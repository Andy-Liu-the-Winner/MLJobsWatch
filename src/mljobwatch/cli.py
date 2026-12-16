"""mljobwatch command line: pass, loop, status, register, resolve, alert, node-event, triggers,
tools, fix.

Exit codes for `pass`/`loop`: 0 clean, 1 degraded (Slurm blind, no heartbeat), 2 something
escalated or needs a human this pass (takes precedence over 1).
`fix ...`: 0 done, 2 (`fix run`) the ticket ended escalated or failed, 3 bad input (unknown
ticket, transition not allowed, bad run.yaml).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from typing import Callable, Optional, Sequence

from . import actions
from .config import ConfigError, load_run, load_runs
from .runner import PassLocked, PassReport, run_pass
from .state import StateError, list_states, load_state
from .types import Policy, SlurmClient


class PolicyUnavailable(Exception):
    """The requested policy cannot be built (missing package, missing API key, bad name)."""


def make_policy(name: str, model: Optional[str] = None, provider: Optional[str] = None) -> tuple[Policy, Policy]:
    """(policy, rule_policy) for --policy rules|naive|llm. Imported lazily. `provider` is
    "anthropic" or "openai" (OpenAI-compatible: OPENAI_API_KEY, OPENAI_BASE_URL)."""
    from .policy_rules import RulePolicy

    rules = RulePolicy()
    if name == "rules":
        return rules, rules
    if name == "naive":
        from .policy_naive import NaivePolicy

        return NaivePolicy(), rules
    if name == "llm":
        from .llm.client import LLMUnavailable, make_client
        from .llm.policy import LLMPolicy

        try:
            client = make_client(provider, model)
        except LLMUnavailable as e:
            raise PolicyUnavailable(str(e)) from None
        return LLMPolicy(client, fallback=rules), rules
    raise PolicyUnavailable(f"unknown policy {name!r}")


def format_status(state) -> str:
    v = (state.verification or {}).get("status")
    if state.attempts and v is None:
        flags = [a.verified for a in state.attempts if a.verified is not None]
        v = ("verified" if flags[-1] else "failed") if flags else None
    verified = {"verified": "yes", "failed": "no", "pending": "pending", None: "-"}.get(v, str(v))
    parts = [
        state.run_id,
        f"attempt={state.attempt}",
        f"job={state.job_id or '-'}",
        f"state={state.last_state or '-'}",
        f"step={state.last_step if state.last_step is not None else '-'}",
        f"action={state.last_action or '-'}",
        f"verified={verified}",
        f"escalated={'yes' if state.escalated else 'no'}",
    ]
    if state.escalated and state.needs_attention and "job cancelled" in state.needs_attention:
        parts[-1] += " (job cancelled)"
    if state.needs_attention:
        parts.append("ATTENTION")
    if state.pending_action:
        parts.append("intent-pending")
    return " ".join(parts)


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--runs", required=True, help="directory of run.yaml files")
    p.add_argument("--state-dir", required=True)
    p.add_argument("--act", action="store_true", help="act (default: observe only)")
    p.add_argument("--policy", choices=["rules", "naive", "llm"], default="rules")
    p.add_argument("--model", default=None)
    p.add_argument("--provider", choices=["anthropic", "openai"], default=None,
                   help="LLM provider (default: $MLJW_LLM_PROVIDER or anthropic); openai = any "
                        "OpenAI-compatible server via OPENAI_BASE_URL and OPENAI_API_KEY")
    p.add_argument("--max-submitted", type=int, default=8)
    p.add_argument("--only", action="append", default=None, metavar="RUN_ID",
                   help="pass over these runs only (an event-driven pass after an alert); repeatable")
    p.add_argument("--library", default=None, metavar="DIR",
                   help="tool library whose person-approved detectors run on every pass")


def _tools_cmd(args, out) -> int:
    from .library import LibraryError, ToolLibrary

    lib = ToolLibrary(args.library)
    try:
        if args.action == "list":
            for e in sorted(lib.entries().values(), key=lambda e: (e.status, e.name)):
                print(f"{e.name:32} {e.level:9} {e.status:16} uses={e.uses} solved={e.solved_uses} "
                      f"calls={e.calls} failed={e.failed_calls}  {e.description[:70]}", file=out)
            return 0
        if args.action == "prune":
            gone = lib.prune(args.min_uses, args.max_fail_rate)
            print("retired: " + (", ".join(gone) or "none"), file=out)
            return 0
        if not args.name:
            print(f"error: `tools {args.action}` needs a tool name", file=sys.stderr)
            return 3
        if args.action == "show":
            e = lib.entries().get(args.name)
            if e is None:
                raise LibraryError(f"no tool named {args.name!r}")
            print(json.dumps(e.to_json(), indent=1), file=out)
            print("--- script ---\n" + lib.script(args.name), file=out)
            return 0
        if args.action == "approve":
            e = lib.approve(args.name, args.by)
        elif args.action == "promote":
            e = lib.promote(args.name, args.by, args.source, args.severity)
        else:
            e = lib.retire(args.name)
        print(f"{e.name}: level={e.level} status={e.status}", file=out)
        return 0
    except LibraryError as e:
        print(f"error: {e}", file=sys.stderr)
        return 3


def _fix_parser(sub) -> None:
    fx = sub.add_parser("fix", help="tiered fixing: fix tickets (list, show, approve, reject, run) and recipes")
    fsub = fx.add_subparsers(dest="fix_cmd", required=True)
    fl = fsub.add_parser("list", help="one line per fix ticket")
    fl.add_argument("--state-dir", required=True)
    fl.add_argument("--run-id", default=None)
    fl.add_argument("--status", default=None, choices=[s.value for s in _ticket_status()])
    fs = fsub.add_parser("show", help="print a ticket as JSON and its patch path")
    fs.add_argument("ticket_id")
    fs.add_argument("--state-dir", required=True)
    fa = fsub.add_parser("approve", help="approve a ticket awaiting approval (the next pass applies it)")
    fa.add_argument("ticket_id")
    fa.add_argument("--state-dir", required=True)
    fa.add_argument("--by", required=True, metavar="NAME", help="who approves (recorded)")
    fr = fsub.add_parser("reject", help="reject a queued ticket or one awaiting approval")
    fr.add_argument("ticket_id")
    fr.add_argument("--state-dir", required=True)
    fr.add_argument("--by", required=True, metavar="NAME", help="who rejects (recorded)")
    fr.add_argument("--reason", default="")
    fw = fsub.add_parser("run", help="work on one queued ticket (recipe or LLM repair, canary, commit)")
    fw.add_argument("ticket_id")
    fw.add_argument("--state-dir", required=True)
    fw.add_argument("--run", required=True, metavar="RUN_YAML", help="the run.yaml of the ticket's run")
    fw.add_argument("--llm", action="store_true", help="allow the LLM repair harness (default: recipes only)")
    fw.add_argument("--model", default=None)
    fw.add_argument("--provider", choices=["anthropic", "openai"], default=None,
                    help="LLM provider (default: $MLJW_LLM_PROVIDER or anthropic)")
    fc = fsub.add_parser("recipes", help="fix recipes: list, approve, retire")
    fc.add_argument("action", choices=["list", "approve", "retire"])
    fc.add_argument("recipe_id", nargs="?", default=None)
    g = fc.add_mutually_exclusive_group(required=True)
    g.add_argument("--state-dir", help="use <state-dir>/recipes")
    g.add_argument("--recipes-dir", help="the recipe store (fix.recipes_dir)")
    fc.add_argument("--by", default=None, metavar="NAME", help="approve: who approves (recorded)")
    fc.add_argument("--status", default=None, choices=["candidate", "approved", "retired"])


def _ticket_status():
    from .fixflow.model import TicketStatus

    return TicketStatus


def _format_ticket(t) -> str:
    return (f"{t.ticket_id} status={t.status.value} run={t.run_id} attempt={t.attempt} "
            f"tier={t.tier if t.tier is not None else '-'} root={t.fingerprint_root or '-'} "
            f"approved_by={t.approved_by or '-'} created={t.created_at:.0f}")


def _fix_cmd(args, out, slurm: Optional[SlurmClient], clock: Callable[[], float]) -> int:
    from .fixflow import handoff, recipes, tickets, worker
    from .fixflow.model import TicketStatus

    try:
        if args.fix_cmd == "list":
            status = TicketStatus(args.status) if args.status else None
            for t in tickets.list_tickets(args.state_dir, run_id=args.run_id, status=status):
                print(_format_ticket(t), file=out)
            return 0
        if args.fix_cmd == "recipes":
            book = recipes.RecipeBook(args.recipes_dir or os.path.join(args.state_dir, "recipes"))
            if args.action == "list":
                for r in book.list(args.status):
                    print(f"{r.recipe_id} status={r.status} tier={r.tier} root={r.fingerprint_root} "
                          f"uses={r.uses} successes={r.successes} source={r.source_ticket or '-'} "
                          f"approved_by={r.approved_by or '-'}", file=out)
                return 0
            if not args.recipe_id:
                print(f"error: `fix recipes {args.action}` needs a recipe id", file=sys.stderr)
                return 3
            if args.action == "approve":
                if not args.by:
                    print("error: `fix recipes approve` needs --by NAME", file=sys.stderr)
                    return 3
                r = book.approve(args.recipe_id, args.by)
            else:
                r = book.retire(args.recipe_id)
            print(f"{r.recipe_id}: status={r.status}", file=out)
            return 0
        if args.fix_cmd == "show":
            t = tickets.load(args.state_dir, args.ticket_id)
            print(json.dumps(t.to_json(), indent=1, sort_keys=True), file=out)
            print(f"patch: {t.patch_path or '-'}", file=out)
            return 0
        if args.fix_cmd == "approve":
            t = tickets.load(args.state_dir, args.ticket_id)
            if t.status is not TicketStatus.AWAITING_APPROVAL:
                print(f"error: ticket {t.ticket_id} is {t.status.value}, not awaiting_approval", file=sys.stderr)
                return 3
            t.approved_by = args.by
            handoff.move(args.state_dir, t, TicketStatus.APPROVED, clock(), by=args.by, note="approved by a person")
            print(_format_ticket(t), file=out)
            return 0
        if args.fix_cmd == "reject":
            t = tickets.load(args.state_dir, args.ticket_id)
            handoff.move(args.state_dir, t, TicketStatus.REJECTED, clock(), by=args.by,
                         note=f"rejected: {args.reason}" if args.reason else "rejected")
            print(_format_ticket(t), file=out)
            return 0
        if args.fix_cmd == "run":
            run = load_run(args.run)
            if run.fix is None:
                print(f"error: {args.run} has no fix: section", file=sys.stderr)
                return 3
            t = tickets.load(args.state_dir, args.ticket_id)
            if t.run_id != run.run_id:
                print(f"error: ticket {t.ticket_id} belongs to run {t.run_id}, not {run.run_id}", file=sys.stderr)
                return 3
            client = None
            if args.llm:
                from .llm.client import LLMUnavailable, make_client

                try:
                    client = make_client(args.provider, args.model)
                except LLMUnavailable as e:
                    raise PolicyUnavailable(str(e)) from None
            if slurm is None:
                from .slurm import RealSlurm

                slurm = RealSlurm()
            t = worker.process_ticket(args.state_dir, args.ticket_id, run, slurm, client)
            print(_format_ticket(t), file=out)
            return 2 if t.status in (TicketStatus.ESCALATED, TicketStatus.FAILED) else 0
    except (KeyError, ValueError) as e:  # TicketError, TransitionError, ConfigError, unknown recipe
        print(f"error: {e.args[0] if isinstance(e, KeyError) and e.args else e}", file=sys.stderr)
        return 3
    print(f"error: unknown fix command {args.fix_cmd!r}", file=sys.stderr)
    return 3


def _print_report(rep: PassReport, out) -> None:
    for r in rep.runs:
        print(f"{r.run_id} attempt={r.attempt} job={r.job_id or '-'} state={r.state or '-'} "
              f"action={r.action or '-'} {r.note}".rstrip(), file=out)
    for e in rep.errors:
        print(f"error: {e}", file=out)
    for fb in rep.llm_fallbacks:
        print(f"warning: policy fell back to the rules: {fb}", file=out)
    if rep.degraded:
        print("DEGRADED: " + "; ".join(rep.degraded_reasons), file=out)
    if rep.escalated:
        print("ESCALATED: " + ", ".join(rep.escalated), file=out)
    if rep.attention:
        print("NEEDS ATTENTION: " + ", ".join(rep.attention), file=out)
    if rep.fix_tickets:
        print("FIX TICKETS OPENED: " + ", ".join(rep.fix_tickets), file=out)
    for node, why in sorted(rep.suspect_nodes.items()):
        print(f"suspect node {node}: {why}", file=out)
    if rep.slurm_calls:
        print("slurm calls: " + ", ".join(f"{k}={v}" for k, v in rep.slurm_calls.items()), file=out)


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    slurm: Optional[SlurmClient] = None,
    deps=None,
    policy_factory: Callable[[str, Optional[str]], tuple[Policy, Policy]] = make_policy,
    clock: Callable[[], float] = time.time,
    out=None,
) -> int:
    out = out or sys.stdout
    ap = argparse.ArgumentParser(prog="mljobwatch")
    sub = ap.add_subparsers(dest="cmd", required=True)
    _common(sub.add_parser("pass", help="one monitor pass"))
    lp = sub.add_parser("loop", help="repeat passes")
    _common(lp)
    lp.add_argument("--interval", type=float, default=120.0)
    lp.add_argument("--max-passes", type=int, default=None)
    st = sub.add_parser("status", help="one line per run")
    st.add_argument("--state-dir", required=True)
    rg = sub.add_parser("register", help="register a run.yaml, optionally with an existing job id")
    rg.add_argument("run_yaml")
    rg.add_argument("--state-dir", required=True)
    rg.add_argument("--job-id", default=None)
    rg.add_argument("--attempt", type=int, default=1)
    rg.add_argument("--runs", default=None, help="copy run.yaml into this runs directory")
    rs = sub.add_parser("resolve", help="manually resolve an unresolved submit intent")
    rs.add_argument("run_id")
    rs.add_argument("--state-dir", required=True)
    g = rs.add_mutually_exclusive_group(required=True)
    g.add_argument("--job-id")
    g.add_argument("--abandon", action="store_true", help="the submission never happened")
    al = sub.add_parser("alert", help="post an alert for a run; the next pass that reaches it reads it")
    al.add_argument("run_id")
    al.add_argument("--state-dir", required=True)
    al.add_argument("--source", required=True, choices=["scheduler", "resources", "training", "process", "storage"])
    al.add_argument("--name", required=True, help="snake_case alert name, e.g. node_unhealthy")
    al.add_argument("--detail", default="")
    al.add_argument("--severity", choices=["info", "warning", "critical"], default="warning")
    ne = sub.add_parser("node-event", help="record a node event (called by a Slurm trigger); the next pass "
                                           "treats the node as suspect for an hour")
    ne.add_argument("--state-dir", required=True)
    ne.add_argument("--event", required=True, choices=["down", "drain", "fail"])
    ne.add_argument("--nodes", required=True, help="node names or a Slurm hostlist, e.g. c[1-3],gpu7")
    ne.add_argument("--detail", default="")
    tl = sub.add_parser("tools", help="the repair tool library: list, show, approve, promote, retire, prune")
    tl.add_argument("action", choices=["list", "show", "approve", "promote", "retire", "prune"])
    tl.add_argument("name", nargs="?", default=None)
    tl.add_argument("--library", required=True, metavar="DIR")
    tl.add_argument("--by", default=os.environ.get("USER", ""), help="who approves or promotes (recorded)")
    tl.add_argument("--source", default="training", choices=["scheduler", "resources", "training", "process",
                                                             "storage"], help="promote: alert source")
    tl.add_argument("--severity", default="warning", choices=["info", "warning", "critical"])
    tl.add_argument("--min-uses", type=int, default=5)
    tl.add_argument("--max-fail-rate", type=float, default=0.5)
    tg = sub.add_parser("triggers", help="print the shell lines that register Slurm triggers for node "
                                         "down/drain/fail events (run them yourself as SlurmUser or root)")
    tg.add_argument("--state-dir", required=True)
    tg.add_argument("--mljobwatch", default="mljobwatch", help="path to the mljobwatch executable")
    _fix_parser(sub)
    args = ap.parse_args(argv)

    try:
        if args.cmd == "status":
            for s in list_states(args.state_dir):
                print(format_status(s), file=out)
            return 0
        if args.cmd == "register":
            run = load_run(args.run_yaml)
            if args.runs:
                os.makedirs(args.runs, exist_ok=True)
                dst = os.path.join(args.runs, os.path.basename(args.run_yaml))
                if os.path.abspath(dst) != os.path.abspath(args.run_yaml):
                    shutil.copyfile(args.run_yaml, dst)
            s = load_state(args.state_dir, run.run_id)
            if s.job_id is not None or s.pending_action:
                print(f"{run.run_id} already registered (job {s.job_id})", file=out)
                return 1
            if args.job_id:
                s.attempt, s.job_id, s.submitted_by_monitor = args.attempt, str(args.job_id), False
            s.save()
            print(format_status(s), file=out)
            return 0
        if args.cmd == "alert":
            from .sources.external import BadAlert, post_alert

            try:
                path = post_alert(args.state_dir, args.run_id, args.source, args.name, args.detail, args.severity)
            except BadAlert as e:
                print(f"error: {e}", file=sys.stderr)
                return 3
            print(f"alert queued: {path}", file=out)
            return 0
        if args.cmd == "node-event":
            from .fleet import post_node_event
            from .slurm import expand_nodelist

            try:
                path = post_node_event(args.state_dir, expand_nodelist(args.nodes.replace(" ", ",")), args.event,
                                       args.detail)
            except ValueError as e:
                print(f"error: {e}", file=sys.stderr)
                return 3
            print(f"node event queued: {path}", file=out)
            return 0
        if args.cmd == "tools":
            return _tools_cmd(args, out)
        if args.cmd == "fix":
            return _fix_cmd(args, out, slurm, clock)
        if args.cmd == "triggers":
            from .fleet import strigger_commands

            print("# Register Slurm triggers that push node events into the monitor (no polling).", file=out)
            print("# Review, then run as SlurmUser or root. `strigger --get` lists them.", file=out)
            for line in strigger_commands(os.path.abspath(args.mljobwatch) if os.sep in args.mljobwatch
                                          else args.mljobwatch, os.path.abspath(args.state_dir)):
                print(line, file=out)
            return 0
        if args.cmd == "resolve":
            s = load_state(args.state_dir, args.run_id, create=False)
            if s is None or not s.pending_action:
                print("no unresolved intent", file=out)
                return 1
            if args.job_id:
                actions.adopt_submission(s, args.job_id, s.pending_action, time.time())
            else:
                s.pending_action = None
                s.needs_attention = None
                s.save()
            print(format_status(s), file=out)
            return 0

        runs = load_runs(args.runs)
        if args.provider is None:
            policy, rule_policy = policy_factory(args.policy, args.model)
        else:
            policy, rule_policy = policy_factory(args.policy, args.model, args.provider)
        if slurm is None:
            from .slurm import RealSlurm

            slurm = RealSlurm()
        library = None
        if args.library:
            from .library import ToolLibrary

            library = ToolLibrary(args.library)
        n = 0
        while True:
            try:
                rep = run_pass(runs, slurm, policy, rule_policy, args.state_dir, args.act, clock(),
                               deps=deps, max_submitted=args.max_submitted, only=args.only, library=library)
            except PassLocked:
                print("another pass holds the state-dir lock", file=out)
                rep = None
            if rep is not None:
                _print_report(rep, out)
            code = 1 if rep is None else rep.exit_code
            n += 1
            if args.cmd == "pass" or (args.max_passes is not None and n >= args.max_passes):
                return code
            time.sleep(args.interval)
    except (ConfigError, StateError, PolicyUnavailable) as e:
        print(f"error: {e}", file=sys.stderr)
        return 3
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
