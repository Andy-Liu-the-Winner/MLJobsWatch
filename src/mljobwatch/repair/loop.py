"""The repair harness: collect -> decide -> guard -> act -> verify, in rounds.

One round:
1. decide: a fresh LLM conversation gets the task, the evidence bundle, earlier rounds, the
   current `git diff` of /ops and its time limit. It investigates with read-only tools
   (read_file, grep, run_command) and may call try_fix any number of times: the harness
   guard-checks the edits, applies them, re-runs the job and returns the checks and logs to
   the model in the same conversation, so it can fix in several steps. It ends the round with
   submit_decision (its diagnosis; edits are optional once a try_fix has been made).
2. guard: the edits are checked inside the same conversation; a rejected decision goes back
   to the model with the reasons (at most `guard_repairs` times). Citations must be grounded
   in something the model was shown.
3. act: the edits are written, shell scripts must pass `bash -n` (else they are reverted).
4. verify: the job is resubmitted from /ops and checked (verify.run_and_verify). A failed
   verification becomes a new evidence section for the next round.

The loop stops when verification passes, the model escalates, the rounds or the time budget
run out, or the token cap is reached. ANALYSIS.md is written after every applied round, so it
exists even if the agent is stopped from outside.
"""

from __future__ import annotations

import asyncio
import json
import re
import shlex
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from .commands import NODE_RE, Refused, check_command
from .contract import Contract, parse_contract
from .executor import Executor
from .guard import Edit, GuardResult, check_edits, normalize_path, parse_edits
from .prompt import SUBMIT_SPEC, SYSTEM_PROMPT, TOOLS, TRY_SPEC
from .sources import Evidence, Section, collect_evidence
from .verify import VerifyResult, run_and_verify

_SNAPSHOT_PY = r"""
import json, os
out = {}
for root, dirs, files in os.walk('/ops'):
    dirs[:] = [d for d in dirs if d not in ('.git', '__pycache__')]
    for f in files:
        p = os.path.join(root, f)
        if f.endswith('.pyc') or os.path.islink(p) or os.path.getsize(p) > 400000:
            continue
        try:
            out[os.path.relpath(p, '/ops')] = open(p, encoding='utf-8').read()
        except (UnicodeDecodeError, OSError):
            pass
print(json.dumps(out))
"""


CUT_OFF = "replies cut off at the output limit"
RETRYABLE = ("model stopped calling tools", "guard rejected every decision", CUT_OFF)


@dataclass
class RepairConfig:
    budget_s: float = 1350.0  # Harbor gives the agent 1500 s; keep a margin
    max_rounds: int = 4
    max_tool_calls: int = 60  # read-only calls per round; the model often sends several per turn
    decide_timeout_s: float = 1e9  # per round; the default lets one round use all the time left
    max_tries: int = 12  # try_fix calls per trial
    try_output_chars: int = 9000
    carry_reasoning_chars: int = 6000  # tail of a cut-off reply's reasoning sent back to the model
    guard_repairs: int = 3
    tool_output_chars: int = 7000
    max_input_tokens: int = 3_000_000  # per trial; at $0.22/M that is $0.66 at most
    verify_reserve_s: float = 200.0
    verify_cap_s: float = 420.0
    price_in_per_mtok: float = 0.22
    price_out_per_mtok: float = 0.66


@dataclass
class Decision:
    action: str
    payload: dict[str, Any]
    edits: list[Edit] = field(default_factory=list)
    guard: Optional[GuardResult] = None
    citations: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class Outcome:
    verified: bool = False
    escalated: bool = False
    rounds: int = 0
    stop_reason: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    llm_calls: int = 0
    tool_calls: int = 0
    guard_rejections: int = 0
    tries: int = 0  # try_fix runs (edits applied and the job re-run, result shown to the model)
    tries_passed: int = 0
    dead_rounds: int = 0  # rounds that ended with no usable decision
    cut_offs: int = 0  # replies that hit the output limit before any tool call
    edits_applied: int = 0
    code_edits: int = 0
    config_edits: int = 0
    files_changed: list[str] = field(default_factory=list)
    final_checks: list[dict[str, Any]] = field(default_factory=list)
    seconds: float = 0.0
    cost_usd: float = 0.0

    def to_json(self) -> dict[str, Any]:
        return dict(self.__dict__)


def _key(path: str) -> str:
    p = str(path).strip()
    return p[len("/ops/"):] if p.startswith("/ops/") else p


class RepairHarness:
    def __init__(
        self,
        ex: Executor,
        client: Any,
        config: Optional[RepairConfig] = None,
        audit_path: Optional[Path] = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.ex = ex
        self.client = client
        self.cfg = config or RepairConfig()
        self.audit_path = audit_path
        self.clock = clock
        self.out = Outcome()
        self.read_ranges: list[tuple[str, int, int]] = []
        self._cmd_n = 0
        self.last_verify: Optional[VerifyResult] = None
        self.carried_reasoning = ""  # tail of the last cut-off reply's reasoning
        self.applied_notes: list[str] = []
        self.job = "train"
        self.instruction = ""

    # ------------------------------------------------------------------ audit

    def audit(self, kind: str, **data: Any) -> None:
        if self.audit_path is None:
            return
        rec = {"t": round(self.clock() - self.t0, 2), "type": kind, **data}
        with open(self.audit_path, "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")

    # ------------------------------------------------------------------ main

    async def run(self, instruction: str) -> Outcome:
        self.t0 = self.clock()
        end = self.t0 + self.cfg.budget_s
        ev = await collect_evidence(self.ex, instruction)
        self.audit("collect", latest_job=ev.latest_job, job=ev.job_name,
                   sections={s.name: len(s.text) for s in ev.sections})
        pristine = await self._snapshot()
        code, ctext = await self.ex.run(f"cat /ops/jobs/{ev.job_name}/CONTRACT.md", 20)
        contract = parse_contract(ctext if code == 0 else "")
        self.audit("contract", contract=contract.__dict__)
        self.job, self.instruction = ev.job_name, instruction
        history: list[str] = []
        last_diag: Optional[dict[str, Any]] = None
        applied_diag: Optional[dict[str, Any]] = None
        applied_notes = self.applied_notes
        for rnd in range(1, self.cfg.max_rounds + 1):
            if end - self.clock() < self.cfg.verify_reserve_s + 60:
                self.out.stop_reason = "time budget"
                break
            if self.out.input_tokens >= self.cfg.max_input_tokens:
                self.out.stop_reason = "token cap"
                break
            self.out.rounds = rnd
            decide_end = min(self.clock() + self.cfg.decide_timeout_s, end - self.cfg.verify_reserve_s)
            self.out.stop_reason = ""
            tries_before = self.out.tries
            dec = await self._decide(instruction, ev, history, contract, pristine, decide_end, rnd)
            if dec is None:
                self.out.stop_reason = self.out.stop_reason or "no decision"
                if self.out.tries > tries_before:
                    history.append(f"Round {rnd} ended ({self.out.stop_reason}) after {self.out.tries - tries_before} "
                                   "try_fix runs; their edits are still applied (see the git diff).")
                if self.out.stop_reason in RETRYABLE:
                    self.out.dead_rounds += 1
                    note = (f"Round {rnd} ended without a usable decision ({self.out.stop_reason}); nothing "
                            "was changed. Investigate with fewer, targeted reads, then submit real edits.")
                    if self.out.stop_reason == CUT_OFF and self.carried_reasoning:
                        note = (f"Round {rnd} ended because your replies hit the output limit before any tool "
                                "call. Do not reason from scratch again: your reasoning ended like this:\n"
                                f"{self.carried_reasoning}\nStart this round with try_fix on your best hypothesis.")
                    history.append(note)
                    continue
                break
            last_diag = dec.payload
            self.audit("decision", round=rnd, action=dec.action, payload=dec.payload)
            if dec.action == "escalate":
                self.out.escalated = True
                self.out.stop_reason = "escalated"
                break
            if not dec.edits:  # the fix was made with try_fix; keep /ops as it is
                applied_diag = dec.payload
                await self._write_analysis(dec.payload, applied_notes, self.last_verify, ev.job_name)
                self.out.stop_reason = "submitted after try_fix"
                if self.last_verify is not None and self.last_verify.ok:
                    self.out.stop_reason = "verified"
                break
            assert dec.guard is not None
            ok, note = await self._apply(dec)
            applied_notes += [f"{e.path}: {e.note}" for e in dec.edits if e.note]
            if not ok:
                history.append(f"Round {rnd}: your edits were written but failed the shell syntax check and were "
                               f"reverted:\n{note}")
                continue
            applied_diag = dec.payload
            await self._write_analysis(dec.payload, applied_notes, None, ev.job_name)
            vbudget = min(self.cfg.verify_cap_s, end - self.clock() - 30)
            vr = await run_and_verify(self.ex, contract, ev.job_name, instruction, dec.guard.cluster_changed, vbudget)
            self.last_verify = vr
            self.audit("verify", round=rnd, ok=vr.ok, checks=[c.__dict__ for c in vr.checks],
                       job_ids=vr.job_ids, elapsed_s=vr.elapsed_s)
            await self._write_analysis(dec.payload, applied_notes, vr, ev.job_name)
            if vr.ok:
                self.out.verified = True
                self.out.stop_reason = "verified"
                break
            sec = Section(f"round{rnd}", f"Verification after round {rnd}:\n{vr.summary()}\n\n{vr.evidence}")
            sec.text = sec.text[-12000:]
            ev.sections.append(sec)
            history.append(
                f"Round {rnd}: you diagnosed: {str(dec.payload.get('mechanism', ''))[:600]}\n"
                f"Edits applied: {', '.join(dec.guard.files)}. The job was re-run; verification FAILED:\n"
                f"{vr.summary()}\nThe full output is in evidence/round{rnd} (cite it by line).")
        else:
            self.out.stop_reason = self.out.stop_reason or "round limit"
        last_verify = self.last_verify
        self.out.verified = bool(last_verify is not None and last_verify.ok)
        if last_diag is not None and (self.out.escalated or last_verify is None):
            # An escalation after an applied round keeps that round's analysis and adds the outcome.
            base = applied_diag if (self.out.escalated and applied_diag is not None) else last_diag
            note = dict(base)
            if self.out.escalated:
                note["action"] = "escalate"
                note["escalation"] = str(last_diag.get("mechanism", ""))
            await self._write_analysis(note, applied_notes, last_verify, ev.job_name)
        if last_verify is not None:
            self.out.final_checks = [c.__dict__ for c in last_verify.checks]
        code, diff = await self.ex.run("git -C /ops diff --stat 2>&1; git -C /ops status --short 2>&1", 20)
        self.out.seconds = round(self.clock() - self.t0, 1)
        self.out.cost_usd = round(self.out.input_tokens / 1e6 * self.cfg.price_in_per_mtok
                                  + self.out.output_tokens / 1e6 * self.cfg.price_out_per_mtok, 4)
        self.audit("final", outcome=self.out.to_json(), diff=diff[-3000:])
        return self.out

    # ------------------------------------------------------------------ repo

    async def _snapshot(self) -> dict[str, str]:
        code, out = await self.ex.run(f"python3 -c {shlex.quote(_SNAPSHOT_PY)}", 60)
        try:
            return json.loads(out.strip().splitlines()[-1])
        except (ValueError, IndexError):
            return {}

    async def _read_current(self, paths: list[str]) -> dict[str, Optional[str]]:
        cur: dict[str, Optional[str]] = {}
        for rel in paths:
            q = shlex.quote(f"/ops/{rel}")
            code, out = await self.ex.run(
                f"test -f {q} && python3 -c 'import sys;sys.stdout.write(open(sys.argv[1]).read())' {q}", 20)
            cur[rel] = out if code == 0 else None
        return cur

    async def _apply(self, dec: Decision) -> tuple[bool, str]:
        assert dec.guard is not None
        before = await self._read_current(list(dec.guard.files))
        for rel, text in dec.guard.files.items():
            await self.ex.write_file(f"/ops/{rel}", text)
        problems = []
        for rel in dec.guard.shell_files:
            code, out = await self.ex.run(f"bash -n {shlex.quote('/ops/' + rel)} 2>&1", 20)
            if code != 0:
                problems.append(f"{rel}: {out.strip()[-400:]}")
        if problems:
            for rel, text in before.items():
                if text is None:
                    await self.ex.run(f"rm -f {shlex.quote('/ops/' + rel)}", 10)
                else:
                    await self.ex.write_file(f"/ops/{rel}", text)
            self.audit("apply", ok=False, problems=problems)
            return False, "\n".join(problems)
        self.out.edits_applied += len(dec.edits)
        self.out.code_edits += sum(e.kind.value == "code_edit" for e in dec.edits)
        self.out.config_edits += sum(e.kind.value == "config_edit" for e in dec.edits)
        self.out.files_changed = sorted(set(self.out.files_changed) | set(dec.guard.files))
        self.audit("apply", ok=True, files=list(dec.guard.files), cluster_changed=dec.guard.cluster_changed)
        return True, ""

    async def _write_analysis(self, d: dict[str, Any], notes: list[str], vr: Optional[VerifyResult],
                              job: str) -> None:
        cites = ", ".join(f"{c.get('file')}:{c.get('line')}" for c in d.get("citations") or [] if isinstance(c, dict))
        parts = [
            "# Analysis", "",
            "## Mechanism", str(d.get("mechanism", "")).strip(), "",
            "## Evidence", str(d.get("evidence", "")).strip(), "", f"Cited: {cites}" if cites else "", "",
            "## Principle violated", str(d.get("principle", "")).strip(), "",
        ]
        if notes:
            parts += ["## Changes", *[f"- {n}" for n in notes], ""]
        if vr is not None:
            parts += [f"## Check on the live cluster (job `{job}` re-run from /ops)", "```", vr.summary(), "```", ""]
        if d.get("action") == "escalate":
            parts += ["## Outcome", "Escalated: the harness found no further fix inside /ops and the contract.",
                      str(d.get("escalation", "")).strip(), ""]
        try:
            await self.ex.write_file("/ops/ANALYSIS.md", "\n".join(parts))
        except OSError as e:
            self.audit("analysis_write_failed", error=str(e))

    # ------------------------------------------------------------------ decide

    def _user_message(self, instruction: str, ev: Evidence, history: list[str], diff: str, rnd: int,
                      deadline: Optional[float] = None) -> str:
        parts = [f"# Task (round {rnd} of at most {self.cfg.max_rounds})", instruction.strip(), ""]
        if deadline is not None:
            mins = max(0.0, (deadline - self.clock()) / 60)
            parts += ["# Time limit",
                      f"You have {mins:.0f} minutes for this round. Then the harness stops you, and /ops is graded "
                      "as it is at that moment (edits from try_fix stay applied). A try_fix re-runs the job and "
                      "usually takes 1 to 3 minutes. Every tool result shows the time left.", ""]
        parts += [
            "# Evidence collected by the harness (cite as evidence/<source>:<line>)", ev.render(), "",
        ]
        if history:
            parts += ["# Earlier rounds", *history, ""]
        parts += ["# Current `git diff` of /ops (your applied edits so far)", diff.strip() or "(no changes yet)", "",
                  "Investigate as needed, test fixes with try_fix, then call submit_decision."]
        return "\n".join(parts)

    def _grounded(self, cites: Any, ev: Evidence) -> list[dict[str, Any]]:
        good = []
        if not isinstance(cites, list):
            return good
        for c in cites:
            try:
                f, line = _key(str(c["file"])), int(c["line"])
            except (KeyError, TypeError, ValueError):
                continue
            sec = next((s for s in ev.sections if s.file == f), None)
            if sec is not None and 1 <= line <= sec.n_lines:
                good.append(c)
            elif any(_key(rf) == f and lo <= line <= hi for rf, lo, hi in self.read_ranges):
                good.append(c)
        return good

    async def _complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], deadline: float) -> Any:
        last: Optional[Exception] = None
        for attempt in range(2):
            remaining = deadline - self.clock()
            if remaining <= 5:
                raise TimeoutError("decision time budget")
            try:
                resp = await asyncio.wait_for(
                    asyncio.to_thread(self.client.complete, SYSTEM_PROMPT, messages, tools, remaining),
                    timeout=remaining + 5)
            except Exception as e:  # API error or timeout: one retry
                last = e
                self.audit("llm_error", error=f"{type(e).__name__}: {str(e)[:300]}")
                await asyncio.sleep(3)
                continue
            self.out.llm_calls += 1
            self.out.input_tokens += resp.input_tokens
            self.out.output_tokens += resp.output_tokens
            return resp
        raise RuntimeError(f"LLM failed twice: {type(last).__name__}")

    async def _decide(self, instruction: str, ev: Evidence, history: list[str], contract: Contract,
                      pristine: dict[str, str], deadline: float, rnd: int) -> Optional[Decision]:
        code, diff = await self.ex.run("git -C /ops diff 2>&1 | head -300", 20)
        messages: list[dict[str, Any]] = [
            {"role": "user", "content": self._user_message(instruction, ev, history, diff, rnd, deadline)}]
        specs = TOOLS + [TRY_SPEC, SUBMIT_SPEC]
        n_tools = 0
        repairs = 0
        nudges = 0  # replies in a row with no tool call
        force_action = False  # after a cut-off reply, offer only try_fix and submit_decision
        while True:
            if self.out.input_tokens >= self.cfg.max_input_tokens:
                self.out.stop_reason = "token cap"
                return None
            try:
                act_only = force_action or n_tools >= self.cfg.max_tool_calls
                offered = [TRY_SPEC, SUBMIT_SPEC] if act_only else specs
                resp = await self._complete(messages, offered, deadline)
            except TimeoutError:
                self.out.stop_reason = "decision timeout"
                return None
            except RuntimeError as e:
                self.out.stop_reason = str(e)
                return None
            self.audit("llm", round=rnd, text=(resp.text or "")[:1500],
                       calls=[{"name": c.name, "input": c.input} for c in resp.tool_calls],
                       in_tok=resp.input_tokens, out_tok=resp.output_tokens,
                       stop=getattr(resp, "stop_reason", ""), reasoning_chars=len(getattr(resp, "reasoning", "") or ""))
            if not resp.tool_calls:
                nudges += 1
                cut = getattr(resp, "stop_reason", "") == "length"
                text = resp.text or ""
                if cut:
                    # The provider drops hidden reasoning from the next request, so a cut-off reply would
                    # otherwise leave the model nothing to continue from: it starts over and is cut off again.
                    self.out.cut_offs += 1
                    thought = (getattr(resp, "reasoning", "") or "") + ("\n" + text if text else "")
                    n = self.cfg.carry_reasoning_chars
                    self.carried_reasoning = ("[...] " + thought[-n:]) if len(thought) > n else thought
                    if self.carried_reasoning.strip():
                        text = ("[My reasoning so far; the reply was cut off at the output limit]\n"
                                + self.carried_reasoning)
                if nudges > 2:
                    self.out.stop_reason = CUT_OFF if cut else "model stopped calling tools"
                    return None
                messages.append({"role": "assistant", "text": text, "tool_calls": [], "raw": resp.raw})
                if cut:
                    force_action = True
                    note = ("Your reply hit the output limit before any tool call. Your reasoning so far is above; "
                            "do not start over. Reason in a few sentences at most, then call try_fix with your best "
                            "hypothesis now (or submit_decision). Only these two tools are offered for this turn.")
                else:
                    note = "Call a tool, or call submit_decision with your decision."
                messages.append({"role": "user", "content": note})
                continue
            nudges = 0
            force_action = False
            messages.append({"role": "assistant", "text": resp.text, "tool_calls": list(resp.tool_calls),
                             "raw": resp.raw})
            results = []
            decided: Optional[Decision] = None
            for c in resp.tool_calls:
                args = c.input if isinstance(c.input, dict) else {}
                if c.name == SUBMIT_SPEC["name"]:
                    if decided is not None:
                        results.append({"id": c.id, "content": "ignored: one decision per turn", "is_error": True})
                        continue
                    dec, problem = await self._check_submit(args, ev, contract, pristine)
                    if problem is None:
                        decided = dec
                        results.append({"id": c.id, "content": "accepted", "is_error": False})
                    else:
                        self.out.guard_rejections += 1
                        self.audit("guard_reject", round=rnd, reasons=problem)
                        results.append({"id": c.id, "is_error": True,
                                        "content": f"decision rejected by the guard:\n{problem}\n"
                                                   "Fix it and call submit_decision again."})
                        repairs += 1
                    continue
                if c.name == TRY_SPEC["name"]:
                    text, is_err = await self._try_fix(args, contract, pristine, deadline, rnd)
                    results.append({"id": c.id, "content": text, "is_error": is_err})
                    continue
                if n_tools >= self.cfg.max_tool_calls:
                    results.append({"id": c.id, "content": "tool budget for this round is used up; call "
                                                           "submit_decision now", "is_error": True})
                    continue
                n_tools += 1
                self.out.tool_calls += 1
                text, is_err = await self._tool(c.name, args)
                results.append({"id": c.id, "content": text, "is_error": is_err})
                self.audit("tool", round=rnd, name=c.name, input=args, is_error=is_err, output=text[:1500])
            left = self.cfg.max_tool_calls - n_tools
            if results:
                note = f"[time left this round: {max(0.0, (deadline - self.clock()) / 60):.1f} minutes"
                if 0 < left <= 10:
                    note += f"; {left} read-only tool calls left, then only try_fix and submit_decision"
                results[-1] = dict(results[-1], content=f"{results[-1]['content']}\n{note}]")
            messages.append({"role": "tool", "results": results})
            if decided is not None:
                return decided
            if repairs > self.cfg.guard_repairs:
                self.out.stop_reason = "guard rejected every decision"
                return None

    async def _check_submit(self, args: dict[str, Any], ev: Evidence, contract: Contract,
                            pristine: dict[str, str]) -> tuple[Optional[Decision], Optional[str]]:
        action = args.get("action")
        if action not in ("edit_and_rerun", "escalate"):
            return None, "action must be edit_and_rerun or escalate"
        for k, n in (("mechanism", 60), ("principle", 25)):
            v = args.get(k)
            if not isinstance(v, str) or len(v.strip()) < n or "placeholder" in v.lower():
                return None, (f"`{k}` must explain the case in full sentences (at least {n} characters, "
                              "no placeholders)")
        cites = self._grounded(args.get("citations"), ev)
        if not cites:
            return None, ("none of the citations points at a line you were shown (cite evidence/<source>:<line>, "
                          "or a file and line you read with read_file or grep)")
        if action == "escalate":
            return Decision("escalate", args, citations=cites), None
        if not args.get("edits") and self.out.tries > 0:  # keep the edits made with try_fix
            return Decision("edit_and_rerun", args, citations=cites), None
        edits, problems = parse_edits(args.get("edits"))
        if problems:
            return None, "\n".join(problems)
        rels = []
        for e in edits:
            r = normalize_path(e.path)
            if r is not None:
                rels.append(r)
        current = await self._read_current(sorted(set(rels)))
        verdict = check_edits(edits, current, pristine, contract)
        if not verdict.ok:
            return None, "\n".join(verdict.reasons)
        return Decision("edit_and_rerun", args, edits=edits, guard=verdict, citations=cites), None

    # ------------------------------------------------------------------ try_fix

    async def _try_fix(self, args: dict[str, Any], contract: Contract, pristine: dict[str, str],
                       deadline: float, rnd: int) -> tuple[str, bool]:
        """Guard-check and apply the edits, re-run the job, and return the result to the model.
        The edits stay applied; the model undoes or changes them with another try_fix."""
        if self.out.tries >= self.cfg.max_tries:
            return f"try_fix limit reached ({self.cfg.max_tries} per task); call submit_decision", True
        edits, problems = parse_edits(args.get("edits"))
        if not problems and not edits:
            problems = ["give at least one edit"]
        if not problems:
            rels = sorted({r for r in (normalize_path(e.path) for e in edits) if r is not None})
            verdict = check_edits(edits, await self._read_current(rels), pristine, contract)
            problems = [] if verdict.ok else list(verdict.reasons)
        if problems:
            self.out.guard_rejections += 1
            self.audit("guard_reject", round=rnd, source="try_fix", reasons="\n".join(problems))
            return "try_fix rejected by the guard; nothing was changed:\n" + "\n".join(problems), True
        dec = Decision("edit_and_rerun", args, edits=edits, guard=verdict)
        ok, note = await self._apply(dec)
        if not ok:
            return f"your edits failed the shell syntax check and were reverted:\n{note}", True
        self.applied_notes += [f"{e.path}: {e.note}" for e in edits if e.note]
        diag = str(args.get("hypothesis", "")).strip()
        await self._write_analysis({"mechanism": diag, "principle": "", "evidence": "", "citations": []},
                                   self.applied_notes, None, self.job)
        vbudget = min(self.cfg.verify_cap_s, deadline - self.clock() - 20)
        if vbudget < 60:
            return "edits applied, but too little time is left to re-run the job; call submit_decision", False
        vr = await run_and_verify(self.ex, contract, self.job, self.instruction, verdict.cluster_changed, vbudget)
        self.last_verify = vr
        self.out.tries += 1
        self.out.tries_passed += int(vr.ok)
        self.audit("try", round=rnd, n=self.out.tries, ok=vr.ok, files=list(verdict.files),
                   checks=[c.__dict__ for c in vr.checks], job_ids=vr.job_ids, elapsed_s=vr.elapsed_s)
        vfile = f"try/{self.out.tries}"
        lines = f"{vr.summary()}\n\n{vr.evidence}".splitlines()
        self.read_ranges.append((vfile, 1, len(lines)))
        body = "\n".join(f"{i:4d}| {line}" for i, line in enumerate(lines, 1))
        head = ("ALL CHECKS PASSED. Your edits stay applied. Call submit_decision with your diagnosis "
                "(edits can be empty) to finish." if vr.ok else
                "Some checks FAILED. Your edits stay applied: change or undo them with another try_fix "
                "(swap old_text and new_text to undo).")
        n = self.cfg.try_output_chars
        if len(body) > n:
            body = body[: n // 2] + f"\n[... {len(body) - n} characters cut ...]\n" + body[-n // 2:]
        return f"{head}\nJob re-run in {vr.elapsed_s:.0f} s. Result (cite as {vfile}:<line>):\n{body}", False

    # ------------------------------------------------------------------ tools

    def _clip(self, text: str) -> str:
        n = self.cfg.tool_output_chars
        if len(text) <= n:
            return text
        return text[: n * 2 // 3] + f"\n[... {len(text) - n} characters cut ...]\n" + text[-n // 3:]

    async def _tool(self, name: str, args: dict[str, Any]) -> tuple[str, bool]:
        node = args.get("node") or None
        if node is not None and (not isinstance(node, str) or not NODE_RE.match(node)):
            return f"bad node name {node!r}", True

        def on(cmd: str) -> str:
            if node in (None, "main", "localhost"):
                return cmd
            return f"ssh -o BatchMode=yes -o ConnectTimeout=5 {shlex.quote(node)} {shlex.quote(cmd)}"

        if name == "read_file":
            path = str(args.get("path", ""))
            try:
                start = max(1, int(args.get("start_line") or 1))
                end = int(args.get("end_line") or start + 199)
            except (TypeError, ValueError):
                return "start_line and end_line must be integers", True
            end = max(start, min(end, start + 399))
            q = shlex.quote(path)
            code, out = await self.ex.run(on(f"sed -n '{start},{end}p' {q} | nl -ba -v {start} -w5 -s'| '"), 30)
            if code != 0 or not out.strip():
                code2, err = await self.ex.run(on(f"test -e {q} && wc -l {q} || echo 'no such file'"), 15)
                return f"nothing read from {path} lines {start}-{end}: {err.strip()}", True
            n_read = len(out.rstrip("\n").splitlines())
            self.read_ranges.append((path, start, start + n_read - 1))
            return self._clip(f"{path} lines {start}-{start + n_read - 1}:\n{out}"), False
        if name == "grep":
            pattern, path = str(args.get("pattern", "")), str(args.get("path", ""))
            if not pattern or not path:
                return "pattern and path are required", True
            code, out = await self.ex.run(
                on(f"grep -rnE --binary-files=without-match -- {shlex.quote(pattern)} {shlex.quote(path)} "
                   f"| head -120"), 30)
            for line in out.splitlines():
                m = re.match(r"^([^:]+):(\d+):", line)
                if m:
                    self.read_ranges.append((m.group(1), int(m.group(2)), int(m.group(2))))
            return self._clip(out or "(no matches)"), False
        if name == "run_command":
            try:
                cmd = check_command(str(args.get("command", "")), node)
            except Refused as e:
                return f"refused: {e}", True
            code, out = await self.ex.run(cmd, 120)
            self._cmd_n += 1
            vfile = f"cmd/{self._cmd_n}"
            lines = (out.rstrip() or "(no output)").splitlines()
            self.read_ranges.append((vfile, 1, len(lines)))
            body = "\n".join(f"{i:4d}| {line}" for i, line in enumerate(lines, 1))
            return self._clip(f"[exit {code}] output (cite as {vfile}:<line>):\n{body}"), code != 0
        return f"unknown tool {name}", True
