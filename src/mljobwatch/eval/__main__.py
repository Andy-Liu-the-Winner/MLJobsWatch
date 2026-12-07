"""python -m mljobwatch.eval {run,replay,score,validate,suite,stability,score-suite,visualize,babel-preflight,babel-run}

The 14-scenario benchmark of implementation_detail.md:
  suite            Tier 2: scenarios x trials x {harness, shell, script} on the simulated cluster
  stability        offline replay of recorded decisions, K=5, for decision stability
  score-suite      every Section 5 metric -> summary.json, runs.json, report.md
  visualize        Figures 1-6 (PNG 300 dpi, PDF, SVG) and dashboard.html
  babel-preflight  Tier 1: shared-path, Slurm and GPU check on Babel
  babel-run        Tier 1: selected live test cases on Babel, at most 3 active at once

Older matrix commands:

  run       run the fault matrix on the simulated cluster (blinded), then check blinding
  replay    replay every recorded decision K times through the given policies (offline)
  score     join audits with the scorer-only ground truth; write summary.json and report.md
  validate  scan everything the monitor could see for leaked ground-truth labels
  live-prepare / live-collect   the same blinded matrix on a real Slurm cluster (see eval/live.py)

Exit codes: 0 ok, 1 blinding violation, 3 bad arguments or unavailable LLM provider.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Optional, Sequence


def _csv(s: Optional[str]) -> Optional[list[str]]:
    return [x.strip() for x in s.split(",") if x.strip()] if s else None


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m mljobwatch.eval", fromfile_prefix_chars="@")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run the fault matrix on the simulated cluster")
    r.add_argument("--out", required=True)
    r.add_argument("--faults", help="comma-separated fault types (default: MVP set + negative controls)")
    r.add_argument("--conditions", default="naive,rules,llm")
    r.add_argument("--trials", type=int, default=5)
    r.add_argument("--ranks", help="comma-separated ranks to sweep (default: each fault's own)")
    r.add_argument("--positions", help="before_first_checkpoint,after_first_checkpoint")
    r.add_argument("--no-negative-controls", action="store_true")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--provider", choices=["anthropic", "openai"], default=None)
    r.add_argument("--model", default=None)
    r.add_argument("--mock-llm", action="store_true",
                   help="use the built-in deterministic stand-in instead of a real model (smoke tests)")

    p = sub.add_parser("replay", help="offline replay, K repeats per decision")
    p.add_argument("--out", required=True)
    p.add_argument("--conditions", default=None, help="whose audits to replay (default: all)")
    p.add_argument("--policies", default=None, help="naive,rules,llm,recorded (default: each condition's own)")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--provider", choices=["anthropic", "openai"], default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--mock-llm", action="store_true")

    s = sub.add_parser("score", help="write summary.json and report.md")
    s.add_argument("--out", required=True)
    s.add_argument("--prices", default=None,
                   help='JSON {"<model id>": {"input_per_mtok": USD, "output_per_mtok": USD}}')

    v = sub.add_parser("validate", help="blinding check")
    v.add_argument("--out", required=True)

    lp = sub.add_parser("live-prepare", help="write blinded run.yaml files, launchers and fault files")
    lp.add_argument("--out", required=True)
    lp.add_argument("--run-root", required=True, help="shared-storage directory for the run directories")
    lp.add_argument("--sbatch-template", required=True, help="for example workload/train.sbatch")
    lp.add_argument("--workload-dir", required=True, help="directory holding train.py")
    lp.add_argument("--faults")
    lp.add_argument("--positions", help="before_first_checkpoint,after_first_checkpoint")
    lp.add_argument("--conditions", default="naive,rules,llm")
    lp.add_argument("--trials", type=int, default=5)
    lp.add_argument("--seed", type=int, default=0)
    lp.add_argument("--no-negative-controls", action="store_true")
    lc = sub.add_parser("live-collect", help="read injection times and sacct accounting after live runs")
    lc.add_argument("--out", required=True)

    # ---- the 14-scenario benchmark (implementation_detail.md)
    su = sub.add_parser("suite", help="Tier 2: 14 scenarios x trials x conditions on the simulated cluster")
    su.add_argument("--out", required=True)
    su.add_argument("--scenarios", help="comma-separated scenario names or numbers (default: all 14)")
    su.add_argument("--conditions", default="harness,shell,script")
    su.add_argument("--trials", type=int, default=5)
    su.add_argument("--workers", type=int, default=1)
    su.add_argument("--seed", type=int, default=0)
    _llm_args(su)

    st = sub.add_parser("stability", help="offline replay: 5x decision stability from recorded snapshots")
    st.add_argument("--out", required=True)
    st.add_argument("--conditions", default="harness,shell,script")
    st.add_argument("--k", type=int, default=5)
    st.add_argument("--max-cases", type=int, default=None)
    _llm_args(st)

    ss = sub.add_parser("score-suite", help="write summary.json, runs.json and report.md for a suite")
    ss.add_argument("--out", required=True)
    ss.add_argument("--prices", default=None)

    vz = sub.add_parser("visualize", help="figures (PNG 300 dpi + PDF + SVG) and dashboard.html")
    vz.add_argument("--out", required=True)
    vz.add_argument("--fig-dir", default=None)

    bm = sub.add_parser("brokenml-report", help="BrokenML runs: runs.json, summary, report, figures, dashboard")
    bm.add_argument("--jobs", required=True, help="Harbor jobs directory (brokenml/runs/jobs)")
    bm.add_argument("--tasks", required=True, help="the rendered tasks (brokenml/tasks/test)")
    bm.add_argument("--prefix", action="append", required=True, help="job name prefix to include (repeatable)")
    bm.add_argument("--out", required=True)
    bm.add_argument("--price-in", type=float, default=0.22, help="USD per million input tokens")
    bm.add_argument("--price-out", type=float, default=0.66, help="USD per million output tokens")
    bm.add_argument("--task-set", default="")

    br = sub.add_parser("brokenml-run", help="BrokenML: one bench run per task and condition, within a budget")
    br.add_argument("--brokenml", required=True, help="the BrokenML checkout")
    br.add_argument("--tasks", required=True, help="comma-separated task ids, or a file with one per line")
    br.add_argument("--model", required=True, help="e.g. fireworks_ai/accounts/fireworks/models/deepseek-v4p1-flash")
    br.add_argument("--run-tag", required=True, help="job name tag; reruns with the same tag resume")
    br.add_argument("--budget-usd", type=float, default=20.0)
    br.add_argument("--env-file", required=True)
    br.add_argument("--conditions", default="harness,shell")
    br.add_argument("--price-in", type=float, default=0.22)
    br.add_argument("--price-out", type=float, default=0.66)
    br.add_argument("--library-dir", default=None, help="tool library for the harness condition")
    br.add_argument("--library-mode", choices=["off", "use", "learn"], default="off",
                    help="learn: build the library on these tasks; use: a frozen library (the test half)")

    for name in ("babel-preflight", "babel-run"):
        b = sub.add_parser(name, help="Tier 1 on Babel: " + ("shared-path and GPU check" if name == "babel-preflight"
                                                            else "selected live test cases, at most 3 active"))
        b.add_argument("--out", required=True)
        b.add_argument("--run-root", required=True, help="shared directory both login and compute nodes see")
        b.add_argument("--workload-dir", required=True)
        b.add_argument("--venv", required=True, help="virtualenv with torch for the training jobs")
        b.add_argument("--partition", default="dei-group")
        b.add_argument("--account", default=None)
        b.add_argument("--sbatch-bin", default="sbatch",
                       help="sbatch to use (a wrapper that drops LLM credentials from the job environment)")
        if name == "babel-run":
            b.add_argument("--scenarios", required=True)
            b.add_argument("--conditions", default="harness,shell,script")
            b.add_argument("--trials", type=int, default=1)
            b.add_argument("--max-active", type=int, default=3)
            b.add_argument("--walltime", type=int, default=600, help="per-job wall-time cap in seconds (10-15 min)")
            b.add_argument("--episode-timeout", type=float, default=1800.0)
            b.add_argument("--seed", type=int, default=0)
            _llm_args(b)
    args = ap.parse_args(argv)

    from ..llm.client import LLMUnavailable
    from .blinding import BlindingViolation

    try:
        if args.cmd == "run":
            return _run(args)
        if args.cmd == "replay":
            return _replay(args)
        if args.cmd == "score":
            from .report import write
            from .scorer import score_all

            js, md = write(score_all(args.out, prices_path=args.prices), args.out)
            print(f"wrote {js}\nwrote {md}")
            return 0
        if args.cmd == "live-prepare":
            from .live import prepare

            truth = prepare(args.out, args.run_root, args.sbatch_template, args.workload_dir,
                            faults=_csv(args.faults), conditions=_csv(args.conditions) or [],
                            n_trials=args.trials, seed=args.seed, positions=_csv(args.positions),
                            negative_controls=not args.no_negative_controls)
            print(f"prepared {len(truth)} runs; next, per condition: mljobwatch loop --runs "
                  f"{args.out}/<condition>/runs.d --state-dir {args.out}/<condition>/state --policy <condition> --act")
            return 0
        if args.cmd == "live-collect":
            from .live import collect

            print(f"{collect(args.out)} jobs in the accounting")
            return 0
        if args.cmd in ("suite", "stability", "score-suite", "visualize", "brokenml-report", "brokenml-run",
                        "babel-preflight",
                        "babel-run"):
            return _suite_cmd(args)
        if args.cmd == "validate":
            from . import manifest
            from .blinding import validate

            import os
            truth = manifest.load(os.path.join(args.out, "scorer", "ground_truth.json"))
            rep = validate(args.out, truth=truth, raise_on_leak=False)
            print(json.dumps({"ok": rep["ok"], "scanned_files": rep["scanned_files"],
                              "violations": rep["violations"][:20]}, indent=1))
            return 0 if rep["ok"] else 1
    except BlindingViolation as e:
        print(f"BLINDING VIOLATION: {e}", file=sys.stderr)
        return 1
    except (LLMUnavailable, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 3
    return 3


def _llm_args(p) -> None:
    p.add_argument("--provider", choices=["anthropic", "openai"], default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--mock-llm", action="store_true", help="deterministic stand-ins (smoke tests only)")


def _opts(args):
    from .episode import AgentOptions

    return AgentOptions(provider=args.provider, model=args.model, mock_llm=args.mock_llm)


def _suite_cmd(args) -> int:
    import os

    if args.cmd == "suite":
        from .episode import run_suite

        if not args.mock_llm:
            from ..llm.client import make_client

            make_client(args.provider, args.model)  # fail early without a key
        res = run_suite(args.out, scenarios=_csv(args.scenarios), conditions=_csv(args.conditions) or [],
                        n_trials=args.trials, seed=args.seed, workers=args.workers, opts=_opts(args))
        b = res["blinding"] or {}
        print(f"{res['n_trials']} trials; blinding {'ok' if b.get('ok') else 'VIOLATIONS: ' + str(b.get('violations', [])[:3])}")
        return 0 if b.get("ok", True) else 1
    if args.cmd == "stability":
        from . import stability
        from .episode import _llm_client

        opts = _opts(args)
        for c in _csv(args.conditions) or []:
            if not os.path.isdir(os.path.join(args.out, c)):
                continue
            if c == "script":
                res = stability.script_result()
            elif c == "shell":
                res = stability.replay_shell(args.out, lambda: _llm_client(opts, shell=True), k=args.k,
                                             max_cases=args.max_cases)
            else:
                res = stability.replay_harness(args.out, lambda: _llm_client(opts), k=args.k, condition=c,
                                               max_cases=args.max_cases)
            print(f"{c}: {res['n_cases']} cases, mean agreement {res['mean_agreement']} -> "
                  f"{stability.write(args.out, c, res)}")
        return 0
    if args.cmd == "score-suite":
        from .metrics import score_suite, write_report

        js, md = write_report(score_suite(args.out, args.prices), args.out)
        print(f"wrote {js}\nwrote {md}")
        return 0
    if args.cmd == "brokenml-run":
        from .brokenml import run_matrix

        if os.path.isfile(args.tasks):
            tasks = [t.strip() for t in open(args.tasks) if t.strip() and not t.startswith("#")]
        else:
            tasks = _csv(args.tasks)
        run_matrix(args.brokenml, tasks, args.model, args.run_tag, args.budget_usd, args.env_file,
                   _csv(args.conditions), args.price_in, args.price_out, log=lambda m: print(m, flush=True),
                   library_dir=args.library_dir, library_mode=args.library_mode)
        return 0
    if args.cmd == "brokenml-report":
        from .brokenml import build

        summ = build(args.jobs, args.prefix, args.tasks, args.out, args.price_in, args.price_out, args.task_set)
        for c, v in summ["conditions"].items():
            print(f"{c}: solved {v['solved']}/{v['graded']} (errors {v['errors']}), cost ${v['cost_usd_total']:.3f}")
        print(f"wrote {args.out}")
        return 0
    if args.cmd == "visualize":
        from .visualize import render_all

        for p in render_all(args.out, args.fig_dir):
            print(f"wrote {p}")
        return 0
    from .babel import BabelConfig, preflight, run_babel

    cfg = BabelConfig(out_dir=args.out, run_root=args.run_root, workload_dir=args.workload_dir, venv=args.venv,
                      partition=args.partition, account=args.account, sbatch_bin=args.sbatch_bin)
    if args.cmd == "babel-preflight":
        rep = preflight(cfg)
        print(json.dumps(rep, indent=1))
        return 0 if rep.get("ok") else 1
    cfg.max_active = args.max_active
    cfg.walltime_s = args.walltime
    if not 1 <= cfg.max_active <= 3:
        raise ValueError("--max-active must be 1, 2 or 3 (spec: at most 3 active test cases)")
    if not 300 <= cfg.walltime_s <= 900:
        raise ValueError("--walltime must be 300-900 s (spec: 10-15 minute cap)")
    if not args.mock_llm:
        from ..llm.client import make_client

        make_client(args.provider, args.model)
    res = run_babel(cfg, scenarios=_csv(args.scenarios) or [], conditions=_csv(args.conditions) or [],
                    n_trials=args.trials, opts=_opts(args), seed=args.seed, episode_timeout_s=args.episode_timeout,
                    log=lambda m: print(m, flush=True))
    print(json.dumps({"n_trials": res["n_trials"], "peak_active": res.get("peak_active"),
                      "blinding_ok": (res.get("blinding") or {}).get("ok")}))
    return 0


def _policy_factory(args):
    from ..cli import make_policy

    def make(condition: str):
        if condition == "llm" and args.mock_llm:
            from ..llm.policy import LLMPolicy
            from ..policy_rules import RulePolicy
            from .mock_llm import MockLLMClient

            rules = RulePolicy()
            return LLMPolicy(MockLLMClient(), fallback=rules), rules
        try:
            return make_policy(condition, args.model, args.provider)
        except Exception as e:  # PolicyUnavailable
            from ..llm.client import LLMUnavailable

            raise LLMUnavailable(f"{e} (or pass --mock-llm for a smoke run)") from None

    return make


def _run(args) -> int:
    from .runner import run_matrix

    res = run_matrix(args.out, faults=_csv(args.faults), conditions=_csv(args.conditions) or [],
                     n_trials=args.trials, ranks=[int(x) for x in _csv(args.ranks)] if args.ranks else None,
                     positions=_csv(args.positions), negative_controls=not args.no_negative_controls,
                     seed=args.seed, policy_factory=_policy_factory(args), progress=print)
    errs = sum(len(t.errors) for t in res.trials)
    print(f"{len(res.trials)} trials; blinding ok ({res.blinding_report['scanned_files']} files scanned); "
          f"pass errors: {errs}")
    return 0


def _replay(args) -> int:
    import os

    from .replay import make_policies, replay_condition

    conds = _csv(args.conditions) or sorted(d for d in os.listdir(args.out)
                                            if os.path.isdir(os.path.join(args.out, d, "state")))
    client = None
    if args.mock_llm:
        from .mock_llm import MockLLMClient
        client = MockLLMClient()
    for c in conds:
        names = _csv(args.policies) or [c]
        pols = make_policies(names, args.provider, args.model, llm_client=client)
        for name, pol in pols.items():
            path = replay_condition(args.out, c, pol, name, k=args.k)
            print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
