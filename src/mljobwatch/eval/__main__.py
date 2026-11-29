"""python -m mljobwatch.eval {run,replay,score,validate}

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
    ap = argparse.ArgumentParser(prog="python -m mljobwatch.eval")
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
