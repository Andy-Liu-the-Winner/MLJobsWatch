"""Re-run a policy and the guard over stored PolicyInputs from an audit JSONL file.

Audit decision lines (PLAN.md workstream E) carry "policy_input", "decision", "rule_decision",
"verdict". Lines whose "policy_input" is missing or null (outcome, intent, submit lines) are skipped. Usage:

    python -m mljobwatch.replay AUDIT.jsonl --policy rules|naive|llm [--model M] [--repeat N]
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Callable, Optional

from mljobwatch.types import Decision, PolicyInput, from_jsonable, to_jsonable


def _load_guard() -> Callable[..., Any]:
    from mljobwatch.guard import apply  # lazy: guard is written in a parallel workstream

    return apply


def replay(audit_path: str, policy: Any, guard_apply: Optional[Callable[..., Any]] = None) -> list[dict]:
    """One result dict per decision line, in file order:
    {"ts", "run_id", "attempt", "decision", "rule_decision", "verdict",
     "original": {"decision", "verdict"}}  (all JSON-able; "original" is what was stored).
    The stored rule_decision is passed to the guard as-is (None if absent)."""
    guard = guard_apply or _load_guard()
    out: list[dict] = []
    with open(audit_path, "r") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue  # torn trailing line
            if not isinstance(rec, dict) or not rec.get("policy_input"):
                continue  # outcome / intent / submit lines carry "policy_input": null
            inp = from_jsonable(PolicyInput, rec["policy_input"])
            rule_raw = rec.get("rule_decision")
            rule = from_jsonable(Decision, rule_raw) if rule_raw else None
            decision = policy.decide(inp)
            verdict = guard(decision, inp, rule)
            out.append({
                "ts": rec.get("ts"),
                "run_id": rec.get("run_id"),
                "attempt": rec.get("attempt"),
                "decision": to_jsonable(decision),
                "rule_decision": rec.get("rule_decision"),
                "verdict": to_jsonable(verdict),
                "original": {"decision": rec.get("decision"), "verdict": rec.get("verdict")},
            })
    return out


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m mljobwatch.replay")
    ap.add_argument("audit")
    ap.add_argument("--policy", choices=["rules", "naive", "llm"], default="rules")
    ap.add_argument("--model", default=None, help="LLM model id (default: $MLJW_LLM_MODEL or built-in)")
    ap.add_argument("--repeat", type=int, default=1, help="replays per input (for stability scoring)")
    ap.add_argument("--out", default="-", help="output JSONL path, or - for stdout")
    args = ap.parse_args(argv)

    if args.policy == "rules":
        from mljobwatch.policy_rules import RulePolicy
        policy: Any = RulePolicy()
    elif args.policy == "naive":
        from mljobwatch.policy_naive import NaivePolicy
        policy = NaivePolicy()
    else:
        from mljobwatch.llm.client import AnthropicClient, LLMUnavailable, check_available
        from mljobwatch.llm.policy import LLMPolicy
        from mljobwatch.policy_rules import RulePolicy
        try:
            check_available()
        except LLMUnavailable as e:
            print(f"error: {e}", file=sys.stderr)
            return 3
        policy = LLMPolicy(AnthropicClient(model=args.model), fallback=RulePolicy())

    sink = sys.stdout if args.out == "-" else open(args.out, "w")
    try:
        for i in range(max(1, args.repeat)):
            for r in replay(args.audit, policy):
                r["replay"] = i
                sink.write(json.dumps(r) + "\n")
    finally:
        if sink is not sys.stdout:
            sink.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
