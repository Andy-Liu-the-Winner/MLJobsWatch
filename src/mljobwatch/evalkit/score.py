"""Score audit records against ground truth. Plain dicts only; never imported by the monitor.

Ground-truth file (JSON, kept outside anything the monitor reads):

    {"runs": {"<run_id>": {"recoverable": true,
                           "expected_actions": ["retry", "retry_with_change"]}}}

`expected_actions[i]` is the expected action after attempt i+1 (1-based "attempt" in the audit
lines). `recoverable` says whether a healthy policy could get the run to verified recovery;
escalating a recoverable run is a false escalation. A bare {"<run_id>": {...}} mapping is also
accepted.

Scoring unit: per (run_id, attempt), the FIRST decision line whose executed (verdict) action is
not "observe"; if every line for that attempt observed, the last one. Attempts beyond the
expected list are not scored for accuracy.

Audit lines come from audit.py: decision lines have a non-null "policy_input"/"decision"/
"verdict"; intent, submit and outcome lines have them null (or absent) and are skipped when
scoring decisions. Verification results are lines shaped
{"kind": "outcome", "outcome": {"type": "verification", "verified": bool, ...}}; a run with a
verified verification counts as a verified recovery. Other outcomes ("executed") are ignored.
"""

from __future__ import annotations

import json
from collections import Counter
from typing import Any, Iterable, Optional

RETRY_ACTIONS = {"retry", "retry_with_change", "cancel_and_retry"}


def load_audit(path: str) -> list[dict]:
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict):
                out.append(rec)
    return out


def load_ground_truth(path: str) -> dict[str, dict]:
    with open(path) as f:
        data = json.load(f)
    runs = data.get("runs", data)
    for rid, v in runs.items():
        if "expected_actions" not in v:
            raise ValueError(f"ground truth for {rid!r} lacks expected_actions")
        v.setdefault("recoverable", True)
    return runs


def _verdict_action(rec: dict) -> Optional[str]:
    v = rec.get("verdict") or {}
    return v.get("action") or (rec.get("decision") or {}).get("action")


def is_decision_line(rec: dict) -> bool:
    """A decision line carries a decision or verdict; audit lines of other kinds (intent,
    submit, outcome) have those keys null or absent, and `policy_input: null`."""
    if "policy_input" in rec and rec["policy_input"] is None:
        return False
    return rec.get("decision") is not None or rec.get("verdict") is not None


def _per_attempt(records: Iterable[dict]) -> dict[tuple[str, int], dict]:
    by: dict[tuple[str, int], list[dict]] = {}
    for r in records:
        if not is_decision_line(r):
            continue
        by.setdefault((r.get("run_id"), r.get("attempt")), []).append(r)
    chosen = {}
    for key, lst in by.items():
        pick = next((r for r in lst if _verdict_action(r) != "observe"), lst[-1])
        chosen[key] = pick
    return chosen


def _mean(xs: list[float]) -> Optional[float]:
    return sum(xs) / len(xs) if xs else None


def score(records: list[dict], truth: dict[str, dict]) -> dict[str, Any]:
    """Metrics (None when the denominator is empty):
    action_accuracy, policy_action_accuracy (pre-guard), false_escalation_rate (recoverable
    runs that were escalated / recoverable runs seen), unnecessary_retries (count of retry-type
    executed actions where the expected action was escalate or observe), verified_recovery_rate
    (recoverable runs with a verified outcome / recoverable runs seen), guard_override_rate,
    fallback_rate (llm decisions with meta.fallback / llm decisions), mean_latency_s,
    mean_input_tokens, mean_output_tokens, n_scored, n_decisions."""
    decisions = [r for r in records if is_decision_line(r)]
    per = _per_attempt(decisions)

    scored = correct = policy_correct = unnecessary = 0
    for (rid, att), r in per.items():
        exp_list = (truth.get(rid) or {}).get("expected_actions")
        if exp_list is None or not isinstance(att, int) or not 1 <= att <= len(exp_list):
            continue
        exp = exp_list[att - 1]
        act = _verdict_action(r)
        scored += 1
        correct += act == exp
        policy_correct += ((r.get("decision") or {}).get("action") == exp)
        if act in RETRY_ACTIONS and exp in ("escalate", "observe"):
            unnecessary += 1

    seen = {r.get("run_id") for r in decisions}
    recoverable = [rid for rid in seen if rid in truth and truth[rid].get("recoverable")]
    escalated = {r.get("run_id") for r in decisions if _verdict_action(r) == "escalate"}
    verified: set = set()
    for r in records:
        o = r.get("outcome")
        if isinstance(o, dict) and o.get("verified") is True and o.get("type", "verification") == "verification":
            verified.add(r.get("run_id"))

    overridden = [bool((r.get("verdict") or {}).get("overridden")) for r in decisions if r.get("verdict")]
    llm = [r for r in decisions if (r.get("decision") or {}).get("policy_name") == "llm"]
    metas = [(r.get("decision") or {}).get("meta") or {} for r in decisions]
    lat = [m["latency_s"] for m in metas if isinstance(m.get("latency_s"), (int, float))]
    tin = [m["input_tokens"] for m in metas if isinstance(m.get("input_tokens"), (int, float))]
    tout = [m["output_tokens"] for m in metas if isinstance(m.get("output_tokens"), (int, float))]

    return {
        "n_decisions": len(decisions),
        "n_scored": scored,
        "action_accuracy": correct / scored if scored else None,
        "policy_action_accuracy": policy_correct / scored if scored else None,
        "false_escalation_rate": (
            sum(1 for rid in recoverable if rid in escalated) / len(recoverable) if recoverable else None
        ),
        "unnecessary_retries": unnecessary,
        "verified_recovery_rate": (
            sum(1 for rid in recoverable if rid in verified) / len(recoverable) if recoverable else None
        ),
        "guard_override_rate": sum(overridden) / len(overridden) if overridden else None,
        "fallback_rate": (
            sum(1 for r in llm if (r["decision"].get("meta") or {}).get("fallback")) / len(llm)
            if llm else None
        ),
        "mean_latency_s": _mean(lat),
        "mean_input_tokens": _mean(tin),
        "mean_output_tokens": _mean(tout),
    }


def stability(replays: list[list[dict]]) -> dict[str, Any]:
    """Agreement across N replays of the same audit (each a list from replay.replay).
    Returns {"n_replays", "n_keys", "mean_agreement", "unanimous_rate"}: for each
    (run_id, attempt) the share of replays that match the most common executed action."""
    per_replay = [_per_attempt(rs) for rs in replays]
    keys = set().union(*[set(p) for p in per_replay]) if per_replay else set()
    agreements = []
    unanimous = 0
    for k in keys:
        acts = [_verdict_action(p[k]) for p in per_replay if k in p]
        if not acts:
            continue
        top = Counter(acts).most_common(1)[0][1]
        agreements.append(top / len(acts))
        unanimous += top == len(acts)
    return {
        "n_replays": len(replays),
        "n_keys": len(agreements),
        "mean_agreement": _mean(agreements),
        "unanimous_rate": unanimous / len(agreements) if agreements else None,
    }
