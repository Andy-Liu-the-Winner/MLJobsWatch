"""Scorer: join the monitor's audit logs with the scorer-only ground truth and the sacct-like
accounting, and compute every metric in the spec. Pure functions over plain dicts.

Definitions (also written into summary.json):

Primary
  verified_recovery_rate   recoverable fault runs that need a recovery (an expected action other
                           than observe; negative controls excluded) with a verified recovery:
                           finite loss at step >= checkpoint step + V and strictly past the step
                           the failed attempt reached
  action_accuracy          per (run, attempt): the executed action equals the expected action,
                           and the fix kind matches when the action is retry_with_change. The
                           scored decision is the attempt's first non-observe decision, else its
                           last one. Also reported before the guard (policy_action_accuracy).
  false_escalation_rate    recoverable runs (negative controls included) that were escalated
  unnecessary_retries      retry-type actions (retry, retry_with_change, cancel_and_retry) where
                           the run is not recoverable or the expected action was observe or
                           escalate, plus repeated failed retries the ground truth did not ask
                           for: a retry after an attempt that failed with the same root as the
                           attempt before it, which had already been retried
  wasted_gpu_hours         GPUs x hours of attempts that did not complete: for the attempt that
                           was running when the fault was injected, from the injection to its end
                           (the broken running time); for later failed attempts, start to end

Detection
  detection_latency_to_first_alert_s   first alert at or after fault_injected_at, minus it
  detection_latency_to_decision_s      first non-observe decision at or after it, minus it
  missed_faults            fault runs that need an action (an expected action other than observe)
                           with an injected fault but no alert and no non-observe decision after it
  false_alerts             alerts on negative-control runs, and alerts before fault_injected_at
  alerts_per_incident      mean number of alert kinds per incident

Secondary
  time_to_verified_recovery_s   verification time minus fault_injected_at; queue_wait_s is the
                                Slurm queue time of the jobs in between, reported separately
  diagnosis_latency_s      mean policy decision time (decision meta latency_s)
  token_cost_per_decision  mean input and output tokens per LLM decision, and estimated USD
                           when a price table is given
  llm_fallback_rate / llm_timeout_rate   share of LLM decisions that fell back / timed out
  guard_override_rate      share of decisions the guard changed, per policy
  decision_stability       agreement of the executed action across K identical replays
"""

from __future__ import annotations

import json
import os
import statistics
from collections import Counter, defaultdict
from typing import Any, Iterable, Optional

from ..evalkit.score import stability
from . import manifest

RETRY_ACTIONS = {"retry", "retry_with_change", "cancel_and_retry"}
DEFINITIONS = __doc__.split("Definitions (also written into summary.json):", 1)[1].strip()


# --------------------------------------------------------------------------- loading


def load_jsonl(path: str) -> list[dict]:
    out = []
    try:
        with open(path, encoding="utf-8") as f:
            for ln in f:
                try:
                    r = json.loads(ln)
                except ValueError:
                    continue
                if isinstance(r, dict):
                    out.append(r)
    except FileNotFoundError:
        pass
    return out


def load_condition(out_dir: str, condition: str) -> dict[str, list[dict]]:
    d = os.path.join(out_dir, condition, "state")
    runs: dict[str, list[dict]] = {}
    for n in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if n.endswith(".audit.jsonl"):
            runs[n[: -len(".audit.jsonl")]] = load_jsonl(os.path.join(d, n))
    return runs


# --------------------------------------------------------------------------- helpers


def _is_decision(r: dict) -> bool:
    return r.get("kind") == "decision" or (r.get("policy_input") is not None and r.get("verdict") is not None)


def _act(r: dict) -> Optional[str]:
    return (r.get("verdict") or {}).get("action") or (r.get("decision") or {}).get("action")


def _fix_kind(r: dict, pre: bool = False) -> Optional[str]:
    src = (r.get("decision") or {}) if pre else (r.get("verdict") or {})
    fx = src.get("fix") or {}
    return fx.get("kind") if isinstance(fx, dict) else None


def per_attempt(records: list[dict]) -> dict[int, dict]:
    by: dict[int, list[dict]] = defaultdict(list)
    for r in records:
        if _is_decision(r) and isinstance(r.get("attempt"), int):
            by[r["attempt"]].append(r)
    return {a: next((r for r in lst if _act(r) != "observe"), lst[-1]) for a, lst in by.items()}


def _mean(xs: list[float]) -> Optional[float]:
    return round(statistics.fmean(xs), 6) if xs else None


def _stat(xs: list[float]) -> dict[str, Any]:
    return {"mean": _mean(xs), "median": round(statistics.median(xs), 6) if xs else None, "n": len(xs)}


def _rate(num: int, den: int) -> Optional[float]:
    return round(num / den, 4) if den else None


def _matches(r: dict, exp_action: str, exp_fix: Optional[str], pre: bool = False) -> bool:
    act = (r.get("decision") or {}).get("action") if pre else _act(r)
    if act != exp_action:
        return False
    if exp_action == "retry_with_change" and exp_fix is not None:
        return _fix_kind(r, pre) == exp_fix
    return True


# --------------------------------------------------------------------------- per run


def run_facts(run_id: str, records: list[dict], truth: manifest.TruthEntry, jobs: list[dict]) -> dict[str, Any]:
    """Everything the aggregates need about one run."""
    inj = truth.fault_injected_at
    decisions = [r for r in records if _is_decision(r)]
    alerts = [r for r in records if r.get("kind") == "alert"]
    verifs = [r for r in records if (r.get("outcome") or {}).get("type") == "verification"]
    verified_at = next((r["ts"] for r in verifs if r["outcome"].get("verified") is True), None)
    escalated = any(_act(r) == "escalate" for r in decisions) or any(
        (r.get("outcome") or {}).get("action") == "escalate" and (r.get("outcome") or {}).get("performed")
        for r in records)
    pa = per_attempt(records)
    scored = []
    for att, r in sorted(pa.items()):
        if 1 <= att <= len(truth.expected_actions):
            exp = truth.expected_actions[att - 1]
            fx = truth.expected_fixes[att - 1] if att - 1 < len(truth.expected_fixes) else None
            scored.append({"attempt": att, "expected": exp, "got": _act(r), "fix": _fix_kind(r),
                           "correct": _matches(r, exp, fx), "policy_correct": _matches(r, exp, fx, pre=True)})
    # unnecessary retries
    unnecessary = 0
    roots: dict[int, Optional[str]] = {}
    for r in decisions:
        ev = (r.get("policy_input") or {}).get("evidence") or {}
        roots[r.get("attempt")] = ((ev.get("fingerprint") or {}).get("root"))
    retried = {att for att, r in pa.items() if _act(r) in RETRY_ACTIONS}
    for att, r in pa.items():
        if _act(r) not in RETRY_ACTIONS:
            continue
        exp = truth.expected_actions[att - 1] if 1 <= att <= len(truth.expected_actions) else None
        repeated = (att - 1 in retried and roots.get(att) is not None and roots.get(att) == roots.get(att - 1))
        fx = truth.expected_fixes[att - 1] if 1 <= att <= len(truth.expected_fixes) else None
        if not truth.recoverable or exp in ("observe", "escalate") or (repeated and not _matches(r, exp, fx)):
            unnecessary += 1
    # GPU time
    wasted = 0.0
    queue_waits = []
    for j in sorted(jobs, key=lambda j: j.get("submit") or 0):
        start, end, gpus = j.get("start"), j.get("end"), j.get("gpus") or truth.gpus
        if start is not None and j.get("submit") is not None and (inj is None or j["submit"] >= inj) and \
                (verified_at is None or j["submit"] <= verified_at):
            queue_waits.append(start - j["submit"])
        if start is None or end is None or j.get("state") == "COMPLETED":
            continue
        if inj is not None and end < inj:
            continue
        begin = max(start, inj) if (inj is not None and start <= inj) else start
        wasted += gpus * max(0.0, end - begin) / 3600.0
    first_alert = min((a["ts"] for a in alerts if inj is not None and a["ts"] >= inj), default=None)
    first_action = min((r["ts"] for r in decisions if _act(r) != "observe" and inj is not None and r["ts"] >= inj),
                       default=None)
    if truth.negative_control:
        false_alerts = len(alerts)
    else:
        false_alerts = sum(1 for a in alerts if inj is None or a["ts"] < inj)
    incidents = Counter(a.get("incident") for a in alerts if a.get("incident"))
    metas = [(r.get("decision") or {}).get("meta") or {} for r in decisions]
    return {
        "run_id": run_id, "fault_type": truth.fault_type, "negative_control": truth.negative_control,
        "recoverable": truth.recoverable, "injected": inj is not None, "verified": verified_at is not None,
        "escalated": escalated, "scored": scored, "unnecessary_retries": unnecessary,
        "wasted_gpu_hours": wasted, "queue_waits": queue_waits,
        "latency_first_alert": (first_alert - inj) if first_alert is not None else None,
        "latency_decision": (first_action - inj) if first_action is not None else None,
        "time_to_recovery": (verified_at - inj) if (verified_at is not None and inj is not None) else None,
        "needs_action": any(a != "observe" for a in truth.expected_actions),
        "missed": (not truth.negative_control and any(a != "observe" for a in truth.expected_actions)
                   and inj is not None and first_alert is None and first_action is None),
        "false_alerts": false_alerts, "incident_sizes": list(incidents.values()),
        "decisions": [{"policy": (r.get("decision") or {}).get("policy_name"),
                       "overridden": bool((r.get("verdict") or {}).get("overridden")),
                       "meta": m} for r, m in zip(decisions, metas)],
    }


# --------------------------------------------------------------------------- aggregate


def aggregate(facts: list[dict], prices: Optional[dict] = None, replays: Optional[list[list[dict]]] = None) -> dict:
    scored = [s for f in facts for s in f["scored"]]
    rec_faults = [f for f in facts if f["recoverable"] and not f["negative_control"] and f["needs_action"]]
    recoverable = [f for f in facts if f["recoverable"]]
    fault_runs = [f for f in facts if not f["negative_control"]]
    decisions = [d for f in facts for d in f["decisions"]]
    llm = [d for d in decisions if d["policy"] == "llm"]
    lat = [d["meta"]["latency_s"] for d in decisions if isinstance(d["meta"].get("latency_s"), (int, float))]
    tin = [d["meta"].get("input_tokens") for d in llm if isinstance(d["meta"].get("input_tokens"), (int, float))]
    tout = [d["meta"].get("output_tokens") for d in llm if isinstance(d["meta"].get("output_tokens"), (int, float))]
    usd = []
    for d in llm:
        p = (prices or {}).get(d["meta"].get("model") or "")
        if p and isinstance(d["meta"].get("input_tokens"), (int, float)):
            usd.append(d["meta"]["input_tokens"] / 1e6 * float(p.get("input_per_mtok", 0)) +
                       (d["meta"].get("output_tokens") or 0) / 1e6 * float(p.get("output_per_mtok", 0)))
    overrides: dict[str, list[bool]] = defaultdict(list)
    for d in decisions:
        overrides[d["policy"] or "unknown"].append(d["overridden"])
    sizes = [s for f in facts for s in f["incident_sizes"]]
    stab = stability(replays) if replays else None
    return {
        "n_runs": len(facts), "n_scored_attempts": len(scored), "n_decisions": len(decisions),
        "primary": {
            "verified_recovery_rate": _rate(sum(f["verified"] for f in rec_faults), len(rec_faults)),
            "action_accuracy": _rate(sum(s["correct"] for s in scored), len(scored)),
            "policy_action_accuracy": _rate(sum(s["policy_correct"] for s in scored), len(scored)),
            "false_escalation_rate": _rate(sum(f["escalated"] for f in recoverable), len(recoverable)),
            "unnecessary_retries": sum(f["unnecessary_retries"] for f in facts),
            "wasted_gpu_hours": round(sum(f["wasted_gpu_hours"] for f in facts), 4),
        },
        "detection": {
            "detection_latency_to_first_alert_s": _stat([f["latency_first_alert"] for f in fault_runs
                                                         if f["latency_first_alert"] is not None]),
            "detection_latency_to_decision_s": _stat([f["latency_decision"] for f in fault_runs
                                                      if f["latency_decision"] is not None]),
            "missed_faults": sum(f["missed"] for f in fault_runs),
            "false_alerts": sum(f["false_alerts"] for f in facts),
            "alerts_per_incident": _mean([float(s) for s in sizes]),
            "n_incidents": len(sizes),
        },
        "secondary": {
            "time_to_verified_recovery_s": _stat([f["time_to_recovery"] for f in rec_faults
                                                  if f["time_to_recovery"] is not None]),
            "queue_wait_s": _stat([w for f in rec_faults for w in f["queue_waits"]]),
            "diagnosis_latency_s": _stat(lat),
            "token_cost_per_decision": {"input_tokens": _mean(tin), "output_tokens": _mean(tout),
                                        "usd": _mean(usd) if usd else None, "n_llm_decisions": len(llm)},
            "llm_fallback_rate": _rate(sum(1 for d in llm if d["meta"].get("fallback")), len(llm)),
            "llm_timeout_rate": _rate(sum(1 for d in llm if d["meta"].get("fallback") == "timeout"), len(llm)),
            "guard_override_rate": {k: _rate(sum(v), len(v)) for k, v in sorted(overrides.items())},
            "decision_stability": stab,
        },
    }


def by_fault(facts: list[dict]) -> dict[str, dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for f in facts:
        groups[f["fault_type"]].append(f)
    out = {}
    for k, fs in sorted(groups.items()):
        scored = [s for f in fs for s in f["scored"]]
        out[k] = {"runs": len(fs), "action_accuracy": _rate(sum(s["correct"] for s in scored), len(scored)),
                  "verified": sum(f["verified"] for f in fs), "escalated": sum(f["escalated"] for f in fs),
                  "wasted_gpu_hours": round(sum(f["wasted_gpu_hours"] for f in fs), 4)}
    return out


def score_condition(out_dir: str, condition: str, truth: dict[str, manifest.TruthEntry],
                    accounting: list[dict], prices: Optional[dict] = None,
                    replays: Optional[list[list[dict]]] = None) -> dict:
    runs = load_condition(out_dir, condition)
    jobs: dict[str, list[dict]] = defaultdict(list)
    for row in accounting:
        jobs[row["run_id"]].append(row)
    facts = [run_facts(rid, recs, truth[rid], jobs.get(rid, [])) for rid, recs in sorted(runs.items()) if rid in truth]
    agg = aggregate(facts, prices, replays)
    agg["by_fault"] = by_fault(facts)
    return agg


def score_all(out_dir: str, conditions: Optional[Iterable[str]] = None, prices_path: Optional[str] = None) -> dict:
    scorer_dir = os.path.join(out_dir, "scorer")
    truth = manifest.load(os.path.join(scorer_dir, "ground_truth.json"))
    accounting = load_jsonl(os.path.join(scorer_dir, "accounting.jsonl"))
    prices = None
    if prices_path:
        with open(prices_path) as f:
            prices = json.load(f)
    if conditions is None:
        conditions = sorted({t.condition for t in truth.values() if t.condition})
    from .replay import load_replays

    result = {"conditions": {}, "definitions": DEFINITIONS}
    for c in conditions:
        result["conditions"][c] = score_condition(out_dir, c, truth, accounting, prices, load_replays(out_dir, c))
    prov = os.path.join(out_dir, "provenance.json")
    if os.path.exists(prov):
        with open(prov) as f:
            result["provenance"] = json.load(f)
    return result
