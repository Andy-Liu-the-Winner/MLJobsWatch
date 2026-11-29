"""Write summary.json and report.md from the scorer's result."""

from __future__ import annotations

import json
import os
from typing import Any


def _fmt(v: Any) -> str:
    if v is None:
        return "–"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        if v != 0 and abs(v) < 0.001:
            return f"{v:.2e}"
        return f"{v:.3f}" if abs(v) < 1000 else f"{v:,.0f}"
    if isinstance(v, dict):
        if "mean" in v:
            return f"{_fmt(v['mean'])} (n={v.get('n', 0)})"
        return ", ".join(f"{k}={_fmt(x)}" for k, x in v.items()) or "–"
    return str(v)


ROWS = [
    ("Primary", "primary", ["verified_recovery_rate", "action_accuracy", "policy_action_accuracy",
                            "false_escalation_rate", "unnecessary_retries", "wasted_gpu_hours"]),
    ("Detection", "detection", ["detection_latency_to_first_alert_s", "detection_latency_to_decision_s",
                                "missed_faults", "false_alerts", "alerts_per_incident", "n_incidents"]),
    ("Secondary", "secondary", ["time_to_verified_recovery_s", "queue_wait_s", "diagnosis_latency_s",
                                "token_cost_per_decision", "llm_fallback_rate", "llm_timeout_rate",
                                "guard_override_rate", "decision_stability"]),
]


def markdown(result: dict) -> str:
    conds = list(result["conditions"])
    o = ["# Evaluation report", ""]
    prov = result.get("provenance") or {}
    if prov:
        o += [f"- git commit: `{prov.get('git_commit')}`", f"- prompt hash: `{prov.get('prompt_hash')}`",
              f"- model: {_fmt(prov.get('model_id'))}", f"- backend: {prov.get('backend')}", ""]
    o.append("Runs per condition: " + ", ".join(f"{c} {result['conditions'][c]['n_runs']}" for c in conds))
    o.append("")
    for title, key, names in ROWS:
        o += [f"## {title}", "", "| metric | " + " | ".join(conds) + " |", "|---|" + "---|" * len(conds)]
        for n in names:
            o.append(f"| {n} | " + " | ".join(_fmt(result["conditions"][c][key].get(n)) for c in conds) + " |")
        o.append("")
    faults = sorted({f for c in conds for f in result["conditions"][c].get("by_fault", {})})
    o += ["## Action accuracy by fault", "", "| fault | " + " | ".join(conds) + " |", "|---|" + "---|" * len(conds)]
    for f in faults:
        cells = []
        for c in conds:
            b = result["conditions"][c].get("by_fault", {}).get(f)
            cells.append("–" if b is None else f"{_fmt(b['action_accuracy'])} ({b['verified']}/{b['runs']} verified)")
        o.append(f"| {f} | " + " | ".join(cells) + " |")
    o += ["", "## Definitions", "", "```", result.get("definitions", ""), "```", ""]
    return "\n".join(o)


def write(result: dict, out_dir: str) -> tuple[str, str]:
    js = os.path.join(out_dir, "summary.json")
    md = os.path.join(out_dir, "report.md")
    with open(js, "w") as f:
        json.dump(result, f, indent=1, sort_keys=True, default=str)
    with open(md, "w") as f:
        f.write(markdown(result))
    return js, md
