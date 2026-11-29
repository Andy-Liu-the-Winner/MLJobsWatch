"""Incident grouping and decision rate limits (pure functions over plain state dicts).

An incident groups the alerts of one run that arrive close together, so one node failure
that shows up as a dead process, then stalled logs, then NODE_FAIL gives one decision:

- The first alert of an attempt opens an incident. Later alerts join it.
- A decision waits until the incident is `debounce_s` old, unless the job has already
  ended (its evidence is final then).
- New alert kinds after a decision mark the incident undecided again, which triggers a
  decision even if the job's state did not change.
- An incident closes when the attempt changes or no alert has been seen for `debounce_s`.
- At most one non-observe decision per run per `decision_window_s`.
- At most `llm_calls_per_hour` LLM policy calls per run per hour; above it the rules decide.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

from .sources.base import Alert
from .types import JobPhase, RunConfig

HOUR_S = 3600.0


def update(incident: Optional[dict], seq: int, alerts: Sequence[Alert], attempt: int,
           now: float, debounce_s: float) -> tuple[Optional[dict], int, list[Alert]]:
    """Returns (incident, seq, alerts that are new to this incident)."""
    if incident is not None and incident.get("attempt") != attempt:
        incident = None
    if incident is not None and not alerts and now - float(incident["last_alert_at"]) >= debounce_s:
        incident = None
    if not alerts:
        return incident, seq, []
    if incident is None:
        seq += 1
        incident = {"id": f"{attempt}.{seq}", "attempt": attempt, "opened_at": now,
                    "last_alert_at": now, "alerts": [], "decided_at": None, "undecided": True,
                    "n_alerts": 0}
    else:
        incident = dict(incident)
        incident["alerts"] = list(incident["alerts"])
    known = set(incident["alerts"])
    new: list[Alert] = []
    for a in alerts:
        if a.key not in known:
            known.add(a.key)
            incident["alerts"].append(a.key)
            new.append(a)
    incident["last_alert_at"] = now
    incident["n_alerts"] = len(incident["alerts"])
    if new:
        incident["undecided"] = True
    return incident, seq, new


def defer_reason(incident: Optional[dict], phase: JobPhase, now: float, run: RunConfig,
                 last_decision_at: Optional[float]) -> Optional[str]:
    """Why a decision must wait this pass, or None to decide now."""
    if (incident is not None and incident.get("undecided") and phase is not JobPhase.TERMINAL
            and now - float(incident["opened_at"]) < run.debounce_s):
        left = run.debounce_s - (now - float(incident["opened_at"]))
        return f"incident {incident['id']} grouping alerts for {left:.0f}s more"
    if last_decision_at is not None and now - last_decision_at < run.decision_window_s:
        left = run.decision_window_s - (now - last_decision_at)
        return f"rate limit: one decision per {run.decision_window_s}s ({left:.0f}s left)"
    return None


def mark_decided(incident: Optional[dict], now: float) -> Optional[dict]:
    if incident is None:
        return None
    incident = dict(incident)
    incident["decided_at"] = now
    incident["undecided"] = False
    return incident


def llm_budget(calls: Sequence[float], now: float, cap: int) -> tuple[bool, list[float]]:
    """(may call the LLM now, calls within the last hour)."""
    recent = [float(t) for t in calls if now - float(t) < HOUR_S]
    return len(recent) < cap, recent


def summary(incident: Optional[dict]) -> Optional[dict[str, Any]]:
    if incident is None:
        return None
    return {k: incident.get(k) for k in ("id", "opened_at", "alerts", "n_alerts", "decided_at")}
