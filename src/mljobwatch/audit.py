"""Append-only audit log: one JSON line per decision or outcome.

Line schema (all keys always present on a decision line):
  {"ts", "run_id", "attempt", "kind", "situation_key", "policy_input", "decision",
   "rule_decision", "verdict", "executed", "outcome", "incident", "llm_trace"}
`kind` is "decision" | "initial_submit" | "owed_retry" | "intent" | "outcome" | "alert" | "fix".
On a decision line, `policy_input.snapshot` holds the decision-time snapshot of the five
observation sources (with bounded file copies), `incident` summarizes the alert group that
triggered it, and `llm_trace` holds every LLM reply and tool call with its exact result
(null for non-LLM policies).
Alert lines are `{"ts","run_id","attempt","kind":"alert","alert":{...},"incident": id}`,
one per alert kind per incident.
Non-decision lines have policy_input/decision/rule_decision/verdict = null.
Outcome lines are `{"ts","run_id","attempt","kind":"outcome","outcome":{...}}`.
Fix lines (tiered fixing, fixflow.handoff.record_transition) are
`{"ts","run_id","attempt","kind":"fix","fix":{"event","ticket_id","status","from","to","by","note",
"fingerprint_root","tier","commit","applied_commit","recipe_id","approved_by"}}`, one per ticket
transition (event "opened" | "transition" | "kept" | "revert_failed"); `attempt` is the attempt
that escalated.

Secrets: environment variables are never recorded wholesale (only the key names the
monitor itself set, via `env_keys`), and every string is scrubbed for secret-looking text.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Iterator, Optional

from .types import to_jsonable

_SECRET_KEY = re.compile(
    r"(^|_)(api_?key|secret|token|password|passwd|credentials?|authorization|auth)($|_)", re.I
)
_SECRET_VALUE = [
    re.compile(r"sk-[A-Za-z0-9_\-]{16,}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"xox[abprs]-[A-Za-z0-9-]{10,}"),
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._\-]{12,}"),
]
_ASSIGN = re.compile(
    r"(?i)\b([A-Za-z0-9_]*(?:api_?key|secret|token|passw(?:or)?d|credential|authorization)[A-Za-z0-9_]*)(\s*[=:]\s*)(\S+)"
)
REDACTED = "[REDACTED]"


def scrub(obj: Any) -> Any:
    """Recursively redact secret-looking strings and values under secret-looking keys.
    A dict under the key "env" is replaced by its sorted key names."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            ks = str(k)
            if ks == "env" and isinstance(v, dict):
                out["env_keys"] = sorted(str(x) for x in v)
            elif _SECRET_KEY.search(ks) and isinstance(v, str):
                out[ks] = REDACTED
            else:
                out[ks] = scrub(v)
        return out
    if isinstance(obj, (list, tuple)):
        return [scrub(x) for x in obj]
    if isinstance(obj, str):
        s = obj
        for pat in _SECRET_VALUE:
            s = pat.sub(REDACTED, s)
        return _ASSIGN.sub(lambda m: f"{m.group(1)}{m.group(2)}{REDACTED}", s)
    return obj


def audit_path(state_dir: str, run_id: str) -> str:
    return os.path.join(state_dir, f"{run_id}.audit.jsonl")


def append(state_dir: str, record: dict) -> None:
    """Scrub, append one line, flush and fsync."""
    os.makedirs(state_dir, exist_ok=True)
    line = json.dumps(scrub(to_jsonable(record)), sort_keys=True, allow_nan=False)
    with open(audit_path(state_dir, record["run_id"]), "a", encoding="utf-8") as fh:
        fh.write(line + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def record(
    *,
    ts: float,
    run_id: str,
    attempt: int,
    kind: str = "decision",
    situation_key: Optional[str] = None,
    policy_input: Any = None,
    decision: Any = None,
    rule_decision: Any = None,
    verdict: Any = None,
    executed: Optional[dict] = None,
    outcome: Optional[dict] = None,
    incident: Optional[dict] = None,
    llm_trace: Any = None,
) -> dict:
    return {
        "ts": ts,
        "run_id": run_id,
        "attempt": attempt,
        "kind": kind,
        "situation_key": situation_key,
        "policy_input": policy_input,
        "decision": decision,
        "rule_decision": rule_decision,
        "verdict": verdict,
        "executed": executed,
        "outcome": outcome,
        "incident": incident,
        "llm_trace": llm_trace,
    }


def alert_record(*, ts: float, run_id: str, attempt: int, alert: dict, incident: Optional[str]) -> dict:
    return {"ts": ts, "run_id": run_id, "attempt": attempt, "kind": "alert", "alert": alert,
            "incident": incident}


def outcome_record(*, ts: float, run_id: str, attempt: int, outcome: dict) -> dict:
    return {"ts": ts, "run_id": run_id, "attempt": attempt, "kind": "outcome", "outcome": outcome}


def read(path: str) -> Iterator[dict]:
    """Yield audit lines, skipping a torn final line."""
    try:
        fh = open(path, encoding="utf-8")
    except FileNotFoundError:
        return
    with fh:
        for line in fh:
            try:
                yield json.loads(line)
            except ValueError:
                continue
