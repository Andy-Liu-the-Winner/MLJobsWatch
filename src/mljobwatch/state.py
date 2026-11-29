"""Per-run state, `<state_dir>/<run_id>.json`, written atomically (temp + fsync + replace).

Schema (schema_version 1):
  run_id, attempt (int, 0 = nothing submitted yet), job_id (str|null),
  submitted_by_monitor (bool), attempts (list of AttemptSummary json, oldest first,
  finished/superseded attempts only), fixes ({FixKind value: value}: latest wins, except exclude_node = union and
  previous_checkpoint = one-shot, dropped once a submission used it),
  pending_action (intent record or null), retry_owed (null | {"action","fix","reason","since"}),
  verification (null | {"attempt","for_attempt","status": pending|verified|failed,"since"}),
  escalated (bool), escalated_at, needs_attention (str|null), last_heartbeat,
  decided_key / dry_key (situation keys already decided with / without --act),
  last_state, last_step, last_action, failure_at,
  incident (null | {"id","attempt","opened_at","last_alert_at","alerts":[source/name],
  "decided_at","undecided"}), incident_seq (int), last_decision_at (time of the last
  non-observe decision, for the per-run decision window), llm_calls (epoch times of LLM
  policy calls in the last hour). Fields added later default when absent.
pending_action = {"kind":"submit","attempt","nonce","comment","job_name","env_keys",
  "extra_args","reason","created_at","prev_job_id"}
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Optional

from .types import AttemptSummary, from_jsonable, to_jsonable

SCHEMA_VERSION = 1


class StateError(Exception):
    """State file unreadable or corrupt. Never silently reset: a reset could double-submit."""


def atomic_write_text(path: str, text: str) -> None:
    d = os.path.dirname(path) or "."
    os.makedirs(d, exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    try:
        dfd = os.open(d, os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    except OSError:
        pass


@dataclass
class RunState:
    run_id: str
    attempt: int = 0
    job_id: Optional[str] = None
    submitted_by_monitor: bool = False
    attempts: list[AttemptSummary] = field(default_factory=list)
    fixes: dict[str, str] = field(default_factory=dict)
    pending_action: Optional[dict] = None
    retry_owed: Optional[dict] = None
    verification: Optional[dict] = None
    escalated: bool = False
    escalated_at: Optional[float] = None
    needs_attention: Optional[str] = None
    last_heartbeat: Optional[float] = None
    decided_key: Optional[str] = None
    dry_key: Optional[str] = None
    last_state: Optional[str] = None
    last_step: Optional[int] = None
    last_action: Optional[str] = None
    failure_at: Optional[float] = None
    incident: Optional[dict] = None
    incident_seq: int = 0
    last_decision_at: Optional[float] = None
    llm_calls: list[float] = field(default_factory=list)
    path: Optional[str] = field(default=None, repr=False, compare=False)

    @property
    def state_dir(self) -> str:
        return os.path.dirname(self.path) if self.path else "."

    def to_dict(self) -> dict:
        d: dict[str, Any] = {"schema_version": SCHEMA_VERSION}
        for k in self.__dataclass_fields__:
            if k == "path":
                continue
            d[k] = to_jsonable(getattr(self, k))
        return d

    def save(self) -> None:
        if not self.path:
            raise StateError("state has no path")
        atomic_write_text(self.path, json.dumps(self.to_dict(), indent=1, sort_keys=True))

    def summary_for(self, attempt: int) -> Optional[AttemptSummary]:
        for s in self.attempts:
            if s.attempt == attempt:
                return s
        return None

    def put_summary(self, summary: AttemptSummary) -> None:
        self.attempts = [s for s in self.attempts if s.attempt != summary.attempt] + [summary]
        self.attempts.sort(key=lambda s: s.attempt)


def state_path(state_dir: str, run_id: str) -> str:
    return os.path.join(state_dir, f"{run_id}.json")


def load_state(state_dir: str, run_id: str, create: bool = True) -> Optional[RunState]:
    """Load the run's state. Missing file -> fresh state (or None if create is False).
    Corrupt file -> StateError."""
    path = state_path(state_dir, run_id)
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except FileNotFoundError:
        return RunState(run_id=run_id, path=path) if create else None
    except (OSError, ValueError) as e:
        raise StateError(f"{path}: unreadable state: {e}") from e
    if not isinstance(data, dict) or data.get("run_id") != run_id:
        raise StateError(f"{path}: not a state file for run {run_id!r}")
    kwargs = {}
    for k, f in RunState.__dataclass_fields__.items():
        if k == "path" or k not in data:
            continue
        kwargs[k] = data[k]
    kwargs["attempts"] = [from_jsonable(AttemptSummary, a) for a in data.get("attempts", [])]
    kwargs.setdefault("fixes", {})
    return RunState(path=path, **kwargs)


def list_states(state_dir: str) -> list[RunState]:
    out = []
    try:
        names = sorted(os.listdir(state_dir))
    except FileNotFoundError:
        return out
    for n in names:
        if n.endswith(".json") and not n.endswith(".audit.jsonl"):
            st = load_state(state_dir, n[:-5], create=False)
            if st is not None:
                out.append(st)
    return out
