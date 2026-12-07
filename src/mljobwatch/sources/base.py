"""Shared read-only observation interface.

The monitor and the evaluation pipeline read the cluster through the same five sources:

  scheduler  controller ping, partition state, batched job state, maintenance notices
  resources  state and reason of the job's nodes, sacct MaxRSS/State, GPU XID counts
  training   metrics JSONL and rank-log tails on shared storage (no Slurm calls)
  process    per-rank heartbeat files, and bounded on-node checks when a stall is suspected
  storage    checkpoint manifest, newest loadable checkpoint, free space and quota

Every source has three operations:

  snapshot(targets, now) -> {run_id: Observation}   one observation per tracked run
  alerts()               -> [Alert]                  alerts raised by the last snapshot
  tools()                -> [SourceTool]             bounded read-only tools for the LLM

Rules: a failed query gives status "unknown" (never "ok"); a maintenance notice gives
"unavailable"; every observation and alert carries source, run, job and observation_time.
Tools read only the decision-time snapshot, so a live decision and an offline replay of it
see exactly the same tool answers.
"""

from __future__ import annotations

import enum
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Protocol, Sequence, runtime_checkable

from ..types import EvidenceRecord, RunConfig, Severity, SlurmJobInfo, to_jsonable

SOURCE_NAMES = ("scheduler", "resources", "training", "process", "storage")
MAX_TOOL_CHARS = 4000


class Status(str, enum.Enum):
    OK = "ok"
    UNKNOWN = "unknown"  # the query failed or the source has nothing to read: never healthy
    UNAVAILABLE = "unavailable"  # the scheduler printed a maintenance notice


@dataclass(frozen=True)
class Observation:
    source: str
    run_id: str
    job_id: Optional[str]
    observation_time: float
    status: Status
    data: dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None

    def to_json(self) -> dict[str, Any]:
        return to_jsonable(self)

    @staticmethod
    def from_json(d: Mapping[str, Any]) -> "Observation":
        return Observation(
            source=str(d["source"]), run_id=str(d["run_id"]), job_id=d.get("job_id"),
            observation_time=float(d["observation_time"]), status=Status(d["status"]),
            data=dict(d.get("data") or {}), error=d.get("error"))


@dataclass(frozen=True)
class Alert:
    source: str
    run_id: str
    job_id: Optional[str]
    observation_time: float
    name: str  # stable id, e.g. "job_failed", "metrics_stalled", "node_unhealthy"
    severity: Severity
    detail: str
    origin: str = "source"  # "source" (raised this pass), "external" (posted) or "detector" (library tool)

    @property
    def key(self) -> str:
        return f"{self.source}/{self.name}"

    def to_json(self) -> dict[str, Any]:
        return to_jsonable(self)


@dataclass(frozen=True)
class Target:
    """One tracked run as the sources see it during a pass."""

    run: RunConfig
    job_id: Optional[str]
    job: Optional[SlurmJobInfo] = None
    evidence: Optional[EvidenceRecord] = None
    prior: Mapping[str, Observation] = field(default_factory=dict)  # earlier sources, this pass


ToolFn = Callable[[dict[str, Any], Mapping[str, Any]], tuple[str, bool]]


@dataclass(frozen=True)
class SourceTool:
    """A read-only tool over the decision-time snapshot: run(args, snapshot) -> (text, is_error)."""

    name: str
    description: str
    input_schema: dict[str, Any]
    run: ToolFn

    def spec(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "input_schema": self.input_schema}


@runtime_checkable
class Source(Protocol):
    name: str

    def snapshot(self, targets: Sequence[Target], now: float) -> dict[str, Observation]: ...

    def alerts(self) -> list[Alert]: ...

    def tools(self) -> list[SourceTool]: ...


def observation(source: str, t: Target, now: float, status: Status, data: Optional[dict] = None,
                error: Optional[str] = None) -> Observation:
    return Observation(source, t.run.run_id, t.job_id, now, status, dict(data or {}), error)


def unknown(source: str, t: Target, now: float, error: str, data: Optional[dict] = None) -> Observation:
    return observation(source, t, now, Status.UNKNOWN, data, error[:300])


def alert(source: str, t: Target, now: float, name: str, severity: Severity, detail: str) -> Alert:
    return Alert(source, t.run.run_id, t.job_id, now, name, severity, detail[:300])


class TTLCache:
    """Answers kept for `ttl_s` seconds of pass time (the `now` the pass was given, so tests
    and the simulator are deterministic). Failures are cached too, so a dead command is not
    retried on every run of the same pass."""

    def __init__(self, ttl_s: float):
        self.ttl_s = ttl_s
        self._d: dict[Any, tuple[float, Any]] = {}

    def get(self, key: Any, now: float) -> tuple[bool, Any]:
        hit = self._d.get(key)
        if hit is None or now - hit[0] >= self.ttl_s or now < hit[0]:
            return False, None
        return True, hit[1]

    def put(self, key: Any, value: Any, now: float) -> None:
        self._d[key] = (now, value)


class BaseSource:
    """Keeps the alerts of the last snapshot and builds the standard status tool."""

    name = "base"
    tool_name = "base_status"
    tool_description = ""

    def __init__(self) -> None:
        self._alerts: list[Alert] = []

    def alerts(self) -> list[Alert]:
        return list(self._alerts)

    def tools(self) -> list[SourceTool]:
        return [status_tool(self.name, self.tool_name, self.tool_description)]


def status_tool(source: str, name: str, description: str) -> SourceTool:
    def run(args: dict[str, Any], snapshot: Mapping[str, Any]) -> tuple[str, bool]:
        obs = (snapshot.get("sources") or {}).get(source)
        if obs is None:
            return f"unavailable: no {source} observation in the decision-time snapshot", True
        alerts = [a for a in snapshot.get("alerts") or [] if a.get("source") == source]
        text = json.dumps({"observation": obs, "alerts": alerts}, sort_keys=True, default=str)
        if len(text) > MAX_TOOL_CHARS:
            text = text[:MAX_TOOL_CHARS] + " [truncated]"
        return text, False

    return SourceTool(
        name=name,
        description=description + " Read-only; answers from the decision-time snapshot.",
        input_schema={"type": "object", "properties": {}, "required": []},
        run=run,
    )
