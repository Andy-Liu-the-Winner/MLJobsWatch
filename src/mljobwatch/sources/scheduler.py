"""Scheduler source: controller ping, partition state, batched job state per pass.

A maintenance notice in place of a command's output makes the scheduler "unavailable" and
is never read as a job failure. Job state is fetched once per pass for all tracked jobs
(`begin_pass`); ping and partitions are cached for a short time.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

from ..detectors import DEFAULT_BLOCKED_PENDING_REASONS, _reason_key
from ..types import JobPhase, Severity, SlurmJobInfo, SlurmMaintenance, SlurmUnavailable, to_jsonable
from .adapters import NotSupported, SchedulerAdapter
from .base import BaseSource, Observation, Status, Target, TTLCache, alert, observation

PING_TTL_S = 30.0
PARTITIONS_TTL_S = 60.0


def _job_data(info: Optional[SlurmJobInfo]) -> Optional[dict[str, Any]]:
    if info is None:
        return None
    d = to_jsonable(info)
    if info.submit_time is not None and info.start_time is not None:
        d["queue_wait_s"] = max(0.0, info.start_time - info.submit_time)
    return d


class SchedulerSource(BaseSource):
    name = "scheduler"
    tool_name = "scheduler_status"
    tool_description = ("Scheduler state for this run: controller ping, partitions, and the "
                        "job's Slurm state, pending reason, nodes, exit code and queue wait.")

    def __init__(self, adapter: SchedulerAdapter, ping_ttl_s: float = PING_TTL_S,
                 partitions_ttl_s: float = PARTITIONS_TTL_S):
        super().__init__()
        self.adapter = adapter
        self._ping = TTLCache(ping_ttl_s)
        self._parts = TTLCache(partitions_ttl_s)
        self._jobs: dict[str, Any] = {}

    # -- per pass
    def begin_pass(self, job_ids: Sequence[str], now: float) -> None:
        self._jobs = self.adapter.jobs(list(job_ids)) if job_ids else {}

    def job(self, job_id: str) -> tuple[bool, Optional[SlurmJobInfo]]:
        """(found, info) from this pass's batch. Raises the batch's SlurmUnavailable for
        this id. found=False means the id was not in the batch (caller asks Slurm)."""
        if job_id not in self._jobs:
            return False, None
        v = self._jobs[job_id]
        if isinstance(v, Exception):
            raise v
        return True, v

    def remember(self, job_id: str, value: Any) -> None:
        self._jobs[job_id] = value

    # -- cached cluster-wide reads
    def _cached(self, cache: TTLCache, fn, now: float) -> tuple[str, Any]:
        hit, v = cache.get("x", now)
        if not hit:
            try:
                v = ("ok", fn())
            except SlurmMaintenance as e:
                v = ("maintenance", str(e))
            except SlurmUnavailable as e:
                v = ("error", str(e))
            except NotSupported as e:
                v = ("unsupported", str(e))
            cache.put("x", v, now)
        return v

    def snapshot(self, targets: Sequence[Target], now: float) -> dict[str, Observation]:
        self._alerts = []
        ping = self._cached(self._ping, self.adapter.ping, now)
        parts = self._cached(self._parts, self.adapter.partitions, now)
        out: dict[str, Observation] = {}
        for t in targets:
            job_val: Any = None
            if t.job is not None:
                job_val = t.job
            elif t.job_id and t.job_id in self._jobs:
                job_val = self._jobs[t.job_id]
            maint = ping[0] == "maintenance" or parts[0] == "maintenance" or isinstance(job_val, SlurmMaintenance)
            data = {
                "controller_up": ping[1] if ping[0] == "ok" else None,
                "partitions": parts[1] if parts[0] == "ok" else None,
                "job": _job_data(job_val) if isinstance(job_val, SlurmJobInfo) else None,
            }
            errors = [f"{k}: {v[1]}" for k, v in (("ping", ping), ("partitions", parts)) if v[0] != "ok"]
            if isinstance(job_val, Exception):
                errors.append(f"job: {job_val}")
            if maint:
                obs = observation(self.name, t, now, Status.UNAVAILABLE, data, "scheduler maintenance notice")
                self._alerts.append(alert(self.name, t, now, "scheduler_unavailable", Severity.WARNING,
                                          "Slurm printed a maintenance notice; job state unknown"))
            elif isinstance(job_val, Exception) or (t.job_id and job_val is None) or ping[0] == "error" or ping[1] is False:
                obs = observation(self.name, t, now, Status.UNKNOWN, data, "; ".join(errors)[:300] or "job not found")
            else:
                obs = observation(self.name, t, now, Status.OK, data, "; ".join(errors)[:300] or None)
            out[t.run.run_id] = obs
            if isinstance(job_val, SlurmJobInfo):
                self._job_alerts(t, job_val, now)
        return out

    def _job_alerts(self, t: Target, info: SlurmJobInfo, now: float) -> None:
        if info.phase is JobPhase.TERMINAL and info.state != "COMPLETED":
            self._alerts.append(alert(self.name, t, now, "job_failed", Severity.CRITICAL,
                                      f"job {info.job_id} ended {info.state} exit={info.exit_code} signal={info.signal}"))
        if info.phase is JobPhase.PENDING and info.reason and _reason_key(info.reason) in DEFAULT_BLOCKED_PENDING_REASONS:
            self._alerts.append(alert(self.name, t, now, "pending_blocked", Severity.WARNING,
                                      f"pending reason {info.reason!r} will not clear by waiting"))
