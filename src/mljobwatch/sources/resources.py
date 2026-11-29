"""Resources source: health of the job's own nodes, sacct MaxRSS/State, GPU XID counts.

Only nodes of tracked jobs are queried (never the whole cluster), and answers are cached.
XID counts come from the process source's on-node probe when one ran this pass; otherwise
they are unknown.
"""

from __future__ import annotations

from typing import Any, Sequence

from ..types import JobPhase, NodeInfo, Severity, SlurmMaintenance, SlurmUnavailable
from .adapters import NotSupported, SchedulerAdapter
from .base import BaseSource, Observation, Status, Target, TTLCache, alert, observation, unknown

NODE_TTL_S = 60.0
USAGE_TTL_S = 60.0
OOM_FRACTION = 0.95


class ResourcesSource(BaseSource):
    name = "resources"
    tool_name = "node_status"
    tool_description = ("Health of this job's nodes (Slurm state and reason), peak memory "
                        "(sacct MaxRSS) and GPU XID error counts when known.")

    def __init__(self, adapter: SchedulerAdapter, node_ttl_s: float = NODE_TTL_S,
                 usage_ttl_s: float = USAGE_TTL_S):
        super().__init__()
        self.adapter = adapter
        self._nodes = TTLCache(node_ttl_s)
        self._usage = TTLCache(usage_ttl_s)

    def _node_infos(self, names: Sequence[str], now: float) -> tuple[dict[str, Any], list[str]]:
        res: dict[str, Any] = {}
        missing = []
        for n in names:
            hit, v = self._nodes.get(n, now)
            if hit:
                res[n] = v
            else:
                missing.append(n)
        errors: list[str] = []
        if missing:
            try:
                got = self.adapter.nodes(missing)
                for n in missing:
                    v = got.get(n)
                    res[n] = v
                    self._nodes.put(n, v, now)
            except SlurmMaintenance:
                raise
            except (SlurmUnavailable, NotSupported) as e:
                errors.append(f"nodes: {e}")
        return res, errors

    def snapshot(self, targets: Sequence[Target], now: float) -> dict[str, Observation]:
        self._alerts = []
        out: dict[str, Observation] = {}
        for t in targets:
            job = t.job
            if job is None:
                out[t.run.run_id] = unknown(self.name, t, now, "no job state this pass")
                continue
            try:
                infos, errors = self._node_infos(job.node_list, now)
            except SlurmMaintenance as e:
                out[t.run.run_id] = observation(self.name, t, now, Status.UNAVAILABLE, {}, str(e))
                continue
            usage: Any = None
            if job.phase in (JobPhase.RUNNING, JobPhase.TERMINAL) and t.job_id:
                hit, usage = self._usage.get(t.job_id, now)
                if not hit:
                    try:
                        usage = self.adapter.job_usage(t.job_id)
                    except (SlurmUnavailable, NotSupported) as e:
                        usage = None
                        errors.append(f"usage: {e}")
                    self._usage.put(t.job_id, usage, now)
            xid = None
            probe = (t.prior.get("process").data.get("probe") if t.prior.get("process") else None) or {}
            if probe.get("xid") is not None:
                xid = probe["xid"]
            nodes = {n: ({"state": v.state, "reason": v.reason, "unhealthy": v.unhealthy}
                         if isinstance(v, NodeInfo) else None) for n, v in infos.items()}
            data = {"nodes": nodes, "max_rss_gb": (usage or {}).get("max_rss_gb"),
                    "sacct_state": (usage or {}).get("state"), "mem_gb": t.run.mem_gb, "xid": xid}
            known_nodes = all(v is not None for v in nodes.values())
            if errors or not known_nodes:
                obs = unknown(self.name, t, now, "; ".join(errors) or "node state not reported", data)
            else:
                obs = observation(self.name, t, now, Status.OK, data)
            out[t.run.run_id] = obs
            for n, v in infos.items():
                if isinstance(v, NodeInfo) and v.unhealthy:
                    self._alerts.append(alert(self.name, t, now, "node_unhealthy", Severity.CRITICAL,
                                              f"node {n} is {v.state} ({v.reason or 'no reason'})"))
            rss, mem = data["max_rss_gb"], t.run.mem_gb
            if data["sacct_state"] == "OUT_OF_MEMORY" or (rss is not None and mem and rss >= OOM_FRACTION * mem):
                self._alerts.append(alert(self.name, t, now, "memory_exhausted", Severity.WARNING,
                                          f"peak memory {rss} GB of {mem} GB (sacct state {data['sacct_state']})"))
            if xid:
                self._alerts.append(alert(self.name, t, now, "gpu_xid", Severity.CRITICAL,
                                          f"{xid} NVRM Xid error(s) in the node's kernel log"))
        return out
