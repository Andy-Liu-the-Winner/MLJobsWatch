"""Process source: per-rank heartbeat files, and bounded on-node confirmation.

Heartbeat files (run.heartbeat_glob, may contain "{job_id}") are small JSON objects
{"rank", "host", "pid", "step", "time"} that each training rank rewrites every few steps.

When a heartbeat is stale or the metrics have been silent for half the stall limit, and the
run allows it (run.process_probe), the source runs one `srun --jobid=<id> --overlap` probe per
node: two process listings a few seconds apart (Linux state and CPU-time growth) and the
node's GPU XID count. Training workers are told apart from the torchrun agent by their
command line. Probes are capped per pass and per run per window.
"""

from __future__ import annotations

import glob
import json
import os
import re
from typing import Any, Optional, Sequence

from ..types import JobPhase, Severity, SlurmMaintenance
from .adapters import NodeProbe, ProbeError
from .base import BaseSource, Observation, Status, Target, alert, observation, unknown

MAX_HEARTBEAT_FILES = 64
MAX_PROBES_PER_PASS = 2
PROBE_WINDOW_S = 300.0
_AGENT_RE = re.compile(r"torchrun|torch\.distributed\.(?:run|launch|elastic)")


class ProbeLedger:
    """When each run was last probed. The hub persists it in the state directory, so the
    per-run window holds across monitor restarts."""

    def __init__(self, data: Optional[dict[str, list[float]]] = None):
        self.data: dict[str, list[float]] = {k: list(v) for k, v in (data or {}).items()}
        self.this_pass = 0

    def allowed(self, run_id: str, now: float, max_per_pass: int, window_s: float) -> Optional[str]:
        if self.this_pass >= max_per_pass:
            return f"probe cap of {max_per_pass} per pass reached"
        recent = [t for t in self.data.get(run_id, []) if now - t < window_s]
        if recent:
            return f"probed {now - max(recent):.0f}s ago (window {window_s:.0f}s)"
        return None

    def record(self, run_id: str, now: float, window_s: float) -> None:
        self.this_pass += 1
        self.data[run_id] = [t for t in self.data.get(run_id, []) if now - t < window_s] + [now]


def read_heartbeats(pattern: str, job_id: Optional[str], now: float, stale_s: float) -> list[dict]:
    pat = pattern.replace("{job_id}", job_id or "*")
    out = []
    for p in sorted(glob.glob(pat))[:MAX_HEARTBEAT_FILES]:
        try:
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
            rank, t = int(d["rank"]), float(d["time"])
        except (OSError, ValueError, KeyError, TypeError):
            out.append({"file": os.path.basename(p), "error": "unreadable"})
            continue
        age = now - t
        out.append({"file": os.path.basename(p), "rank": rank, "host": str(d.get("host") or ""),
                    "pid": d.get("pid"), "step": d.get("step"), "time": t, "age_s": age,
                    "stale": age > stale_s})
    return out


def classify(probe: dict[str, Any], worker_pids: set[int]) -> dict[str, Any]:
    """Workers and agents from two process listings."""
    s1 = {p["pid"]: p for p in probe["samples"][0]}
    s2 = {p["pid"]: p for p in probe["samples"][1]}
    agents = {pid for pid, p in s1.items() if _AGENT_RE.search(p.get("args") or "")}
    workers = set(worker_pids) & set(s1) if worker_pids else set()
    if not workers:
        workers = {pid for pid, p in s1.items() if pid not in agents and "python" in (p.get("args") or "")
                   and (p.get("ppid") in agents or "train" in (p.get("args") or ""))}
    rows = []
    for pid in sorted(workers | (set(worker_pids) - set(s1))):
        a, b = s1.get(pid), s2.get(pid)
        if a is None or b is None:
            state = "dead"
            growth = None
        else:
            st = (b.get("stat") or "?")[0]
            growth = b["cpu_s"] - a["cpu_s"]
            state = {"T": "stopped", "t": "stopped", "Z": "zombie", "D": "io_wait"}.get(st)
            if state is None:
                state = "busy" if growth > 0 else "idle"
        rows.append({"pid": pid, "role": "worker", "state": state, "cpu_growth_s": growth,
                     "args": ((a or b or {}).get("args") or "")[:120]})
    for pid in sorted(agents):
        b = s2.get(pid)
        rows.append({"pid": pid, "role": "agent", "state": "alive" if b else "dead",
                     "cpu_growth_s": None, "args": (s1[pid].get("args") or "")[:120]})
    return {"processes": rows, "xid": probe.get("xid"), "interval_s": probe.get("interval_s")}


class ProcessSource(BaseSource):
    name = "process"
    tool_name = "process_status"
    tool_description = ("Training processes for this job: per-rank heartbeats (step, age) and, "
                        "when a stall was suspected, an on-node check of each worker's Linux "
                        "state and CPU-time growth, told apart from the torchrun agent.")

    def __init__(self, probe: Optional[NodeProbe] = None, ledger: Optional[ProbeLedger] = None,
                 max_probes_per_pass: int = MAX_PROBES_PER_PASS, probe_window_s: float = PROBE_WINDOW_S):
        super().__init__()
        self.probe = probe
        self.ledger = ledger or ProbeLedger()
        self.max_probes_per_pass = max_probes_per_pass
        self.probe_window_s = probe_window_s

    def begin_pass(self) -> None:
        self.ledger.this_pass = 0

    def snapshot(self, targets: Sequence[Target], now: float) -> dict[str, Observation]:
        self._alerts = []
        out: dict[str, Observation] = {}
        for t in targets:
            out[t.run.run_id] = self._one(t, now)
        return out

    def _suspect(self, t: Target, beats: list[dict]) -> Optional[str]:
        if any(b.get("stale") for b in beats):
            return "stale heartbeat"
        tr = t.prior.get("training")
        s = tr.data.get("seconds_since_last_metric") if tr else None
        if s is not None and s > t.run.stall_seconds / 2:
            return f"no metric for {s:.0f}s"
        return None

    def _one(self, t: Target, now: float) -> Observation:
        run, job = t.run, t.job
        beats = read_heartbeats(run.heartbeat_glob, t.job_id, now, run.heartbeat_stale_s) if run.heartbeat_glob else []
        data: dict[str, Any] = {"heartbeats": beats, "probe": None, "probe_skipped": None}
        running = job is not None and job.phase is JobPhase.RUNNING
        stale = [b["rank"] for b in beats if b.get("stale")]
        if running and stale:
            self._alerts.append(alert(self.name, t, now, "heartbeat_stale", Severity.WARNING,
                                      f"heartbeat of rank(s) {stale} older than {run.heartbeat_stale_s}s"))
        why = self._suspect(t, beats) if running else None
        if why:
            data["suspect"] = why
            data["probe_skipped"] = self._maybe_probe(t, beats, now, data)
        if not beats and data["probe"] is None:
            reason = "no heartbeat files configured" if not run.heartbeat_glob else "no heartbeat files found"
            return unknown(self.name, t, now, reason, data)
        if any("error" in b for b in beats):
            return unknown(self.name, t, now, "unreadable heartbeat file", data)
        return observation(self.name, t, now, Status.OK, data)

    def _maybe_probe(self, t: Target, beats: list[dict], now: float, data: dict) -> Optional[str]:
        run, job = t.run, t.job
        if not run.process_probe:
            return "process_probe is off for this run"
        if self.probe is None or job is None or not job.node_list:
            return "no node probe available"
        block = self.ledger.allowed(run.run_id, now, self.max_probes_per_pass, self.probe_window_s)
        if block:
            return block
        self.ledger.record(run.run_id, now, self.probe_window_s)
        results: dict[str, Any] = {}
        xids: list[int] = []
        for node in job.node_list[:4]:
            pids = {int(b["pid"]) for b in beats if b.get("host") == node and isinstance(b.get("pid"), int)}
            try:
                res = classify(self.probe.probe(t.job_id or "", node), pids)
            except SlurmMaintenance:
                results[node] = {"error": "scheduler maintenance"}
                continue
            except ProbeError as e:
                results[node] = {"error": str(e)[:200]}
                continue
            if run.py_spy:
                w = next((p for p in res["processes"] if p["role"] == "worker" and p["state"] in ("idle", "io_wait")), None)
                if w:
                    try:
                        res["py_spy"] = {"pid": w["pid"], "dump": self.probe.py_spy(t.job_id or "", node, w["pid"])}
                    except ProbeError as e:
                        res["py_spy"] = {"pid": w["pid"], "error": str(e)[:200]}
            results[node] = res
            if res.get("xid") is not None:
                xids.append(int(res["xid"]))
            self._process_alerts(t, node, res, now)
        data["probe"] = {"nodes": results, "xid": sum(xids) if xids else None}
        return None

    def _process_alerts(self, t: Target, node: str, res: dict, now: float) -> None:
        workers = [p for p in res["processes"] if p["role"] == "worker"]
        agents = [p for p in res["processes"] if p["role"] == "agent"]
        dead = [p["pid"] for p in workers if p["state"] in ("dead", "zombie")]
        if dead or (agents and not workers):
            self._alerts.append(alert(self.name, t, now, "process_dead", Severity.CRITICAL,
                                      f"on {node}: worker(s) {dead or 'none found'} not running"))
        stopped = [p["pid"] for p in workers if p["state"] == "stopped"]
        if stopped:
            self._alerts.append(alert(self.name, t, now, "process_stopped", Severity.CRITICAL,
                                      f"on {node}: worker(s) {stopped} are stopped (T state)"))
        if workers and all(p["state"] in ("idle", "io_wait") for p in workers):
            self._alerts.append(alert(self.name, t, now, "process_idle", Severity.WARNING,
                                      f"on {node}: no CPU-time growth in any worker"))
