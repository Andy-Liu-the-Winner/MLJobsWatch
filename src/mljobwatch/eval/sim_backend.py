"""A simulated Slurm cluster, all in Python: no sbatch, no sacct, no GPU.

SimCluster implements the SlurmClient protocol and the read-only extras the observation
sources use (query_many, ping, partitions, nodes, job_usage, find_by_comment), and
`SimCluster.probe` implements the on-node NodeProbe. A simulated trainer writes the real
training-contract files (metrics.jsonl, checkpoints.json and zip checkpoints, per-rank logs,
heartbeat files), so the monitor's real evidence builder, detectors, policies, guard and
verification run unchanged.

Time is virtual: `advance(t)` moves the cluster to time t. Modelled:
  - queue wait before a job starts (seeded random), node placement that honours --exclude
    and avoids down nodes, time limits (--time) with a checkpoint at the USR1 signal
  - checkpoint resume (RESUME_FROM or newest in the manifest) and real step progress
  - the faults in eval.catalog, including multi-alert cascades (node failure: process dies,
    logs and heartbeats stop, the node goes down*, then NODE_FAIL) and DDP cascades
  - scheduler maintenance windows: every Slurm call prints a maintenance notice
The fault spec lives only in memory (and in the scorer's manifest): nothing about it is
written to job names, paths or logs.
"""

from __future__ import annotations

import datetime
import json
import os
import random
import re
import zipfile
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from ..slurm import MAINTENANCE_MARKER
from ..types import JobPhase, NodeInfo, SlurmJobInfo, SlurmMaintenance

PG_TIMEOUT_S = 60.0  # DDP collective timeout before the watchdog fires
NODE_FAIL_AFTER_S = 30.0  # node dies -> Slurm reports NODE_FAIL
NODE_DOWN_AFTER_S = 8.0  # node dies -> sinfo shows down*
SIGNAL_MARGIN_S = 20.0  # USR1 this long before the time limit
OOM_NEED_FACTOR = 1.5  # a mem_overrun fault needs this much more memory than the base request


@dataclass
class SimFault:
    kind: str
    step: int
    rank: int = 0
    pause_s: float = 0.0  # negative controls: how long the suspicious pause lasts
    node: Optional[str] = None  # bad_node: the faulty node, or None = first node the run uses
    duration_s: float = 0.0  # scheduler_maintenance: window length
    slow_factor: float = 3.0  # slow_node: step time multiplier from the injection step on


@dataclass
class SimRunSpec:
    run_id: str
    run_dir: str
    world: int = 1
    steps: int = 300
    step_time_s: float = 1.0
    log_every: int = 10
    ckpt_every: int = 100
    keep: int = 3
    time_limit_s: int = 3600
    mem_gb: int = 16
    batch_size: int = 32
    fault: Optional[SimFault] = None


@dataclass
class SimJob:
    job_id: str
    run_id: str
    env: dict[str, str]
    extra_args: list[str]
    submit_t: float
    queue_wait_s: float
    comment: str = ""
    job_name: str = ""
    state: str = "PENDING"
    start_t: Optional[float] = None
    end_t: Optional[float] = None
    node: Optional[str] = None
    exit_code: Optional[int] = None
    signal: Optional[int] = None
    time_limit_s: int = 3600
    mem_gb: int = 16
    exclude: set[str] = field(default_factory=set)
    # trainer state
    step: int = 0
    next_t: Optional[float] = None
    frozen: bool = False  # hung: alive, no progress
    dead_ranks: set[int] = field(default_factory=set)
    pending_end: Optional[tuple[float, str, Optional[int], Optional[int]]] = None
    signaled: bool = False
    paused_until: Optional[float] = None
    io_until: Optional[float] = None  # in a slow checkpoint write until then (D state)
    max_rss_gb: float = 0.0
    pids: dict[int, int] = field(default_factory=dict)  # rank -> pid
    agent_pid: Optional[int] = None
    cpu_s: dict[int, float] = field(default_factory=dict)


def _batch(job: "SimJob", spec: "SimRunSpec") -> int:
    try:
        return int(job.env.get("BATCH_SIZE") or spec.batch_size)
    except ValueError:
        return spec.batch_size


def iso(t: float) -> str:
    dt = datetime.datetime.fromtimestamp(t, datetime.timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _parse_time_arg(v: str) -> Optional[int]:
    m = re.fullmatch(r"(?:(\d+)-)?(\d+):(\d+):(\d+)", v.strip())
    if not m:
        return None
    d, h, mi, s = (int(x or 0) for x in m.groups())
    return d * 86400 + h * 3600 + mi * 60 + s


class SimCluster:
    def __init__(self, t0: float, nodes: Sequence[str] = ("gpua001", "gpua002", "gpua003", "gpua004"),
                 seed: int = 0, queue_wait: tuple[float, float] = (5.0, 40.0), placement: str = "spread"):
        """placement: "spread" puts each new job on the next free node in turn, so a run's
        attempts land on different nodes; "sticky" always takes the first free node, the way a
        failing node that frees up fast keeps receiving the next job."""
        self.now = t0
        self.placement = placement
        self._placed = 0
        self.rng = random.Random(seed)
        self.queue_wait = queue_wait
        self.node_names = list(nodes)
        self.node_state: dict[str, tuple[str, Optional[str]]] = {n: ("idle", None) for n in nodes}
        self.node_down_at: dict[str, float] = {}
        self.runs: dict[str, SimRunSpec] = {}
        self.jobs: dict[str, SimJob] = {}
        self.maintenance: list[tuple[float, float]] = []
        self.injected_at: dict[str, float] = {}  # run_id -> first time its fault fired
        self.claimed: set[tuple[str, str]] = set()  # once-faults already fired
        self.bad_node: dict[str, str] = {}  # run_id -> node chosen for "bad_node"
        self.events: list[dict[str, Any]] = []  # cluster health feed (node down) for the harness
        self.submitted: list[tuple[str, dict[str, str], list[str]]] = []
        self.cancelled: list[str] = []
        self._next_id = 7000000
        self._next_pid = 20000
        self.probe = SimProbe(self)

    # ------------------------------------------------------------------ setup
    def add_run(self, spec: SimRunSpec) -> None:
        self.runs[spec.run_id] = spec
        for d in ("logs", "ckpt", "heartbeat"):
            os.makedirs(os.path.join(spec.run_dir, d), exist_ok=True)
        f = spec.fault
        if f and f.kind == "scheduler_maintenance":
            # the window opens when the run would reach f.step; approximated from the start
            pass

    def _in_maintenance(self) -> bool:
        return any(a <= self.now < b for a, b in self.maintenance)

    def _check(self) -> None:
        if self._in_maintenance():
            raise SlurmMaintenance(MAINTENANCE_MARKER)

    # ------------------------------------------------------------------ SlurmClient
    def submit(self, script: str, env: dict[str, str], extra_args: list[str]) -> str:
        self._check()
        run_id = env.get("MLJW_SIM_RUN") or self._run_for_script(script)
        spec = self.runs[run_id]
        self._next_id += 1
        jid = str(self._next_id)
        comment = next((a.split("=", 1)[1] for a in extra_args if a.startswith("--comment=")), "")
        name = next((a.split("=", 1)[1] for a in extra_args if a.startswith("--job-name=")), "")
        limit = spec.time_limit_s
        mem = spec.mem_gb
        exclude: set[str] = set()
        for a in extra_args:
            if a.startswith("--time="):
                limit = _parse_time_arg(a.split("=", 1)[1]) or limit
            elif a.startswith("--mem="):
                m = re.match(r"(\d+)", a.split("=", 1)[1])
                if m:
                    mem = int(m.group(1))
            elif a.startswith("--exclude="):
                exclude |= {x for x in a.split("=", 1)[1].split(",") if x}
        wait = self.rng.uniform(*self.queue_wait)
        job = SimJob(jid, run_id, dict(env), list(extra_args), self.now, wait, comment, name,
                     time_limit_s=limit, mem_gb=mem, exclude=exclude)
        self.jobs[jid] = job
        self.submitted.append((script, dict(env), list(extra_args)))
        return jid

    def _run_for_script(self, script: str) -> str:
        for rid, spec in self.runs.items():
            if script.endswith(rid + ".sbatch") or os.path.basename(os.path.dirname(script)) == rid:
                return rid
        if len(self.runs) == 1:
            return next(iter(self.runs))
        raise KeyError(f"no simulated run for {script}")

    def cancel(self, job_id: str) -> bool:
        self._check()
        job = self.jobs.get(job_id)
        if job is None:
            return False
        self.cancelled.append(job_id)
        if job.state == "PENDING":
            self._end(job, self.now, "CANCELLED", 0, None)
        elif job.state == "RUNNING":
            spec = self.runs[job.run_id]
            if not job.frozen and not job.dead_ranks and job.pending_end is None:
                self._checkpoint(job, spec, self.now)
                self._log(job, spec, 0, self.now, f"received SIGTERM; checkpoint written at step {job.step}, exiting")
            self._end(job, self.now + 1.0, "CANCELLED", 0, 15)
        return True

    def _info(self, job: SimJob) -> SlurmJobInfo:
        phase = {"PENDING": JobPhase.PENDING, "RUNNING": JobPhase.RUNNING}.get(job.state, JobPhase.TERMINAL)
        return SlurmJobInfo(
            job_id=job.job_id, state=job.state, phase=phase,
            exit_code=job.exit_code if phase is JobPhase.TERMINAL else None,
            signal=job.signal if phase is JobPhase.TERMINAL else None,
            reason="Priority" if job.state == "PENDING" else None,
            node_list=(job.node,) if job.node and job.state != "PENDING" else (),
            submit_time=job.submit_t, start_time=job.start_t, end_time=job.end_t,
            time_limit_s=job.time_limit_s)

    def query(self, job_id: str) -> Optional[SlurmJobInfo]:
        self._check()
        job = self.jobs.get(job_id)
        return self._info(job) if job else None

    def query_many(self, job_ids: Sequence[str]) -> dict[str, Optional[SlurmJobInfo]]:
        self._check()
        return {j: (self._info(self.jobs[j]) if j in self.jobs else None) for j in job_ids}

    def find_by_comment(self, comment: str) -> Optional[str]:
        self._check()
        ids = [j for j, job in self.jobs.items() if job.comment == comment]
        return max(ids, key=int) if ids else None

    def ping(self) -> bool:
        self._check()
        return True

    def partitions(self) -> list[dict]:
        self._check()
        states: dict[str, int] = {}
        for n in self.node_names:
            s = self.node_state[n][0]
            states[s] = states.get(s, 0) + 1
        return [{"name": "gpuA40x4", "avail": "up", "nodes": len(self.node_names), "states": states}]

    def nodes_info(self) -> dict[str, NodeInfo]:
        return {n: NodeInfo(n, s, r) for n, (s, r) in self.node_state.items()}

    def nodes(self, names: Sequence[str]) -> dict[str, NodeInfo]:
        self._check()
        info = self.nodes_info()
        return {n: info[n] for n in names if n in info}

    def job_usage(self, job_id: str) -> dict:
        self._check()
        job = self.jobs.get(job_id)
        if job is None or job.start_t is None:
            return {"max_rss_gb": None, "state": None}
        return {"max_rss_gb": round(job.max_rss_gb, 2), "state": job.state}

    # ------------------------------------------------------------------ time
    def advance(self, t: float) -> None:
        """Move the cluster to time t, processing every event up to it in order."""
        for _ in range(1_000_000):
            nxt = self._next_event_time(t)
            if nxt is None:
                break
            self.now = max(self.now, nxt)
            self._process_due(self.now)
        else:
            raise RuntimeError("simulator made no progress: an event was never consumed")
        self.now = max(self.now, t)
        self._update_nodes()

    def _next_event_time(self, t: float) -> Optional[float]:
        cands = []
        for job in self.jobs.values():
            if job.state == "PENDING":
                cands.append(job.submit_t + job.queue_wait_s)
            elif job.state == "RUNNING":
                if job.pending_end is not None:
                    cands.append(job.pending_end[0])
                elif job.next_t is not None and not job.frozen:
                    cands.append(job.next_t)
                if job.start_t is not None and not job.signaled:
                    cands.append(job.start_t + job.time_limit_s - SIGNAL_MARGIN_S)
                if job.start_t is not None:
                    cands.append(job.start_t + job.time_limit_s)
        for n, t_down in self.node_down_at.items():
            if self.node_state[n][0] != "down*":
                cands.append(t_down + NODE_DOWN_AFTER_S)
        due = [c for c in cands if c <= t]
        return min(due) if due else None

    def _update_nodes(self) -> None:
        busy = {j.node for j in self.jobs.values() if j.state == "RUNNING" and j.node}
        for n in self.node_names:
            if n in self.node_down_at and self.now >= self.node_down_at[n] + NODE_DOWN_AFTER_S:
                self.node_state[n] = ("down*", "Not responding")
            elif n in self.node_down_at:
                self.node_state[n] = ("mixed" if n in busy else "idle", None)
            else:
                self.node_state[n] = ("mixed" if n in busy else "idle", None)

    def _process_due(self, now: float) -> None:
        self._update_nodes()
        for job in list(self.jobs.values()):
            spec = self.runs[job.run_id]
            if job.state == "PENDING" and job.submit_t + job.queue_wait_s <= now:
                self._start(job, spec, now)
            if job.state != "RUNNING":
                continue
            if job.pending_end is not None and job.pending_end[0] <= now:
                _, state, code, sig = job.pending_end
                self._end(job, job.pending_end[0], state, code, sig)
                continue
            limit_t = job.start_t + job.time_limit_s
            if not job.signaled and now >= limit_t - SIGNAL_MARGIN_S:
                job.signaled = True
                if not job.frozen and not job.dead_ranks:
                    self._checkpoint(job, spec, now)
                    self._log(job, spec, 0, now, f"received USR1; checkpoint written at step {job.step}")
                    job.next_t = None  # the trainer stops at the signal; Slurm ends it at the limit
            if now >= limit_t:
                self._end(job, limit_t, "TIMEOUT", 0, 15)
                continue
            while job.state == "RUNNING" and job.pending_end is None and not job.frozen \
                    and job.next_t is not None and job.next_t <= now:
                self._step(job, spec, job.next_t)

    def _place(self, job: SimJob) -> Optional[str]:
        down = set(self.node_down_at)
        free = [n for n in self.node_names if n not in job.exclude and n not in down]
        if not free:
            return None
        if self.placement == "sticky":
            return free[0]
        self._placed += 1
        return free[(self._placed - 1) % len(free)]

    def _start(self, job: SimJob, spec: SimRunSpec, now: float) -> None:
        node = self._place(job)
        if node is None:
            job.queue_wait_s += 60.0  # nothing free: keep waiting
            return
        job.node, job.state, job.start_t = node, "RUNNING", now
        for r in range(spec.world):
            self._next_pid += 1
            job.pids[r] = self._next_pid
            job.cpu_s[r] = 0.0
        if spec.world > 1:
            self._next_pid += 1
            job.agent_pid = self._next_pid
        job.max_rss_gb = 0.4 * job.mem_gb
        f = spec.fault
        if f and f.kind == "bad_node" and spec.run_id not in self.bad_node:
            self.bad_node[spec.run_id] = f.node or node
        if f and f.kind == "scheduler_maintenance" and not self.maintenance:
            t_m = now + f.step * spec.step_time_s
            self.maintenance.append((t_m, t_m + f.duration_s))
            self.injected_at.setdefault(spec.run_id, t_m)
        resume = job.env.get("RESUME_FROM") or self._newest_ckpt(spec)
        start_step = 0
        if resume:
            self._log(job, spec, 0, now, f"loading checkpoint {resume}")
            err = self._load_error(job, spec, resume)
            if err:
                for r in range(spec.world):
                    self._traceback(job, spec, r, now + 1, err, where="load_checkpoint")
                job.pending_end = (now + 2.0, "FAILED", 1, None)
                return
            start_step = int(re.search(r"ckpt_(\d+)\.pt$", resume).group(1)) if re.search(r"ckpt_(\d+)\.pt$", resume) else 0
        job.step = start_step
        for r in range(spec.world):
            self._log(job, spec, r, now, f"resumed_from_step={start_step}")
            self._heartbeat(job, spec, r, now)
        job.next_t = now + 3.0 + spec.step_time_s

    # ------------------------------------------------------------------ faults
    def _claim(self, spec: SimRunSpec, what: str) -> bool:
        key = (spec.run_id, what)
        if key in self.claimed:
            return False
        self.claimed.add(key)
        return True

    def _mark_injected(self, spec: SimRunSpec, t: float) -> None:
        self.injected_at.setdefault(spec.run_id, t)

    def _load_error(self, job: SimJob, spec: SimRunSpec, path: str) -> Optional[str]:
        f = spec.fault
        if f and f.kind == "transient_load_error" and self._claim(spec, "read"):
            return f"OSError: [Errno 5] Input/output error: '{path}'"
        try:
            ok = zipfile.is_zipfile(path)
        except OSError:
            ok = False
        if not ok:
            return "RuntimeError: PytorchStreamReader failed reading zip archive: failed finding central directory"
        return None

    def _step(self, job: SimJob, spec: SimRunSpec, t: float) -> None:
        f = spec.fault
        k = job.step  # about to run step k -> k+1
        if job.paused_until is not None:
            job.paused_until = None
        if f is not None and self._fault_at_step_start(job, spec, f, k, t):
            return
        job.step = k + 1
        done = job.step
        for r in range(spec.world):
            job.cpu_s[r] = job.cpu_s.get(r, 0.0) + spec.step_time_s * 0.9
        finite = True
        if f and f.kind == "nan_persistent" and done >= f.step:
            finite = False
            self._mark_injected(spec, t)
        if f and f.kind == "nan_once" and k == f.step and self._claim(spec, "nan"):
            finite = False
            self._mark_injected(spec, t)
        if done % spec.log_every == 0 or not finite:
            loss = 1.0 / (1.0 + 0.01 * done) if finite else None
            with open(os.path.join(spec.run_dir, "metrics.jsonl"), "a") as fh:
                fh.write(json.dumps({"step": done, "loss": loss, "finite": finite, "wall_time": t,
                                     "gpu_util": 0.93 if finite else 0.9}) + "\n")
            self._log(job, spec, 0, t, f"step {done} loss {loss if loss is not None else float('nan'):.6f}")
        if done % spec.log_every == 0:
            for r in range(spec.world):
                self._heartbeat(job, spec, r, t)
        next_t = t + spec.step_time_s
        if f and f.kind == "slow_node" and done >= f.step:
            if done == f.step:
                self._mark_injected(spec, t)
            next_t = t + spec.step_time_s * f.slow_factor
        if done % spec.ckpt_every == 0 or done == spec.steps:
            if f and f.kind == "slow_checkpoint" and done >= f.step and self._claim(spec, "slowckpt"):
                self._mark_injected(spec, t)
                job.io_until = t + f.pause_s
                t += f.pause_s
                next_t = t + spec.step_time_s
            self._checkpoint(job, spec, t)
        if done >= spec.steps:
            self._log(job, spec, 0, t, f"finished {done} steps")
            job.pending_end = (t + 1.0, "COMPLETED", 0, None)
            return
        job.next_t = next_t

    def _fault_at_step_start(self, job: SimJob, spec: SimRunSpec, f: SimFault, k: int, t: float) -> bool:
        """Apply a fault that fires before step k runs. True when the step does not run."""
        kind = f.kind
        if kind == "hang" and k == f.step and self._claim(spec, "hang"):
            self._mark_injected(spec, t)
            job.frozen = True
            return True
        if kind in ("crash", "ddp_worker_loss") and k == f.step and self._claim(spec, kind):
            self._mark_injected(spec, t)
            self._kill_rank(job, spec, f.rank, t)
            return True
        if kind == "corrupt_checkpoint" and k == f.step and self._claim(spec, kind):
            self._mark_injected(spec, t)
            p = self._newest_ckpt(spec)
            if p and os.path.exists(p):
                size = os.path.getsize(p)
                with open(p, "r+b") as fh:
                    fh.truncate(max(1, size // 2))
            self._kill_rank(job, spec, 0, t)
            return True
        if kind == "transient_load_error" and k == f.step and self._claim(spec, "crash"):
            self._mark_injected(spec, t)
            self._kill_rank(job, spec, 0, t)
            return True
        if kind == "exception" and k == f.step:
            self._mark_injected(spec, t)
            self._traceback(job, spec, 0, t, "RuntimeError: mat1 and mat2 shapes cannot be multiplied (32x15 and 16x64)",
                            where="run")
            job.pending_end = (t + 1.0, "FAILED", 1, None)
            return True
        if kind == "bad_node" and k >= f.step and job.node == self.bad_node.get(spec.run_id):
            self._mark_injected(spec, t)
            self._kill_rank(job, spec, 0, t)
            return True
        if kind == "node_loss" and k == f.step and self._claim(spec, kind):
            self._mark_injected(spec, t)
            node = job.node
            self.node_down_at[node] = t
            job.dead_ranks = set(range(spec.world))
            job.pending_end = (t + NODE_FAIL_AFTER_S, "NODE_FAIL", 0, None)
            self.events.append({"time": t + NODE_DOWN_AFTER_S, "type": "node_down", "node": node,
                                "run_id": spec.run_id, "job_id": job.job_id})
            return True
        if kind == "mem_overrun" and k == f.step and job.mem_gb < spec.mem_gb * OOM_NEED_FACTOR \
                and _batch(job, spec) > spec.batch_size // 2:  # more memory or a halved batch both fix it
            self._mark_injected(spec, t)
            job.max_rss_gb = float(job.mem_gb)
            self._log(job, spec, 0, t, f"slurmstepd: error: Detected 1 oom_kill event in StepId={job.job_id}.batch. "
                                       "Some of the step tasks have been OOM Killed.")
            job.pending_end = (t + 1.0, "OUT_OF_MEMORY", 0, 9)
            return True
        if kind == "preempt" and k == f.step and self._claim(spec, kind):
            self._mark_injected(spec, t)
            self._checkpoint(job, spec, t)
            self._log(job, spec, 0, t, f"received SIGTERM; checkpoint written at step {job.step}, exiting")
            job.pending_end = (t + 1.0, "PREEMPTED", 0, 15)
            return True
        if kind == "ddp_collective_mismatch" and k >= f.step:
            self._mark_injected(spec, t)
            job.frozen = True
            fail_t = t + PG_TIMEOUT_S
            for r in range(spec.world):
                seq = k + (1 if r == f.rank else 0)
                self._traceback(job, spec, r, fail_t,
                                f"torch.distributed.DistBackendError: [rank{r}]:[E] ProcessGroupNCCL watchdog caught "
                                f"collective operation timeout: WorkNCCL(SeqNum={seq}, OpType=ALLREDUCE, "
                                f"Timeout(ms)={int(PG_TIMEOUT_S * 1000)}) ran for {int(PG_TIMEOUT_S * 1000) + 5} milliseconds",
                                where="run")
            job.pending_end = (fail_t + 2.0, "FAILED", 1, None)
            return True
        if kind == "eval_pause" and k == f.step and self._claim(spec, kind):
            self._mark_injected(spec, t)
            self._log(job, spec, 0, t, f"running evaluation at step {k}")
            job.paused_until = t + f.pause_s
            job.next_t = t + f.pause_s
            for r in range(spec.world):
                job.cpu_s[r] = job.cpu_s.get(r, 0.0) + f.pause_s * 0.9
            return True
        return False

    def _kill_rank(self, job: SimJob, spec: SimRunSpec, rank: int, t: float) -> None:
        """SIGKILL one rank. One rank alone: the job fails at once. DDP: the other ranks hit
        the collective timeout and the job fails after it."""
        job.dead_ranks.add(rank)
        if spec.world == 1:
            job.pending_end = (t + 1.0, "FAILED", 0, 9)
            return
        job.frozen = True
        fail_t = t + PG_TIMEOUT_S
        for r in range(spec.world):
            if r == rank:
                continue
            self._traceback(job, spec, r, fail_t,
                            f"torch.distributed.DistNetworkError: [rank{r}]: Connection closed by peer "
                            f"[gpua-ib]:29500 (NCCL timeout waiting for rank {rank})", where="run")
        job.pending_end = (fail_t + 2.0, "FAILED", 1, None)

    # ------------------------------------------------------------------ files
    def _log(self, job: SimJob, spec: SimRunSpec, rank: int, t: float, msg: str) -> None:
        if rank in job.dead_ranks and not msg.startswith("Traceback"):
            return
        p = os.path.join(spec.run_dir, "logs", f"{job.job_id}.rank{rank}.log")
        with open(p, "a") as fh:
            fh.write(f"{iso(t)} {msg}\n")

    def _traceback(self, job: SimJob, spec: SimRunSpec, rank: int, t: float, exc: str, where: str) -> None:
        p = os.path.join(spec.run_dir, "logs", f"{job.job_id}.rank{rank}.log")
        lines = ["Traceback (most recent call last):",
                 f'  File "/workload/train.py", line 212, in {where}',
                 "    loss = F.mse_loss(model(x), y)" if where == "run" else "    ck = torch.load(io.BytesIO(data))",
                 exc]
        with open(p, "a") as fh:
            for ln in lines:
                fh.write(f"{iso(t)} {ln}\n")

    def _heartbeat(self, job: SimJob, spec: SimRunSpec, rank: int, t: float) -> None:
        if rank in job.dead_ranks:
            return
        p = os.path.join(spec.run_dir, "heartbeat", f"{job.job_id}.rank{rank}.json")
        with open(p + ".tmp", "w") as fh:
            json.dump({"rank": rank, "host": job.node, "pid": job.pids.get(rank), "step": job.step, "time": t}, fh)
        os.replace(p + ".tmp", p)

    def _manifest_path(self, spec: SimRunSpec) -> str:
        return os.path.join(spec.run_dir, "checkpoints.json")

    def _manifest(self, spec: SimRunSpec) -> list[dict]:
        try:
            with open(self._manifest_path(spec)) as fh:
                return list(json.load(fh)["checkpoints"])
        except (OSError, ValueError, KeyError):
            return []

    def _newest_ckpt(self, spec: SimRunSpec) -> Optional[str]:
        m = self._manifest(spec)
        return m[0]["path"] if m else None

    def _checkpoint(self, job: SimJob, spec: SimRunSpec, t: float) -> None:
        step = job.step
        path = os.path.join(spec.run_dir, "ckpt", f"ckpt_{step:08d}.pt")
        with zipfile.ZipFile(path + ".tmp", "w") as z:
            z.writestr("archive/data.pkl", json.dumps({"step": step}) + "x" * 2048)
        os.replace(path + ".tmp", path)
        entries = [e for e in self._manifest(spec) if e["step"] != step]
        entries = sorted([{"step": step, "path": path}] + entries, key=lambda e: -e["step"])
        kept, dropped = entries[:spec.keep], entries[spec.keep:]
        with open(self._manifest_path(spec) + ".tmp", "w") as fh:
            json.dump({"checkpoints": kept}, fh)
        os.replace(self._manifest_path(spec) + ".tmp", self._manifest_path(spec))
        for e in dropped:
            try:
                os.unlink(e["path"])
            except OSError:
                pass

    def _end(self, job: SimJob, t: float, state: str, code: Optional[int], sig: Optional[int]) -> None:
        job.state, job.end_t, job.exit_code, job.signal = state, t, code, sig
        job.pending_end = None
        job.next_t = None

    # ------------------------------------------------------------------ accounting
    def accounting(self) -> list[dict[str, Any]]:
        """What sacct would report: one row per job (for the scorer, never the monitor)."""
        out = []
        for job in self.jobs.values():
            spec = self.runs[job.run_id]
            out.append({"run_id": job.run_id, "job_id": job.job_id, "state": job.state, "node": job.node,
                        "submit": job.submit_t, "start": job.start_t, "end": job.end_t, "gpus": spec.world,
                        "job_name": job.job_name, "comment": job.comment})
        return out


class SimProbe:
    """NodeProbe for the simulator: process listings that match each job's simulated state."""

    def __init__(self, cluster: SimCluster):
        self.cluster = cluster
        self.calls: list[tuple[str, str]] = []

    def _rows(self, job: SimJob, spec: SimRunSpec, later: bool) -> list[dict[str, Any]]:
        rows = []
        if job.agent_pid:
            rows.append({"pid": job.agent_pid, "ppid": 1, "stat": "S", "cpu_s": 3.0,
                         "args": f"torchrun --nproc_per_node={spec.world} train.py"})
        in_io = job.io_until is not None and self.cluster.now < job.io_until
        busy = not job.frozen and job.pending_end is None and not in_io
        for r, pid in job.pids.items():
            if r in job.dead_ranks:
                continue
            cpu = job.cpu_s.get(r, 0.0) + (1.8 if (later and busy) else 0.0)
            stat = "D" if in_io else ("R" if busy else "S")
            rows.append({"pid": pid, "ppid": job.agent_pid or 1, "stat": stat, "cpu_s": cpu,
                         "args": "python -u /workload/train.py --run-dir run"})
        return rows

    def probe(self, job_id: str, node: str) -> dict[str, Any]:
        from ..sources.adapters import ProbeError

        self.calls.append((job_id, node))
        c = self.cluster
        c._check()
        if node in c.node_down_at:
            raise ProbeError("srun: error: Unable to create step: Node not responding")
        job = c.jobs.get(job_id)
        if job is None or job.state != "RUNNING" or job.node != node:
            raise ProbeError("srun: error: Unable to create step for job: Job/step already completing or completed")
        spec = c.runs[job.run_id]
        return {"samples": [self._rows(job, spec, False), self._rows(job, spec, True)], "xid": 0, "interval_s": 2.0}

    def py_spy(self, job_id: str, node: str, pid: int) -> str:
        job = self.cluster.jobs.get(job_id)
        if job and job.frozen:
            return f"Process {pid}: python -u train.py\nThread {pid} (idle): \"MainThread\"\n    wait (threading.py:331)"
        return f"Process {pid}: python -u train.py\nThread {pid} (active): \"MainThread\"\n    forward (train.py:150)"
