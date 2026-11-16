"""LocalSlurm: a SlurmClient test double that runs workload/train.py as a local CPU subprocess.

`submit` launches the trainer with the given env (plus SLURM_JOB_ID and SLURMD_NODENAME, a
fake node it assigns, honouring `--exclude=`), `query` reports RUNNING while the process is
alive and afterwards COMPLETED / FAILED (with the exit code or the killing signal) /
CANCELLED, and `cancel` kills it. Times are real clock times.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

from mljobwatch.types import JobPhase, SlurmJobInfo

WORKLOAD = Path(__file__).resolve().parents[2] / "workload"
DELTA_PY = "/sw/rh9.4/user/python/conda-env/pytorch-2.12.1-cu130/bin/python"


def find_torch_python() -> Optional[str]:
    for c in (os.environ.get("MLJW_TORCH_PYTHON"), DELTA_PY, sys.executable):
        if not c or not os.path.exists(c):
            continue
        try:
            if subprocess.run([c, "-c", "import torch"], capture_output=True, timeout=120).returncode == 0:
                return c
        except Exception:
            continue
    return None


class _Job:
    def __init__(self, job_id, proc, node, start, comment):
        self.job_id, self.proc, self.node, self.start, self.comment = job_id, proc, node, start, comment
        self.cancelled = False
        self.end: Optional[float] = None


class LocalSlurm:
    def __init__(self, python: str, run_dir: str, work_dir: Path, train_args: list[str],
                 fault_file: Optional[str] = None, nodes=("nodea001", "nodeb002"),
                 placement: str = "round_robin"):
        """placement: "round_robin" (submission i goes to node i mod N, so no node 'owns'
        the failures) or "first" (always the first node that is not excluded)."""
        self.placement = placement
        self.python, self.run_dir, self.work_dir = python, run_dir, Path(work_dir)
        self.train_args, self.fault_file, self.nodes = train_args, fault_file, list(nodes)
        self.jobs: dict[str, _Job] = {}
        self.submitted: list[tuple[str, dict, list]] = []
        self.cancelled: list[str] = []
        self._n = 5_000_000
        self.work_dir.mkdir(parents=True, exist_ok=True)

    # -- SlurmClient
    def submit(self, script: str, env: dict[str, str], extra_args: list[str]) -> str:
        self._n += 1
        job_id = str(self._n)
        excluded = {n for a in extra_args if a.startswith("--exclude=") for n in a.split("=", 1)[1].split(",")}
        comment = next((a.split("=", 1)[1] for a in extra_args if a.startswith("--comment=")), "")
        order = self.nodes
        if self.placement == "round_robin":
            k = (self._n - 5_000_001) % len(self.nodes)
            order = self.nodes[k:] + self.nodes[:k]
        node = next((n for n in order if n not in excluded), self.nodes[-1])
        e = {k: v for k, v in os.environ.items()
             if k not in ("RESUME_FROM", "BATCH_SIZE", "MLJW_FAULT_FILE", "SLURM_JOB_ID",
                          "SLURMD_NODENAME", "WORLD_SIZE", "RANK", "LOCAL_RANK", "EXCLUDE_NODES")}
        e.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1")
        if self.fault_file:  # what the sbatch script would export
            e["MLJW_FAULT_FILE"] = self.fault_file
        e.update(env)
        e.update(SLURM_JOB_ID=job_id, SLURMD_NODENAME=node)
        out = open(self.work_dir / f"{job_id}.out", "w")
        proc = subprocess.Popen(
            [self.python, str(WORKLOAD / "train.py"), "--run-dir", self.run_dir, *self.train_args],
            env=e, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        self.submitted.append((script, dict(env), list(extra_args)))
        self.jobs[job_id] = _Job(job_id, proc, node, time.time(), comment)
        return job_id

    def query(self, job_id: str) -> Optional[SlurmJobInfo]:
        j = self.jobs.get(job_id)
        if j is None:
            return None
        rc = j.proc.poll()
        if rc is None:
            return SlurmJobInfo(job_id, "RUNNING", JobPhase.RUNNING, node_list=(j.node,),
                                submit_time=j.start, start_time=j.start)
        if j.end is None:
            j.end = time.time()
        if j.cancelled:
            state, code, sig = "CANCELLED", 0, 15
        elif rc == 0:
            state, code, sig = "COMPLETED", 0, None
        elif rc < 0:
            state, code, sig = "FAILED", 0, -rc
        else:
            state, code, sig = "FAILED", rc, None
        return SlurmJobInfo(job_id, state, JobPhase.TERMINAL, exit_code=code, signal=sig,
                            node_list=(j.node,), submit_time=j.start, start_time=j.start, end_time=j.end)

    def cancel(self, job_id: str) -> bool:
        self.cancelled.append(job_id)
        j = self.jobs.get(job_id)
        if j is not None and j.proc.poll() is None:
            j.cancelled = True
            j.proc.kill()
            try:
                j.proc.wait(10)
            except subprocess.TimeoutExpired:
                pass
        return True

    def find_by_comment(self, comment: str) -> Optional[str]:
        ids = [j.job_id for j in self.jobs.values() if j.comment == comment]
        return max(ids, key=int) if ids else None

    # -- test helpers
    def wait_for_step(self, metrics_path: str, step: int, timeout: float = 60.0) -> bool:
        """Poll the metrics file until some point has step >= `step`."""
        import json

        end = time.time() + timeout
        while time.time() < end:
            try:
                with open(metrics_path) as f:
                    if any(json.loads(ln)["step"] >= step for ln in f if ln.strip()):
                        return True
            except (OSError, ValueError):
                pass
            time.sleep(0.1)
        return False

    def close(self) -> None:
        for j in self.jobs.values():
            if j.proc.poll() is None:
                j.proc.kill()
                try:
                    j.proc.wait(10)
                except subprocess.TimeoutExpired:
                    pass
