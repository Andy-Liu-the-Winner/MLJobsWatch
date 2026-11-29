"""Shared harness for the fast end-to-end tests: real default_deps(), FakeSlurm, real policy
and guard, small hand-written run files in a tmp dir. `Env.tick` is one monitor pass."""

from __future__ import annotations

import json
import os
from typing import Optional

from mljobwatch import audit
from mljobwatch.policy_rules import RulePolicy
from mljobwatch.runner import default_deps, run_pass
from mljobwatch.slurm import FakeSlurm, phase_of
from mljobwatch.state import load_state
from mljobwatch.types import FixKind, RunConfig, SlurmJobInfo

T0 = 1_800_000_000.0

TRACEBACK = [
    "Traceback (most recent call last):",
    '  File "/w/train.py", line 150, in run',
    "    loss = F.mse_loss(model(x), y)",
    "RuntimeError: mat1 and mat2 shapes cannot be multiplied (32x15 and 16x64)",
]


def ts(i: int) -> str:
    return f"2026-11-13T10:{(i // 60) % 60:02d}:{i % 60:02d}.000Z"


class Env:
    def __init__(self, tmp_path, **run_kw):
        self.root = tmp_path
        self.run_dir = str(tmp_path / "run")
        self.sd = str(tmp_path / "state")
        os.makedirs(os.path.join(self.run_dir, "logs"))
        os.makedirs(os.path.join(self.run_dir, "ckpt"))
        kw = dict(
            run_id="e2e", sbatch_script=str(tmp_path / "train.sbatch"), run_dir=self.run_dir,
            metrics_path=os.path.join(self.run_dir, "metrics.jsonl"),
            manifest_path=os.path.join(self.run_dir, "checkpoints.json"),
            log_glob=os.path.join(self.run_dir, "logs", "{job_id}.rank*.log"),
            allowed_fixes=tuple(FixKind), batch_size=32, mem_gb=16, max_mem_gb=64,
            max_walltime_s=86400, verify_steps=10, stall_seconds=300, nan_steps=3,
            # decide on the first pass that sees a change (these tests predate incident grouping)
            debounce_s=0, decision_window_s=0,
        )
        kw.update(run_kw)
        self.run = RunConfig(**kw)
        self.slurm = FakeSlurm()
        self.rules = RulePolicy()
        self.policy = self.rules
        self.deps = default_deps()

    # -- passes
    def tick(self, now: float, act: bool = True, policy=None, **kw):
        return run_pass([self.run], self.slurm, policy or self.policy, self.rules, self.sd, act,
                        now, deps=self.deps, **kw)

    def state(self):
        return load_state(self.sd, self.run.run_id)

    def audit_lines(self):
        return list(audit.read(audit.audit_path(self.sd, self.run.run_id)))

    def executed(self) -> list[str]:
        """Actions the monitor executed, in order (observe omitted)."""
        out = []
        for r in self.audit_lines():
            if r["kind"] in ("initial_submit", "owed_retry") and (r["executed"] or {}).get("performed"):
                out.append("submit" if r["kind"] == "initial_submit" else "owed_submit")
            elif r["kind"] == "outcome" and r["outcome"].get("type") == "executed":
                a = r["outcome"]["action"]
                if a != "observe" and r["outcome"].get("performed"):
                    out.append(a)
        return out

    def verifications(self) -> list[bool]:
        return [r["outcome"]["verified"] for r in self.audit_lines()
                if r["kind"] == "outcome" and r["outcome"].get("type") == "verification"]

    # -- slurm
    def job(self, job_id: str, state: str, start: Optional[float] = None, end: Optional[float] = None,
            exit_code=None, signal=None, nodes=(), reason=None) -> None:
        self.slurm.set(job_id, SlurmJobInfo(
            job_id=job_id, state=state, phase=phase_of(state), exit_code=exit_code, signal=signal,
            reason=reason, node_list=tuple(nodes), start_time=start, end_time=end))

    # -- files
    def log(self, job_id: str, lines, resumed: Optional[int] = 0) -> str:
        body = ([f"resumed_from_step={resumed}"] if resumed is not None else []) + list(lines)
        p = os.path.join(self.run_dir, "logs", f"{job_id}.rank0.log")
        with open(p, "w") as f:
            for i, ln in enumerate(body):
                f.write(f"{ts(i)} {ln}\n")
        return p

    def metrics(self, points, append: bool = True) -> None:
        """points: (step, loss_or_None, wall_time)."""
        with open(self.run.metrics_path, "a" if append else "w") as f:
            for step, loss, wall in points:
                f.write(json.dumps({"step": step, "loss": loss, "finite": loss is not None,
                                    "wall_time": wall, "gpu_util": None}) + "\n")

    def manifest(self, steps) -> list[str]:
        entries = []
        for s in sorted(steps, reverse=True):
            p = os.path.join(self.run_dir, "ckpt", f"ckpt_{s:08d}.pt")
            with open(p, "wb") as f:
                f.write(b"x" * 16)
            entries.append({"step": s, "path": p})
        with open(self.run.manifest_path, "w") as f:
            json.dump({"checkpoints": entries}, f)
        return [e["path"] for e in entries]
