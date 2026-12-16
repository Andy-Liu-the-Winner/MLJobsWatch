"""Canary run (WS-C): a short trial job from the fix branch before a full resubmit.

The canary submits run.sbatch_script with cwd/env pointing at the fix worktree, plus
MLJOBWATCH_MAX_STEPS=<steps> and MLJOBWATCH_CANARY=1 in the env, plus canary.extra_args. It
polls the job until it ends or timeout_s, then reads the metrics it wrote and checks: the job
completed, >= steps steps logged, every loss finite, median step time within
max_slowdown_pct of the baseline (when a baseline is known)."""

from __future__ import annotations

from typing import Callable, Optional

from ..slurm import SlurmClient
from ..types import RunConfig
from .model import CanaryConfig, CanaryResult


def run_canary(
    run: RunConfig,
    slurm: SlurmClient,
    workdir: str,
    cfg: CanaryConfig,
    *,
    baseline_step_s: Optional[float] = None,
    metrics_path: Optional[str] = None,  # where the canary writes metrics; default: under workdir
    clock: Callable[[], float],
    sleep: Callable[[float], None],
    poll_s: float = 5.0,
) -> CanaryResult:
    raise NotImplementedError


def as_verifier(run: RunConfig, slurm: SlurmClient, workdir: str, cfg: CanaryConfig, **kw):
    """Adapter for repair.RepairHarness: returns an async callable
    (cluster_changed: bool, budget_s: float) -> repair.verify.VerifyResult."""
    raise NotImplementedError
