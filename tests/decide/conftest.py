"""Factories for decide tests. Exposed through the `f` fixture (no cross-dir imports)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Optional

import pytest

from mljobwatch import detectors, history
from mljobwatch.types import (
    AttemptSummary,
    BudgetLimits,
    Checkpoint,
    EvidenceRecord,
    Fingerprint,
    JobPhase,
    LogExcerpt,
    PolicyInput,
    Progress,
    RunConfig,
    SlurmJobInfo,
)

NOW = 100_000.0


def phase_of(state: str) -> JobPhase:
    if state == "PENDING":
        return JobPhase.PENDING
    if state == "RUNNING":
        return JobPhase.RUNNING
    return JobPhase.TERMINAL


def run_cfg(**kw) -> RunConfig:
    base = dict(
        run_id="r1",
        sbatch_script="/s/train.sbatch",
        run_dir="/s/run",
        metrics_path="/s/run/metrics.jsonl",
        manifest_path="/s/run/checkpoints.json",
        log_glob="/s/run/logs/{job_id}.rank*.log",
    )
    base.update(kw)
    return RunConfig(**base)


def excerpt(file="logs/1.rank0.log", start=10, lines=("Traceback (most recent call last):", "ValueError: x"), role="first_failure", rank=0):
    return LogExcerpt(file, start, start + len(lines) - 1, tuple(lines), rank, role)


def evidence(
    attempt=1,
    state="FAILED",
    root: Optional[str] = "ValueError: x",
    entity: Optional[str] = None,
    resume_step=0,
    last_step: Optional[int] = 100,
    last_checkpoint_step: Optional[int] = None,
    checkpoints=(),
    nodes=("gpua001",),
    excerpts=None,
    reason=None,
    time_limit_s=3600,
    start_time=None,
    **kw,
) -> EvidenceRecord:
    job = SlurmJobInfo(
        job_id=str(1000 + attempt),
        state=state,
        phase=phase_of(state),
        reason=reason,
        node_list=tuple(nodes),
        start_time=start_time,
        time_limit_s=time_limit_s,
    )
    if excerpts is None:
        excerpts = (excerpt(),) if state not in ("RUNNING", "PENDING", "COMPLETED") else ()
    return EvidenceRecord(
        run_id="r1",
        attempt=attempt,
        observed_at=NOW,
        job=job,
        resume_step=resume_step,
        last_step=last_step,
        last_checkpoint_step=last_checkpoint_step,
        checkpoints=tuple(Checkpoint(s, p) for s, p in checkpoints),
        excerpts=tuple(excerpts),
        fingerprint=Fingerprint(root, entity),
        **kw,
    )


def attempt(n=1, state="FAILED", root="ValueError: x", entity=None, progress=Progress.UNKNOWN, **kw) -> AttemptSummary:
    base = dict(
        attempt=n,
        job_id=str(1000 + n),
        slurm_state=state,
        fingerprint=Fingerprint(root, entity),
        resume_step=0,
        last_step=100,
        last_checkpoint_step=None,
        node_list=("gpua001",),
        progress=progress,
    )
    base.update(kw)
    return AttemptSummary(**base)


def make_input(ev, hist=(), run=None, now=NOW) -> PolicyInput:
    """Real budget and detectors over the given evidence/history."""
    run = run or run_cfg()
    hist = tuple(hist)
    return PolicyInput(
        evidence=ev,
        history=hist,
        budget=history.compute_budget(hist, ev, run.budgets),
        findings=detectors.run_detectors(ev, hist, run, now),
        run=run,
    )


@pytest.fixture
def f():
    return SimpleNamespace(
        NOW=NOW,
        run=run_cfg,
        evidence=evidence,
        attempt=attempt,
        excerpt=excerpt,
        inp=make_input,
        Limits=BudgetLimits,
    )
