"""Running-job and fleet detectors (pure). Time comes in as `now`."""

from __future__ import annotations

from typing import Collection, Optional, Sequence

from .types import (
    AttemptSummary,
    EvidenceRecord,
    Finding,
    JobPhase,
    RunConfig,
    Severity,
)

STORM_ATTEMPTS = 5
STORM_WINDOW_S = 1800
STALLED_PROGRESS_ATTEMPTS = 3

# Pending reasons that will not clear by waiting. Matched on the part before any
# "," / "(" (Slurm prints e.g. "ReqNodeNotAvail, UnavailableNodes:gpua001").
DEFAULT_BLOCKED_PENDING_REASONS = frozenset(
    {
        "AssocGrpBillingMinutes",
        "AssocGrpBillingRunMinutes",
        "QOSMaxJobsPerUserLimit",
        "PartitionTimeLimit",
        "ReqNodeNotAvail",
        "JobHeldUser",
        "JobHeldAdmin",
        "InvalidAccount",
        "InvalidQOS",
        "PartitionConfig",
    }
)


def _reason_key(reason: str) -> str:
    return reason.split(",")[0].split("(")[0].strip()


def run_detectors(
    evidence: EvidenceRecord,
    history: Sequence[AttemptSummary],
    run: RunConfig,
    now: float,
    blocked_reasons: Optional[Collection[str]] = None,
) -> tuple[Finding, ...]:
    """All findings that apply right now, in a fixed order."""
    job = evidence.job
    out: list[Finding] = []

    s = evidence.seconds_since_last_metric
    if job.phase == JobPhase.RUNNING and s is not None and s > run.stall_seconds:
        out.append(
            Finding(
                "stall",
                Severity.CRITICAL,
                f"no new metric for {s:.0f}s (limit {run.stall_seconds}s) while RUNNING",
            )
        )

    if evidence.nonfinite_streak >= run.nan_steps:
        out.append(
            Finding(
                "nonfinite_loss",
                Severity.CRITICAL,
                f"{evidence.nonfinite_streak} consecutive non-finite logged steps "
                f"(limit {run.nan_steps})",
            )
        )

    starts = [a.start_time for a in history if a.start_time is not None]
    if job.start_time is not None:
        starts.append(job.start_time)
    recent = [t for t in starts if now - STORM_WINDOW_S <= t <= now]
    if len(recent) >= STORM_ATTEMPTS:
        out.append(
            Finding(
                "restart_storm",
                Severity.CRITICAL,
                f"{len(recent)} attempts started in the last {STORM_WINDOW_S // 60} minutes",
            )
        )

    finished = list(history)
    steps = [a.last_checkpoint_step for a in finished]
    if job.phase == JobPhase.TERMINAL:
        steps.append(evidence.last_checkpoint_step)
    streak = 0
    for step in reversed(steps):
        if step is None or step != steps[-1]:
            break
        streak += 1
    if steps and steps[-1] is not None and streak >= STALLED_PROGRESS_ATTEMPTS:
        out.append(
            Finding(
                "stalled_progress",
                Severity.WARNING,
                f"{streak} finished attempts ended at checkpoint step {steps[-1]}",
            )
        )

    b, r = evidence.step_time_baseline_s, evidence.step_time_recent_s
    if (job.phase == JobPhase.RUNNING and run.slowdown_pct > 0 and b and r
            and r > b * (1 + run.slowdown_pct / 100)):
        out.append(
            Finding(
                "slowdown",
                Severity.WARNING,
                f"steps take {r:.2f}s now against {b:.2f}s early in this attempt "
                f"({(r / b - 1) * 100:.0f}% slower; limit {run.slowdown_pct}%)",
            )
        )

    if job.phase == JobPhase.PENDING and job.reason:
        blocked = DEFAULT_BLOCKED_PENDING_REASONS if blocked_reasons is None else blocked_reasons
        if _reason_key(job.reason) in blocked:
            out.append(
                Finding(
                    "pending_blocked",
                    Severity.WARNING,
                    f"pending reason {job.reason!r} will not clear by waiting",
                )
            )
    return tuple(out)
