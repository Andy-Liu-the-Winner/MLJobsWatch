"""Recovery verification: did training really resume and stay finite?"""

from __future__ import annotations

from typing import Optional, Sequence

from .types import MetricPoint, RunConfig


def check(
    run: RunConfig,
    resume_step: Optional[int],
    metrics: Sequence[MetricPoint],
    *,
    ended: bool = False,
    must_pass_step: Optional[int] = None,
) -> Optional[bool]:
    """True once a finite point exists at step >= resume_step + run.verify_steps and no
    non-finite point exists after resume_step. False when a non-finite point exists after
    resume_step, or when the attempt `ended` first (the plan's signature has no job
    argument, so the caller passes `ended`). Otherwise None (still waiting).

    `must_pass_step` is the step the failed attempt being verified reached (its last_step).
    When given, the finite point must also be at a step strictly greater than it: an attempt
    that dies at the same step as its predecessor has not recovered. None keeps the plain
    rule (used when that step is unknown).

    Callers should pass only points written by this attempt (the runner filters by
    wall_time >= job start), since the metrics file is shared across attempts.
    """
    if resume_step is None:
        return False if ended else None
    after = [m for m in metrics if m.step > resume_step]
    if any((not m.finite) or m.loss is None for m in after):
        return False
    need = resume_step + run.verify_steps
    if any(
        m.step >= need and (must_pass_step is None or m.step > must_pass_step)
        for m in after
    ):
        return True
    return False if ended else None
