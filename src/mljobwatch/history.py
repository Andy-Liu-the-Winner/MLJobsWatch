"""Attempt history and retry budgets (pure).

Budget semantics (read this before touching `compute_budget`)
-------------------------------------------------------------
Every limit in `BudgetLimits` means **retries allowed**. A ledger's count is the number
of retries already *spent* on a streak of non-advancing attempts, i.e. the number of
recurrences: the first occurrence of a failure has spent nothing, the second occurrence
(same ledger, no progress) has spent one retry, and so on. A ledger is exhausted when its
count is greater than or equal to its limit: no retry is left to spend.

With `same_root_no_progress=2` this gives, for a failure that keeps recurring without
progress:

    occurrence 1 -> count 0, may be retried
    occurrence 2 -> count 1, may be retried   (first recurrence)
    occurrence 3 -> count 2 >= 2, EXHAUSTED -> the guard forces escalate

so two retries are executed. The same shape holds for every ledger (`limit + 1` is the
occurrence that exhausts it): same-root-and-entity (limit 1) exhausts on occurrence 2,
job_no_progress and unknown_progress (limit 3) on occurrence 4. For the unknown-progress
ledger the "occurrence" is an attempt whose progress is UNKNOWN and which follows another
attempt.

Rules for the walk (newest attempt first, the current attempt included):

- An attempt whose state is TIMEOUT or PREEMPTED and that advanced is "excused": it is
  skipped, neither counted nor breaking a streak. If the current attempt is excused every
  ledger is 0.
- Same-root ledger: attempts must share the current attempt's root (root not None).
  Same-root-and-entity ledger: same root and the same non-None entity. Job ledger: any
  non-COMPLETED attempt.
- An attempt spends a retry when it did not advance (SAME or REGRESSED) and the attempt
  before it also belongs to the ledger. ADVANCED ends the streak; UNKNOWN progress also
  ends the streak of the three no-progress ledgers but is never counted there.
- Unknown ledger: counts attempts whose progress is UNKNOWN (after another attempt)
  consecutively; any known progress ends it.
"""

from __future__ import annotations

from typing import Callable, Optional, Sequence

from .types import (
    AttemptSummary,
    BudgetLimits,
    BudgetState,
    EvidenceRecord,
    Fingerprint,
    FixKind,
    Progress,
    RunConfig,
)

NONFINITE_ROOT = "nonfinite_loss"
DEFAULT_NAN_STEPS = 3
EXCUSED_STATES = frozenset({"TIMEOUT", "PREEMPTED"})
_NO_ADVANCE = (Progress.SAME, Progress.REGRESSED)


def _cmp(prev: int, cur: int) -> Progress:
    if cur > prev:
        return Progress.ADVANCED
    if cur == prev:
        return Progress.SAME
    return Progress.REGRESSED


def compare_progress(
    prev: AttemptSummary, last_step: Optional[int], last_checkpoint_step: Optional[int]
) -> Progress:
    """Compare against the previous attempt: `last_step` when both known, else the
    checkpoint step when both known, else UNKNOWN."""
    if prev.last_step is not None and last_step is not None:
        return _cmp(prev.last_step, last_step)
    if prev.last_checkpoint_step is not None and last_checkpoint_step is not None:
        return _cmp(prev.last_checkpoint_step, last_checkpoint_step)
    return Progress.UNKNOWN


def summarize(
    evidence: EvidenceRecord,
    prev: Optional[AttemptSummary],
    nan_steps: int = DEFAULT_NAN_STEPS,
) -> AttemptSummary:
    """Fold one attempt's evidence into an AttemptSummary.

    `progress` is UNKNOWN when there is no previous attempt. `action_taken`, `fix`, and
    `verified` are left for the orchestrator to fill in.

    `ended_nonfinite` is set when the attempt's loss tail ended with at least `nan_steps`
    consecutive non-finite points; the fingerprint is left untouched.
    """
    fp = evidence.fingerprint
    progress = (
        compare_progress(prev, evidence.last_step, evidence.last_checkpoint_step)
        if prev is not None
        else Progress.UNKNOWN
    )
    job = evidence.job
    return AttemptSummary(
        attempt=evidence.attempt,
        job_id=job.job_id,
        slurm_state=job.state,
        fingerprint=fp,
        ended_nonfinite=evidence.nonfinite_streak >= nan_steps,
        resume_step=evidence.resume_step,
        last_step=evidence.last_step,
        last_checkpoint_step=evidence.last_checkpoint_step,
        node_list=job.node_list,
        progress=progress,
        start_time=job.start_time,
        end_time=job.end_time,
    )


def _excused(a: AttemptSummary) -> bool:
    return a.slurm_state in EXCUSED_STATES and a.progress == Progress.ADVANCED


def _spent(
    eff: Sequence[AttemptSummary],
    match: Callable[[AttemptSummary], bool],
    hit: Callable[[AttemptSummary], bool],
) -> int:
    """Retries spent along `eff` (newest first, excused attempts removed)."""
    count = 0
    for i, a in enumerate(eff):
        if not match(a) or not hit(a):
            break
        if i + 1 < len(eff) and match(eff[i + 1]):
            count += 1
        else:
            break
    return count


def compute_budget(
    history: Sequence[AttemptSummary], evidence: EvidenceRecord, limits: BudgetLimits
) -> BudgetState:
    """Budget ledgers for the current attempt. See the module docstring for semantics."""
    prev = history[-1] if history else None
    cur = summarize(evidence, prev)
    seq = list(history) + [cur]
    if _excused(cur):
        return BudgetState(limits=limits)
    eff = [a for a in reversed(seq) if not _excused(a)]
    fp = cur.fingerprint

    def no_advance(a: AttemptSummary) -> bool:
        return a.progress in _NO_ADVANCE

    failed = lambda a: a.slurm_state != "COMPLETED"  # noqa: E731
    same_root = _spent(eff, lambda a: a.fingerprint.same_root(fp), no_advance)
    same_entity = _spent(eff, lambda a: a.fingerprint.same_root_and_entity(fp), no_advance)
    job_total = _spent(eff, failed, no_advance)
    unknown = _spent(eff, failed, lambda a: a.progress == Progress.UNKNOWN)

    counts = {
        "same_root_no_progress": same_root,
        "same_root_entity_no_progress": same_entity,
        "job_no_progress": job_total,
        "unknown_progress": unknown,
    }
    exhausted = tuple(name for name, n in counts.items() if n >= getattr(limits, name))
    return BudgetState(**counts, limits=limits, exhausted=exhausted)


# ------------------------------------------------------------- applied-fix bookkeeping


def _to_int(value: Optional[str]) -> Optional[int]:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def last_fix_value(history: Sequence[AttemptSummary], kind: FixKind) -> Optional[str]:
    """Value of the most recent fix of `kind` recorded in history, else None."""
    for a in reversed(history):
        if a.fix is not None and a.fix.kind == kind and a.fix.value is not None:
            return a.fix.value
    return None


def current_batch_size(run: RunConfig, history: Sequence[AttemptSummary]) -> Optional[int]:
    """Batch size the next attempt would use: last HALVE_BATCH value, else the run config."""
    v = _to_int(last_fix_value(history, FixKind.HALVE_BATCH))
    return v if v is not None else run.batch_size


def current_mem_gb(history: Sequence[AttemptSummary]) -> Optional[int]:
    """Memory (GB) set by the last MORE_MEMORY fix. None when never raised (the caller
    then falls back to run.mem_gb)."""
    return _to_int(last_fix_value(history, FixKind.MORE_MEMORY))


def excluded_nodes(history: Sequence[AttemptSummary]) -> frozenset[str]:
    """Nodes already excluded by earlier EXCLUDE_NODE fixes."""
    out: set[str] = set()
    for a in history:
        if a.fix is not None and a.fix.kind == FixKind.EXCLUDE_NODE and a.fix.value:
            out.update(n.strip() for n in a.fix.value.split(",") if n.strip())
    return frozenset(out)
