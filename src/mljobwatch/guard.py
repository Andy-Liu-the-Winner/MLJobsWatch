"""Action guard (pure). One deterministic guard for every policy.

Outputs are limited to: the policy's decision, a downgrade of it (retry_with_change ->
retry), the `rule_decision` fallback (or a plain retry when there is none), a forced
escalate on budget exhaustion, and two safe stops when no action can be executed:
OBSERVE (job not in a state that allows the action) and ESCALATE (no loadable
checkpoint to resume from). Every change is recorded in `reasons`.

Notes on behaviour:
- Surviving citations replace the originals in `verdict.original.diagnosis`; the dropped
  ones are listed in `reasons`.
- A fallback to `rule_decision` is trusted for the early-escalate gate (the rule policy
  names its own escalations), but still goes through every other check.
- A fresh retry_with_change fix (no earlier attempt applied the same kind and value) is
  exempt from the same-root ledgers (not from job_no_progress / unknown_progress).
- Budget exhaustion only forces escalate on retry-type actions; observing is never
  turned into an escalation by the ledgers.
"""

from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass
from typing import Optional

from .history import current_batch_size
from .types import (
    Action,
    Citation,
    Decision,
    Diagnosis,
    EvidenceStatus,
    Fix,
    FixKind,
    GuardVerdict,
    JobPhase,
    PolicyInput,
    RetryOutlook,
)

_RETRY_TYPES = (Action.RETRY, Action.RETRY_WITH_CHANGE, Action.CANCEL_AND_RETRY)
# Rule-policy escalations the guard lets through even without citations: the rule names
# them itself and they are deterministic (blocked pending reason, repeated or final
# non-finite loss).
RULE_ESCALATIONS = frozenset({"pending_blocked", "nonfinite_repeat", "completed_nonfinite"})
_NODE_RE = re.compile(r"^[A-Za-z0-9._-]+$")


@dataclass(frozen=True)
class _Accept:
    action: Action
    fix: Optional[Fix]
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class _Reject:
    reason: str
    safe: Action  # what to do if the fallback is rejected too


def surviving_citations(decision: Decision, inp: PolicyInput) -> tuple[Citation, ...]:
    """Citations that fall inside an excerpt's file and line range, or inside a range the
    policy read through its tools (`decision.meta["tool_read_ranges"]`, a list of
    {file, start_line, end_line})."""
    ranges = [(e.file, e.start_line, e.end_line) for e in inp.evidence.excerpts]
    for r in decision.meta.get("tool_read_ranges") or ():
        try:
            ranges.append((str(r["file"]), int(r["start_line"]), int(r["end_line"])))
        except (KeyError, TypeError, ValueError):
            continue
    return tuple(
        c
        for c in decision.diagnosis.citations
        if any(f == c.file and lo <= c.line <= hi for f, lo, hi in ranges)
    )


def _ground(decision: Decision, inp: PolicyInput, reasons: list[str]) -> Decision:
    kept = surviving_citations(decision, inp)
    dropped = [c for c in decision.diagnosis.citations if c not in kept]
    if not dropped:
        return decision
    reasons.append(
        "dropped citations outside the excerpts: "
        + ", ".join(f"{c.file}:{c.line}" for c in dropped)
    )
    return dataclasses.replace(
        decision, diagnosis=dataclasses.replace(decision.diagnosis, citations=kept)
    )


def _can_resume(inp: PolicyInput) -> bool:
    ev = inp.evidence
    if ev.checkpoints:
        return True
    never_wrote = ev.last_checkpoint_step is None and all(
        a.last_checkpoint_step is None for a in inp.history
    )
    return ev.resume_step in (None, 0) and never_wrote


def _posint(value: Optional[str]) -> Optional[int]:
    try:
        n = int(str(value).strip())
    except (TypeError, ValueError):
        return None
    return n if n > 0 else None


def validate_fix(fix: Optional[Fix], inp: PolicyInput) -> Optional[str]:
    """None when the fix is allowed, valid, and within caps; else the reason it is not."""
    run, ev = inp.run, inp.evidence
    if fix is None:
        return "retry_with_change without a fix"
    if fix.kind not in run.allowed_fixes:
        return f"fix {fix.kind.value} is not in the run's allowed_fixes"
    if fix.kind == FixKind.EXCLUDE_NODE:
        nodes = [n.strip() for n in (fix.value or "").split(",")]
        if not nodes or not all(_NODE_RE.match(n) for n in nodes):
            return f"invalid node list {fix.value!r}"
    elif fix.kind == FixKind.PREVIOUS_CHECKPOINT:
        if fix.value not in {c.path for c in ev.checkpoints}:
            return f"checkpoint {fix.value!r} is not in the manifest"
    elif fix.kind == FixKind.MORE_WALLTIME:
        n = _posint(fix.value)
        if n is None:
            return f"invalid walltime {fix.value!r}"
        if run.max_walltime_s is None or n > run.max_walltime_s:
            return f"walltime {n}s exceeds the cap ({run.max_walltime_s})"
        if ev.job.time_limit_s is not None and n <= ev.job.time_limit_s:
            return f"walltime {n}s is not more than the current limit {ev.job.time_limit_s}s"
    elif fix.kind == FixKind.MORE_MEMORY:
        n = _posint(fix.value)
        if n is None:
            return f"invalid memory {fix.value!r}"
        if run.max_mem_gb is None or n > run.max_mem_gb:
            return f"memory {n}GB exceeds the cap ({run.max_mem_gb})"
    elif fix.kind == FixKind.HALVE_BATCH:
        n = _posint(fix.value)
        cur = current_batch_size(run, inp.history)
        if n is None:
            return f"invalid batch size {fix.value!r}"
        if cur is None:
            return "run config does not declare a batch size"
        if n >= cur:
            return f"batch size {n} is not smaller than the current {cur}"
    return None


JOB_LEVEL_LEDGERS = frozenset({"job_no_progress", "unknown_progress"})


def _fresh_fix_exempt(action: Action, fix: Optional[Fix], inp: PolicyInput) -> bool:
    """A valid retry_with_change whose fix no earlier attempt applied (same kind and value)
    is the very thing that could address a repeated failure, so the same-root ledgers do
    not block it. The job-level ledgers always do."""
    if action != Action.RETRY_WITH_CHANGE or fix is None:
        return False
    if set(inp.budget.exhausted) & JOB_LEVEL_LEDGERS:
        return False
    if validate_fix(fix, inp) is not None:
        return False
    return not any(a.fix == fix for a in inp.history)


def _judge(
    action: Action,
    fix: Optional[Fix],
    diag: Diagnosis,
    inp: PolicyInput,
    is_fallback: bool,
    kept_citations: int,
    rule: str = "",
) -> "_Accept | _Reject":
    job = inp.evidence.job
    notes: list[str] = []
    failed_terminal = job.phase == JobPhase.TERMINAL and job.state != "COMPLETED"
    if action not in (Action.RETRY_WITH_CHANGE, Action.CANCEL_AND_RETRY) and fix is not None:
        notes.append(f"dropped fix {fix.kind.value}: not valid with action {action.value}")
        fix = None

    if action == Action.OBSERVE:
        if failed_terminal and not is_fallback:
            return _Reject("observe on a terminal failed job", Action.OBSERVE)
        return _Accept(action, fix, tuple(notes))

    if action == Action.ESCALATE:
        if inp.budget.exhausted or is_fallback or rule in RULE_ESCALATIONS:
            return _Accept(action, fix, tuple(notes))
        problems = []
        if diag.retry_outlook != RetryOutlook.CANNOT_RECOVER:
            problems.append(f"retry_outlook is {diag.retry_outlook.value}")
        if diag.evidence_status not in (EvidenceStatus.ESTABLISHED, EvidenceStatus.SUPPORTED):
            problems.append(f"evidence_status is {diag.evidence_status.value}")
        if kept_citations < 1:
            problems.append("no surviving citation")
        if problems:
            return _Reject("early escalate not allowed: " + "; ".join(problems), Action.OBSERVE)
        return _Accept(action, fix, tuple(notes))

    # retry-type actions
    ok_state = failed_terminal or (action == Action.CANCEL_AND_RETRY and job.phase == JobPhase.RUNNING)
    if not ok_state:
        return _Reject(
            f"{action.value} needs a terminal failed job"
            + (" (or RUNNING for cancel_and_retry)" if action == Action.CANCEL_AND_RETRY else "")
            + f", job is {job.phase.value}/{job.state}",
            Action.OBSERVE,
        )
    if inp.budget.exhausted:
        if _fresh_fix_exempt(action, fix, inp):
            notes.append(
                f"same-failure budget exhausted ({', '.join(inp.budget.exhausted)}) "
                f"but fix {fix.kind.value} is new: allowed"  # type: ignore[union-attr]
            )
        else:
            notes.append(
                f"forced escalate: budget exhausted ({', '.join(inp.budget.exhausted)}), "
                f"policy chose {action.value}"
            )
            return _Accept(Action.ESCALATE, None, tuple(notes))
    if not _can_resume(inp):
        return _Reject("no checkpoint to resume from", Action.ESCALATE)
    if action == Action.RETRY_WITH_CHANGE:
        err = validate_fix(fix, inp)
        if err is not None:
            notes.append(f"downgraded retry_with_change to retry: {err}")
            return _Accept(Action.RETRY, None, tuple(notes))
    if action == Action.CANCEL_AND_RETRY and fix is not None:
        err = validate_fix(fix, inp)
        if err is not None:
            notes.append(f"dropped fix {fix.kind.value} from cancel_and_retry: {err}")
            fix = None
    return _Accept(action, fix, tuple(notes))


def apply(decision: Decision, inp: PolicyInput, rule_decision: Optional[Decision],
          fallback_to_rules: bool = True) -> GuardVerdict:
    """fallback_to_rules=False (evaluation without rules fallback): a rejected decision ends
    in the safe stop (usually OBSERVE), never in rule_decision or a plain retry."""
    reasons: list[str] = []
    d = _ground(decision, inp, reasons)
    kept = len(d.diagnosis.citations)

    r = _judge(d.action, d.fix, d.diagnosis, inp, False, kept, d.rule)
    extra: list[str] = []
    if (
        isinstance(r, _Accept)
        and r.action != Action.ESCALATE
        and rule_decision is not None
        and rule_decision.rule == "completed_nonfinite"
    ):
        # A job that finished with a non-finite loss is never silently accepted.
        r = _Reject("job completed with non-finite loss", Action.OBSERVE)
    if isinstance(r, _Reject) and not fallback_to_rules:
        extra.append(f"rejected {d.action.value}: {r.reason}; no fallback, safe stop {r.safe.value}")
        r = _Accept(r.safe, None)
    if isinstance(r, _Reject):
        extra.append(f"rejected {d.action.value}: {r.reason}")
        if rule_decision is not None:
            fb = (rule_decision.action, rule_decision.fix, rule_decision.diagnosis)
            fb_name = f"rule_decision ({rule_decision.action.value})"
        else:
            fb = (Action.RETRY, None, Diagnosis())
            fb_name = "plain retry (no rule_decision)"
        extra.append(f"fell back to {fb_name}")
        r2 = _judge(fb[0], fb[1], fb[2], inp, True, len(fb[2].citations))
        if isinstance(r2, _Reject):
            extra.append(f"fallback rejected: {r2.reason}; safe stop {r2.safe.value}")
            r = _Accept(r2.safe, None)
        else:
            r = r2

    assert isinstance(r, _Accept)
    changed = (r.action, r.fix) != (d.action, d.fix)
    if changed:
        reasons.extend(extra)
    reasons.extend(r.notes)
    return GuardVerdict(r.action, r.fix, changed, tuple(reasons), d)
