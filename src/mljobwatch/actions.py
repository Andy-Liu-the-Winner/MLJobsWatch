"""Executing guard verdicts: submissions, cancels, escalation reports.

Idempotency protocol for every submission:
  1. write an intent record (`state.pending_action`) and fsync the state file,
  2. call slurm.submit with `--comment=mljw:<run_id>:<attempt>:<nonce>` and `--job-name`,
  3. store the new job id, clear the intent, fsync again.
A crash between 2 and 3 leaves the intent; the next pass calls `resolve_intent`, which asks
`slurm.find_by_comment(comment) -> str | None` whether the job exists. (A client without
that method, which the contract no longer allows, leaves the intent unresolved and flags
the run `needs_attention`; it is never resubmitted blindly.)
If sbatch itself rejects the submission (SlurmSubmitError) the intent is cleared, the error
text goes into the audit, and the run is escalated with that reason; it is never retried.
"""

from __future__ import annotations

import os
import uuid
from typing import Any, Optional, Sequence

from . import audit
from .state import RunState, atomic_write_text
from .slurm import SlurmSubmitError
from .types import (
    Action,
    Decision,
    Diagnosis,
    EvidenceStatus,
    FailureDomain,
    FixKind,
    GuardVerdict,
    JobPhase,
    RetryOutlook,
    RunConfig,
    Severity,
    SlurmClient,
    SlurmUnavailable,
)

INTENT_GRACE_S = 60.0
CANCEL_STALE_S = 600.0  # an accepted cancel should have made the job terminal by then

# Fix persistence (see `merge_fix`): PREVIOUS_CHECKPOINT applies to the next submission
# only; EXCLUDE_NODE accumulates as a union; every other kind keeps the latest value.
ONE_SHOT_FIXES = frozenset({FixKind.PREVIOUS_CHECKPOINT.value})

# Critical findings that mean the RUNNING job itself is unhealthy (so an escalation also
# cancels it). restart_storm is fleet-level and says nothing about the current job.
UNHEALTHY_JOB_FINDINGS = frozenset({"stall", "nonfinite_loss"})
CANCELLED_NOTE = "escalated; job cancelled"


def should_cancel_on_escalate(evidence: Any, findings: Sequence[Any]) -> bool:
    """True when the job is still PENDING/RUNNING and a CRITICAL finding marks it unhealthy."""
    job = getattr(evidence, "job", None)
    if job is None or job.phase not in (JobPhase.RUNNING, JobPhase.PENDING):
        return False
    return any(f.severity is Severity.CRITICAL and f.name in UNHEALTHY_JOB_FINDINGS for f in findings)


# --------------------------------------------------------------------------- submission


def _pos_int(v: Optional[str]) -> Optional[int]:
    try:
        n = int(str(v))
    except (TypeError, ValueError):
        return None
    return n if n > 0 else None


def _slurm_time(seconds: int) -> str:
    d, rem = divmod(seconds, 86400)
    h, rem = divmod(rem, 3600)
    m, s = divmod(rem, 60)
    return f"{d}-{h:02d}:{m:02d}:{s:02d}"


def build_submission(run: RunConfig, fixes: dict[str, str]) -> tuple[dict[str, str], list[str], list[str]]:
    """(env, extra_sbatch_args, notes) for the accumulated fixes. Invalid values are
    skipped and reported in notes. Env holds only variables the monitor itself sets."""
    env: dict[str, str] = {}
    args: list[str] = []
    notes: list[str] = []
    for kind_s, value in sorted(fixes.items()):
        try:
            kind = FixKind(kind_s)
        except ValueError:
            notes.append(f"unknown fix {kind_s!r} ignored")
            continue
        if kind is FixKind.PREVIOUS_CHECKPOINT:
            if value:
                env["RESUME_FROM"] = str(value)
            else:
                notes.append("previous_checkpoint without value ignored")
        elif kind is FixKind.HALVE_BATCH:
            n = _pos_int(value)
            if n:
                env["BATCH_SIZE"] = str(n)
            else:
                notes.append(f"halve_batch value {value!r} invalid")
        elif kind is FixKind.EXCLUDE_NODE:
            nodes = ",".join(x.strip() for x in str(value or "").split(",") if x.strip())
            if nodes:
                args.append(f"--exclude={nodes}")
                env["EXCLUDE_NODES"] = nodes
            else:
                notes.append("exclude_node without value ignored")
        elif kind is FixKind.MORE_WALLTIME:
            n = _pos_int(value)
            if n:
                args.append(f"--time={_slurm_time(n)}")
            else:
                notes.append(f"more_walltime value {value!r} invalid")
        elif kind is FixKind.MORE_MEMORY:
            n = _pos_int(value)
            if n:
                args.append(f"--mem={n}G")
            else:
                notes.append(f"more_memory value {value!r} invalid")
    return env, args, notes


def merge_fix(fixes: dict[str, str], kind: FixKind, value: str) -> None:
    """Record a fix in the accumulated set (persistence rules in the module comment)."""
    if kind is FixKind.EXCLUDE_NODE:
        have = [x.strip() for x in fixes.get(kind.value, "").split(",") if x.strip()]
        new = [x.strip() for x in str(value).split(",") if x.strip()]
        fixes[kind.value] = ",".join(sorted(set(have) | set(new)))
    else:
        fixes[kind.value] = str(value)


def adopt_submission(state: RunState, job_id: str, intent: dict, now: float) -> None:
    """Record that the intent became job `job_id`, and save."""
    n = int(intent["attempt"])
    for k in ONE_SHOT_FIXES:  # consumed by this submission
        state.fixes.pop(k, None)
    state.attempt = n
    state.job_id = str(job_id)
    state.submitted_by_monitor = True
    state.pending_action = None
    state.retry_owed = None
    state.needs_attention = None
    state.decided_key = None
    state.dry_key = None
    state.failure_at = None
    state.last_state = None
    state.last_step = None
    if intent.get("reason") == "initial" or n <= 1:
        state.verification = None
    else:
        state.verification = {"attempt": n, "for_attempt": n - 1, "status": "pending", "since": now}
    state.save()


def _do_submit(run: RunConfig, state: RunState, slurm: SlurmClient, intent: dict) -> str:
    env, args, _ = build_submission(run, state.fixes)
    args = args + [f"--comment={intent['comment']}", f"--job-name={intent['job_name']}"]
    return str(slurm.submit(run.sbatch_script, env, args))


def reject_submission(
    run: RunConfig, state: RunState, err: SlurmSubmitError, *, now: float, evidence: Any = None
) -> dict:
    """sbatch rejected the submission: clear the intent, escalate the run with the error
    text as the reason (report written, no further actions), and never retry on its own."""
    text = str(err)
    reason = f"sbatch rejected the submission: {text}"
    state.pending_action = None
    state.retry_owed = None
    state.decided_key = None
    diag = Diagnosis(
        FailureDomain.INFRASTRUCTURE, RetryOutlook.CANNOT_RECOVER, EvidenceStatus.ESTABLISHED, reason
    )
    dec = Decision(Action.ESCALATE, diag, "monitor", rule="submit_rejected")
    verdict = GuardVerdict(Action.ESCALATE, None, False, (reason,), dec)
    state.escalated = True
    state.escalated_at = now
    state.needs_attention = reason
    report = write_escalation(verdict, run, state, evidence=evidence, now=now)
    state.save()
    return {"action": "submit", "act": True, "performed": False, "rejected": True, "error": text, "report": report}


def submit_attempt(
    run: RunConfig, state: RunState, slurm: SlurmClient, act: bool, *, reason: str, now: float = 0.0,
    evidence: Any = None,
) -> dict:
    """Submit the next attempt with all accumulated fixes. With act=False change nothing."""
    attempt = state.attempt + 1
    env, args, notes = build_submission(run, state.fixes)
    info = {"attempt": attempt, "reason": reason, "env_keys": sorted(env), "extra_args": args, "notes": notes}
    if not act:
        return {"action": "submit", "act": False, "performed": False, "would": info}
    nonce = uuid.uuid4().hex[:12]
    intent = {
        "kind": "submit",
        "attempt": attempt,
        "nonce": nonce,
        "comment": f"mljw:{run.run_id}:{attempt}:{nonce}",
        "job_name": f"mljw-{run.run_id}-{attempt}",
        "env_keys": sorted(env),
        "extra_args": args,
        "reason": reason,
        "created_at": now,
        "prev_job_id": state.job_id,
    }
    state.pending_action = intent
    state.save()  # fsynced intent BEFORE sbatch
    try:
        job_id = _do_submit(run, state, slurm, intent)
    except SlurmSubmitError as e:
        return {**reject_submission(run, state, e, now=now, evidence=evidence), **info}
    adopt_submission(state, job_id, intent, now)
    return {"action": "submit", "act": True, "performed": True, "job_id": job_id, "comment": intent["comment"], **info}


def resolve_intent(
    run: RunConfig, state: RunState, slurm: SlurmClient, act: bool, *, now: float, grace_s: float = INTENT_GRACE_S
) -> dict:
    """Resolve an unresolved submit intent left by a crash. Statuses: none, adopted,
    waiting, unresolvable, not_found (observe-only), resubmitted, rejected (sbatch refused the
    resubmission; the run is escalated). May raise SlurmUnavailable."""
    intent = state.pending_action
    if not intent:
        return {"status": "none"}
    finder = getattr(slurm, "find_by_comment", None)
    if not callable(finder):
        msg = (
            f"unresolved submit intent for attempt {intent['attempt']} (comment {intent['comment']}) "
            "and the Slurm client has no find_by_comment; not resubmitting"
        )
        if state.needs_attention != msg:
            state.needs_attention = msg
            state.save()
        return {"status": "unresolvable", "detail": msg}
    job_id = finder(intent["comment"])
    if job_id:
        adopt_submission(state, str(job_id), intent, now)
        return {"status": "adopted", "job_id": str(job_id), "attempt": intent["attempt"]}
    if now - float(intent.get("created_at") or 0.0) < grace_s:
        return {"status": "waiting"}
    if not act:
        return {"status": "not_found"}
    # Searched and found nothing past the grace period: sbatch never happened. Reuse the same
    # comment so a still-racing job would be found by the next search.
    try:
        job_id = _do_submit(run, state, slurm, intent)
    except SlurmSubmitError as e:
        return {"status": "rejected", **reject_submission(run, state, e, now=now)}
    adopt_submission(state, job_id, intent, now)
    return {"status": "resubmitted", "job_id": job_id, "attempt": intent["attempt"]}


# --------------------------------------------------------------------------- verdicts


def execute(
    verdict: GuardVerdict,
    run: RunConfig,
    state: RunState,
    slurm: SlurmClient,
    act: bool,
    *,
    now: float = 0.0,
    evidence: Any = None,
    defer_submit: bool = False,
    findings: Sequence[Any] = (),
) -> dict:
    """Carry out `verdict`. Returns a JSON-able description of what was (or would be) done.

    With act=False nothing is changed or written. `defer_submit` turns an immediate retry
    into an owed retry (used when the concurrent-submission cap is full). `findings` are the
    detector findings of this pass; an escalation of a still-live job with a critical
    unhealthy finding also cancels the job (`should_cancel_on_escalate`).
    """
    action = verdict.action
    fix = verdict.fix
    res: dict = {"action": action.value, "act": act, "performed": False}
    if fix is not None:
        res["fix"] = {"kind": fix.kind.value, "value": fix.value}
    if action is Action.OBSERVE:
        res["performed"] = act
        return res
    if not act:
        res["would"] = _describe(verdict, run, state, evidence, findings)
        return res
    if fix is not None and fix.value is not None and action is Action.RETRY_WITH_CHANGE:
        merge_fix(state.fixes, fix.kind, str(fix.value))
    if action in (Action.RETRY, Action.RETRY_WITH_CHANGE):
        if defer_submit:
            state.retry_owed = {"action": action.value, "reason": "deferred_cap", "since": now}
            state.save()
            res.update(performed=True, deferred=True)
            return res
        res.update(submit_attempt(run, state, slurm, True, reason=action.value, now=now, evidence=evidence))
        res["action"] = action.value
        return res
    if action is Action.CANCEL_AND_RETRY:
        if not state.job_id:
            res["error"] = "no job to cancel"
            return res
        ok = slurm.cancel(state.job_id)
        res["cancelled"] = state.job_id
        res["cancel_accepted"] = bool(ok)
        if ok:
            if fix is not None and fix.value is not None:  # applies to the owed resubmission
                merge_fix(state.fixes, fix.kind, str(fix.value))
            state.retry_owed = {
                "action": action.value,
                "reason": "cancel_and_retry",
                "since": now,
                "fix": res.get("fix"),
            }
            state.save()
            res["performed"] = True
        return res
    if action is Action.ESCALATE:
        cancel_note = None
        if state.job_id and should_cancel_on_escalate(evidence, findings):
            res["cancelled"] = state.job_id
            try:
                ok = bool(slurm.cancel(state.job_id))
                res["cancel_accepted"] = ok
                cancel_note = CANCELLED_NOTE if ok else "escalated; job cancel was not accepted, job may still be running"
            except SlurmUnavailable as e:
                res["cancel_accepted"] = False
                res["cancel_error"] = f"slurm unavailable: {e}"
                cancel_note = f"escalated; job cancel failed ({res['cancel_error']}), job may still be running"
            except Exception as e:  # a failed cancel must not stop the escalation record
                res["cancel_accepted"] = False
                res["cancel_error"] = f"{type(e).__name__}: {e}"
                cancel_note = f"escalated; job cancel failed ({res['cancel_error']}), job may still be running"
        res["report"] = write_escalation(verdict, run, state, evidence=evidence, now=now, note=cancel_note)
        state.escalated = True
        state.escalated_at = now
        state.retry_owed = None
        if cancel_note:
            state.needs_attention = cancel_note
        state.save()
        res["performed"] = True
        return res
    res["error"] = f"unhandled action {action}"
    return res


def _describe(verdict: GuardVerdict, run: RunConfig, state: RunState, evidence: Any = None, findings: Sequence[Any] = ()) -> dict:
    d: dict = {"action": verdict.action.value}
    if verdict.action in (Action.RETRY, Action.RETRY_WITH_CHANGE):
        fixes = dict(state.fixes)
        if verdict.fix is not None and verdict.fix.value is not None:
            merge_fix(fixes, verdict.fix.kind, str(verdict.fix.value))
        env, args, notes = build_submission(run, fixes)
        d.update(attempt=state.attempt + 1, env_keys=sorted(env), extra_args=args, notes=notes)
    elif verdict.action is Action.CANCEL_AND_RETRY:
        d.update(cancel=state.job_id, then="submit once terminal")
    elif verdict.action is Action.ESCALATE:
        d.update(report=escalation_path(state.state_dir, run.run_id))
        if state.job_id and should_cancel_on_escalate(evidence, findings):
            d.update(cancel=state.job_id)
    return d


# --------------------------------------------------------------------------- escalation


def escalation_path(state_dir: str, run_id: str) -> str:
    return os.path.join(state_dir, f"{run_id}.ESCALATED.md")


def write_escalation(
    verdict: GuardVerdict, run: RunConfig, state: RunState, *, evidence: Any = None, now: float = 0.0,
    note: Optional[str] = None,
) -> str:
    dg = verdict.original.diagnosis
    excerpt_lines: dict[tuple[str, int], str] = {}
    for ex in getattr(evidence, "excerpts", ()) or ():
        for i, line in enumerate(ex.lines):
            excerpt_lines[(ex.file, ex.start_line + i)] = line
    out = [
        f"# Escalation: {run.run_id}",
        "",
        f"- attempt: {state.attempt}",
        f"- job: {state.job_id}",
        f"- time: {now}",
        f"- policy: {verdict.original.policy_name} (rule: {verdict.original.rule or 'n/a'})",
        f"- policy's original action: {verdict.original.action.value}",
        f"- executed action: {verdict.action.value} (guard overrode: {verdict.overridden})",
        *([f"- job: {note}"] if note else []),
        "",
        "## Diagnosis",
        "",
        f"- failure domain: {dg.failure_domain.value}",
        f"- retry outlook: {dg.retry_outlook.value}",
        f"- evidence status: {dg.evidence_status.value}",
        f"- summary: {dg.summary or '(none)'}",
        "",
        "## Guard reasons",
        "",
    ]
    out += [f"- {r}" for r in verdict.reasons] or ["- (none)"]
    out += ["", "## Citations", ""]
    for c in dg.citations:
        text = excerpt_lines.get((c.file, c.line))
        out.append(f"- {c.file}:{c.line}" + (f"  `{text.strip()}`" if text else ""))
    if not dg.citations:
        out.append("- (none)")
    out += ["", "## Accumulated fixes", ""]
    out += [f"- {k} = {v}" for k, v in sorted(state.fixes.items())] or ["- (none)"]
    out += ["", "## Attempt history", "", "| attempt | job | state | root | entity | resume | last step | ckpt | progress | action | verified |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for a in state.attempts:
        out.append(
            f"| {a.attempt} | {a.job_id} | {a.slurm_state} | {a.fingerprint.root} | {a.fingerprint.entity} | "
            f"{a.resume_step} | {a.last_step} | {a.last_checkpoint_step} | {a.progress.value} | "
            f"{a.action_taken.value if a.action_taken else '-'} | {a.verified} |"
        )
    out.append("")
    path = escalation_path(state.state_dir, run.run_id)
    atomic_write_text(path, audit.scrub("\n".join(out)))
    return path
