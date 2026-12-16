"""Monitor side of tiered fixing (WS-B): called from runner.run_pass.

- maybe_open_ticket: after an ESCALATE verdict, open a ticket when tiers.eligible(...).
- on_pass: for each run with a ticket, apply an approved ticket (gitops.apply_to_main, clear the
  escalation, owe a resubmit), mark an applied ticket verified once its attempt verifies, or roll
  it back (gitops.revert) when that attempt fails with the same fingerprint root.
- record_transition / move: every ticket transition is appended to the run's audit log as a
  `"fix"` line (scrubbed by audit.append).

gitops and recipes are called through their modules (`gitops.apply_to_main`, ...) so tests and
the integration layer can replace them.
"""

from __future__ import annotations

import os
from typing import Any, Callable, Optional, Sequence

from .. import actions, audit
from ..types import (
    Action,
    Decision,
    Diagnosis,
    EvidenceStatus,
    FailureDomain,
    GuardVerdict,
    RetryOutlook,
    RunConfig,
)
from . import gitops, recipes, tickets, tiers
from .model import FixTicket, TicketStatus

EVIDENCE_MAX_CHARS = 20_000
FIX_APPLIED_REASON = "fix_applied"  # retry_owed["reason"] for the resubmit after an applied fix


# --------------------------------------------------------------------------- audit


def record_transition(state_dir: str, ticket: FixTicket, now: float, *, event: str = "transition",
                      detail: Optional[dict] = None) -> None:
    """Append one `"fix"` audit line for the ticket's latest history entry (or `event`)."""
    last = ticket.history[-1] if ticket.history else {}
    fix = {
        "event": event,
        "ticket_id": ticket.ticket_id,
        "status": ticket.status.value,
        "from": last.get("from"),
        "to": last.get("to", ticket.status.value),
        "by": last.get("by"),
        "note": last.get("note", ""),
        "fingerprint_root": ticket.fingerprint_root,
        "tier": ticket.tier,
        "commit": ticket.commit,
        "applied_commit": ticket.applied_commit,
        "recipe_id": ticket.recipe_id,
        "approved_by": ticket.approved_by,
    }
    if detail:
        fix.update(detail)
    audit.append(state_dir, {"ts": now, "run_id": ticket.run_id, "attempt": ticket.attempt, "kind": "fix",
                             "fix": fix})


def move(state_dir: str, ticket: FixTicket, to: TicketStatus, now: float, *, by: str = "harness",
         note: str = "") -> FixTicket:
    """tickets.transition + save + audit line. Raises tickets.TransitionError (nothing written)."""
    tickets.transition(ticket, to, now, by=by, note=note)
    if note:
        ticket.notes.append(note)
    tickets.save(state_dir, ticket)
    record_transition(state_dir, ticket, now)
    return ticket


# --------------------------------------------------------------------------- opening


def _evidence_text(run: RunConfig, st: Any, verdict: GuardVerdict, evidence: Any, limit: int) -> str:
    dg = verdict.original.diagnosis
    head = [
        f"run: {run.run_id}  attempt: {st.attempt}  job: {st.job_id}",
        f"slurm state: {getattr(getattr(evidence, 'job', None), 'state', None)}",
        f"fingerprint: {getattr(getattr(evidence, 'fingerprint', None), 'root', None)}"
        f" / {getattr(getattr(evidence, 'fingerprint', None), 'entity', None)}",
        f"failure domain: {dg.failure_domain.value}  retry outlook: {dg.retry_outlook.value}"
        f"  evidence: {dg.evidence_status.value}",
        f"diagnosis: {dg.summary or '(none)'}",
    ]
    if verdict.reasons:
        head.append("guard reasons: " + "; ".join(verdict.reasons))
    lines_at: dict[tuple[str, int], str] = {}
    excerpts = tuple(getattr(evidence, "excerpts", ()) or ())
    for ex in excerpts:
        for i, line in enumerate(ex.lines):
            lines_at[(ex.file, ex.start_line + i)] = line
    if dg.citations:
        head.append("citations:")
        for c in dg.citations:
            text = lines_at.get((c.file, c.line))
            head.append(f"  {c.file}:{c.line}" + (f"  {text.strip()}" if text else ""))
    text = "\n".join(head)
    body: list[str] = []
    for ex in excerpts:
        rank = f" rank {ex.rank}" if ex.rank is not None else ""
        body.append(f"\n--- {ex.file}:{ex.start_line}-{ex.end_line} ({ex.role}{rank}) ---")
        body.extend(ex.lines)
    if body:
        text += "\n\nlog excerpts:" + "\n".join(body)
    text = audit.scrub(text)
    if len(text) > limit:
        marker = "\n[... truncated ...]"
        text = text[: limit - len(marker)] + marker
    return text


def maybe_open_ticket(state_dir: str, run: RunConfig, st: Any, verdict: GuardVerdict, evidence: Any,
                      now: float, *, escalation_path: Optional[str] = None) -> Optional[FixTicket]:
    """Open (save, audit) a QUEUED ticket for an executed ESCALATE verdict when the run has a
    `fix:` policy, tiers.eligible(...) holds and the run has no open ticket. Returns it, else None."""
    if run.fix is None or verdict.action is not Action.ESCALATE:
        return None
    dg = verdict.original.diagnosis
    root = getattr(getattr(evidence, "fingerprint", None), "root", None)
    if not tiers.eligible(dg.failure_domain, root, run.fix):
        return None
    if tickets.open_for_run(state_dir, run.run_id) is not None:
        return None
    t = FixTicket(
        ticket_id=tickets.new_ticket_id(run.run_id, st.attempt),
        run_id=run.run_id,
        attempt=st.attempt,
        fingerprint_root=root,
        created_at=now,
        escalation_path=escalation_path or actions.escalation_path(state_dir, run.run_id),
        evidence_text=_evidence_text(run, st, verdict, evidence, EVIDENCE_MAX_CHARS),
        diagnosis=audit.scrub(dg.summary or ""),
    )
    t.history.append({"t": now, "from": None, "to": TicketStatus.QUEUED.value, "by": "monitor",
                      "note": f"opened on escalation of attempt {st.attempt}"})
    tickets.save(state_dir, t)
    record_transition(state_dir, t, now, event="opened")
    return t


# --------------------------------------------------------------------------- each pass


def recipe_book(state_dir: str, run: RunConfig) -> Any:
    d = (run.fix.recipes_dir if run.fix is not None else None) or os.path.join(state_dir, "recipes")
    return recipes.RecipeBook(d)


def _escalate(run, st, slurm, evidence, findings, now, summary: str, rule: str) -> str:
    """Escalate the run the usual way (actions.execute: report, cancel an unhealthy live job)."""
    diag = Diagnosis(FailureDomain.WORKLOAD, RetryOutlook.CANNOT_RECOVER, EvidenceStatus.SUPPORTED, summary)
    dec = Decision(Action.ESCALATE, diag, "monitor", rule=rule)
    verdict = GuardVerdict(Action.ESCALATE, None, False, (summary,), dec)
    res = actions.execute(verdict, run, st, slurm, True, now=now, evidence=evidence, findings=findings)
    st.needs_attention = st.needs_attention or summary
    st.last_action = "escalate"
    st.save()
    return res.get("report", "")


def _result(t: FixTicket, event: str, note: str, *, escalated: bool = False, resubmit: bool = False) -> dict:
    return {"ticket_id": t.ticket_id, "event": event, "note": note, "escalated": escalated, "resubmit": resubmit}


def _resolved_attempt(st: Any, t: FixTicket) -> Optional[tuple[int, str]]:
    """(attempt, "verified"|"failed") when a verification of an attempt after the ticket's resolved."""
    v = st.verification or {}
    if v.get("status") in ("verified", "failed") and int(v.get("attempt") or 0) > t.attempt:
        return int(v["attempt"]), v["status"]
    return None


def on_pass(
    state_dir: str,
    run: RunConfig,
    st: Any,
    evidence: Any,
    act: bool,
    now: float,
    *,
    slurm: Any = None,
    findings: Sequence[Any] = (),
    summarize: Optional[Callable[[], Any]] = None,
) -> Optional[dict]:
    """Advance the run's open ticket after this pass's observation and verification of `st`.

    Called once per run per pass (only for runs with `fix:`), before any decision. Returns None
    when nothing happened, else {"ticket_id", "event", "note", "escalated", "resubmit"}; event is
    applied | verified | rolled_back | failed | waiting | kept | would_* (dry run). With act=False
    nothing is written: the note says what would happen. `summarize()` returns the current
    attempt's AttemptSummary, recorded before a rollback escalation."""
    if run.fix is None:
        return None
    t = tickets.open_for_run(state_dir, run.run_id)
    if t is None:
        return None

    if t.status is TicketStatus.APPROVED:
        if not st.escalated or st.pending_action or st.retry_owed:
            return _result(t, "waiting", f"fix ticket {t.ticket_id} approved; waiting for the run to be "
                                         "escalated and idle before applying")
        if not act:
            return _result(t, "would_apply", f"observe-only: would apply fix ticket {t.ticket_id} "
                                             f"(commit {t.commit}) and resubmit")
        try:
            if not t.commit:
                raise gitops.GitError("ticket has no fix commit")
            new_head = gitops.apply_to_main(run.fix.repo_root, t.commit)
        except Exception as e:  # any git trouble: FAILED + escalation, never a broken pass
            msg = f"fix ticket {t.ticket_id}: apply to main failed: {type(e).__name__}: {e}"
            move(state_dir, t, TicketStatus.FAILED, now, by="monitor", note=msg)
            _escalate(run, st, slurm, evidence, findings, now, msg, "fix_apply_failed")
            return _result(t, "failed", msg, escalated=True)
        t.applied_commit = str(new_head) if new_head else t.commit
        move(state_dir, t, TicketStatus.APPLIED, now, by="monitor",
             note=f"applied to main as {t.applied_commit}; resubmitting from the latest checkpoint")
        # Clear the escalation and owe a plain retry; the runner's owed-retry path submits it
        # once the job is terminal (resuming from the latest checkpoint, as any plain retry).
        st.escalated = False
        st.escalated_at = None
        st.needs_attention = None
        st.decided_key = None
        st.retry_owed = {"action": Action.RETRY.value, "reason": FIX_APPLIED_REASON, "since": now,
                         "ticket": t.ticket_id}
        st.save()
        return _result(t, "applied", f"fix ticket {t.ticket_id} applied ({t.applied_commit}); resubmit owed",
                       resubmit=True)

    if t.status is not TicketStatus.APPLIED:
        return None
    resolved = _resolved_attempt(st, t)
    if resolved is None:
        return None
    attempt, outcome = resolved
    if outcome == "verified":
        if not act:
            return _result(t, "would_verify", f"observe-only: would mark fix ticket {t.ticket_id} verified")
        move(state_dir, t, TicketStatus.VERIFIED, now, by="monitor", note=f"attempt {attempt} verified")
        try:
            book = recipe_book(state_dir, run)
            book.add_from_ticket(t, now)
            if t.recipe_id:
                book.record_outcome(t.recipe_id, True)
        except Exception as e:  # the recipe store must not undo a verified fix
            t.notes.append(f"recipe update failed: {type(e).__name__}: {e}")
            tickets.save(state_dir, t)
        return _result(t, "verified", f"fix ticket {t.ticket_id} verified (attempt {attempt})")

    root = getattr(getattr(evidence, "fingerprint", None), "root", None)
    same = t.fingerprint_root is None or (root is not None and root == t.fingerprint_root)
    if not same:
        note = (f"attempt {attempt} failed with a different root ({root}); fix kept, "
                f"the monitor handles the new failure")
        if not act:
            return _result(t, "would_keep", "observe-only: " + note)
        if note in t.notes:
            return None  # reported on an earlier pass
        t.notes.append(note)
        tickets.save(state_dir, t)
        record_transition(state_dir, t, now, event="kept", detail={"note": note})
        return _result(t, "kept", f"fix ticket {t.ticket_id}: {note}")

    if not act:
        return _result(t, "would_roll_back", f"observe-only: would revert fix ticket {t.ticket_id} "
                                             f"({t.applied_commit}) and escalate")
    revert_failed = f"revert of {t.applied_commit} failed"
    if any(n.startswith(revert_failed) for n in t.notes):
        return None  # already reported; a person has to sort out the repository
    if summarize is not None and st.summary_for(st.attempt) is None:
        try:
            import dataclasses

            st.put_summary(dataclasses.replace(summarize(), action_taken=Action.ESCALATE))
        except Exception:
            pass
    try:
        gitops.revert(run.fix.repo_root, t.applied_commit or t.commit)
    except Exception as e:
        # APPLIED has no FAILED transition: keep the ticket applied, record and escalate.
        msg = f"{revert_failed}: {type(e).__name__}: {e}"
        t.notes.append(msg)
        tickets.save(state_dir, t)
        record_transition(state_dir, t, now, event="revert_failed", detail={"note": msg})
        _escalate(run, st, slurm, evidence, findings, now,
                  f"fix ticket {t.ticket_id}: attempt {attempt} failed again ({root}) and {msg}", "fix_revert_failed")
        return _result(t, "failed", f"fix ticket {t.ticket_id}: {msg}", escalated=True)
    msg = f"attempt {attempt} failed with the same root ({root}); reverted {t.applied_commit}"
    move(state_dir, t, TicketStatus.ROLLED_BACK, now, by="monitor", note=msg)
    if t.recipe_id:
        try:
            recipe_book(state_dir, run).record_outcome(t.recipe_id, False)
        except Exception as e:
            t.notes.append(f"recipe update failed: {type(e).__name__}: {e}")
            tickets.save(state_dir, t)
    _escalate(run, st, slurm, evidence, findings, now, f"fix ticket {t.ticket_id} rolled back: {msg}",
              "fix_rolled_back")
    return _result(t, "rolled_back", f"fix ticket {t.ticket_id} rolled back; escalated", escalated=True)
