"""Rule-based policy (pure). Ordered rules; the rule that fired is named in Decision.rule.

It never escalates on its own diagnosis except for the cases named below (blocked
pending reason, repeated non-finite loss). Budget exhaustion is the guard's job.
"""

from __future__ import annotations

from typing import Optional

from .history import (
    current_batch_size,
    current_mem_gb,
    excluded_nodes,
)
from .types import (
    Action,
    Citation,
    Decision,
    Diagnosis,
    EvidenceStatus,
    FailureDomain,
    Fix,
    FixKind,
    JobPhase,
    LogExcerpt,
    PolicyInput,
    RetryOutlook,
)

_NOT_FAILURES = frozenset({"COMPLETED", "TIMEOUT", "PREEMPTED"})


def _finding(inp: PolicyInput, name: str):
    return next((f for f in inp.findings if f.name == name), None)


def _first_failure(inp: PolicyInput) -> Optional[LogExcerpt]:
    return next((e for e in inp.evidence.excerpts if e.role == "first_failure" and e.lines), None)


def _is_checkpoint_entity(entity: Optional[str], inp: PolicyInput) -> bool:
    if entity is None:
        return False
    ev = inp.evidence
    if any(c.path == entity for c in ev.checkpoints):
        return True
    return "/" in entity and entity not in ev.job.node_list


# ------------------------------------------------------------------ fix planning
# Each returns a Fix within run caps, or None when the fix is not available.


def plan_more_memory(inp: PolicyInput) -> Optional[Fix]:
    """Double memory, capped at max_mem_gb. The base is the last MORE_MEMORY value in
    history, else run.mem_gb. Not available without a base, without a cap, or once the
    cap is reached."""
    cap = inp.run.max_mem_gb
    if FixKind.MORE_MEMORY not in inp.run.allowed_fixes or cap is None:
        return None
    base = current_mem_gb(inp.history)
    if base is None:
        base = inp.run.mem_gb
    if base is None or base >= cap:
        return None
    return Fix(FixKind.MORE_MEMORY, str(min(base * 2, cap)))


def plan_more_walltime(inp: PolicyInput) -> Optional[Fix]:
    """Double the job's time limit up to max_walltime_s (seconds)."""
    cap = inp.run.max_walltime_s
    cur = inp.evidence.job.time_limit_s
    if FixKind.MORE_WALLTIME not in inp.run.allowed_fixes or cap is None or cur is None:
        return None
    if cur >= cap:
        return None
    return Fix(FixKind.MORE_WALLTIME, str(min(cur * 2, cap)))


def plan_halve_batch(inp: PolicyInput) -> Optional[Fix]:
    """batch_size // 2, minimum 1. Needs the run to declare a batch size."""
    if FixKind.HALVE_BATCH not in inp.run.allowed_fixes:
        return None
    cur = current_batch_size(inp.run, inp.history)
    if cur is None or cur <= 1:
        return None
    return Fix(FixKind.HALVE_BATCH, str(max(1, cur // 2)))


def plan_previous_checkpoint(inp: PolicyInput, failed_path: str) -> Optional[Fix]:
    """Path of the checkpoint just older than `failed_path` in evidence.checkpoints."""
    if FixKind.PREVIOUS_CHECKPOINT not in inp.run.allowed_fixes:
        return None
    paths = [c.path for c in inp.evidence.checkpoints]
    if failed_path not in paths:
        return None
    i = paths.index(failed_path)
    if i + 1 >= len(paths):
        return None
    return Fix(FixKind.PREVIOUS_CHECKPOINT, paths[i + 1])


def plan_clean_checkpoint(inp: PolicyInput) -> Optional[Fix]:
    """For non-finite loss: the newest checkpoint at or before the last finite-loss step,
    when it is allowed, exists, and is not already the newest checkpoint (a newest
    checkpoint that predates the NaN is clean and needs no fix)."""
    ev = inp.evidence
    if FixKind.PREVIOUS_CHECKPOINT not in inp.run.allowed_fixes:
        return None
    if ev.last_finite_step is None or not ev.checkpoints:
        return None
    clean = next((c for c in ev.checkpoints if c.step <= ev.last_finite_step), None)
    if clean is None or clean.path == ev.checkpoints[0].path:
        return None
    return Fix(FixKind.PREVIOUS_CHECKPOINT, clean.path)


def plan_exclude_node(inp: PolicyInput) -> Optional[Fix]:
    """Nodes common to the trailing run of failing attempts (current included), when at
    least two attempts share one and it is not already excluded. Failures of OTHER runs on
    the same node (a `shared_node_failure` finding) count as that second attempt, so a node
    that breaks several runs at once is excluded on the first failure."""
    if FixKind.EXCLUDE_NODE not in inp.run.allowed_fixes:
        return None
    ev = inp.evidence
    shared = _finding(inp, "shared_node_failure")
    if shared is not None:
        nodes = (set(shared.entities) & set(ev.job.node_list)) - excluded_nodes(inp.history)
        if nodes:
            return Fix(FixKind.EXCLUDE_NODE, ",".join(sorted(nodes)))
    common = set(ev.job.node_list)
    n = 1
    for a in reversed(inp.history):
        if a.slurm_state in _NOT_FAILURES:
            break
        nxt = common & set(a.node_list)
        if not nxt:
            break
        common = nxt
        n += 1
    if n < 2 or not common:
        return None
    common -= excluded_nodes(inp.history)
    if not common:
        return None
    return Fix(FixKind.EXCLUDE_NODE, ",".join(sorted(common)))


# ------------------------------------------------------------------ policy


class RulePolicy:
    name = "rules"

    def _decision(
        self,
        inp: PolicyInput,
        rule: str,
        action: Action,
        domain: FailureDomain,
        outlook: RetryOutlook,
        status: EvidenceStatus,
        summary: str,
        fix: Optional[Fix] = None,
        cite: bool = True,
    ) -> Decision:
        citations: tuple[Citation, ...] = ()
        ff = _first_failure(inp) if cite else None
        if ff is not None:
            citations = (Citation(ff.file, ff.start_line),)
            summary = f"{summary} First failure line ({ff.file}:{ff.start_line}): {ff.lines[0].strip()[:200]}"
        diag = Diagnosis(domain, outlook, status, summary, citations)
        return Decision(action, diag, self.name, fix=fix, rule=rule)

    def decide(self, inp: PolicyInput) -> Decision:
        ev = inp.evidence
        job = ev.job
        D, O, S = FailureDomain, RetryOutlook, EvidenceStatus

        # 1. pending
        if job.phase == JobPhase.PENDING:
            if _finding(inp, "pending_blocked"):
                return self._decision(
                    inp, "pending_blocked", Action.ESCALATE, D.INFRASTRUCTURE,
                    O.CANNOT_RECOVER, S.ESTABLISHED,
                    f"Job is pending with reason {job.reason!r}, which does not clear by waiting.",
                )
            return self._decision(
                inp, "pending_wait", Action.OBSERVE, D.UNKNOWN, O.UNKNOWN, S.HYPOTHESIS,
                f"Job is pending ({job.reason or 'no reason given'}); normal queueing.",
            )

        # Slurm could not tell us: never act on that.
        if job.phase == JobPhase.UNKNOWN:
            return self._decision(
                inp, "phase_unknown", Action.OBSERVE, D.UNKNOWN, O.UNKNOWN, S.HYPOTHESIS,
                "Job phase is unknown; waiting for Slurm.",
            )

        # 2-4. running
        if job.phase == JobPhase.RUNNING:
            stall = _finding(inp, "stall")
            if stall:
                return self._decision(
                    inp, "stall", Action.CANCEL_AND_RETRY, D.UNKNOWN, O.MAY_RECOVER,
                    S.SUPPORTED, f"Job is RUNNING but stalled: {stall.detail}.",
                )
            nonfinite = _finding(inp, "nonfinite_loss")
            if nonfinite:
                prev_nan = bool(inp.history) and inp.history[-1].ended_nonfinite
                if prev_nan:
                    return self._decision(
                        inp, "nonfinite_repeat", Action.ESCALATE, D.WORKLOAD,
                        O.CANNOT_RECOVER, S.SUPPORTED,
                        f"Loss is non-finite again after a retry: {nonfinite.detail}.",
                    )
                fix = plan_clean_checkpoint(inp)
                return self._decision(
                    inp, "nonfinite_first", Action.CANCEL_AND_RETRY, D.WORKLOAD,
                    O.MAY_RECOVER, S.SUPPORTED,
                    f"Loss went non-finite: {nonfinite.detail}."
                    + (f" Newer checkpoints postdate the last finite loss (step "
                       f"{inp.evidence.last_finite_step}); resuming from {fix.value}." if fix else ""),
                    fix=fix,
                )
            slow = _finding(inp, "slowdown")
            if slow:
                # A slow job still makes progress: report it, do not interrupt it.
                return self._decision(
                    inp, "slowdown", Action.OBSERVE, D.UNKNOWN, O.UNKNOWN, S.SUPPORTED,
                    f"Job is running but slower than its own baseline: {slow.detail}.", cite=False,
                )
            return self._decision(
                inp, "running_ok", Action.OBSERVE, D.UNKNOWN, O.UNKNOWN, S.HYPOTHESIS,
                "Job is running without detector findings.",
            )

        state = job.state

        # 5. completed
        if state == "COMPLETED":
            if ev.nonfinite_streak >= inp.run.nan_steps:
                return self._decision(
                    inp, "completed_nonfinite", Action.ESCALATE, D.WORKLOAD,
                    O.CANNOT_RECOVER, S.SUPPORTED,
                    f"Job completed but its loss ended non-finite ({ev.nonfinite_streak} "
                    f"consecutive logged steps, limit {inp.run.nan_steps}); the result is unusable.",
                )
            return self._decision(
                inp, "completed", Action.OBSERVE, D.UNKNOWN, O.UNKNOWN, S.ESTABLISHED,
                "Job completed.",
            )

        # 6. states Slurm already explains
        if state in ("TIMEOUT", "PREEMPTED", "NODE_FAIL"):
            fix = None
            rule = f"slurm_{state.lower()}"
            if (
                state == "TIMEOUT"
                and inp.history
                and inp.history[-1].slurm_state == "TIMEOUT"
                and inp.budget.job_no_progress > 0
            ):
                # A repeat timeout that did not advance: the limit is too short to
                # reach the next checkpoint.
                fix = plan_more_walltime(inp)
                if fix is not None:
                    rule = "timeout_no_progress"
            why = f"Slurm reported {state}."
            if state == "NODE_FAIL" and _finding(inp, "shared_node_failure") is not None:
                # The node also broke other runs (or a trigger reported it): retry without it.
                fix = plan_exclude_node(inp)
                if fix is not None:
                    rule = "node_fail_shared"
                    why += f" Other runs failed on node(s) {fix.value} too: {_finding(inp, 'shared_node_failure').detail}."
            return self._decision(
                inp, rule,
                Action.RETRY_WITH_CHANGE if fix else Action.RETRY,
                D.INFRASTRUCTURE, O.MAY_RECOVER, S.ESTABLISHED,
                why, fix=fix,
            )

        # 7. out of memory
        if state == "OUT_OF_MEMORY":
            fix = plan_more_memory(inp) or plan_halve_batch(inp)
            return self._decision(
                inp, "oom", Action.RETRY_WITH_CHANGE if fix else Action.RETRY,
                D.WORKLOAD, O.MAY_RECOVER, S.ESTABLISHED,
                "Slurm reported OUT_OF_MEMORY.", fix=fix,
            )

        fp = ev.fingerprint
        prev = inp.history[-1] if inp.history else None

        # 8. checkpoint-load failure repeated on the same entity
        if (
            prev is not None
            and fp.same_root_and_entity(prev.fingerprint)
            and _is_checkpoint_entity(fp.entity, inp)
        ):
            fix = plan_previous_checkpoint(inp, fp.entity)  # type: ignore[arg-type]
            return self._decision(
                inp, "previous_checkpoint" if fix else "previous_checkpoint_unavailable",
                Action.RETRY_WITH_CHANGE if fix else Action.RETRY,
                D.WORKLOAD, O.MAY_RECOVER, S.SUPPORTED,
                f"The same checkpoint ({fp.entity}) failed to load on consecutive attempts.",
                fix=fix,
            )

        # 9. failures following one node
        fix = plan_exclude_node(inp)
        if fix is not None:
            return self._decision(
                inp, "exclude_node", Action.RETRY_WITH_CHANGE, D.INFRASTRUCTURE,
                O.MAY_RECOVER, S.SUPPORTED,
                (f"Other runs failed on node(s) {fix.value} too: {_finding(inp, 'shared_node_failure').detail}."
                 if _finding(inp, "shared_node_failure") is not None
                 and set(fix.value.split(",")) <= set(_finding(inp, "shared_node_failure").entities)
                 else f"Consecutive failures share node(s) {fix.value}."), fix=fix,
            )

        # 10. anything else
        return self._decision(
            inp, "default_retry", Action.RETRY, D.UNKNOWN, O.UNKNOWN, S.HYPOTHESIS,
            f"Attempt ended in {state}; no specific signature recognised.",
        )
