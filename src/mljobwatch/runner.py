"""One monitor pass over all registered runs."""

from __future__ import annotations

import dataclasses
import fcntl
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

from . import actions, audit, fleet as fleet_mod, incidents, verify
from .fixflow import handoff as fix_handoff, tiers as fix_tiers
from .sources import external
from .sources.hub import ObservationHub, RunObservation, default_hub
from .state import RunState, StateError, atomic_write_text, load_state
from .types import (
    Action,
    AttemptSummary,
    Decision,
    Diagnosis,
    Fix,
    GuardVerdict,
    JobPhase,
    Policy,
    PolicyInput,
    RunConfig,
    SlurmClient,
    SlurmUnavailable,
    to_jsonable,
)

HEARTBEAT = "heartbeat"
VERIFY_TAIL = 1000


@dataclass
class Deps:
    """Injectable pipeline pieces (signatures from PLAN.md)."""

    read_metrics: Callable[..., list]
    build_evidence: Callable[..., Any]
    summarize: Callable[..., AttemptSummary]
    compute_budget: Callable[..., Any]
    run_detectors: Callable[..., tuple]
    guard_apply: Callable[..., GuardVerdict]


def default_deps() -> Deps:
    from . import detectors, evidence, guard, history, readers

    return Deps(
        read_metrics=readers.read_metrics,
        build_evidence=evidence.build_evidence,
        summarize=history.summarize,
        compute_budget=history.compute_budget,
        run_detectors=detectors.run_detectors,
        guard_apply=guard.apply,
    )


@dataclass
class RunReport:
    run_id: str
    attempt: int = 0
    job_id: Optional[str] = None
    state: Optional[str] = None
    action: Optional[str] = None  # what was decided/executed this pass
    note: str = ""


@dataclass
class PassReport:
    runs: list[RunReport] = field(default_factory=list)
    degraded: bool = False
    degraded_reasons: list[str] = field(default_factory=list)
    escalated: list[str] = field(default_factory=list)  # escalated this pass
    attention: list[str] = field(default_factory=list)  # runs needing a human (unresolved intent)
    submitted: list[str] = field(default_factory=list)  # run ids submitted this pass
    errors: list[str] = field(default_factory=list)
    llm_fallbacks: list[str] = field(default_factory=list)  # "run_id: reason" per fallback decision
    heartbeat_written: bool = False
    suspect_nodes: dict[str, str] = field(default_factory=dict)  # node -> why (failures across runs, triggers)
    slurm_calls: dict[str, int] = field(default_factory=dict)  # Slurm commands this pass ran, by name
    fix_tickets: list[str] = field(default_factory=list)  # fix ticket ids opened this pass

    @property
    def exit_code(self) -> int:
        """2 if anything escalated or needs attention, else 1 if degraded, else 0."""
        if self.escalated or self.attention:
            return 2
        return 1 if self.degraded else 0


class PassLocked(Exception):
    """Another monitor pass holds the state-dir lock."""


@dataclass
class _Work:
    run: RunConfig
    state: RunState
    kind: str  # "initial" | "owed" | "decide"
    report: RunReport
    evidence: Any = None
    findings: tuple = ()
    budget: Any = None
    key: Optional[str] = None
    obs: Optional[RunObservation] = None


def situation_key(attempt: int, job_phase: JobPhase, job_state: str, findings: Sequence[Any]) -> str:
    return f"{attempt}|{job_phase.value}|{job_state}|{','.join(sorted(f.name for f in findings))}"


def _degrade(report: PassReport, rr: RunReport, why: str) -> None:
    report.degraded = True
    report.degraded_reasons.append(f"{rr.run_id}: {why}")
    rr.note = f"degraded: {why}"


def run_pass(
    runs: Sequence[RunConfig],
    slurm: SlurmClient,
    policy: Policy,
    rule_policy: Policy,
    state_dir: str,
    act: bool,
    now: float,
    *,
    deps: Optional[Deps] = None,
    max_submitted: int = 8,
    intent_grace_s: float = actions.INTENT_GRACE_S,
    cancel_stale_s: float = actions.CANCEL_STALE_S,
    hub: Optional[ObservationHub] = None,
    only: Optional[Sequence[str]] = None,
    library: Any = None,
) -> PassReport:
    """Observe every run, decide where the situation changed, act (only if `act`).

    `max_submitted` caps monitor-submitted jobs that are pending or running; submissions
    beyond it are deferred as owed retries and made on a later pass. A cancel that was
    accepted but left the job non-terminal for `cancel_stale_s` flags the run as needing
    attention. `hub` reads the five observation sources (default: `default_hub(slurm)`).
    `only` limits the pass to these run ids (an event-driven pass for an alerted run).
    `library` (a library.ToolLibrary) adds the alerts of its person-approved detectors.
    """
    deps = deps or default_deps()
    os.makedirs(state_dir, exist_ok=True)
    lock = open(os.path.join(state_dir, ".lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        lock.close()
        raise PassLocked(state_dir) from None
    try:
        hub = hub or default_hub(slurm, state_dir)
        if only is not None:
            wanted = set(only)
            runs = [r for r in runs if r.run_id in wanted]
        before = dict(getattr(slurm, "calls", {}) or {})
        rep = _run_pass(runs, slurm, policy, rule_policy, state_dir, act, now, deps, max_submitted, intent_grace_s, cancel_stale_s, hub, library)
        after = dict(getattr(slurm, "calls", {}) or {})
        rep.slurm_calls = {k: v - before.get(k, 0) for k, v in sorted(after.items()) if v - before.get(k, 0)}
        return rep
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


def _peek_job_ids(runs, state_dir) -> list[str]:
    ids = []
    for run in runs:
        try:
            st = load_state(state_dir, run.run_id, create=False)
        except StateError:
            continue
        if st is not None and st.job_id:
            ids.append(st.job_id)
    return ids


def _run_pass(runs, slurm, policy, rule_policy, state_dir, act, now, deps, max_submitted, grace, stale_s, hub,
              library=None) -> PassReport:
    report = PassReport()
    work: list[_Work] = []
    active = 0
    fleet = fleet_mod.load(state_dir)
    fleet_mod.take_node_events(state_dir, fleet)
    fleet.prune(now)
    try:
        hub.begin_pass(_peek_job_ids(runs, state_dir), now)
    except Exception as e:  # sources must never stop a pass; jobs fall back to slurm.query
        report.errors.append(f"observation hub: {type(e).__name__}: {e}")
    for run in runs:
        rr = RunReport(run.run_id)
        report.runs.append(rr)
        try:
            w, is_active = _observe(run, slurm, state_dir, act, now, deps, grace, report, rr, stale_s, hub, fleet,
                                    library)
        except SlurmUnavailable as e:
            _degrade(report, rr, f"slurm unavailable ({e})")
            continue
        except Exception as e:  # one broken run must not stop the others
            report.errors.append(f"{run.run_id}: {type(e).__name__}: {e}")
            _degrade(report, rr, f"{type(e).__name__}: {e}")
            continue
        active += int(is_active)
        if w is not None:
            work.append(w)

    # Every run's failures are recorded now; refresh the cross-run finding of each pending decision,
    # so a run observed early in the pass also sees failures of runs observed after it.
    for w in work:
        ev = w.evidence
        if ev is None or not ev.job.node_list or ev.job.phase is JobPhase.PENDING:
            continue
        kind = _node_failure_kind(ev.job, ev, w.findings)
        shared = fleet.finding_for(ev.job.node_list, now, events_only=kind is None)
        rest = tuple(f for f in w.findings if f.name != "shared_node_failure")
        w.findings = rest + ((shared,) if shared is not None else ())

    def order(w: _Work):
        fa = w.state.failure_at
        return (-w.run.team_priority, fa if fa is not None else float("inf"), w.run.run_id)

    for w in sorted(work, key=order):
        rr = w.report
        try:
            submitted = _process(w, slurm, policy, rule_policy, state_dir, act, now, deps, active >= max_submitted, report, hub)
        except SlurmUnavailable as e:
            _degrade(report, rr, f"slurm unavailable during action ({e})")
            continue
        except Exception as e:
            report.errors.append(f"{w.run.run_id}: {type(e).__name__}: {e}")
            _degrade(report, rr, f"{type(e).__name__}: {e}")
            continue
        if submitted:
            active += 1
            report.submitted.append(w.run.run_id)

    try:
        hub.end_pass()
    except Exception as e:
        report.errors.append(f"observation hub: {type(e).__name__}: {e}")
    report.suspect_nodes = fleet.suspects(now)
    try:
        fleet_mod.save(state_dir, fleet)
    except OSError as e:
        report.errors.append(f"fleet record: {e}")
    if not report.degraded:
        atomic_write_text(os.path.join(state_dir, HEARTBEAT), f"{now}\n")
        report.heartbeat_written = True
    return report


# --------------------------------------------------------------------------- observe


# A failure counts against its nodes only when it looks like the machine, not the code: a code
# exception or a corrupt checkpoint in two runs that happen to share a node says nothing about it.
_NODE_ERROR = re.compile(r"nccl|gloo|cuda error|cudnn|ecc|xid|uncorrectable|illegal memory|bus error|"
                         r"connection (?:reset|refused|closed)|broken pipe|socket|no route to host|"
                         r"input/output error|hardware", re.I)


def _node_failure_kind(info, ev, findings) -> Optional[str]:
    # A stall is not counted: hangs come from code (a deadlock, a slow collective) as often as
    # from a node, and two unrelated hangs on a shared node would wrongly implicate it.
    if info.phase is JobPhase.TERMINAL and info.state == "NODE_FAIL":
        return "node_fail"
    root = ev.fingerprint.root if ev is not None else None
    if info.phase is JobPhase.TERMINAL and info.state not in ("COMPLETED", "TIMEOUT", "PREEMPTED", "CANCELLED") \
            and root and _NODE_ERROR.search(root):
        return "node_error"
    return None


def _fleet_finding(fleet, run, info, ev, findings, now):
    """Record this run's node-like failure on its nodes; return a shared_node_failure finding when
    a node it ran on is suspect (node-like failures in several runs, or a Slurm trigger said so)."""
    if fleet is None or not info.node_list or info.phase is JobPhase.PENDING:
        return None
    kind = _node_failure_kind(info, ev, findings)
    if kind:
        fleet.record_failure(run.run_id, info.node_list, kind, now)
    # Other runs' failures only explain this run's trouble when its own failure looks like the
    # node too; a Slurm trigger's word about the node always counts.
    return fleet.finding_for(info.node_list, now, events_only=kind is None)


def _observe(run, slurm, state_dir, act, now, deps, grace, report, rr, stale_s=actions.CANCEL_STALE_S, hub=None,
             fleet=None, library=None):
    """Load state, resolve intents, query Slurm, build evidence, verify. Returns
    (work item or None, whether the run has an active monitor-submitted job)."""
    try:
        st = load_state(state_dir, run.run_id)
    except StateError as e:
        report.errors.append(str(e))
        report.attention.append(run.run_id)
        rr.note = f"state unreadable: {e}"
        return None, False
    rr.attempt, rr.job_id = st.attempt, st.job_id

    if st.pending_action:
        intent_attempt = int(st.pending_action["attempt"])
        res = actions.resolve_intent(run, st, slurm, act, now=now, grace_s=grace)
        status = res["status"]
        audit.append(state_dir, audit.record(ts=now, run_id=run.run_id, attempt=intent_attempt, kind="intent", executed=res))
        if status == "unresolvable":
            report.attention.append(run.run_id)
            rr.note = "needs attention: " + res["detail"]
            return None, False
        if status in ("waiting", "not_found"):
            rr.note = f"submit intent unresolved ({status})"
            return None, False
        if status == "rejected":
            report.escalated.append(run.run_id)
            rr.action, rr.note = "escalate", f"submission rejected: {res.get('error')}"
            return None, False
        if status == "resubmitted":
            report.submitted.append(run.run_id)
        rr.attempt, rr.job_id = st.attempt, st.job_id

    if st.job_id is None:
        rr.state = "UNSUBMITTED"
        if st.escalated:
            return None, False
        if not act and st.dry_key == "initial":
            rr.note = "unsubmitted; observe-only"
            return None, False
        return _Work(run, st, "initial", rr), False

    info = hub.job(st.job_id) if hub is not None else slurm.query(st.job_id)
    if info is None:
        _degrade(report, rr, f"job {st.job_id} unknown to slurm (not treating as gone)")
        return None, st.submitted_by_monitor
    rr.state = info.state
    ev = deps.build_evidence(run, st.attempt, info, now)
    history = tuple(st.attempts)
    findings = deps.run_detectors(ev, history, run, now)
    shared = _fleet_finding(fleet, run, info, ev, findings, now)
    if shared is not None:
        findings = tuple(findings) + (shared,)
    budget = deps.compute_budget(history, ev, run.budgets)
    st.last_heartbeat = now
    st.last_state = info.state
    st.last_step = ev.last_step
    if info.phase is JobPhase.TERMINAL and info.state != "COMPLETED" and st.failure_at is None:
        st.failure_at = info.end_time if info.end_time is not None else now
    is_active = st.submitted_by_monitor and info.phase in (JobPhase.PENDING, JobPhase.RUNNING)

    _verify_progress(run, st, info, ev, deps, state_dir, now)
    st.save()

    fix_note = _fix_pass(run, st, ev, findings, slurm, state_dir, act, now, deps, report, rr) \
        if run.fix is not None else None
    if st.escalated:
        rr.note = fix_note or "escalated; no further actions"
        return None, is_active
    if fix_note:
        rr.note = fix_note
    if info.phase is JobPhase.UNKNOWN:
        _degrade(report, rr, f"job {st.job_id} phase unknown")
        return None, is_active
    if st.retry_owed:
        if info.phase is JobPhase.TERMINAL:
            return _Work(run, st, "owed", rr, ev, findings, budget), is_active
        rr.note = "retry owed; waiting for job to become terminal"
        owed = st.retry_owed
        since = owed.get("since")
        if (
            owed.get("reason") == "cancel_and_retry"
            and since is not None
            and now - float(since) > stale_s
        ):
            msg = (
                f"scancel of job {st.job_id} was accepted {now - float(since):.0f}s ago "
                f"but the job is still {info.state}; check it by hand"
            )
            if st.needs_attention is None:
                st.needs_attention = msg
                st.save()
                audit.append(state_dir, audit.record(ts=now, run_id=run.run_id, attempt=st.attempt, kind="attention", executed={"note": msg}))
            report.attention.append(run.run_id)
            rr.note = "needs attention: " + msg
        return None, is_active
    ro = _observe_sources(hub, run, st, info, ev, now, report, state_dir, library)
    key = situation_key(st.attempt, info.phase, info.state, findings)
    forced = bool(st.incident and st.incident.get("undecided"))
    if (key == st.decided_key or (not act and key == st.dry_key)) and not forced:
        st.save()
        rr.note = "situation unchanged"
        return None, is_active
    why = incidents.defer_reason(st.incident, info.phase, now, run, st.last_decision_at)
    st.save()
    if why:
        rr.note = why
        return None, is_active
    return _Work(run, st, "decide", rr, ev, findings, budget, key, ro), is_active


def _detector_alerts(library, run, job_id, now, report) -> list:
    """Alerts from the library's person-approved detectors (library.run_detector) for one run.
    A detector that fails is reported as an error and raises nothing."""
    from .library import run_detector
    from .sources.base import SOURCE_NAMES, Alert
    from .types import Severity

    out = []
    env = {"RUN_ID": run.run_id, "RUN_DIR": run.run_dir, "METRICS_PATH": run.metrics_path,
           "LOG_GLOB": run.log_glob.replace("{job_id}", job_id or ""), "JOB_ID": job_id or ""}
    for e in library.entries().values():
        if e.level != "detector" or e.status != "active":
            continue
        res, err = run_detector(library, e, env)
        if res is None:
            report.errors.append(f"{run.run_id}: detector {e.name}: {err}")
            continue
        if res.get("alert"):
            sev = res.get("severity", e.severity)
            out.append(Alert(e.source if e.source in SOURCE_NAMES else "training", run.run_id, job_id, now,
                             f"tool_{e.name}"[:48], Severity(sev if sev in ("info", "warning", "critical") else "warning"),
                             str(res.get("detail", ""))[:300], origin="detector"))
    return out


def _observe_sources(hub, run, st, info, ev, now, report, state_dir, library=None) -> Optional[RunObservation]:
    """Read the five sources for this run, group their alerts into the run's incident, and
    log each alert kind once per incident."""
    if hub is None:
        return None
    try:
        ro = hub.observe(run, st.job_id, info, ev, now)
    except Exception as e:  # a broken source must not stop monitoring
        report.errors.append(f"{run.run_id}: observation sources: {type(e).__name__}: {e}")
        return None
    ro.alerts += external.take_alerts(state_dir, run.run_id, st.job_id)
    if library is not None and info.phase is JobPhase.RUNNING:
        ro.alerts += _detector_alerts(library, run, st.job_id, now, report)
    st.incident, st.incident_seq, new = incidents.update(
        st.incident, st.incident_seq, ro.alerts, st.attempt, now, run.debounce_s)
    for a in new:
        audit.append(state_dir, audit.alert_record(
            ts=now, run_id=run.run_id, attempt=st.attempt, alert=a.to_json(),
            incident=st.incident["id"] if st.incident else None))
    return ro


def _verify_progress(run, st, info, ev, deps, state_dir, now) -> None:
    v = st.verification
    if not v or v.get("status") != "pending" or v.get("attempt") != st.attempt:
        return
    terminal = info.phase is JobPhase.TERMINAL
    pts = deps.read_metrics(run.metrics_path, VERIFY_TAIL)
    if info.start_time is not None:
        pts = [p for p in pts if p.wall_time >= info.start_time]
    prev = st.summary_for(v["for_attempt"]) if v.get("for_attempt") is not None else None
    res = verify.check(
        run, ev.resume_step, pts, ended=terminal,
        must_pass_step=prev.last_step if prev is not None else None,
    )
    if res is None:
        return
    v["status"] = "verified" if res else "failed"
    v["resolved_at"] = now
    if prev is not None:
        st.put_summary(dataclasses.replace(prev, verified=res))
    audit.append(
        state_dir,
        audit.outcome_record(
            ts=now,
            run_id=run.run_id,
            attempt=v["for_attempt"] if v.get("for_attempt") is not None else st.attempt,
            outcome={"type": "verification", "verified": res, "new_attempt": st.attempt, "job_id": st.job_id, "resume_step": ev.resume_step, "last_step": ev.last_step},
        ),
    )


# --------------------------------------------------------------------------- act


def _failed_decision(policy_name: str, reason: str) -> Decision:
    """An explicit LLM failure under no-fallback evaluation: observe, marked as a failure."""
    return Decision(action=Action.OBSERVE, diagnosis=Diagnosis(), policy_name=policy_name, fix=None,
                    rule="llm_failure", meta={"llm_failure": reason})


def _process(w: _Work, slurm, policy, rule_policy, state_dir, act, now, deps, capped, report, hub=None) -> bool:
    """Handle one work item. Returns True if a job was submitted."""
    run, st, rr = w.run, w.state, w.report
    if w.kind in ("initial", "owed"):
        kind = "initial_submit" if w.kind == "initial" else "owed_retry"
        reason = "initial" if w.kind == "initial" else (st.retry_owed or {}).get("action", "retry")
        if not act:
            res = actions.submit_attempt(run, st, slurm, False, reason=reason, now=now)
            rr.action, rr.note = "submit(dry-run)", "observe-only: would submit"
            if w.kind == "initial":
                st.dry_key = "initial"
                st.save()
            audit.append(state_dir, audit.record(ts=now, run_id=run.run_id, attempt=st.attempt + 1, kind=kind, executed=res))
            return False
        if capped:
            rr.note = "submission deferred: monitor-submitted job cap reached"
            return False
        owed = dict(st.retry_owed or {})
        if w.kind == "owed" and st.summary_for(st.attempt) is None:
            summ = deps.summarize(w.evidence, _prev(st), run.nan_steps)
            fix = _owed_fix(st, owed)
            if fix is not None and fix.value is not None and fix.kind.value not in st.fixes:
                actions.merge_fix(st.fixes, fix.kind, str(fix.value))  # owed fix must reach the submission
            st.put_summary(dataclasses.replace(summ, action_taken=Action(owed.get("action", "retry")), fix=fix))
            st.save()
        res = actions.submit_attempt(run, st, slurm, True, reason=reason, now=now, evidence=w.evidence)
        rr.action, rr.attempt, rr.job_id = "submit", st.attempt, st.job_id
        audit.append(state_dir, audit.record(ts=now, run_id=run.run_id, attempt=st.attempt + int(bool(res.get("rejected"))), kind=kind, executed=res))
        if res.get("rejected"):
            rr.action, rr.note = "escalate", f"submission rejected: {res.get('error')}"
            st.last_action = "escalate"
            st.save()
            report.escalated.append(run.run_id)
            return False
        st.last_action = "submit" if w.kind == "initial" else owed.get("action", "retry")
        st.save()
        return True

    ev = w.evidence
    snapshot = None
    if hub is not None and w.obs is not None:
        try:
            snapshot = hub.decision_snapshot(w.obs, run, ev, now)
        except Exception as e:
            report.errors.append(f"{run.run_id}: decision snapshot: {type(e).__name__}: {e}")
    inp = PolicyInput(evidence=ev, history=tuple(st.attempts), budget=w.budget, findings=w.findings, run=run,
                      snapshot=snapshot)
    t_rule = time.perf_counter()
    rule_dec = rule_policy.decide(inp)
    rule_dec = _with_latency(rule_dec, time.perf_counter() - t_rule)
    no_fb = bool(getattr(policy, "no_fallback", False))
    if policy is rule_policy:
        dec = rule_dec
    else:
        is_llm = getattr(policy, "name", "") == "llm"
        allowed = True
        if is_llm:
            allowed, st.llm_calls = incidents.llm_budget(st.llm_calls, now, run.llm_calls_per_hour)
        if not allowed and no_fb:
            dec = _failed_decision(policy.name, "rate_limited")
        elif not allowed:
            dec = dataclasses.replace(rule_dec, policy_name=policy.name,
                                      meta={**rule_dec.meta, "fallback": "rate_limited"})
        else:
            if is_llm:
                st.llm_calls.append(now)
            try:
                t_pol = time.perf_counter()
                dec = policy.decide(inp)
                dec = _with_latency(dec, time.perf_counter() - t_pol)
            except Exception as e:  # a broken policy must not stop recovery: use the rules
                if no_fb:
                    dec = _failed_decision(policy.name, f"policy error: {type(e).__name__}")
                else:
                    dec = dataclasses.replace(rule_dec, meta={**rule_dec.meta, "fallback": f"policy error: {type(e).__name__}"})
    llm_trace = dec.meta.get("trace")
    if llm_trace is not None:
        dec = dataclasses.replace(dec, meta={k: v for k, v in dec.meta.items() if k != "trace"})
    if dec.meta.get("fallback"):
        report.llm_fallbacks.append(f"{run.run_id}: {dec.meta['fallback']}")
    verdict = deps.guard_apply(dec, inp, rule_dec, fallback_to_rules=False) if no_fb else \
        deps.guard_apply(dec, inp, rule_dec)
    rr.action = verdict.action.value
    plan = {"status": "planned", "act": act, "action": verdict.action.value, "fix": to_jsonable(verdict.fix)}
    audit.append(
        state_dir,
        audit.record(
            ts=now,
            run_id=run.run_id,
            attempt=st.attempt,
            situation_key=w.key,
            policy_input=to_jsonable(inp),
            decision=to_jsonable(dec),
            rule_decision=to_jsonable(rule_dec),
            verdict=to_jsonable(verdict),
            executed=plan,
            incident=incidents.summary(st.incident),
            llm_trace=llm_trace,
        ),
    )
    st.incident = incidents.mark_decided(st.incident, now)
    if verdict.action is not Action.OBSERVE:
        st.last_decision_at = now
    submit_like = verdict.action in (Action.RETRY, Action.RETRY_WITH_CHANGE)
    if act and verdict.action is not Action.OBSERVE and verdict.action is not Action.CANCEL_AND_RETRY:
        summ = deps.summarize(ev, _prev(st), run.nan_steps)
        st.put_summary(dataclasses.replace(summ, action_taken=verdict.action, fix=verdict.fix))
        st.save()
    res = actions.execute(verdict, run, st, slurm, act, now=now, evidence=ev, defer_submit=submit_like and capped, findings=w.findings)
    audit.append(state_dir, audit.outcome_record(ts=now, run_id=run.run_id, attempt=ev.attempt, outcome={"type": "executed", **res}))
    if act:
        if res.get("performed"):
            st.decided_key = w.key
        st.last_action = verdict.action.value
        if verdict.action is Action.ESCALATE or res.get("rejected"):
            report.escalated.append(run.run_id)
            if res.get("cancelled"):
                rr.note = "escalated; job cancelled" if res.get("cancel_accepted") else f"escalated; job cancel failed ({res.get('cancel_error') or 'not accepted'})"
            if res.get("rejected"):
                rr.action, st.last_action = "escalate", "escalate"
            elif run.fix is not None and verdict.action is Action.ESCALATE and res.get("performed"):
                _open_fix_ticket(state_dir, run, st, verdict, ev, now, res.get("report"), report, rr)
        rr.attempt, rr.job_id = st.attempt, st.job_id
        st.save()
    else:
        st.dry_key = w.key
        if (res.get("would") or {}).get("cancel"):
            rr.note = "observe-only: would escalate and cancel the job"
        if run.fix is not None and verdict.action is Action.ESCALATE and fix_tiers.eligible(
                verdict.original.diagnosis.failure_domain, ev.fingerprint.root, run.fix):
            rr.note = "; ".join(x for x in (rr.note, "observe-only: would open a fix ticket") if x)
        st.last_action = f"{verdict.action.value}(dry-run)"
        st.save()
    return bool(res.get("job_id")) and res.get("performed", False)


def _open_fix_ticket(state_dir, run, st, verdict, ev, now, report_path, report: PassReport, rr: RunReport) -> None:
    """After an executed escalation of a run with `fix:`: open a fix ticket when eligible."""
    try:
        t = fix_handoff.maybe_open_ticket(state_dir, run, st, verdict, ev, now, escalation_path=report_path)
    except Exception as e:  # the ticket store must never break the escalation
        report.errors.append(f"{run.run_id}: fix ticket: {type(e).__name__}: {e}")
        return
    if t is not None:
        report.fix_tickets.append(t.ticket_id)
        rr.note = "; ".join(x for x in (rr.note, f"fix ticket {t.ticket_id} opened") if x)


def _fix_pass(run, st, ev, findings, slurm, state_dir, act, now, deps, report: PassReport,
              rr: RunReport) -> Optional[str]:
    """handoff.on_pass for a run with `fix:`; returns the note for the run report."""
    try:
        res = fix_handoff.on_pass(state_dir, run, st, ev, act, now, slurm=slurm, findings=findings,
                                  summarize=lambda: deps.summarize(ev, _prev(st), run.nan_steps))
    except Exception as e:  # tickets must never stop monitoring
        report.errors.append(f"{run.run_id}: fix ticket: {type(e).__name__}: {e}")
        return None
    if not res:
        return None
    if res.get("escalated"):
        report.escalated.append(run.run_id)
        rr.action = "escalate"
    return res.get("note") or None


def _with_latency(dec: Decision, seconds: float) -> Decision:
    """Record the policy's decision time unless the policy recorded its own."""
    if "latency_s" in dec.meta:
        return dec
    return dataclasses.replace(dec, meta={**dec.meta, "latency_s": round(seconds, 6)})


def _prev(st: RunState) -> Optional[AttemptSummary]:
    earlier = [a for a in st.attempts if a.attempt < st.attempt]
    return earlier[-1] if earlier else None


def _owed_fix(st: RunState, owed: dict) -> Optional[Fix]:
    f = owed.get("fix")
    if isinstance(f, dict) and f.get("kind"):
        from .types import FixKind

        return Fix(FixKind(f["kind"]), f.get("value"))
    return None
