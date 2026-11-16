import dataclasses

import pytest

from mljobwatch import history
from mljobwatch.policy_rules import RulePolicy
from mljobwatch.types import (
    Action, EvidenceStatus, FailureDomain, Fix, FixKind, Progress, RetryOutlook,
)

P = RulePolicy()
ALL = tuple(FixKind)


def decide(f, ev, hist=(), run=None):
    return P.decide(f.inp(ev, hist, run))


def test_name():
    assert P.name == "rules"


def test_pending_observe_and_escalate(f):
    d = decide(f, f.evidence(state="PENDING", reason="Priority"))
    assert (d.action, d.rule) == (Action.OBSERVE, "pending_wait")
    d = decide(f, f.evidence(state="PENDING", reason="AssocGrpBillingMinutes"))
    assert (d.action, d.rule) == (Action.ESCALATE, "pending_blocked")
    assert d.diagnosis.retry_outlook == RetryOutlook.CANNOT_RECOVER
    assert d.diagnosis.evidence_status == EvidenceStatus.ESTABLISHED


def test_running_stall(f):
    d = decide(f, f.evidence(state="RUNNING", seconds_since_last_metric=5000))
    assert (d.action, d.rule) == (Action.CANCEL_AND_RETRY, "stall")


def test_running_nonfinite_first_then_escalate(f):
    ev = f.evidence(state="RUNNING", nonfinite_streak=5)
    d = decide(f, ev)
    assert (d.action, d.rule) == (Action.CANCEL_AND_RETRY, "nonfinite_first")
    prev = history.summarize(f.evidence(state="CANCELLED", root="slurm:CANCELLED", nonfinite_streak=5), None)
    d = decide(f, f.evidence(attempt=2, state="RUNNING", nonfinite_streak=5), [prev])
    assert (d.action, d.rule) == (Action.ESCALATE, "nonfinite_repeat")
    assert d.diagnosis.retry_outlook == RetryOutlook.CANNOT_RECOVER
    # previous attempt failed for another reason: still the first time
    prev2 = f.attempt(1, state="FAILED", root="ValueError: x")
    d = decide(f, f.evidence(attempt=2, state="RUNNING", nonfinite_streak=5), [prev2])
    assert d.rule == "nonfinite_first"


def test_running_ok(f):
    d = decide(f, f.evidence(state="RUNNING", seconds_since_last_metric=10))
    assert (d.action, d.rule) == (Action.OBSERVE, "running_ok")


def test_stall_beats_nonfinite(f):
    d = decide(f, f.evidence(state="RUNNING", seconds_since_last_metric=5000, nonfinite_streak=9))
    assert d.rule == "stall"


def test_completed(f):
    d = decide(f, f.evidence(state="COMPLETED"))
    assert (d.action, d.rule) == (Action.OBSERVE, "completed")


@pytest.mark.parametrize("state", ["TIMEOUT", "PREEMPTED", "NODE_FAIL"])
def test_slurm_explained_states(f, state):
    d = decide(f, f.evidence(state=state, root=f"slurm:{state}"))
    assert d.action == Action.RETRY and d.fix is None
    assert d.diagnosis.failure_domain == FailureDomain.INFRASTRUCTURE
    assert d.diagnosis.retry_outlook == RetryOutlook.MAY_RECOVER
    assert d.diagnosis.evidence_status == EvidenceStatus.ESTABLISHED


def test_repeat_timeout_without_progress_gets_more_walltime(f):
    run = f.run(allowed_fixes=(FixKind.MORE_WALLTIME,), max_walltime_s=14400)
    prev = history.summarize(f.evidence(state="TIMEOUT", root="slurm:TIMEOUT", last_step=100), None)
    ev = f.evidence(attempt=2, state="TIMEOUT", root="slurm:TIMEOUT", last_step=100, time_limit_s=3600)
    d = decide(f, ev, [prev], run)
    assert d.action == Action.RETRY_WITH_CHANGE and d.fix == Fix(FixKind.MORE_WALLTIME, "7200")
    # cap reached -> plain retry
    ev = f.evidence(attempt=2, state="TIMEOUT", root="slurm:TIMEOUT", last_step=100, time_limit_s=14400)
    assert decide(f, ev, [prev], run).action == Action.RETRY
    # advanced -> plain retry
    ev = f.evidence(attempt=2, state="TIMEOUT", root="slurm:TIMEOUT", last_step=200)
    assert decide(f, ev, [prev], run).action == Action.RETRY


def test_oom_more_memory_doubles_to_cap(f):
    run = f.run(allowed_fixes=ALL, max_mem_gb=64, mem_gb=16, batch_size=32)
    ev = f.evidence(state="OUT_OF_MEMORY", root="slurm:OUT_OF_MEMORY")
    d = decide(f, ev, (), run)
    assert (d.action, d.rule) == (Action.RETRY_WITH_CHANGE, "oom")
    assert d.fix == Fix(FixKind.MORE_MEMORY, "32")  # base is run.mem_gb when history has none
    # changed deliberately: with no base at all more_memory is unavailable (no jump to the cap)
    d = decide(f, ev, (), f.run(allowed_fixes=ALL, max_mem_gb=64, batch_size=32))
    assert d.fix == Fix(FixKind.HALVE_BATCH, "16")
    d = decide(f, ev, (), f.run(allowed_fixes=ALL, mem_gb=16, batch_size=32))  # no cap
    assert d.fix == Fix(FixKind.HALVE_BATCH, "16")
    d = decide(f, ev, (), f.run(allowed_fixes=ALL, mem_gb=64, max_mem_gb=64, batch_size=32))  # at cap
    assert d.fix == Fix(FixKind.HALVE_BATCH, "16")
    h = [f.attempt(1, state="OUT_OF_MEMORY", fix=Fix(FixKind.MORE_MEMORY, "24"), progress=Progress.UNKNOWN)]
    d = decide(f, f.evidence(attempt=2, state="OUT_OF_MEMORY", root="slurm:OUT_OF_MEMORY"), h, run)
    assert d.fix == Fix(FixKind.MORE_MEMORY, "48")
    h = [f.attempt(1, state="OUT_OF_MEMORY", fix=Fix(FixKind.MORE_MEMORY, "40"))]
    d = decide(f, f.evidence(attempt=2, state="OUT_OF_MEMORY", root="slurm:OUT_OF_MEMORY"), h, run)
    assert d.fix == Fix(FixKind.MORE_MEMORY, "64")  # clipped to cap


def test_oom_falls_to_halve_batch_then_retry(f):
    ev = f.evidence(state="OUT_OF_MEMORY", root="slurm:OUT_OF_MEMORY")
    # memory at cap, batch allowed
    run = f.run(allowed_fixes=ALL, max_mem_gb=64, batch_size=32)
    h = [f.attempt(1, state="OUT_OF_MEMORY", fix=Fix(FixKind.MORE_MEMORY, "64"))]
    d = decide(f, f.evidence(attempt=2, state="OUT_OF_MEMORY", root="slurm:OUT_OF_MEMORY"), h, run)
    assert d.fix == Fix(FixKind.HALVE_BATCH, "16")
    # memory cap missing, batch size 1 -> plain retry
    run = f.run(allowed_fixes=ALL, batch_size=1)
    d = decide(f, ev, (), run)
    assert d.action == Action.RETRY and d.fix is None
    # batch size not declared
    assert decide(f, ev, (), f.run(allowed_fixes=(FixKind.HALVE_BATCH,))).action == Action.RETRY
    # not allowed at all
    assert decide(f, ev, (), f.run(max_mem_gb=64, batch_size=8)).action == Action.RETRY
    # batch 5 -> 2, history-aware: halved earlier to 8 -> 4
    run = f.run(allowed_fixes=(FixKind.HALVE_BATCH,), batch_size=5)
    assert decide(f, ev, (), run).fix.value == "2"
    run = f.run(allowed_fixes=(FixKind.HALVE_BATCH,), batch_size=16)
    h = [f.attempt(1, state="OUT_OF_MEMORY", fix=Fix(FixKind.HALVE_BATCH, "8"))]
    assert decide(f, f.evidence(attempt=2, state="OUT_OF_MEMORY"), h, run).fix.value == "4"


CK = (("300", "/ck/s300.pt"), ("200", "/ck/s200.pt"), ("100", "/ck/s100.pt"))
CKPTS = tuple((int(s), p) for s, p in CK)


def load_err(f, n, entity="/ck/s300.pt"):
    return f.evidence(attempt=n, root="RuntimeError: failed to load checkpoint", entity=entity,
                      checkpoints=CKPTS, nodes=(f"gpua00{n}",))


def test_checkpoint_first_load_failure_is_plain_retry(f):
    run = f.run(allowed_fixes=ALL)
    d = decide(f, load_err(f, 1), (), run)
    assert d.action == Action.RETRY and d.rule == "default_retry"


def test_checkpoint_repeated_goes_to_previous(f):
    run = f.run(allowed_fixes=ALL)
    prev = history.summarize(load_err(f, 1), None)
    d = decide(f, load_err(f, 2), [prev], run)
    assert (d.action, d.rule) == (Action.RETRY_WITH_CHANGE, "previous_checkpoint")
    assert d.fix == Fix(FixKind.PREVIOUS_CHECKPOINT, "/ck/s200.pt")
    # failing one is the second newest -> third
    prev = history.summarize(load_err(f, 1, "/ck/s200.pt"), None)
    d = decide(f, load_err(f, 2, "/ck/s200.pt"), [prev], run)
    assert d.fix.value == "/ck/s100.pt"


def test_checkpoint_repeated_but_no_older_or_not_allowed(f):
    prev = history.summarize(load_err(f, 1, "/ck/s100.pt"), None)
    d = decide(f, load_err(f, 2, "/ck/s100.pt"), [prev], f.run(allowed_fixes=ALL))
    assert d.action == Action.RETRY and d.fix is None
    prev = history.summarize(load_err(f, 1), None)
    d = decide(f, load_err(f, 2), [prev], f.run(allowed_fixes=()))
    assert d.action == Action.RETRY and d.fix is None


def test_checkpoint_rule_needs_same_entity(f):
    run = f.run(allowed_fixes=(FixKind.PREVIOUS_CHECKPOINT,))
    prev = history.summarize(load_err(f, 1, "/ck/s200.pt"), None)
    d = decide(f, load_err(f, 2, "/ck/s300.pt"), [prev], run)
    assert d.action == Action.RETRY


def test_exclude_node_when_failures_follow_a_node(f):
    run = f.run(allowed_fixes=(FixKind.EXCLUDE_NODE,))
    e1 = f.evidence(attempt=1, root="signal:9", nodes=("gpua010", "gpua011"))
    s1 = history.summarize(e1, None)
    e2 = f.evidence(attempt=2, root="signal:9", nodes=("gpua011", "gpua012"))
    d = decide(f, e2, [s1], run)
    assert (d.action, d.rule) == (Action.RETRY_WITH_CHANGE, "exclude_node")
    assert d.fix == Fix(FixKind.EXCLUDE_NODE, "gpua011")
    # all nodes common -> comma separated, sorted
    e2 = f.evidence(attempt=2, root="signal:9", nodes=("gpua011", "gpua010"))
    assert decide(f, e2, [s1], run).fix.value == "gpua010,gpua011"


def test_exclude_node_not_when_nodes_differ_or_not_allowed_or_first(f):
    run = f.run(allowed_fixes=(FixKind.EXCLUDE_NODE,))
    s1 = history.summarize(f.evidence(attempt=1, nodes=("a1",)), None)
    assert decide(f, f.evidence(attempt=2, nodes=("a2",)), [s1], run).action == Action.RETRY
    assert decide(f, f.evidence(attempt=1, nodes=("a1",)), (), run).action == Action.RETRY
    assert decide(f, f.evidence(attempt=2, nodes=("a1",)), [s1], f.run()).action == Action.RETRY
    # a timeout in between is not a failure that follows the node
    t = history.summarize(f.evidence(attempt=1, state="TIMEOUT", root="slurm:TIMEOUT", nodes=("a1",)), None)
    assert decide(f, f.evidence(attempt=2, nodes=("a1",)), [t], run).action == Action.RETRY


def test_exclude_node_not_repeated_when_already_excluded(f):
    run = f.run(allowed_fixes=(FixKind.EXCLUDE_NODE,))
    s1 = dataclasses.replace(
        history.summarize(f.evidence(attempt=1, nodes=("a1",)), None),
        fix=Fix(FixKind.EXCLUDE_NODE, "a1"),
    )
    assert decide(f, f.evidence(attempt=2, nodes=("a1",)), [s1], run).action == Action.RETRY


def test_default_retry(f):
    d = decide(f, f.evidence(state="FAILED"))
    assert (d.action, d.rule, d.fix) == (Action.RETRY, "default_retry", None)
    d = decide(f, f.evidence(state="CANCELLED", root="slurm:CANCELLED"))
    assert d.action == Action.RETRY


def test_citation_is_first_line_of_first_failure(f):
    ex = (f.excerpt(file="a.log", start=40, lines=("Traceback", "boom")),
          f.excerpt(file="a.log", start=90, lines=("tail",), role="tail"))
    d = decide(f, f.evidence(state="FAILED", excerpts=ex))
    c = d.diagnosis.citations
    assert len(c) == 1 and (c[0].file, c[0].line) == ("a.log", 40)
    assert "Traceback" in d.diagnosis.summary
    # no first_failure excerpt -> no citation
    d = decide(f, f.evidence(state="FAILED", excerpts=(ex[1],)))
    assert d.diagnosis.citations == ()


def test_completed_with_nonfinite_tail_escalates(f):
    run = f.run(allowed_fixes=ALL)
    d = decide(f, f.evidence(state="COMPLETED", root=None, nonfinite_streak=3), (), run)
    assert (d.action, d.rule) == (Action.ESCALATE, "completed_nonfinite")
    assert d.diagnosis.retry_outlook == RetryOutlook.CANNOT_RECOVER
    # below run.nan_steps: an ordinary completion
    d = decide(f, f.evidence(state="COMPLETED", root=None, nonfinite_streak=2), (), run)
    assert (d.action, d.rule) == (Action.OBSERVE, "completed")
    d = decide(f, f.evidence(state="COMPLETED", root=None, nonfinite_streak=2), (), f.run(nan_steps=2))
    assert d.rule == "completed_nonfinite"


def test_nonfinite_repeat_reads_ended_nonfinite_field(f):
    prev = f.attempt(1, state="CANCELLED", root="slurm:CANCELLED", ended_nonfinite=True)
    d = decide(f, f.evidence(attempt=2, state="RUNNING", nonfinite_streak=5), [prev])
    assert d.rule == "nonfinite_repeat"
    prev = f.attempt(1, state="CANCELLED", root="slurm:CANCELLED")
    d = decide(f, f.evidence(attempt=2, state="RUNNING", nonfinite_streak=5), [prev])
    assert d.rule == "nonfinite_first"


CK = [(300, "/ck/s300.pt"), (200, "/ck/s200.pt"), (100, "/ck/s100.pt")]


def nan_ev(f, **kw):
    return f.evidence(state="RUNNING", nonfinite_streak=8, checkpoints=CK, last_checkpoint_step=300, **kw)


def test_nonfinite_first_attaches_last_clean_checkpoint(f):
    d = decide(f, nan_ev(f, last_finite_step=240), (), f.run(allowed_fixes=ALL))
    assert (d.action, d.rule) == (Action.CANCEL_AND_RETRY, "nonfinite_first")
    assert d.fix == Fix(FixKind.PREVIOUS_CHECKPOINT, "/ck/s200.pt")
    # checkpoint exactly at the last finite step is clean
    d = decide(f, nan_ev(f, last_finite_step=200), (), f.run(allowed_fixes=ALL))
    assert d.fix == Fix(FixKind.PREVIOUS_CHECKPOINT, "/ck/s200.pt")


def test_nonfinite_first_no_fix_cases(f):
    run = f.run(allowed_fixes=ALL)
    # newest checkpoint already clean
    assert decide(f, nan_ev(f, last_finite_step=310), (), run).fix is None
    # unknown last finite step
    assert decide(f, nan_ev(f, last_finite_step=None), (), run).fix is None
    # no clean checkpoint exists
    assert decide(f, nan_ev(f, last_finite_step=50), (), run).fix is None
    # fix not allowed
    d = decide(f, nan_ev(f, last_finite_step=240), (), f.run(allowed_fixes=(FixKind.EXCLUDE_NODE,)))
    assert (d.action, d.fix) == (Action.CANCEL_AND_RETRY, None)
    # no checkpoints at all
    ev = f.evidence(state="RUNNING", nonfinite_streak=8, last_finite_step=240)
    assert decide(f, ev, (), run).fix is None
