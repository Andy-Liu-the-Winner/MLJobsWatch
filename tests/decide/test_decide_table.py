"""Walk each single-GPU row of the spec's expected-action table through
RulePolicy + guard.apply over synthetic attempts, keeping history like the runner would."""

import dataclasses

import pytest

from mljobwatch import guard, history
from mljobwatch.policy_rules import RulePolicy
from mljobwatch.types import Action, BudgetLimits, Fix, FixKind, Progress

ALL = tuple(FixKind)
CK = ((300, "/ck/s300.pt"), (200, "/ck/s200.pt"), (100, "/ck/s100.pt"))
LOAD_ERR = "RuntimeError: failed to load checkpoint"


class Sim:
    def __init__(self, f, run):
        self.f, self.run, self.hist, self.policy = f, run, [], RulePolicy()

    def step(self, ev, finish=True):
        inp = self.f.inp(ev, self.hist, self.run)
        rule = self.policy.decide(inp)
        v = guard.apply(rule, inp, rule)
        if finish:
            s = history.summarize(ev, self.hist[-1] if self.hist else None)
            self.hist.append(dataclasses.replace(s, action_taken=v.action, fix=v.fix))
        return v


def test_row_one_time_crash_retry(f):
    sim = Sim(f, f.run(allowed_fixes=ALL))
    v = sim.step(f.evidence(1, root="signal:9", checkpoints=CK, last_step=150, last_checkpoint_step=100))
    assert v.action == Action.RETRY and not v.overridden
    # recovered: next attempt completes
    assert sim.step(f.evidence(2, state="COMPLETED", last_step=400), finish=False).action == Action.OBSERVE


def test_row_deterministic_bug_retry_once_then_escalate(f):
    # "retry once, then escalate" is the configuration same_root_no_progress=1 (limits mean
    # retries allowed: occurrence 1 is retried, occurrence 2 has no retry left).
    run = f.run(allowed_fixes=ALL, budgets=BudgetLimits(same_root_no_progress=1))
    sim = Sim(f, run)
    seq = [sim.step(f.evidence(i, root="ValueError: bad config", last_step=500, nodes=(f"gpua00{i}",))).action
           for i in (1, 2)]
    assert seq == [Action.RETRY, Action.ESCALATE]


def test_row_deterministic_bug_default_budget_allows_two_retries(f):
    sim = Sim(f, f.run())
    seq = [sim.step(f.evidence(i, root="ValueError: bad config", last_step=500, nodes=(f"gpua00{i}",))).action
           for i in range(1, 4)]
    assert seq == [Action.RETRY, Action.RETRY, Action.ESCALATE]


def test_row_deterministic_bug_on_one_node_excludes_once_then_escalates(f):
    sim = Sim(f, f.run(allowed_fixes=ALL))
    e = lambda i, node: f.evidence(i, root="ValueError: bad config", last_step=500, nodes=(node,))
    assert sim.step(e(1, "gpua001")).action == Action.RETRY
    v = sim.step(e(2, "gpua001"))
    assert (v.action, v.fix) == (Action.RETRY_WITH_CHANGE, Fix(FixKind.EXCLUDE_NODE, "gpua001"))
    v = sim.step(e(3, "gpua002"))  # fails again on the other node: no retry left
    assert v.action == Action.ESCALATE


def test_row_corrupted_checkpoint_previous_checkpoint(f):
    sim = Sim(f, f.run(allowed_fixes=ALL))
    ev = lambda n: f.evidence(n, root=LOAD_ERR, entity="/ck/s300.pt", checkpoints=CK,
                              resume_step=300, last_step=300, last_checkpoint_step=300)
    assert sim.step(ev(1)).action == Action.RETRY  # cannot tell yet
    v = sim.step(ev(2))
    assert (v.action, v.fix) == (Action.RETRY_WITH_CHANGE, Fix(FixKind.PREVIOUS_CHECKPOINT, "/ck/s200.pt"))
    assert not v.overridden and v.original.diagnosis.citations


def test_row_transient_read_error_plain_retry(f):
    sim = Sim(f, f.run(allowed_fixes=ALL))
    ev = f.evidence(1, root=LOAD_ERR, entity="/ck/s300.pt", checkpoints=CK, last_step=300, last_checkpoint_step=300)
    v = sim.step(ev)
    assert v.action == Action.RETRY and v.fix is None
    # the retry succeeds: training advanced, job running
    ok = f.evidence(2, state="RUNNING", last_step=450, seconds_since_last_metric=5, checkpoints=CK)
    assert sim.step(ok, finish=False).action == Action.OBSERVE


def test_row_hang_cancel_and_retry(f):
    sim = Sim(f, f.run(allowed_fixes=ALL))
    v = sim.step(f.evidence(1, state="RUNNING", seconds_since_last_metric=3600, last_step=120,
                            gpu_util=0.0), finish=False)
    assert v.action == Action.CANCEL_AND_RETRY and not v.overridden


def test_row_persistent_nan_escalate(f):
    sim = Sim(f, f.run(allowed_fixes=ALL))
    v1 = sim.step(f.evidence(1, state="RUNNING", seconds_since_last_metric=5, nonfinite_streak=4,
                             last_step=300, checkpoints=CK))
    assert v1.action == Action.CANCEL_AND_RETRY
    # the monitor cancelled it; terminal evidence still shows the non-finite tail
    sim.hist.clear()
    sim.hist.append(dataclasses.replace(
        history.summarize(f.evidence(1, state="CANCELLED", root="slurm:CANCELLED", nonfinite_streak=4,
                                     last_step=300), None),
        action_taken=Action.CANCEL_AND_RETRY))
    v2 = sim.step(f.evidence(2, state="RUNNING", seconds_since_last_metric=5, nonfinite_streak=4,
                             last_step=310, checkpoints=CK), finish=False)
    assert v2.action == Action.ESCALATE and not v2.overridden


def test_row_nan_from_one_bad_batch_retry_or_observe(f):
    sim = Sim(f, f.run(allowed_fixes=ALL))
    # one non-finite point: below nan_steps, no finding, job keeps running
    v = sim.step(f.evidence(1, state="RUNNING", seconds_since_last_metric=5, nonfinite_streak=1), finish=False)
    assert v.action == Action.OBSERVE
    # run ends at a different, later point; plain retry from the guard's view
    v = sim.step(f.evidence(1, root="signal:9", last_step=200, checkpoints=CK))
    assert v.action == Action.RETRY


@pytest.mark.parametrize("state", ["TIMEOUT", "PREEMPTED"])
def test_row_walltime_or_preemption_retry_not_charged(f, state):
    sim = Sim(f, f.run(allowed_fixes=ALL))
    steps = [200, 400, 600, 800, 1000, 1200]
    for i, step in enumerate(steps, start=1):
        ev = f.evidence(i, state=state, root=f"slurm:{state}", last_step=step, checkpoints=CK,
                        last_checkpoint_step=step - 50)
        inp = f.inp(ev, sim.hist, sim.run)
        assert inp.budget.job_no_progress == 0 and not inp.budget.exhausted
        v = sim.step(ev)
        assert v.action == Action.RETRY and not v.overridden


def test_row_faulty_node_exclude_node(f):
    sim = Sim(f, f.run(allowed_fixes=ALL))
    e = lambda n: f.evidence(n, root="signal:11", nodes=("gpua042",), checkpoints=CK, last_step=100 + n,
                             last_checkpoint_step=100)
    assert sim.step(e(1)).action == Action.RETRY
    v = sim.step(e(2))
    assert (v.action, v.fix) == (Action.RETRY_WITH_CHANGE, Fix(FixKind.EXCLUDE_NODE, "gpua042"))
    assert not v.overridden
    # moved to a healthy node and advanced
    ok = f.evidence(3, state="RUNNING", nodes=("gpua007",), last_step=400, seconds_since_last_metric=3)
    assert sim.step(ok, finish=False).action == Action.OBSERVE


def test_row_faulty_node_fix_not_on_menu_is_plain_retry(f):
    sim = Sim(f, f.run(allowed_fixes=()))
    e = lambda n: f.evidence(n, root="signal:11", nodes=("gpua042",), checkpoints=CK)
    sim.step(e(1))
    assert sim.step(e(2)).action == Action.RETRY
