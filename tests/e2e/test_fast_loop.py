"""Fast end-to-end tests: runner.run_pass with the real default_deps(), FakeSlurm, the real
RulePolicy and guard, and small hand-written log/metrics/manifest files."""

import os

import pytest

from mljobwatch.actions import escalation_path

from .env import T0, TRACEBACK, Env


@pytest.fixture
def env(tmp_path):
    return Env(tmp_path)


def start_attempt(env, job_id, start, *, resumed=0, steps=(), lines=(), nodes=()):
    """Job starts running at `start`; it logged `steps` as (step, wall offset)."""
    env.job(job_id, "RUNNING", start=start, nodes=nodes)
    env.metrics([(s, 1.0 / (1 + s), start + off) for s, off in steps])
    env.log(job_id, lines, resumed=resumed)


def finish(env, job_id, state, start, end, **kw):
    env.job(job_id, state, start=start, end=end, **kw)


def test_crash_then_retry_then_verified(env):
    rep = env.tick(T0)
    assert env.slurm.submitted and rep.submitted == ["e2e"]
    env.manifest([10])
    start_attempt(env, "9000001", T0 + 10, steps=[(10, 10), (20, 20)])
    env.tick(T0 + 40)
    finish(env, "9000001", "FAILED", T0 + 10, T0 + 50, exit_code=0, signal=9)
    env.tick(T0 + 60)
    assert env.executed() == ["submit", "retry"]
    st = env.state()
    assert (st.attempt, st.job_id) == (2, "9000002")
    assert len(env.slurm.submitted) == 2
    # attempt 2 resumes from the checkpoint and advances past resume + verify_steps
    start_attempt(env, "9000002", T0 + 100, resumed=10, steps=[(20, 5), (30, 10)])
    env.tick(T0 + 130)
    assert env.verifications() == [True]
    assert env.state().attempts[0].verified is True
    finish(env, "9000002", "COMPLETED", T0 + 100, T0 + 200, exit_code=0)
    env.tick(T0 + 210)
    assert env.executed() == ["submit", "retry"]  # nothing more to do


def fail_exception(env, job_id, start):
    start_attempt(env, job_id, start, steps=[(10, 1), (12, 2)], lines=TRACEBACK)
    finish(env, job_id, "FAILED", start, start + 3, exit_code=1)


def test_same_exception_escalates_by_budget(env):
    env.tick(T0)
    env.manifest([10])
    for n in range(1, 8):
        job = env.state().job_id
        fail_exception(env, job, T0 + 100 * n)
        rep = env.tick(T0 + 100 * n + 50)
        if rep.escalated:
            break
    # same_root_no_progress=2: two retries are executed, the 3rd identical failure escalates.
    assert env.executed() == ["submit", "retry", "retry", "escalate"]
    assert rep.escalated == ["e2e"] and rep.exit_code == 2
    report = open(escalation_path(env.sd, "e2e")).read()
    assert "shapes cannot be multiplied" in report and "budget exhausted (same_root_no_progress)" in report
    st = env.state()
    assert st.escalated and len(env.slurm.submitted) == 3
    # escalated runs are left alone
    env.tick(T0 + 5000)
    assert len(env.slurm.submitted) == 3 and env.executed()[-1] == "escalate"
    last = [r for r in env.audit_lines() if r["kind"] == "decision"][-1]
    assert last["verdict"]["action"] == "escalate" and last["decision"]["action"] == "retry"
    assert last["verdict"]["overridden"] is True


def test_advanced_timeout_is_retried_and_not_charged(env):
    env.tick(T0)
    env.manifest([100])
    for n in range(1, 7):
        job = env.state().job_id
        start = T0 + 1000 * n
        start_attempt(env, job, start, steps=[(100 * n, 5)])
        finish(env, job, "TIMEOUT", start, start + 100, exit_code=0)
        rep = env.tick(start + 200)
        assert not rep.escalated
    assert env.executed() == ["submit"] + ["retry"] * 6
    for r in env.audit_lines():
        if r["kind"] == "decision":
            assert r["policy_input"]["budget"]["job_no_progress"] == 0
            assert r["verdict"]["action"] == "retry" and not r["verdict"]["overridden"]


def test_pending_job_with_blocked_reason_escalates(env):
    env.tick(T0)
    env.job("9000001", "PENDING", reason="AssocGrpBillingMinutes")
    rep = env.tick(T0 + 30)
    assert env.executed() == ["submit", "escalate"]
    assert rep.escalated == ["e2e"]
    assert "AssocGrpBillingMinutes" in open(escalation_path(env.sd, "e2e")).read()
    env.tick(T0 + 60)
    assert len(env.slurm.submitted) == 1 and env.executed() == ["submit", "escalate"]


def test_pending_normal_queueing_is_left_alone(env):
    env.tick(T0)
    env.job("9000001", "PENDING", reason="Priority")
    for k in range(3):
        env.tick(T0 + 30 * (k + 1))
    assert env.executed() == ["submit"]


def test_stall_cancels_then_resubmits_once_terminal(env):
    env.tick(T0)
    env.manifest([10])
    start_attempt(env, "9000001", T0 + 10, steps=[(10, 5), (20, 10)])
    env.tick(T0 + 1020)  # no metric for 1000s (stall_seconds is 300)
    assert env.slurm.cancelled == ["9000001"]
    assert env.executed() == ["submit", "cancel_and_retry"]
    env.tick(T0 + 1080)  # still RUNNING: no second cancel, no submit
    assert env.slurm.cancelled == ["9000001"] and len(env.slurm.submitted) == 1
    finish(env, "9000001", "CANCELLED", T0 + 10, T0 + 1090)
    env.tick(T0 + 1100)
    assert env.executed() == ["submit", "cancel_and_retry", "owed_submit"]
    assert env.state().attempt == 2 and len(env.slurm.submitted) == 2
    assert env.state().attempts[0].action_taken.value == "cancel_and_retry"


def test_stall_before_first_metric_uses_job_start(env):
    env.tick(T0)
    env.job("9000001", "RUNNING", start=T0 + 10)  # nothing logged at all
    env.tick(T0 + 200)  # 190s since start: fine
    assert env.slurm.cancelled == []
    env.tick(T0 + 400)  # 390s > 300
    assert env.slurm.cancelled == ["9000001"]


def test_observe_only_changes_nothing(env):
    rep = env.tick(T0, act=False)
    assert env.slurm.submitted == [] and rep.exit_code == 0
    env.job("77", "FAILED", start=T0, end=T0 + 5, exit_code=1)
    st = env.state()
    st.attempt, st.job_id = 1, "77"
    st.save()
    env.manifest([10])
    env.log("77", TRACEBACK)
    before = dict(env.slurm.jobs)
    env.tick(T0 + 100, act=False)
    env.job("78", "RUNNING", start=T0)
    st = env.state()
    st.attempt, st.job_id = 2, "78"
    st.save()
    env.tick(T0 + 5000, act=False)
    assert env.slurm.submitted == [] and env.slurm.cancelled == []
    assert env.slurm.jobs["77"] == before["77"]
    assert not os.path.exists(escalation_path(env.sd, "e2e"))
    assert env.executed() == []
    st = env.state()
    assert not st.escalated and st.pending_action is None and st.retry_owed is None


@pytest.mark.parametrize("initial", [True, False])
def test_crash_between_intent_and_submit_is_recovered(env, initial):
    if not initial:
        env.tick(T0)
        env.manifest([10])
        fail_exception(env, "9000001", T0 + 10)
    real_submit = env.slurm.submit
    boom = {"on": True}

    def submit_then_die(script, e, args):
        job = real_submit(script, e, args)
        if boom["on"]:
            raise RuntimeError("monitor died after sbatch")
        return job

    env.slurm.submit = submit_then_die
    rep = env.tick(T0 + 100)
    assert rep.degraded and env.state().pending_action is not None
    boom["on"] = False
    n_before = len(env.slurm.submitted)
    env.tick(T0 + 130)  # inside the intent grace period: found by comment
    st = env.state()
    assert st.pending_action is None and st.job_id is not None
    assert len(env.slurm.submitted) == n_before  # exactly one job for that intent
    assert st.attempt == (1 if initial else 2)
    env.tick(T0 + 200)
    assert len(env.slurm.submitted) == n_before


def test_retry_dying_at_the_same_step_is_not_verified(env):
    """verify_steps=10, resume 200, the failed attempt reached 250: reaching 250 again is
    not a recovery (the old rule, step >= resume + V, would have said verified)."""
    env.tick(T0)
    env.manifest([100, 200])
    start_attempt(env, "9000001", T0 + 10, resumed=0, steps=[(200, 5), (240, 8), (250, 9)], lines=TRACEBACK)
    finish(env, "9000001", "FAILED", T0 + 10, T0 + 20, exit_code=1)
    env.tick(T0 + 30)
    assert env.executed() == ["submit", "retry"]
    start_attempt(env, "9000002", T0 + 100, resumed=200, steps=[(210, 2), (250, 6)], lines=TRACEBACK)
    env.tick(T0 + 110)
    assert env.verifications() == []  # reached resume+V but not past 250: still pending
    finish(env, "9000002", "FAILED", T0 + 100, T0 + 120, exit_code=1)
    env.tick(T0 + 130)
    assert env.verifications() == [False]
    assert env.state().attempts[0].verified is False


def test_nan_retry_resumes_from_last_clean_checkpoint_then_escalates_and_cancels(env):
    env.tick(T0)
    ck = env.manifest([100, 200, 300])  # 300 was written after the loss went NaN
    pts = [(s, 1.0, T0 + 10 + (s - 100) / 10) for s in range(100, 250, 10)]
    pts += [(s, None, T0 + 10 + (s - 100) / 10) for s in range(250, 330, 10)]
    env.job("9000001", "RUNNING", start=T0 + 10)
    env.metrics(pts)
    env.log("9000001", [], resumed=100)
    env.tick(T0 + 100)
    st = env.state()
    assert env.slurm.cancelled == ["9000001"]
    assert st.retry_owed["fix"] == {"kind": "previous_checkpoint", "value": ck[1]}  # newest first: ck[1] is step 200
    assert ck[1].endswith("ckpt_00000200.pt")
    finish(env, "9000001", "CANCELLED", T0 + 10, T0 + 110)
    env.tick(T0 + 120)
    assert env.executed() == ["submit", "cancel_and_retry", "owed_submit"]
    assert env.slurm.submitted[-1][1]["RESUME_FROM"] == ck[1]
    assert env.state().attempts[0].fix.value == ck[1]
    # attempt 2 goes non-finite again
    env.job("9000002", "RUNNING", start=T0 + 200)
    env.metrics([(210, 1.0, T0 + 201), (220, None, T0 + 202), (221, None, T0 + 203), (222, None, T0 + 204)])
    env.log("9000002", [], resumed=200)
    rep = env.tick(T0 + 210)
    assert rep.escalated == ["e2e"]
    assert env.slurm.cancelled == ["9000001", "9000002"]
    st = env.state()
    assert st.escalated and st.needs_attention == "escalated; job cancelled"
    assert env.executed()[-1] == "escalate"
