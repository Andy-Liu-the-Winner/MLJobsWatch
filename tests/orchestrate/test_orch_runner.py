import json
import os

import pytest

from mljobwatch import audit, actions
from mljobwatch.cli import main
from mljobwatch.runner import run_pass
from mljobwatch.state import load_state
from mljobwatch.types import Action, Citation, Fix, FixKind, LogExcerpt, MetricPoint
import orch_stubs as S
from orch_stubs import FakeSlurm, FindableSlurm, ScriptedPolicy, decision, NOW
from conftest import make_run


def go(runs, slurm, policy, sd, deps, act=True, now=NOW, **kw):
    return run_pass(runs, slurm, policy, policy, sd, act, now, deps=deps, **kw)


def audit_lines(sd, rid="r1"):
    return list(audit.read(audit.audit_path(sd, rid)))


def start_running(sd, slurm, world, deps, run=None, state="FAILED"):
    """Register attempt 1 as job 1000 via an initial submit, then set its state."""
    run = run or make_run()
    pol = ScriptedPolicy(decision(Action.OBSERVE))
    go([run], slurm, pol, sd, deps)
    slurm.set("1000", state)
    return run


# ----------------------------------------------------------------- initial submit / act=False


def test_initial_submit_needs_act(sd, deps):
    slurm, run, pol = FindableSlurm(), make_run(), ScriptedPolicy(decision(Action.OBSERVE))
    rep = go([run], slurm, pol, sd, deps, act=False)
    assert slurm.submitted == [] and rep.exit_code == 0
    n = len(audit_lines(sd))
    go([run], slurm, pol, sd, deps, act=False)
    assert len(audit_lines(sd)) == n  # dry run does not spam
    rep = go([run], slurm, pol, sd, deps, act=True)
    assert len(slurm.submitted) == 1 and rep.submitted == ["r1"]
    script, env, args = slurm.submitted[0]
    assert script == "/x/train.sbatch" and env == {}
    assert any(a.startswith("--comment=mljw:r1:1:") for a in args)
    assert "--job-name=mljw-r1-1" in args
    st = load_state(sd, "r1")
    assert st.attempt == 1 and st.job_id == "1000" and st.pending_action is None


def test_register_with_existing_job(sd, deps, tmp_path):
    y = tmp_path / "run.yaml"
    y.write_text("run_id: r1\nsbatch_script: s.sh\nrun_dir: .\nmetrics_path: m\nmanifest_path: c\nlog_glob: l\n")
    assert main(["register", str(y), "--state-dir", sd, "--job-id", "777"]) == 0
    st = load_state(sd, "r1")
    assert (st.attempt, st.job_id, st.submitted_by_monitor) == (1, "777", False)
    slurm = FindableSlurm()
    slurm.set("777", "RUNNING")
    go([make_run()], slurm, ScriptedPolicy(decision(Action.OBSERVE)), sd, deps)
    assert slurm.submitted == []


# ----------------------------------------------------------------- idempotency


def test_crash_between_intent_and_submit_found(sd, deps):
    slurm, run = FindableSlurm(), make_run()
    slurm.crash_after_submit = True
    rep = go([run], slurm, ScriptedPolicy(decision(Action.OBSERVE)), sd, deps)
    assert rep.degraded and len(slurm.submitted) == 1
    st = load_state(sd, "r1")
    assert st.pending_action and st.job_id is None
    slurm.crash_after_submit = False
    go([run], slurm, ScriptedPolicy(decision(Action.OBSERVE)), sd, deps)
    assert len(slurm.submitted) == 1  # adopted, not resubmitted
    st = load_state(sd, "r1")
    assert st.job_id == "1000" and st.pending_action is None


def test_unresolved_intent_without_find_marks_attention(sd, deps):
    slurm, run = FakeSlurm(), make_run()  # no find_by_comment
    slurm.crash_after_submit = True
    go([run], slurm, ScriptedPolicy(decision(Action.OBSERVE)), sd, deps)
    slurm.crash_after_submit = False
    rep = go([run], slurm, ScriptedPolicy(decision(Action.OBSERVE)), sd, deps, now=NOW + 999)
    assert len(slurm.submitted) == 1 and rep.attention == ["r1"] and rep.exit_code == 2
    assert "find_by_comment" in load_state(sd, "r1").needs_attention
    # operator resolves it
    assert main(["resolve", "r1", "--state-dir", sd, "--job-id", "1000"]) == 0
    assert load_state(sd, "r1").needs_attention is None


def test_intent_not_found_resubmits_only_after_grace_with_same_comment(sd, deps):
    slurm, run = FindableSlurm(), make_run()
    slurm.unavailable = False
    # simulate crash before sbatch ever ran: intent exists, no job
    st = load_state(sd, "r1")
    st.pending_action = {"kind": "submit", "attempt": 1, "nonce": "n", "comment": "mljw:r1:1:n",
                         "job_name": "mljw-r1-1", "env_keys": [], "extra_args": [], "reason": "initial",
                         "created_at": NOW, "prev_job_id": None}
    st.save()
    pol = ScriptedPolicy(decision(Action.OBSERVE))
    go([run], slurm, pol, sd, deps, now=NOW + 5)
    assert slurm.submitted == []
    go([run], slurm, pol, sd, deps, now=NOW + 500)
    assert len(slurm.submitted) == 1
    assert "--comment=mljw:r1:1:n" in slurm.submitted[0][2]


# ----------------------------------------------------------------- decide once


def test_no_redecision_when_unchanged(sd, deps, world):
    slurm = FindableSlurm()
    run = start_running(sd, slurm, world, deps)
    pol = ScriptedPolicy(decision(Action.OBSERVE))
    for i in range(3):
        go([run], slurm, pol, sd, deps, now=NOW + i)
    assert pol.calls == 1
    world.findings["1000"] = (S.finding("stall"),)
    slurm.set("1000", "RUNNING")
    go([run], slurm, pol, sd, deps, now=NOW + 10)
    assert pol.calls == 2  # key changed


def test_act_false_changes_nothing(sd, deps, world):
    slurm = FindableSlurm()
    run = start_running(sd, slurm, world, deps)
    pol = ScriptedPolicy(decision(Action.RETRY))
    go([run], slurm, pol, sd, deps, act=False)
    go([run], slurm, pol, sd, deps, act=False)
    assert pol.calls == 1 and len(slurm.submitted) == 1
    st = load_state(sd, "r1")
    assert st.attempts == [] and st.attempt == 1 and st.last_action == "retry(dry-run)"
    go([run], slurm, pol, sd, deps, act=True)  # act later: still decides once
    assert pol.calls == 2 and len(slurm.submitted) == 2


# ----------------------------------------------------------------- degraded


def test_degraded_no_heartbeat_no_actions(sd, deps, world):
    slurm = FindableSlurm()
    run = start_running(sd, slurm, world, deps)
    hb = os.path.join(sd, "heartbeat")
    assert os.path.exists(hb)
    os.remove(hb)
    slurm.unavailable = True
    pol = ScriptedPolicy(decision(Action.RETRY))
    rep = go([run], slurm, pol, sd, deps)
    assert rep.degraded and rep.exit_code == 1 and not os.path.exists(hb)
    assert pol.calls == 0 and len(slurm.submitted) == 1
    slurm.unavailable = False
    rep = go([run], slurm, pol, sd, deps)
    assert rep.exit_code == 0 and os.path.exists(hb)


def test_unknown_job_is_not_gone(sd, deps):
    slurm = FindableSlurm()
    st = load_state(sd, "r1")
    st.attempt, st.job_id = 1, "555"
    st.save()
    rep = go([make_run()], slurm, ScriptedPolicy(decision(Action.RETRY)), sd, deps)
    assert rep.degraded and slurm.submitted == []


# ----------------------------------------------------------------- retry, fixes, cancel


def test_retry_with_fix_persists_across_plain_retry(sd, deps, world):
    slurm = FindableSlurm()
    run = start_running(sd, slurm, world, deps)
    pol = ScriptedPolicy(
        decision(Action.RETRY_WITH_CHANGE, fix=Fix(FixKind.EXCLUDE_NODE, "gpua001")),
        decision(Action.RETRY),
    )
    go([run], slurm, pol, sd, deps)
    _, env, args = slurm.submitted[-1]
    assert "--exclude=gpua001" in args and env["EXCLUDE_NODES"] == "gpua001"
    slurm.set("1001", "FAILED")
    go([run], slurm, pol, sd, deps)
    assert "--exclude=gpua001" in slurm.submitted[-1][2]
    st = load_state(sd, "r1")
    assert st.attempt == 3 and [a.attempt for a in st.attempts] == [1, 2]
    assert st.attempts[0].action_taken is Action.RETRY_WITH_CHANGE
    assert st.attempts[0].fix == Fix(FixKind.EXCLUDE_NODE, "gpua001")


def test_fix_mappings(sd):
    run = make_run()
    env, args, notes = actions.build_submission(run, {
        "previous_checkpoint": "/c/ck_100.pt", "halve_batch": "32", "more_walltime": "90000",
        "more_memory": "48", "exclude_node": "a, b",
    })
    assert env["RESUME_FROM"] == "/c/ck_100.pt" and env["BATCH_SIZE"] == "32"
    assert "--time=1-01:00:00" in args and "--mem=48G" in args and "--exclude=a,b" in args and not notes
    assert actions.build_submission(run, {"halve_batch": "x"})[2]


def test_cancel_and_retry_two_phase(sd, deps, world):
    slurm = FindableSlurm()
    run = start_running(sd, slurm, world, deps, state="RUNNING")
    world.findings["1000"] = (S.finding("stall"),)
    pol = ScriptedPolicy(decision(Action.CANCEL_AND_RETRY))
    go([run], slurm, pol, sd, deps)
    assert slurm.cancelled == ["1000"] and len(slurm.submitted) == 1
    assert load_state(sd, "r1").retry_owed
    go([run], slurm, pol, sd, deps)  # still running: wait
    assert len(slurm.submitted) == 1 and pol.calls == 1
    slurm.set("1000", "CANCELLED")
    go([run], slurm, pol, sd, deps)
    assert len(slurm.submitted) == 2 and pol.calls == 1  # policy not asked again
    st = load_state(sd, "r1")
    assert st.attempt == 2 and st.retry_owed is None
    assert st.attempts[0].action_taken is Action.CANCEL_AND_RETRY
    kinds = [l["kind"] for l in audit_lines(sd)]
    assert "owed_retry" in kinds


# ----------------------------------------------------------------- priority and cap


def test_priority_order_and_cap(sd, deps, world):
    slurm = FindableSlurm()
    runs = [make_run("lo", 1), make_run("hi", 5), make_run("mid", 3)]
    pol = ScriptedPolicy(decision(Action.OBSERVE))
    go(runs, slurm, pol, sd, deps)  # initial submits: order by priority
    assert [a for _, _, args in slurm.submitted for a in args if a.startswith("--job-name")] == [
        "--job-name=mljw-hi-1", "--job-name=mljw-mid-1", "--job-name=mljw-lo-1"]
    ids = {r: load_state(sd, r).job_id for r in ("lo", "hi", "mid")}
    for j in ids.values():
        slurm.set(j, "FAILED")
    before = len(slurm.submitted)
    class RetryUnlessDone(ScriptedPolicy):
        def decide(self, inp):
            self.calls += 1
            return decision(Action.RETRY if inp.evidence.job.state == "FAILED" else Action.OBSERVE)

    pol = RetryUnlessDone()
    rep = go(runs, slurm, pol, sd, deps, max_submitted=2)
    new = [a for _, _, args in slurm.submitted[before:] for a in args if a.startswith("--job-name")]
    assert new == ["--job-name=mljw-hi-2", "--job-name=mljw-mid-2"]
    assert load_state(sd, "lo").retry_owed["reason"] == "deferred_cap"
    # cap frees up
    slurm.set(load_state(sd, "hi").job_id, "COMPLETED")
    go(runs, slurm, pol, sd, deps, max_submitted=2)
    names = [a for _, _, args in slurm.submitted for a in args if a.startswith("--job-name")]
    assert "--job-name=mljw-lo-2" in names
    assert pol.calls == 5  # 3 retries + mid pending + hi completed; lo owed retry never asked
    assert load_state(sd, 'lo').retry_owed is None


# ----------------------------------------------------------------- escalation


def test_escalation_report_and_exit(sd, deps, world):
    slurm = FindableSlurm()
    world.excerpts = (LogExcerpt("/x/1000.log", 10, 12, ("a", "ValueError: boom", "c")),)
    run = start_running(sd, slurm, world, deps)
    pol = ScriptedPolicy(decision(Action.ESCALATE, summary="same bug", citations=[Citation("/x/1000.log", 11)]))
    rep = go([run], slurm, pol, sd, deps)
    assert rep.exit_code == 2 and rep.escalated == ["r1"]
    md = open(os.path.join(sd, "r1.ESCALATED.md")).read()
    assert "same bug" in md and "/x/1000.log:11" in md and "ValueError: boom" in md
    assert load_state(sd, "r1").escalated
    rep = go([run], slurm, pol, sd, deps)  # nothing more happens
    assert rep.exit_code == 0 and pol.calls == 1 and len(slurm.submitted) == 1


# ----------------------------------------------------------------- verification


def mp(step, finite=True):
    return MetricPoint(step=step, loss=1.0 if finite else None, wall_time=NOW, finite=finite)


def retried(sd, deps, world):
    slurm = FindableSlurm()
    run = start_running(sd, slurm, world, deps)
    go([run], slurm, ScriptedPolicy(decision(Action.RETRY)), sd, deps)
    world.resume_step["1001"] = 100
    slurm.set("1001", "RUNNING")
    return slurm, run


def test_verification_success(sd, deps, world):
    slurm, run = retried(sd, deps, world)
    pol = ScriptedPolicy(decision(Action.OBSERVE))
    world.metrics = [mp(110)]
    go([run], slurm, pol, sd, deps)
    assert load_state(sd, "r1").verification["status"] == "pending"
    world.metrics = [mp(110), mp(155)]
    go([run], slurm, pol, sd, deps)
    st = load_state(sd, "r1")
    assert st.verification["status"] == "verified" and st.attempts[0].verified is True
    out = [l for l in audit_lines(sd) if l["kind"] == "outcome" and l["outcome"].get("type") == "verification"]
    assert out and out[0]["attempt"] == 1 and out[0]["outcome"]["verified"] is True


def test_verification_failure_when_attempt_ends(sd, deps, world):
    slurm, run = retried(sd, deps, world)
    world.metrics = [mp(110)]
    slurm.set("1001", "FAILED")
    go([run], slurm, ScriptedPolicy(decision(Action.OBSERVE)), sd, deps)
    st = load_state(sd, "r1")
    assert st.verification["status"] == "failed" and st.attempts[0].verified is False


# ----------------------------------------------------------------- audit hygiene, cli


def test_audit_never_holds_env_or_secrets(sd, deps, world, monkeypatch):
    monkeypatch.setenv("MY_SECRET_ENV", "hunter2-very-secret")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-abcdefghijklmnopqrstuvwxyz")
    world.excerpts = (LogExcerpt("/x/1000.log", 1, 3, (
        "export OPENAI_API_KEY=sk-abcdefghijklmnopqrstuvwxyz123456", "token: ghp_abcdefghijklmnopqrstuvwxyz0123", "ok")),)
    slurm = FindableSlurm()
    run = start_running(sd, slurm, world, deps)
    go([run], slurm, ScriptedPolicy(decision(Action.RETRY_WITH_CHANGE, fix=Fix(FixKind.HALVE_BATCH, "32"))), sd, deps)
    raw = open(audit.audit_path(sd, "r1")).read()
    for bad in ("hunter2", "sk-ant", "sk-abcdef", "ghp_abc"):
        assert bad not in raw
    assert "BATCH_SIZE" in raw and '"env"' not in raw
    ex = [l for l in audit_lines(sd) if l["kind"] == "outcome"]
    assert any(l["outcome"].get("env_keys") == ["BATCH_SIZE"] for l in ex)
    assert audit.scrub({"env": {"A": "b"}}) == {"env_keys": ["A"]}


def test_decision_line_schema(sd, deps, world):
    slurm = FindableSlurm()
    run = start_running(sd, slurm, world, deps)
    go([run], slurm, ScriptedPolicy(decision(Action.RETRY)), sd, deps)
    d = [l for l in audit_lines(sd) if l["kind"] == "decision"][0]
    assert set(d) >= {"ts", "run_id", "attempt", "policy_input", "decision", "rule_decision", "verdict", "executed", "outcome"}
    from mljobwatch.types import PolicyInput, from_jsonable
    inp = from_jsonable(PolicyInput, d["policy_input"])
    assert inp.run.run_id == "r1" and d["verdict"]["action"] == "retry"


def test_cli_status_and_pass(sd, deps, world, tmp_path, capsys):
    runs = tmp_path / "runs"
    runs.mkdir()
    (runs / "r1.yaml").write_text("run_id: r1\nsbatch_script: s.sh\nrun_dir: .\nmetrics_path: m\nmanifest_path: c\nlog_glob: l\n")
    slurm = FindableSlurm()
    pol = ScriptedPolicy(decision(Action.OBSERVE))
    argv = ["pass", "--runs", str(runs), "--state-dir", sd, "--act"]
    code = main(argv, slurm=slurm, deps=deps, policy_factory=lambda n, m: (pol, pol))
    assert code == 0 and len(slurm.submitted) == 1
    capsys.readouterr()
    assert main(["status", "--state-dir", sd]) == 0
    line = capsys.readouterr().out.strip()
    assert line.startswith("r1 attempt=1 job=1000") and "verified=-" in line and "escalated=no" in line
    assert "action=submit" in line


def test_verification_requires_passing_the_failed_attempts_step(sd, deps, world):
    slurm = FindableSlurm()
    run = start_running(sd, slurm, world, deps)
    world.last_step["1000"] = 250  # attempt 1 died at step 250
    go([run], slurm, ScriptedPolicy(decision(Action.RETRY)), sd, deps)
    world.resume_step["1001"] = 200
    slurm.set("1001", "RUNNING")
    pol = ScriptedPolicy(decision(Action.OBSERVE))
    world.metrics = [mp(210), mp(250)]  # resume+50 reached, but not past 250
    go([run], slurm, pol, sd, deps)
    assert load_state(sd, "r1").verification["status"] == "pending"
    slurm.set("1001", "FAILED")  # dies at the same step again
    go([run], slurm, pol, sd, deps)
    st = load_state(sd, "r1")
    assert st.verification["status"] == "failed" and st.attempts[0].verified is False


def test_verification_succeeds_once_past_the_failed_step(sd, deps, world):
    slurm = FindableSlurm()
    run = start_running(sd, slurm, world, deps)
    world.last_step["1000"] = 250
    go([run], slurm, ScriptedPolicy(decision(Action.RETRY)), sd, deps)
    world.resume_step["1001"] = 200
    slurm.set("1001", "RUNNING")
    world.metrics = [mp(210), mp(250), mp(260)]
    go([run], slurm, ScriptedPolicy(decision(Action.OBSERVE)), sd, deps)
    assert load_state(sd, "r1").verification["status"] == "verified"


# ----------------------------------------------------------------- cancel_and_retry with a fix


def test_cancel_and_retry_fix_reaches_the_owed_submission(sd, deps, world):
    slurm = FindableSlurm()
    run = start_running(sd, slurm, world, deps, state="RUNNING")
    world.findings["1000"] = (S.finding("nonfinite_loss"),)
    fix = Fix(FixKind.PREVIOUS_CHECKPOINT, "/c/ck_200.pt")
    pol = ScriptedPolicy(decision(Action.CANCEL_AND_RETRY, fix=fix))
    go([run], slurm, pol, sd, deps)
    assert slurm.cancelled == ["1000"] and len(slurm.submitted) == 1
    st = load_state(sd, "r1")
    assert st.retry_owed["fix"] == {"kind": "previous_checkpoint", "value": "/c/ck_200.pt"}
    assert st.fixes["previous_checkpoint"] == "/c/ck_200.pt"
    slurm.set("1000", "CANCELLED")
    go([run], slurm, pol, sd, deps)  # owed phase
    assert slurm.submitted[-1][1]["RESUME_FROM"] == "/c/ck_200.pt"
    st = load_state(sd, "r1")
    assert st.attempt == 2 and "previous_checkpoint" not in st.fixes  # one-shot
    assert st.attempts[0].fix == fix and st.attempts[0].action_taken is Action.CANCEL_AND_RETRY


def test_cancel_and_retry_fix_not_kept_when_cancel_refused(sd, deps, world):
    slurm = FindableSlurm()
    slurm.cancel_ok = False
    run = start_running(sd, slurm, world, deps, state="RUNNING")
    world.findings["1000"] = (S.finding("nonfinite_loss"),)
    fix = Fix(FixKind.PREVIOUS_CHECKPOINT, "/c/ck_200.pt")
    go([run], slurm, ScriptedPolicy(decision(Action.CANCEL_AND_RETRY, fix=fix)), sd, deps)
    assert "previous_checkpoint" not in load_state(sd, "r1").fixes


# ----------------------------------------------------------------- escalation cancels a live unhealthy job


def esc_run(sd, deps, world, finding, state="RUNNING", act=True):
    slurm = FindableSlurm()
    run = start_running(sd, slurm, world, deps, state=state)
    if finding:
        world.findings["1000"] = (S.critical(finding),)
    pol = ScriptedPolicy(decision(Action.ESCALATE, summary="bad"))
    rep = go([run], slurm, pol, sd, deps, act=act)
    return slurm, rep


def test_escalate_cancels_running_job_with_critical_finding(sd, deps, world):
    slurm, rep = esc_run(sd, deps, world, "nonfinite_loss")
    assert slurm.cancelled == ["1000"] and rep.escalated == ["r1"]
    st = load_state(sd, "r1")
    assert st.escalated and st.needs_attention == "escalated; job cancelled"
    assert "job cancelled" in rep.runs[0].note
    ex = [l for l in audit_lines(sd) if l["kind"] == "outcome" and l["outcome"].get("type") == "executed"][-1]
    assert ex["outcome"]["cancelled"] == "1000" and ex["outcome"]["cancel_accepted"] is True
    assert "job cancelled" in open(os.path.join(sd, "r1.ESCALATED.md")).read()
    from mljobwatch.cli import format_status
    assert "(job cancelled)" in format_status(st)


def test_escalate_observe_only_does_not_cancel(sd, deps, world):
    slurm, rep = esc_run(sd, deps, world, "stall", act=False)
    assert slurm.cancelled == []
    ex = [l for l in audit_lines(sd) if l["kind"] == "outcome" and l["outcome"].get("type") == "executed"][-1]
    assert ex["outcome"]["would"]["cancel"] == "1000"


def test_escalate_does_not_cancel_healthy_or_terminal_jobs(sd, deps, world):
    slurm, _ = esc_run(sd, deps, world, None)  # running, no finding
    assert slurm.cancelled == []
    assert load_state(sd, "r1").needs_attention is None


def test_escalate_terminal_job_not_cancelled(tmp_path, world):
    sd2 = str(tmp_path / "s2")
    deps2 = S.make_deps(world)
    slurm, _ = esc_run(sd2, deps2, world, "nonfinite_loss", state="FAILED")
    assert slurm.cancelled == []


def test_escalate_cancel_failure_is_recorded_not_fatal(sd, deps, world):
    slurm = FindableSlurm()
    run = start_running(sd, slurm, world, deps, state="RUNNING")
    world.findings["1000"] = (S.critical("nonfinite_loss"),)
    slurm.cancel_ok = False
    rep = go([run], slurm, ScriptedPolicy(decision(Action.ESCALATE)), sd, deps)
    st = load_state(sd, "r1")
    assert st.escalated and "may still be running" in st.needs_attention and not rep.errors
    # slurm unavailable at cancel time
    class Down(FindableSlurm):
        def cancel(self, job_id):
            raise S.SlurmUnavailable("down")
    s2 = Down()
    sdb = sd + "b"
    run2 = start_running(sdb, s2, world, deps, state="RUNNING")
    world.findings["1000"] = (S.critical("stall"),)
    rep = go([run2], s2, ScriptedPolicy(decision(Action.ESCALATE)), sdb, deps)
    st = load_state(sdb, "r1")
    assert st.escalated and "cancel failed" in st.needs_attention and not rep.errors


def test_failure_at_not_set_for_completed_job(sd, deps, world):
    slurm = FindableSlurm()
    run = start_running(sd, slurm, world, deps, state="COMPLETED")
    slurm.set("1000", "COMPLETED", end=555.0)
    go([run], slurm, ScriptedPolicy(decision(Action.OBSERVE)), sd, deps)
    assert load_state(sd, "r1").failure_at is None
    slurm.set("1000", "FAILED", end=777.0)
    go([run], slurm, ScriptedPolicy(decision(Action.OBSERVE)), sd, deps)
    assert load_state(sd, "r1").failure_at == 777.0
