"""Incident grouping (45 s window), decision rate limits, and the LLM hourly cap, through the
real runner with FakeSlurm."""

import json
import os

from mljobwatch import incidents
from mljobwatch.policy_rules import RulePolicy
from mljobwatch.sources.base import Alert
from mljobwatch.types import JobPhase, NodeInfo, Severity

from e2e.env import T0, Env
from e2e.test_fast_loop import start_attempt


def heartbeat(env, job, t, host="nodea001"):
    d = os.path.join(env.run_dir, "heartbeat")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, f"{job}.rank0.json"), "w") as f:
        json.dump({"rank": 0, "host": host, "pid": 4242, "step": 10, "time": t}, f)


def lines(env, kind):
    return [r for r in env.audit_lines() if r["kind"] == kind]


def test_node_failure_cascade_is_one_incident_and_one_decision(tmp_path):
    env = Env(tmp_path, debounce_s=45, decision_window_s=45, stall_seconds=400, heartbeat_stale_s=60,
              heartbeat_glob=os.path.join(str(tmp_path / "run"), "heartbeat", "{job_id}.rank*.json"))
    env.tick(T0)
    env.manifest([10])
    start_attempt(env, "9000001", T0 + 10, steps=[(10, 5)], nodes=("nodea001",))
    heartbeat(env, "9000001", T0 + 15)
    env.tick(T0 + 30)  # healthy and running
    before = len(lines(env, "decision"))

    t0 = T0 + 400
    env.tick(t0)  # the process stops: heartbeat stale; metrics not yet past the stall limit
    env.tick(t0 + 20)  # logs stall
    env.slurm.node_infos = {"nodea001": NodeInfo("nodea001", "down*", "Not responding")}
    env.job("9000001", "NODE_FAIL", start=T0 + 10, end=t0 + 38, nodes=("nodea001",))
    env.tick(t0 + 40)  # Slurm reports NODE_FAIL

    alerts = lines(env, "alert")
    assert [a["alert"]["name"] for a in alerts] == ["heartbeat_stale", "metrics_stalled", "job_failed", "node_unhealthy"]
    assert len({a["incident"] for a in alerts}) == 1
    decisions = lines(env, "decision")[before:]
    assert len(decisions) == 1
    d = decisions[0]
    assert d["ts"] == t0 + 40 and d["incident"]["n_alerts"] == 4
    assert d["verdict"]["action"] == "retry"
    snap = d["policy_input"]["snapshot"]
    assert snap["sources"]["resources"]["data"]["nodes"]["nodea001"]["unhealthy"] is True


def test_running_incident_decides_after_the_window(tmp_path):
    env = Env(tmp_path, debounce_s=45, decision_window_s=45, stall_seconds=300)
    env.tick(T0)
    env.manifest([10])
    start_attempt(env, "9000001", T0 + 10, steps=[(10, 5)])
    env.tick(T0 + 30)
    rep = env.tick(T0 + 400)  # stall: incident opens, decision waits
    assert env.slurm.cancelled == []
    assert "grouping alerts" in rep.runs[0].note
    env.tick(T0 + 430)
    assert env.slurm.cancelled == []
    env.tick(T0 + 446)  # 46 s after the first alert
    assert env.slurm.cancelled == ["9000001"]


def test_rate_limit_and_gate_are_pure():
    class R:
        debounce_s, decision_window_s = 45, 45

    a = Alert("training", "r", "1", 0.0, "metrics_stalled", Severity.CRITICAL, "x")
    inc, seq, new = incidents.update(None, 0, [a], 1, 100.0, 45)
    assert seq == 1 and [x.name for x in new] == ["metrics_stalled"]
    assert incidents.defer_reason(inc, JobPhase.RUNNING, 120.0, R, None).startswith("incident")
    assert incidents.defer_reason(inc, JobPhase.TERMINAL, 120.0, R, None) is None
    assert incidents.defer_reason(inc, JobPhase.RUNNING, 146.0, R, None) is None
    inc2, _, new2 = incidents.update(inc, seq, [a], 1, 130.0, 45)
    assert new2 == [] and inc2["id"] == inc["id"]
    decided = incidents.mark_decided(inc2, 150.0)
    assert incidents.defer_reason(decided, JobPhase.RUNNING, 160.0, R, 150.0).startswith("rate limit")
    assert incidents.defer_reason(decided, JobPhase.RUNNING, 196.0, R, 150.0) is None
    # quiet for the window: closes; a new alert opens a new incident
    assert incidents.update(decided, seq, [], 1, 200.0, 45)[0] is None
    assert incidents.update(None, seq, [a], 1, 300.0, 45)[0]["id"] == "1.2"
    ok, recent = incidents.llm_budget([0.0, 3000.0, 3500.0], 3700.0, 2)
    assert recent == [3000.0, 3500.0] and ok is False


class CountingLLM:
    """Named "llm" so the runner applies the hourly cap; decides like the rules."""

    name = "llm"

    def __init__(self):
        self.calls = 0
        self.rules = RulePolicy()

    def decide(self, inp):
        self.calls += 1
        return self.rules.decide(inp)


def test_llm_hourly_cap_falls_back_to_rules(tmp_path):
    env = Env(tmp_path, llm_calls_per_hour=1)
    pol = CountingLLM()
    env.tick(T0, policy=pol)
    env.manifest([10])
    start_attempt(env, "9000001", T0 + 10, steps=[(10, 5)])
    env.tick(T0 + 30, policy=pol)  # decision 1: LLM called
    env.job("9000001", "COMPLETED", start=T0 + 10, end=T0 + 50)
    env.tick(T0 + 60, policy=pol)  # decision 2: over the cap
    dec = lines(env, "decision")
    assert pol.calls == 1
    assert dec[-1]["decision"]["meta"]["fallback"] == "rate_limited"
    assert dec[-1]["decision"]["policy_name"] == "llm"


def test_external_alert_and_event_driven_pass_for_one_run(tmp_path):
    from mljobwatch import cli

    env = Env(tmp_path)
    env.tick(T0)
    env.manifest([10])
    start_attempt(env, "9000001", T0 + 10, steps=[(10, 5)])
    env.tick(T0 + 30)
    n = len(lines(env, "decision"))
    assert cli.main(["alert", "e2e", "--state-dir", env.sd, "--source", "resources", "--name", "node_unhealthy",
                     "--detail", "drained by admin"]) == 0
    rep = env.tick(T0 + 40, only=["e2e", "other"])
    alerts = lines(env, "alert")
    assert alerts[-1]["alert"]["name"] == "node_unhealthy" and alerts[-1]["alert"]["origin"] == "external"
    assert len(lines(env, "decision")) == n + 1  # the alert forced a decision; the job state did not change
    assert os.listdir(os.path.join(env.sd, "alerts.d")) == []
    assert [r.run_id for r in rep.runs] == ["e2e"]
    assert env.tick(T0 + 50, only=["other"]).runs == []


def test_bad_external_alert_is_rejected(tmp_path):
    import pytest

    from mljobwatch.sources.external import BadAlert, post_alert

    with pytest.raises(BadAlert):
        post_alert(str(tmp_path), "r", "bogus", "x")
    with pytest.raises(BadAlert):
        post_alert(str(tmp_path), "r", "storage", "Has Spaces")


def test_storage_write_error_in_logs_raises_alert(tmp_path):
    env = Env(tmp_path)
    env.tick(T0)
    env.manifest([10])
    start_attempt(env, "9000001", T0 + 10, steps=[(10, 5)],
                  lines=["Traceback (most recent call last):", '  File "t.py", line 1, in save',
                         "OSError: [Errno 28] No space left on device"])
    env.job("9000001", "FAILED", start=T0 + 10, end=T0 + 20, exit_code=1)
    env.tick(T0 + 30)
    assert "storage_write_error" in [a["alert"]["name"] for a in lines(env, "alert")]
