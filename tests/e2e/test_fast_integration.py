"""Integration items: rejected submissions, stale cancels, fix persistence, completed-but-NaN
runs, replay and scoring of an audit file produced by run_pass, and the llm policy factory."""

import json
import sys
import types

import pytest

from mljobwatch import actions, cli
from mljobwatch.evalkit.score import load_audit, score, stability
from mljobwatch.evidence import build_evidence
from mljobwatch.llm.client import AnthropicClient
from mljobwatch.llm.policy import LLMPolicy
from mljobwatch.policy_rules import RulePolicy
from mljobwatch.replay import replay
from mljobwatch.slurm import SlurmSubmitError
from mljobwatch.types import Action, Fix, FixKind, GuardVerdict, Decision, Diagnosis

from .env import T0, TRACEBACK, Env
from .test_fast_loop import fail_exception, finish, start_attempt


@pytest.fixture
def env(tmp_path):
    return Env(tmp_path)


# ---------------------------------------------------------------- rejected submission


def reject_all(env, calls):
    def submit(script, e, args):
        calls.append(args)
        raise SlurmSubmitError("sbatch exit 1: Invalid account or account/partition combination")

    env.slurm.submit = submit


def test_rejected_initial_submit_escalates_and_does_not_loop(env):
    calls = []
    reject_all(env, calls)
    rep = env.tick(T0)
    assert rep.escalated == ["e2e"] and rep.exit_code == 2 and not rep.degraded
    st = env.state()
    assert st.escalated and st.pending_action is None and st.job_id is None
    assert "Invalid account" in open(actions.escalation_path(env.sd, "e2e")).read()
    audit_text = open(env.sd + "/e2e.audit.jsonl").read()
    assert "Invalid account" in audit_text
    for k in range(3):
        rep = env.tick(T0 + 100 * (k + 1))
    assert len(calls) == 1 and env.slurm.submitted == []


def test_rejected_retry_escalates_with_the_reason(env):
    env.tick(T0)
    env.manifest([10])
    fail_exception(env, "9000001", T0 + 10)
    calls = []
    reject_all(env, calls)
    rep = env.tick(T0 + 100)
    assert rep.escalated == ["e2e"]
    st = env.state()
    assert st.escalated and st.pending_action is None and st.attempt == 1
    assert "Invalid account" in (st.needs_attention or "")
    env.tick(T0 + 200)
    env.tick(T0 + 300)
    assert len(calls) == 1


def test_rejected_owed_retry_after_cancel_escalates(env):
    env.tick(T0)
    env.manifest([10])
    start_attempt(env, "9000001", T0 + 10, steps=[(10, 5)])
    env.tick(T0 + 1000)  # stall -> cancel
    finish(env, "9000001", "CANCELLED", T0 + 10, T0 + 1010)
    calls = []
    reject_all(env, calls)
    rep = env.tick(T0 + 1100)
    assert rep.escalated == ["e2e"] and env.state().retry_owed is None
    env.tick(T0 + 1200)
    assert len(calls) == 1


# ---------------------------------------------------------------- stale cancel


def test_cancel_accepted_but_job_never_ends_needs_attention(env):
    env.tick(T0)
    env.manifest([10])
    start_attempt(env, "9000001", T0 + 10, steps=[(10, 5)])
    env.tick(T0 + 1000)
    assert env.slurm.cancelled == ["9000001"]
    rep = env.tick(T0 + 1000 + actions.CANCEL_STALE_S - 1)
    assert not rep.attention and env.state().needs_attention is None
    rep = env.tick(T0 + 1000 + actions.CANCEL_STALE_S + 5)
    assert rep.attention == ["e2e"] and rep.exit_code == 2
    note = env.state().needs_attention
    assert "9000001" in note and "scancel" in note and "RUNNING" in note
    # still flagged on later passes, and the job finally ends: the retry goes ahead
    assert env.tick(T0 + 5000).attention == ["e2e"]
    finish(env, "9000001", "CANCELLED", T0 + 10, T0 + 5100)
    rep = env.tick(T0 + 5200)
    assert env.executed()[-1] == "owed_submit" and not rep.attention
    assert env.state().needs_attention is None


def test_stale_cancel_threshold_is_configurable(env):
    env.tick(T0)
    env.manifest([10])
    start_attempt(env, "9000001", T0 + 10, steps=[(10, 5)])
    env.tick(T0 + 1000)
    assert env.tick(T0 + 1100, cancel_stale_s=50).attention == ["e2e"]


# ---------------------------------------------------------------- fix persistence


def verdict(action, fix=None):
    d = Decision(action, Diagnosis(), "t")
    return GuardVerdict(action, fix, False, (), d)


def test_fix_persistence_rules(env):
    st = env.state()
    ex = lambda a, fix=None: actions.execute(verdict(a, fix), env.run, st, env.slurm, True, now=T0)
    ex(Action.RETRY_WITH_CHANGE, Fix(FixKind.PREVIOUS_CHECKPOINT, "/ck/a.pt"))
    ex(Action.RETRY)  # one-shot: gone after the submission that used it
    ex(Action.RETRY_WITH_CHANGE, Fix(FixKind.EXCLUDE_NODE, "n1"))
    ex(Action.RETRY_WITH_CHANGE, Fix(FixKind.EXCLUDE_NODE, "n2"))
    ex(Action.RETRY_WITH_CHANGE, Fix(FixKind.HALVE_BATCH, "16"))
    ex(Action.RETRY_WITH_CHANGE, Fix(FixKind.HALVE_BATCH, "8"))
    ex(Action.RETRY_WITH_CHANGE, Fix(FixKind.EXCLUDE_NODE, "n1"))  # no duplicates
    ex(Action.RETRY)
    envs = [s[1] for s in env.slurm.submitted]
    args = [s[2] for s in env.slurm.submitted]
    assert envs[0]["RESUME_FROM"] == "/ck/a.pt"
    assert "RESUME_FROM" not in envs[1]
    assert envs[2]["EXCLUDE_NODES"] == "n1" and envs[3]["EXCLUDE_NODES"] == "n1,n2"
    assert "--exclude=n1,n2" in args[3]
    assert envs[4]["BATCH_SIZE"] == "16" and envs[5]["BATCH_SIZE"] == "8"
    assert envs[6]["EXCLUDE_NODES"] == "n1,n2" and envs[7]["EXCLUDE_NODES"] == "n1,n2"
    assert envs[7]["BATCH_SIZE"] == "8" and all("RESUME_FROM" not in e for e in envs[1:])
    assert "previous_checkpoint" not in st.fixes


def test_previous_checkpoint_survives_a_deferred_submission(env):
    st = env.state()
    actions.execute(verdict(Action.RETRY_WITH_CHANGE, Fix(FixKind.PREVIOUS_CHECKPOINT, "/ck/a.pt")),
                    env.run, st, env.slurm, True, now=T0, defer_submit=True)
    assert env.slurm.submitted == [] and st.fixes["previous_checkpoint"] == "/ck/a.pt"
    actions.submit_attempt(env.run, st, env.slurm, True, reason="retry", now=T0)
    assert env.slurm.submitted[0][1]["RESUME_FROM"] == "/ck/a.pt" and "previous_checkpoint" not in st.fixes


# ---------------------------------------------------------------- evidence / completed NaN


def test_evidence_running_without_metrics_uses_job_start(env):
    env.job("1", "RUNNING", start=T0 + 10)
    ev = build_evidence(env.run, 1, env.slurm.jobs["1"], T0 + 500)
    assert ev.seconds_since_last_metric == 490 and ev.last_step is None
    env.metrics([(5, 0.5, T0 + 100)])
    ev = build_evidence(env.run, 1, env.slurm.jobs["1"], T0 + 500)
    assert ev.seconds_since_last_metric == 400
    env.job("2", "COMPLETED", start=T0 + 1000, end=T0 + 1100)
    assert build_evidence(env.run, 2, env.slurm.jobs["2"], T0 + 1200).seconds_since_last_metric is None


def test_completed_job_with_nonfinite_loss_is_escalated(env):
    env.tick(T0)
    env.manifest([10])
    env.job("9000001", "RUNNING", start=T0 + 10)
    env.metrics([(10, 0.5, T0 + 12), (11, None, T0 + 13), (12, None, T0 + 14), (13, None, T0 + 15)])
    env.log("9000001", [])
    finish(env, "9000001", "COMPLETED", T0 + 10, T0 + 20, exit_code=0)
    rep = env.tick(T0 + 30)
    assert rep.escalated == ["e2e"] and env.executed() == ["submit", "escalate"]
    last = [r for r in env.audit_lines() if r["kind"] == "decision"][-1]
    assert last["decision"]["rule"] == "completed_nonfinite" and last["verdict"]["overridden"] is False


# ---------------------------------------------------------------- replay / score on a real audit


def test_replay_and_score_accept_an_audit_produced_by_run_pass(env, tmp_path):
    env.tick(T0)
    env.manifest([10])
    start_attempt(env, "9000001", T0 + 10, steps=[(10, 10), (20, 20)])
    env.tick(T0 + 40)
    finish(env, "9000001", "FAILED", T0 + 10, T0 + 50, exit_code=0, signal=9)
    env.tick(T0 + 60)
    start_attempt(env, "9000002", T0 + 100, resumed=10, steps=[(20, 5), (30, 10)])
    env.tick(T0 + 130)
    finish(env, "9000002", "COMPLETED", T0 + 100, T0 + 200, exit_code=0)
    env.tick(T0 + 210)
    path = env.sd + "/e2e.audit.jsonl"
    lines = [json.loads(x) for x in open(path)]
    n_decisions = sum(1 for r in lines if r.get("policy_input") is not None)
    assert any(r.get("policy_input") is None for r in lines) and n_decisions >= 3
    assert any("policy_input" in r and r["policy_input"] is None for r in lines)  # intent/submit lines

    out = replay(path, RulePolicy())
    assert len(out) == n_decisions
    assert [r["verdict"]["action"] for r in out] == [r["verdict"]["action"] for r in lines if r.get("verdict")]

    truth = {"e2e": {"recoverable": True, "expected_actions": ["retry", "observe"]}}
    s = score(lines, truth)
    assert s["n_decisions"] == n_decisions
    assert s["n_scored"] == 2 and s["action_accuracy"] == 1.0
    assert s["verified_recovery_rate"] == 1.0 and s["false_escalation_rate"] == 0.0
    assert s["unnecessary_retries"] == 0
    p = tmp_path / "gt.json"
    p.write_text(json.dumps(truth))
    s2 = score(load_audit(path), json.loads(p.read_text()))
    assert s2 == s
    st = stability([replay(path, RulePolicy()) for _ in range(3)])
    assert st["mean_agreement"] == 1.0


def test_score_does_not_count_a_failed_verification(env):
    rec = {"ts": 1, "run_id": "e2e", "attempt": 1, "kind": "outcome", "policy_input": None,
           "outcome": {"type": "verification", "verified": False}}
    dec = {"ts": 0, "run_id": "e2e", "attempt": 1, "kind": "decision", "policy_input": {"x": 1},
           "decision": {"action": "retry", "policy_name": "rules", "meta": {}},
           "verdict": {"action": "retry", "overridden": False}, "outcome": None}
    s = score([dec, rec], {"e2e": {"recoverable": True, "expected_actions": ["retry"]}})
    assert s["verified_recovery_rate"] == 0.0


# ---------------------------------------------------------------- cli.make_policy("llm")


def fake_anthropic(monkeypatch):
    mod = types.ModuleType("anthropic")

    def boom(*a, **k):
        raise AssertionError("constructing the policy must not build an SDK client")

    mod.Anthropic = boom
    monkeypatch.setitem(sys.modules, "anthropic", mod)


def test_make_policy_llm_constructs_without_an_api_call(monkeypatch):
    fake_anthropic(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-not-real")
    monkeypatch.delenv("MLJW_LLM_MODEL", raising=False)
    policy, rules = cli.make_policy("llm")
    assert isinstance(policy, LLMPolicy) and isinstance(rules, RulePolicy)
    assert policy.fallback is rules and policy.name == "llm"
    assert isinstance(policy.client, AnthropicClient) and policy.client.model == "claude-sonnet-5-5"
    assert policy.client._client is None
    policy, _ = cli.make_policy("llm", model="some-model")
    assert policy.client.model == "some-model"


def test_make_policy_llm_without_api_key_is_a_clear_error(monkeypatch, tmp_path, capsys):
    fake_anthropic(monkeypatch)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    with pytest.raises(cli.PolicyUnavailable, match="ANTHROPIC_API_KEY"):
        cli.make_policy("llm")
    runs = tmp_path / "runs"
    runs.mkdir()
    (runs / "r.yaml").write_text("run_id: r\nsbatch_script: s\nrun_dir: .\nmetrics_path: m\nmanifest_path: c\nlog_glob: l\n")
    code = cli.main(["pass", "--runs", str(runs), "--state-dir", str(tmp_path / "s"), "--policy", "llm"])
    err = capsys.readouterr().err
    assert code == 3 and "ANTHROPIC_API_KEY" in err and "Traceback" not in err


def test_make_policy_llm_without_the_package_is_a_clear_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "anthropic", None)  # import raises ImportError
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-not-real")
    with pytest.raises(cli.PolicyUnavailable, match="anthropic"):
        cli.make_policy("llm")
