"""LLM policy through the real runner, guard and evidence builder, with the scripted fake
client from tests/llm (no API call)."""

import pytest

from mljobwatch.llm.client import LLMResponse
from mljobwatch.llm.policy import LLMPolicy

from llm.test_llm import FakeClient, submit, tool

from .env import T0, TRACEBACK, Env


@pytest.fixture
def env(tmp_path):
    return Env(tmp_path)


def failed_with_long_log(env):
    env.tick(T0)
    env.manifest([10])
    lines = [f"step {i} loss 0.5" for i in range(60)] + TRACEBACK + ["done"]
    env.job("9000001", "RUNNING", start=T0 + 10)
    path = env.log("9000001", lines)
    env.metrics([(10, 0.5, T0 + 12), (12, 0.4, T0 + 13)])
    env.job("9000001", "FAILED", start=T0 + 10, end=T0 + 20, exit_code=1)
    return path


def llm(env, script):
    client = FakeClient(script)
    return LLMPolicy(client, env.rules), client


def test_llm_escalate_citing_a_line_it_read_with_a_tool(env):
    path = failed_with_long_log(env)
    ev_first = 2  # line 2 is well outside the first-failure window and the tail
    pol, client = llm(env, [
        tool("read_lines", file=path, start=1, end=5),
        submit(path, ev_first, action="escalate", failure_domain="workload",
               retry_outlook="cannot_recover", evidence_status="established"),
    ])
    rep = env.tick(T0 + 100, policy=pol)
    assert len(client.calls) == 2
    dec = [r for r in env.audit_lines() if r["kind"] == "decision"][-1]
    assert dec["decision"]["policy_name"] == "llm" and "fallback" not in dec["decision"]["meta"]
    assert dec["decision"]["meta"]["tool_read_ranges"][0]["start_line"] == 1
    assert dec["verdict"]["action"] == "escalate" and dec["verdict"]["overridden"] is False
    assert dec["verdict"]["original"]["diagnosis"]["citations"][0]["line"] == 2
    assert rep.escalated == ["e2e"] and env.executed() == ["submit", "escalate"]


def test_llm_ungrounded_escalate_is_downgraded_to_the_rule_retry(env):
    path = failed_with_long_log(env)
    pol, _ = llm(env, [
        tool("read_lines", file=path, start=1, end=5),
        # cites a line it never read and that no excerpt covers -> dropped by the policy
        submit(path, 30, action="escalate", failure_domain="workload",
               retry_outlook="cannot_recover", evidence_status="established"),
    ])
    env.tick(T0 + 100, policy=pol)
    dec = [r for r in env.audit_lines() if r["kind"] == "decision"][-1]
    assert dec["decision"]["meta"]["fallback"] == "no_valid_citations"
    assert dec["verdict"]["action"] == "retry"
    assert env.executed() == ["submit", "retry"]


def test_llm_retry_decision_is_executed(env):
    path = failed_with_long_log(env)
    first_failure_line = 62  # the Traceback line; inside the first-failure excerpt
    pol, _ = llm(env, [submit(path, first_failure_line, action="retry")])
    env.tick(T0 + 100, policy=pol)
    assert env.executed() == ["submit", "retry"] and len(env.slurm.submitted) == 2


def test_llm_api_error_falls_back_to_rules(env):
    failed_with_long_log(env)
    pol, _ = llm(env, [RuntimeError("api down")])
    env.tick(T0 + 100, policy=pol)
    dec = [r for r in env.audit_lines() if r["kind"] == "decision"][-1]
    assert dec["decision"]["meta"]["fallback"].startswith("api_error")
    assert env.executed() == ["submit", "retry"]


def test_fallbacks_are_reported_in_the_pass_report_and_cli(env, tmp_path, capsys):
    failed_with_long_log(env)
    pol, _ = llm(env, [RuntimeError("api down")])
    rep = env.tick(T0 + 100, policy=pol)
    assert len(rep.llm_fallbacks) == 1 and rep.llm_fallbacks[0].startswith("e2e: api_error:")
    assert rep.exit_code == 0
    from mljobwatch.cli import _print_report

    _print_report(rep, __import__("sys").stdout)
    out = capsys.readouterr().out
    assert out.count("warning: policy fell back to the rules: e2e: api_error") == 1
