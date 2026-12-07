"""OpenAI-compatible provider: message mapping, tool-call parsing, and the same policy loop
(grounding, fallback, token logging) as the Anthropic client. No network."""

import json
import sys
import types
from types import SimpleNamespace as NS

import pytest

from mljobwatch import cli
from mljobwatch.llm.client import LLMUnavailable, ToolCall, make_client, resolve_provider
from mljobwatch.llm.openai_client import OpenAICompatClient
from mljobwatch.llm.policy import LLMPolicy
from mljobwatch.types import Action

from .conftest import StubFallback
from .test_llm import Clock


def completion(content=None, calls=(), prompt=7, completion_tokens=3, finish="tool_calls"):
    tc = [NS(id=c[0], type="function", function=NS(name=c[1], arguments=c[2])) for c in calls]
    msg = NS(content=content, tool_calls=tc or None)
    return NS(choices=[NS(message=msg, finish_reason=finish)], model="served-model",
              usage=NS(prompt_tokens=prompt, completion_tokens=completion_tokens))


class FakeSDK:
    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kw):
        self.requests.append(kw)
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def submit_args(file, line, **over):
    a = {"action": "retry", "fix": None, "failure_domain": "workload", "retry_outlook": "may_recover",
         "evidence_status": "supported", "summary": "s", "citations": [{"file": file, "line": line}]}
    a.update(over)
    return json.dumps(a)


def test_tool_loop_grounding_and_tokens(inp):
    f = inp.evidence.excerpts[0].file
    sdk = FakeSDK([
        completion(calls=[("c1", "read_lines", json.dumps({"file": f, "start": 75, "end": 80}))]),
        completion(calls=[("c2", "submit_decision", submit_args(f, 77, action="escalate"))]),
    ])
    client = OpenAICompatClient(model="m", sdk_client=sdk)
    d = LLMPolicy(client, StubFallback(), clock=Clock()).decide(inp)
    assert d.action is Action.ESCALATE and "fallback" not in d.meta
    assert d.meta["input_tokens"] == 14 and d.meta["output_tokens"] == 6 and d.meta["model"] == "served-model"
    second = sdk.requests[1]["messages"]
    assert second[0]["role"] == "system"
    assert second[2]["role"] == "assistant" and second[2]["tool_calls"][0]["function"]["name"] == "read_lines"
    assert second[3] == {"role": "tool", "tool_call_id": "c1", "content": second[3]["content"]}
    assert second[3]["content"].startswith("75: ")
    tools = sdk.requests[0]["tools"]
    assert tools[0]["type"] == "function" and {"name", "description", "parameters"} <= set(tools[0]["function"])
    assert sdk.requests[0]["tool_choice"] == "auto" and sdk.requests[0]["model"] == "m"


def test_ungrounded_and_malformed_answers_fall_back(inp):
    f = inp.evidence.excerpts[0].file
    bad_cite = FakeSDK([completion(calls=[("c", "submit_decision", submit_args(f, 3))])])
    d = LLMPolicy(OpenAICompatClient("m", sdk_client=bad_cite), StubFallback(), clock=Clock()).decide(inp)
    assert d.meta["fallback"] == "no_valid_citations" and d.rule == "stub_rule"
    garbage = FakeSDK([completion(calls=[("c", "submit_decision", "{not json")])])
    d = LLMPolicy(OpenAICompatClient("m", sdk_client=garbage), StubFallback(), clock=Clock()).decide(inp)
    assert d.meta["fallback"].startswith("malformed")
    text_only = FakeSDK([completion(content="I would retry", finish="stop")])
    d = LLMPolicy(OpenAICompatClient("m", sdk_client=text_only), StubFallback(), clock=Clock()).decide(inp)
    assert d.meta["fallback"] == "no_submit"
    down = FakeSDK([ConnectionError("refused")])
    d = LLMPolicy(OpenAICompatClient("m", sdk_client=down), StubFallback(), clock=Clock()).decide(inp)
    assert d.meta["fallback"] == "api_error:ConnectionError"


def test_timeout_is_passed_per_request(inp):
    f = inp.evidence.excerpts[0].file
    sdk = FakeSDK([completion(calls=[("c", "submit_decision", submit_args(f, 50))])])
    LLMPolicy(OpenAICompatClient("m", sdk_client=sdk), StubFallback(), timeout_s=30, clock=Clock()).decide(inp)
    assert sdk.requests[0]["timeout"] == 30


def test_error_results_are_marked():
    msgs = OpenAICompatClient._to_api_messages("sys", [
        {"role": "user", "content": "u"},
        {"role": "assistant", "text": "", "tool_calls": [ToolCall("a", "grep_log", {"file": "x"})]},
        {"role": "tool", "results": [{"id": "a", "content": "refused", "is_error": True}]},
    ])
    assert msgs[2]["content"] is None and msgs[3]["content"] == "error: refused"


def test_parses_real_sdk_types():
    openai = pytest.importorskip("openai")
    from openai.types.chat import ChatCompletion

    resp = ChatCompletion.model_validate({
        "id": "x", "object": "chat.completion", "created": 0, "model": "served",
        "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": None,
            "tool_calls": [{"id": "t1", "type": "function",
                            "function": {"name": "metrics_tail", "arguments": "{\"n\": 5}"}}]}}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 2, "total_tokens": 13}})
    sdk = NS(chat=NS(completions=NS(create=lambda **kw: resp)))
    r = OpenAICompatClient("m", sdk_client=sdk).complete("s", [{"role": "user", "content": "u"}], [])
    assert r.tool_calls == (ToolCall("t1", "metrics_tail", {"n": 5}),)
    assert (r.input_tokens, r.output_tokens, r.model, r.stop_reason) == (11, 2, "served", "tool_calls")


def test_provider_selection_and_clear_errors(monkeypatch):
    monkeypatch.delenv("MLJW_LLM_PROVIDER", raising=False)
    assert resolve_provider() == "anthropic"
    monkeypatch.setenv("MLJW_LLM_PROVIDER", "openai")
    assert resolve_provider() == "openai"
    with pytest.raises(LLMUnavailable):
        resolve_provider("bogus")
    monkeypatch.setitem(sys.modules, "openai", types.ModuleType("openai"))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(LLMUnavailable, match="OPENAI_API_KEY"):
        make_client("openai", "m")
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.delenv("MLJW_LLM_MODEL", raising=False)
    with pytest.raises(LLMUnavailable, match="--model"):
        make_client("openai")
    c = make_client("openai", "accounts/fireworks/models/x")
    assert isinstance(c, OpenAICompatClient) and c.model == "accounts/fireworks/models/x"
    monkeypatch.setitem(sys.modules, "openai", None)
    with pytest.raises(cli.PolicyUnavailable, match="openai"):
        cli.make_policy("llm", "m", "openai")


def test_cli_passes_provider_to_the_factory(tmp_path):
    seen = []

    def factory(name, model, provider=None):
        seen.append((name, model, provider))
        from mljobwatch.policy_rules import RulePolicy
        r = RulePolicy()
        return r, r

    runs = tmp_path / "runs"
    runs.mkdir()
    from mljobwatch.slurm import FakeSlurm

    cli.main(["pass", "--runs", str(runs), "--state-dir", str(tmp_path / "s"), "--policy", "llm",
              "--provider", "openai", "--model", "m"], slurm=FakeSlurm(), policy_factory=factory)
    cli.main(["pass", "--runs", str(runs), "--state-dir", str(tmp_path / "s")], slurm=FakeSlurm(),
             policy_factory=lambda n, m: factory(n, m))
    assert seen == [("llm", "m", "openai"), ("rules", None, None)]


def test_keeps_hidden_reasoning_of_a_cut_off_reply():
    """DeepSeek on Fireworks returns its reasoning as `reasoning_content`, an extra field the SDK
    keeps in model_extra. A reply cut off at max_tokens has only that, and the client must keep it."""
    openai = pytest.importorskip("openai")
    from openai.types.chat import ChatCompletion

    resp = ChatCompletion.model_validate({
        "id": "x", "object": "chat.completion", "created": 0, "model": "served",
        "choices": [{"index": 0, "finish_reason": "length", "message": {
            "role": "assistant", "content": None, "reasoning_content": "the shard index is off by one"}}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 32768, "total_tokens": 32779}})
    sdk = NS(chat=NS(completions=NS(create=lambda **kw: resp)))
    r = OpenAICompatClient("m", sdk_client=sdk).complete("s", [{"role": "user", "content": "u"}], [])
    assert (r.stop_reason, r.text, r.tool_calls) == ("length", "", ())
    assert r.reasoning == "the shard index is off by one"
    # plain attribute form too (other servers / SDK versions)
    sdk2 = FakeSDK([completion(finish="length")])
    sdk2.replies[0].choices[0].message.reasoning = "thinking"
    assert OpenAICompatClient("m", sdk_client=sdk2).complete("s", [], []).reasoning == "thinking"
