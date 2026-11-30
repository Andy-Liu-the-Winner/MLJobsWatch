import json

import pytest

from mljobwatch.llm.client import AnthropicClient, LLMResponse, ToolCall
from mljobwatch.llm.policy import LLMPolicy
from mljobwatch.llm.prompt import render_input
from mljobwatch.llm.tools import LogTools
from mljobwatch.types import Action, FixKind

from .conftest import StubFallback


class FakeClient:
    model = "fake-model"

    def __init__(self, script, clock=None, tick=0.0):
        self.script = list(script)
        self.calls = []
        self.clock, self.tick = clock, tick

    def complete(self, system, messages, tools, timeout_s=None):
        self.calls.append((system, list(messages), [t["name"] for t in tools]))
        if self.clock:
            self.clock.t += self.tick
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class Clock:
    t = 0.0

    def __call__(self):
        return self.t


def submit(file, line, **over):
    args = {
        "action": "retry", "fix": None, "failure_domain": "workload", "retry_outlook": "may_recover",
        "evidence_status": "supported", "summary": "s", "citations": [{"file": file, "line": line}],
    }
    args.update(over)
    return LLMResponse(tool_calls=(ToolCall("s1", "submit_decision", args),), input_tokens=10, output_tokens=5)


def tool(name, **args):
    return LLMResponse(tool_calls=(ToolCall("t1", name, args),), input_tokens=3, output_tokens=2)


def fname(inp):
    return inp.evidence.excerpts[0].file


def pol(client, **kw):
    return LLMPolicy(client, StubFallback(), clock=kw.pop("clock", Clock()), **kw)


def test_happy_path(inp):
    c = FakeClient([submit(fname(inp), 50, action="retry_with_change",
                           fix={"kind": "exclude_node", "value": "gpua001"})])
    d = pol(c).decide(inp)
    assert d.policy_name == "llm" and d.action is Action.RETRY_WITH_CHANGE
    assert d.fix.kind is FixKind.EXCLUDE_NODE and d.fix.value == "gpua001"
    assert d.diagnosis.citations[0].line == 50
    assert "fallback" not in d.meta
    assert d.meta["input_tokens"] == 10 and d.meta["model"] == "fake-model"
    assert d.meta["tool_read_ranges"] == [] and len(d.meta["prompt_hash"]) == 16
    assert "latency_s" in d.meta and d.meta["tool_calls"] == 0


def test_tool_use_extends_citable_set(inp):
    f = fname(inp)
    # line 80 is not in the excerpt (40-60); read it via tool first
    c = FakeClient([tool("read_lines", file=f, start=75, end=85), submit(f, 80)])
    d = pol(c).decide(inp)
    assert "fallback" not in d.meta and d.meta["tool_calls"] == 1
    assert d.meta["tool_read_ranges"] == [{"file": f, "start_line": 75, "end_line": 85}]
    # tool result was fed back to the model
    last = c.calls[1][1][-1]
    assert last["role"] == "tool" and "80: line 80" in last["results"][0]["content"]


def test_ungrounded_citation_falls_back(inp):
    d = pol(FakeClient([submit(fname(inp), 80)])).decide(inp)
    assert d.policy_name == "llm" and d.rule == "stub_rule"
    assert d.meta["fallback"] == "no_valid_citations"


def test_partially_grounded_keeps_valid_only(inp):
    c = FakeClient([submit(fname(inp), 50, citations=[
        {"file": fname(inp), "line": 50}, {"file": fname(inp), "line": 99}, {"file": "nope", "line": 1}])])
    d = pol(c).decide(inp)
    assert [x.line for x in d.diagnosis.citations] == [50]


@pytest.mark.parametrize("over", [
    {"action": "explode"}, {"failure_domain": "x"}, {"fix": {"kind": "nuke", "value": "1"}},
    {"citations": "oops"}, {"summary": None},
])
def test_malformed_answer(inp, over):
    d = pol(FakeClient([submit(fname(inp), 50, **over)])).decide(inp)
    assert d.policy_name == "llm" and d.meta["fallback"].startswith("malformed")


def test_missing_field_and_plain_text(inp):
    bad = LLMResponse(tool_calls=(ToolCall("s", "submit_decision", {"action": "retry"}),))
    assert pol(FakeClient([bad])).decide(inp).meta["fallback"].startswith("malformed")
    assert pol(FakeClient([LLMResponse(text="I think retry")])).decide(inp).meta["fallback"] == "no_submit"


def test_api_error_falls_back(inp):
    d = pol(FakeClient([RuntimeError("secret-key-xyz")])).decide(inp)
    assert d.meta["fallback"] == "api_error:RuntimeError"
    assert "secret" not in json.dumps(d.meta)


def test_timeout_with_injected_clock(inp):
    clk = Clock()
    c = FakeClient([tool("metrics_tail", n=2), submit(fname(inp), 50)], clock=clk, tick=100.0)
    d = LLMPolicy(c, StubFallback(), timeout_s=120, clock=clk).decide(inp)
    assert d.meta["fallback"] == "timeout" and d.policy_name == "llm"


def test_tool_budget_then_submit_only(inp):
    f = fname(inp)
    c = FakeClient([tool("metrics_tail", n=1), tool("metrics_tail", n=1), submit(f, 50)])
    d = pol(c, max_tool_calls=2).decide(inp)
    assert "fallback" not in d.meta
    assert c.calls[2][2] == ["submit_decision"]  # budget spent: only submit offered


def test_tool_budget_never_submits(inp):
    c = FakeClient([tool("metrics_tail", n=1)] * 10)
    d = pol(c, max_tool_calls=1).decide(inp)
    assert d.meta["fallback"] in ("tool_budget", "no_submit")


def test_path_traversal_refused(inp, logdir):
    t = LogTools(inp.run, inp.evidence)
    for bad in ["../secret.txt", str(logdir / "secret.txt"), "/etc/passwd", "", None,
                str(logdir / "logs" / ".." / "secret.txt")]:
        text, err = t.execute("read_lines", {"file": bad, "start": 1, "end": 3})
        assert err and "refused" in text
        text, err = t.execute("grep_log", {"file": bad, "pattern": "top"})
        assert err
    assert t.read_ranges == []


def test_symlink_escape_refused(inp, logdir):
    (logdir / "logs" / "link.log").symlink_to(logdir / "secret.txt")
    t = LogTools(inp.run, inp.evidence)
    # glob picks up the link only if it matches log_glob; it does not (no job id / rank)
    text, err = t.execute("read_lines", {"file": "link.log", "start": 1, "end": 1})
    assert err


def test_tools_bounded_and_work(inp, logdir):
    t = LogTools(inp.run, inp.evidence)
    f = "123.rank0.log"
    text, err = t.execute("grep_log", {"file": f, "pattern": "boom"})
    assert not err and text.startswith("50: RuntimeError")
    text, _ = t.execute("grep_log", {"file": f, "pattern": "line", "max_matches": 10000})
    assert len(text.splitlines()) == 50
    text, _ = t.execute("read_lines", {"file": f, "start": 1, "end": 1000})
    assert len(text.splitlines()) == 100
    text, _ = t.execute("read_lines", {"file": f, "start": 1, "end": 5})
    assert len(text.splitlines()) == 5
    assert t.execute("grep_log", {"file": f, "pattern": "("})[1]
    text, err = t.execute("metrics_tail", {"n": 1})
    assert not err and '"step": 2' in text
    assert t.execute("nope", {})[1]
    assert t.execute("read_lines", {"file": f, "start": "a", "end": 2})[1]


def test_prompt_content(inp):
    s = render_input(inp).replace(fname(inp), "F")
    assert "exclude_node" in s and "Permitted fixes" in s 
    assert "F:45| x45" in s
    for word in ("inject", "fault", "expected answer"):
        assert word not in s.lower().replace("excerpts", "")


def test_anthropic_client_lazy_and_model(monkeypatch):
    import sys
    sys.modules.pop("anthropic", None)
    monkeypatch.delenv("MLJW_LLM_MODEL", raising=False)
    assert AnthropicClient().model == "claude-sonnet-5-5"
    monkeypatch.setenv("MLJW_LLM_MODEL", "env-model")
    assert AnthropicClient().model == "env-model"
    assert AnthropicClient(model="arg-model").model == "arg-model"
    assert "anthropic" not in sys.modules


def test_anthropic_client_message_shapes():
    class B:
        def __init__(self, **kw):
            self.__dict__.update(kw)

        def model_dump(self, **_):
            return {k: v for k, v in self.__dict__.items()}

    captured = {}

    class Msgs:
        def create(self, **kw):
            captured.update(kw)
            return B(content=[B(type="text", text="hi"), B(type="tool_use", id="u1", name="x", input={"a": 1})],
                     usage=B(input_tokens=7, output_tokens=3), model="m", stop_reason="tool_use")

    class SDK:
        messages = Msgs()

    c = AnthropicClient(sdk_client=SDK())
    r = c.complete("sys", [{"role": "user", "content": "q"},
                           {"role": "tool", "results": [{"id": "u0", "content": "ok", "is_error": True}]}],
                   [{"name": "x", "description": "d", "input_schema": {"type": "object"}}], timeout_s=5)
    assert r.tool_calls[0].input == {"a": 1} and r.input_tokens == 7 and r.text == "hi"
    assert captured["tool_choice"] == {"type": "auto"} and captured["timeout"] == 5.0
    assert captured["messages"][1]["content"][0]["is_error"] is True


# --------------------------------------------------------------------------- evaluation: no fallback


def test_no_fallback_api_error_is_explicit_observe(inp):
    d = pol(FakeClient([RuntimeError("boom")]), no_fallback=True).decide(inp)
    assert d.action is Action.OBSERVE and d.rule == "llm_failure"
    assert d.meta["llm_failure"].startswith("api_error") and "fallback" not in d.meta


def test_no_fallback_ungrounded_is_explicit_failure(inp):
    d = pol(FakeClient([submit(fname(inp), 80)]), no_fallback=True).decide(inp)
    assert d.action is Action.OBSERVE and d.meta["llm_failure"] == "no_valid_citations"


def test_repair_turn_fixes_an_ungrounded_citation(inp):
    c = FakeClient([submit(fname(inp), 80), submit(fname(inp), 50)])
    d = pol(c, no_fallback=True, repair_turns=1).decide(inp)
    assert d.action is Action.RETRY and d.meta.get("repairs") == 1 and "llm_failure" not in d.meta
    last = c.calls[1][1][-1]
    assert last["role"] == "tool" and "rejected" in last["results"][0]["content"]
