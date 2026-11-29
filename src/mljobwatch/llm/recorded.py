"""Deterministic replay of a recorded LLM decision.

`RecordedLLMClient(trace)` plays back the model replies stored in an audit line's
`llm_trace`, in order. Together with SnapshotTools (which returns the recorded tool results)
the LLM policy reaches the same decision again without any API call. When the replies run
out it raises, and the policy falls back to the rules, as it would on an API error.
"""

from __future__ import annotations

from typing import Any, Optional

from .client import LLMResponse, ToolCall


class RecordingExhausted(RuntimeError):
    pass


def response_to_json(r: LLMResponse) -> dict[str, Any]:
    return {"text": r.text, "tool_calls": [{"id": c.id, "name": c.name, "input": c.input} for c in r.tool_calls],
            "input_tokens": r.input_tokens, "output_tokens": r.output_tokens, "model": r.model,
            "stop_reason": r.stop_reason}


def response_from_json(d: dict[str, Any]) -> LLMResponse:
    return LLMResponse(
        text=str(d.get("text") or ""),
        tool_calls=tuple(ToolCall(str(c["id"]), str(c["name"]), dict(c.get("input") or {}))
                         for c in d.get("tool_calls") or ()),
        input_tokens=int(d.get("input_tokens") or 0), output_tokens=int(d.get("output_tokens") or 0),
        model=str(d.get("model") or ""), stop_reason=str(d.get("stop_reason") or ""))


class RecordedLLMClient:
    def __init__(self, trace: Optional[dict[str, Any]], model: Optional[str] = None):
        self._replies = [response_from_json(r) for r in (trace or {}).get("responses") or ()]
        self.model = model or next((r.model for r in self._replies if r.model), "recorded")
        self._i = 0

    def complete(self, system: str, messages: list, tools: list, timeout_s: Optional[float] = None) -> LLMResponse:
        if self._i >= len(self._replies):
            raise RecordingExhausted("no more recorded replies")
        r = self._replies[self._i]
        self._i += 1
        return r
