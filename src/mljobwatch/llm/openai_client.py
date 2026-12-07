"""OpenAI-compatible chat-completions provider (OpenAI, Fireworks, vLLM, and other servers
that speak the same API).

Configuration comes from the environment only, read by the SDK: OPENAI_API_KEY, and
OPENAI_BASE_URL for a non-OpenAI server. The key is never read, stored or logged here.

The policy's neutral conversation format (see client.py) maps to chat messages like this:
  user      -> {"role": "user", "content": str}
  assistant -> {"role": "assistant", "content": text|None, "tool_calls": [function calls]}
  tool      -> one {"role": "tool", "tool_call_id", "content"} per result
Tool calls, grounding, the hard timeout, the fallback to the rules and token logging are
the policy's job and are the same for every provider.
"""

from __future__ import annotations

import json
import os
from typing import Any, Optional

from .client import MODEL_ENV, LLMResponse, LLMUnavailable, ToolCall

API_KEY_ENV = "OPENAI_API_KEY"
BASE_URL_ENV = "OPENAI_BASE_URL"


def check_available(model: Optional[str] = None) -> None:
    """Raise LLMUnavailable when the SDK, the key, or a model id is missing. No API call."""
    try:
        import openai  # noqa: F401
    except ImportError:
        raise LLMUnavailable(
            "the openai provider needs the `openai` package, which is not installed "
            "(pip install 'mljobwatch[openai]', or use --provider anthropic)") from None
    if not os.environ.get(API_KEY_ENV):
        raise LLMUnavailable(f"the openai provider needs an API key: set {API_KEY_ENV} "
                             f"(and {BASE_URL_ENV} for a non-OpenAI server)")
    if not (model or os.environ.get(MODEL_ENV)):
        raise LLMUnavailable(f"the openai provider has no default model: pass --model or set {MODEL_ENV}")


class OpenAICompatClient:
    def __init__(self, model: Optional[str] = None, max_tokens: int = 4096, sdk_client: Any = None,
                 base_url: Optional[str] = None):
        self.model = model or os.environ.get(MODEL_ENV) or ""
        self.max_tokens = max_tokens
        self.base_url = base_url
        self._client = sdk_client

    def _sdk(self) -> Any:
        if self._client is None:
            import openai  # lazy: the rest of the package works without it

            kw: dict[str, Any] = {"max_retries": 1}
            if self.base_url:
                kw["base_url"] = self.base_url
            self._client = openai.OpenAI(**kw)
        return self._client

    @staticmethod
    def _to_api_messages(system: str, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = [{"role": "system", "content": system}]
        for m in messages:
            role = m["role"]
            if role == "user":
                out.append({"role": "user", "content": m["content"]})
            elif role == "assistant":
                msg: dict[str, Any] = {"role": "assistant", "content": m.get("text") or None}
                calls = [
                    {"id": c.id, "type": "function",
                     "function": {"name": c.name, "arguments": json.dumps(c.input, sort_keys=True)}}
                    for c in m.get("tool_calls", ())
                ]
                if calls:
                    msg["tool_calls"] = calls
                out.append(msg)
            elif role == "tool":
                for r in m["results"]:
                    content = r["content"]
                    if r.get("is_error"):
                        content = f"error: {content}"
                    out.append({"role": "tool", "tool_call_id": r["id"], "content": content})
            else:
                raise ValueError(f"unknown message role {role!r}")
        return out

    @staticmethod
    def _to_api_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [{"type": "function",
                 "function": {"name": t["name"], "description": t["description"], "parameters": t["input_schema"]}}
                for t in tools]

    @staticmethod
    def _parse_args(raw: Any) -> dict[str, Any]:
        if isinstance(raw, dict):
            return raw
        try:
            v = json.loads(raw or "{}")
        except (TypeError, ValueError):
            return {}
        return v if isinstance(v, dict) else {}

    @staticmethod
    def _reasoning(msg: Any) -> str:
        """Hidden reasoning returned beside the content (`reasoning_content` on DeepSeek/Fireworks,
        `reasoning` on some other servers); empty when the server returns none."""
        for name in ("reasoning_content", "reasoning"):
            v = getattr(msg, name, None)
            if v is None:
                v = (getattr(msg, "model_extra", None) or {}).get(name)
            if isinstance(v, str) and v:
                return v
        return ""

    def complete(self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]],
                 timeout_s: Optional[float] = None) -> LLMResponse:
        kwargs: dict[str, Any] = {}
        if timeout_s is not None:
            kwargs["timeout"] = max(1.0, float(timeout_s))
        resp = self._sdk().chat.completions.create(
            model=self.model,
            max_tokens=self.max_tokens,
            messages=self._to_api_messages(system, messages),
            tools=self._to_api_tools(tools),
            tool_choice="auto",
            **kwargs,
        )
        choice = resp.choices[0]
        msg = choice.message
        calls = tuple(
            ToolCall(id=str(c.id), name=c.function.name, input=self._parse_args(c.function.arguments))
            for c in (getattr(msg, "tool_calls", None) or ())
            if getattr(c, "function", None) is not None
        )
        usage = getattr(resp, "usage", None)
        return LLMResponse(
            text=getattr(msg, "content", None) or "",
            tool_calls=calls,
            input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(usage, "completion_tokens", 0) or 0,
            model=getattr(resp, "model", self.model) or self.model,
            stop_reason=getattr(choice, "finish_reason", "") or "",
            reasoning=self._reasoning(msg),
            cached_input_tokens=getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", 0) or 0,
            raw=None,  # chat messages are rebuilt from the neutral form on the next turn
        )
