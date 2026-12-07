"""Provider boundary. Everything provider-specific (message shapes, SDK calls) lives here.

Neutral conversation format used by the policy (list of dicts):
  {"role": "user", "content": str}
  {"role": "assistant", "text": str, "tool_calls": [ToolCall...], "raw": <opaque, from LLMResponse.raw>}
  {"role": "tool", "results": [{"id": str, "content": str, "is_error": bool}, ...]}
Tools are neutral dicts: {"name", "description", "input_schema"}.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol, runtime_checkable

DEFAULT_MODEL = "claude-sonnet-5-5"
MODEL_ENV = "MLJW_LLM_MODEL"
PROVIDER_ENV = "MLJW_LLM_PROVIDER"
PROVIDERS = ("anthropic", "openai")


class LLMUnavailable(RuntimeError):
    """The LLM policy cannot be used: `anthropic` is not installed or no credentials are set."""


API_KEY_ENVS = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")


def check_available() -> None:
    """Raise LLMUnavailable with a readable message when the SDK or credentials are
    missing. Makes no API call and never reads the key's value."""
    try:
        import anthropic  # noqa: F401
    except ImportError:
        raise LLMUnavailable(
            "the llm policy needs the `anthropic` package, which is not installed "
            "(pip install anthropic, or run with --policy rules)"
        ) from None
    if not any(os.environ.get(k) for k in API_KEY_ENVS):
        raise LLMUnavailable(
            "the llm policy needs an API key: set ANTHROPIC_API_KEY in the environment "
            "(or run with --policy rules)"
        )


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    input: dict[str, Any]


@dataclass(frozen=True)
class LLMResponse:
    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""
    stop_reason: str = ""
    raw: Any = field(default=None, compare=False, repr=False)  # opaque assistant content
    # Hidden reasoning the provider returned separately (e.g. `reasoning_content`), if any. Kept so a
    # caller can carry it over when a reply is cut off before any tool call.
    reasoning: str = field(default="", compare=False, repr=False)
    # Input tokens the provider served from its prompt cache (a subset of input_tokens), when reported.
    cached_input_tokens: int = field(default=0, compare=False)


@runtime_checkable
class LLMClient(Protocol):
    model: str

    def complete(
        self,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        timeout_s: Optional[float] = None,
    ) -> LLMResponse:
        """One model turn. Raises on API error or timeout."""


class AnthropicClient:
    """Messages API with tool use. Key comes from the SDK's own environment lookup only;
    it is never read, stored, or logged here. `anthropic` is imported on first use.

    Model precedence: constructor argument, then $MLJW_LLM_MODEL, then DEFAULT_MODEL.
    Note: claude-sonnet-5-5 rejects forced tool_choice, so tool_choice is "auto" and the
    system prompt requires a submit_decision call; a turn without one is treated as malformed
    by the policy.
    """

    def __init__(self, model: Optional[str] = None, max_tokens: int = 4096, sdk_client: Any = None):
        self.model = model or os.environ.get(MODEL_ENV) or DEFAULT_MODEL
        self.max_tokens = max_tokens
        self._client = sdk_client

    def _sdk(self) -> Any:
        if self._client is None:
            import anthropic  # lazy: the rest of the package works without it

            self._client = anthropic.Anthropic(max_retries=1)
        return self._client

    @staticmethod
    def _to_api_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for m in messages:
            role = m["role"]
            if role == "user":
                out.append({"role": "user", "content": m["content"]})
            elif role == "assistant":
                if m.get("raw") is not None:
                    content = m["raw"]
                else:
                    content = []
                    if m.get("text"):
                        content.append({"type": "text", "text": m["text"]})
                    for c in m.get("tool_calls", ()):
                        content.append(
                            {"type": "tool_use", "id": c.id, "name": c.name, "input": c.input}
                        )
                out.append({"role": "assistant", "content": content})
            elif role == "tool":
                out.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": r["id"],
                                "content": r["content"],
                                **({"is_error": True} if r.get("is_error") else {}),
                            }
                            for r in m["results"]
                        ],
                    }
                )
            else:
                raise ValueError(f"unknown message role {role!r}")
        return out

    def complete(
        self,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        timeout_s: Optional[float] = None,
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {}
        if timeout_s is not None:
            kwargs["timeout"] = max(1.0, float(timeout_s))
        resp = self._sdk().messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=self._to_api_messages(messages),
            tools=[
                {"name": t["name"], "description": t["description"], "input_schema": t["input_schema"]}
                for t in tools
            ],
            tool_choice={"type": "auto"},
            **kwargs,
        )
        text = "".join(b.text for b in resp.content if b.type == "text")
        calls = tuple(
            ToolCall(id=b.id, name=b.name, input=dict(b.input or {}))
            for b in resp.content
            if b.type == "tool_use"
        )
        usage = getattr(resp, "usage", None)
        return LLMResponse(
            text=text,
            tool_calls=calls,
            input_tokens=getattr(usage, "input_tokens", 0) or 0,
            output_tokens=getattr(usage, "output_tokens", 0) or 0,
            model=getattr(resp, "model", self.model) or self.model,
            stop_reason=getattr(resp, "stop_reason", "") or "",
            raw=[b.model_dump(exclude_none=True) for b in resp.content],
        )


def resolve_provider(provider: Optional[str] = None) -> str:
    """--provider, else $MLJW_LLM_PROVIDER, else "anthropic"."""
    p = provider or os.environ.get(PROVIDER_ENV) or "anthropic"
    if p not in PROVIDERS:
        raise LLMUnavailable(f"unknown LLM provider {p!r} (choose from {', '.join(PROVIDERS)})")
    return p


def make_client(provider: Optional[str] = None, model: Optional[str] = None) -> "LLMClient":
    """Check the provider is usable (no API call) and build its client."""
    p = resolve_provider(provider)
    if p == "openai":
        from .openai_client import OpenAICompatClient
        from .openai_client import check_available as check_openai

        check_openai(model)
        return OpenAICompatClient(model=model)
    check_available()
    return AnthropicClient(model=model)
