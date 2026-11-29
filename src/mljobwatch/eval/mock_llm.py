"""A deterministic stand-in for an LLM, for smoke tests and CI (no API call, no key).

It is not a model and its accuracy means nothing: it reads the rendered prompt, calls one
source tool, and submits a simple decision (stall or non-finite finding -> cancel_and_retry;
failed job -> retry; otherwise observe), citing the first log line shown in the prompt. With
no log line to cite, the policy's grounding check rejects it and the rules decide, so the
fallback path is exercised too. Token counts are len(text) // 4.
"""

from __future__ import annotations

import re
from typing import Any, Optional

from ..llm.client import LLMResponse, ToolCall

_CITE = re.compile(r"^(\S+):(\d+)\| ", re.M)
_STATE = re.compile(r"state=([A-Z_]+) phase=(\w+)")


class MockLLMClient:
    model = "mock-llm"

    def complete(self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]],
                 timeout_s: Optional[float] = None) -> LLMResponse:
        prompt = str(messages[0].get("content", ""))
        tokens_in = (len(system) + sum(len(str(m)) for m in messages)) // 4
        names = {t["name"] for t in tools}
        if len(messages) == 1 and "training_status" in names:
            return LLMResponse(tool_calls=(ToolCall("m1", "training_status", {}),), input_tokens=tokens_in,
                               output_tokens=12, model=self.model, stop_reason="tool_use")
        m = _STATE.search(prompt)
        state, phase = (m.group(1), m.group(2)) if m else ("", "")
        findings = prompt.split("## Detector findings", 1)[-1].split("##", 1)[0]
        if "stall" in findings or "nonfinite_loss" in findings:
            action = "cancel_and_retry"
        elif phase == "terminal" and state not in ("COMPLETED",):
            action = "retry"
        else:
            action = "observe"
        cites = [{"file": c.group(1), "line": int(c.group(2))} for c in list(_CITE.finditer(prompt))[:1]]
        args = {"action": action, "fix": None, "failure_domain": "unknown", "retry_outlook": "may_recover",
                "evidence_status": "hypothesis", "summary": f"mock decision for state {state or '?'}",
                "citations": cites}
        return LLMResponse(tool_calls=(ToolCall("m2", "submit_decision", args),), input_tokens=tokens_in,
                           output_tokens=40, model=self.model, stop_reason="tool_use")
