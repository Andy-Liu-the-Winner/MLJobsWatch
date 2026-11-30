"""LLMPolicy: tool-using decision loop with grounding and fallback."""

from __future__ import annotations

import dataclasses
import hashlib
import time
from typing import Any, Callable, Optional

from mljobwatch.types import (
    Action, Citation, Decision, Diagnosis, EvidenceStatus, FailureDomain, Fix, FixKind,
    Policy, PolicyInput, RetryOutlook,
)

from .client import LLMClient
from .prompt import SUBMIT_SPEC, SYSTEM_PROMPT, render_input
from .recorded import response_to_json
from .snapshot_tools import SnapshotTools
from .tools import LogTools


class _Fallback(Exception):
    pass


def _parse(args: dict[str, Any]) -> tuple[Action, Optional[Fix], Diagnosis]:
    """Validate a submit_decision payload. Citations are returned unchecked."""
    try:
        action = Action(args["action"])
        fd = FailureDomain(args["failure_domain"])
        ro = RetryOutlook(args["retry_outlook"])
        es = EvidenceStatus(args["evidence_status"])
        summary = args["summary"]
        raw_fix = args.get("fix")
        raw_cites = args["citations"]
    except (KeyError, ValueError, TypeError) as e:
        raise _Fallback(f"malformed:{type(e).__name__}:{e}"[:120])
    if not isinstance(summary, str) or not isinstance(raw_cites, list):
        raise _Fallback("malformed:types")
    fix = None
    if raw_fix is not None:
        try:
            value = raw_fix.get("value")
            fix = Fix(FixKind(raw_fix["kind"]), None if value is None else str(value))
        except (KeyError, ValueError, TypeError, AttributeError) as e:
            raise _Fallback(f"malformed_fix:{type(e).__name__}"[:120])
    cites: list[Citation] = []
    for c in raw_cites:
        try:
            cites.append(Citation(str(c["file"]), int(c["line"])))
        except (KeyError, ValueError, TypeError):
            raise _Fallback("malformed_citation")
    return action, fix, Diagnosis(fd, ro, es, summary, tuple(cites))


def _grounded(c: Citation, inp: PolicyInput, ranges: list[dict[str, Any]]) -> bool:
    for ex in inp.evidence.excerpts:
        if ex.file == c.file and ex.start_line <= c.line <= ex.end_line:
            return True
    return any(r["file"] == c.file and r["start_line"] <= c.line <= r["end_line"] for r in ranges)


class LLMPolicy:
    name = "llm"

    def __init__(
        self,
        client: LLMClient,
        fallback: Policy,
        max_tool_calls: int = 8,
        timeout_s: float = 120,
        clock: Callable[[], float] = time.monotonic,
        tools_factory: Optional[Callable[[PolicyInput], Any]] = None,
        no_fallback: bool = False,
        repair_turns: int = 0,
    ):
        self.client = client
        self.fallback = fallback
        # no_fallback: a failed decision (timeout, malformed or ungrounded answer, API error)
        # becomes an explicit OBSERVE marked meta["llm_failure"], never the rules' decision.
        self.no_fallback = no_fallback
        # repair_turns: how many times a malformed or ungrounded submit_decision is sent back
        # to the model with the reason, inside the same decision and the same time budget.
        self.repair_turns = repair_turns
        self.max_tool_calls = max_tool_calls
        self.timeout_s = timeout_s
        self.clock = clock
        # Builds the tool box for one decision. Default: answer from the decision-time
        # snapshot when the input has one, else read the run's live files.
        self.tools_factory = tools_factory

    def decide(self, inp: PolicyInput) -> Decision:
        start = self.clock()
        stats: dict[str, Any] = {
            "model": getattr(self.client, "model", ""),
            "input_tokens": 0, "output_tokens": 0, "tool_calls": 0,
        }
        user = render_input(inp)
        stats["prompt_hash"] = hashlib.sha256((SYSTEM_PROMPT + "\n" + user).encode()).hexdigest()[:16]
        tools = self._tools(inp)
        trace: dict[str, Any] = {"responses": [], "tool_calls": []}
        stats["trace"] = trace
        try:
            decision = self._run(inp, user, tools, start, stats)
            decision.meta.update(stats)
            decision.meta["latency_s"] = self.clock() - start
            decision.meta["tool_read_ranges"] = list(tools.read_ranges)
            return decision
        except _Fallback as f:
            reason = str(f)
        except Exception as e:  # API error, timeout, anything provider-side
            reason = f"api_error:{type(e).__name__}"
        stats["latency_s"] = self.clock() - start
        if reason == "timeout":
            stats["timeout"] = True
        if self.no_fallback:
            stats["llm_failure"] = reason
            diag = Diagnosis(FailureDomain.UNKNOWN, RetryOutlook.UNKNOWN, EvidenceStatus.HYPOTHESIS,
                             f"LLM decision failed ({reason}); no action taken", ())
            return Decision(action=Action.OBSERVE, diagnosis=diag, policy_name=self.name, fix=None,
                            rule="llm_failure", meta=stats)
        fb = self.fallback.decide(inp)
        stats["fallback"] = reason
        return dataclasses.replace(fb, policy_name=self.name, meta={**fb.meta, **stats})

    def _tools(self, inp: PolicyInput) -> Any:
        if self.tools_factory is not None:
            return self.tools_factory(inp)
        if inp.snapshot and inp.snapshot.get("files") is not None:
            return SnapshotTools(inp)
        return LogTools(inp.run, inp.evidence)

    def _run(self, inp: PolicyInput, user: str, tools: Any, start: float,
             stats: dict[str, Any]) -> Decision:
        deadline = start + self.timeout_s
        messages: list[dict[str, Any]] = [{"role": "user", "content": user}]
        specs = tools.specs() + [SUBMIT_SPEC]
        submit_only = [SUBMIT_SPEC]
        n_calls = 0
        repairs = 0
        payload: Optional[dict[str, Any]] = None
        for _ in range(self.max_tool_calls + 3 + self.repair_turns):
            remaining = deadline - self.clock()
            if remaining <= 0:
                raise _Fallback("timeout")
            resp = self.client.complete(
                SYSTEM_PROMPT, messages, submit_only if n_calls >= self.max_tool_calls else specs,
                timeout_s=remaining,
            )
            stats["trace"]["responses"].append(response_to_json(resp))
            stats["input_tokens"] += resp.input_tokens
            stats["output_tokens"] += resp.output_tokens
            if resp.model:
                stats["model"] = resp.model
            if self.clock() > deadline:
                raise _Fallback("timeout")
            submit = [c for c in resp.tool_calls if c.name == SUBMIT_SPEC["name"]]
            if submit:
                payload = submit[0].input
                problem = self._check_submit(payload, inp, tools)
                if problem is None or repairs >= self.repair_turns:
                    break
                repairs += 1
                stats["repairs"] = repairs
                messages.append({"role": "assistant", "text": resp.text,
                                 "tool_calls": list(resp.tool_calls), "raw": resp.raw})
                messages.append({"role": "tool", "results": [
                    {"id": c.id, "is_error": True,
                     "content": (f"submit_decision rejected: {problem}. Call submit_decision again, citing "
                                 "file and line numbers that appear in the evidence excerpts or in a tool "
                                 "result you read.") if c is submit[0] else "ignored"}
                    for c in resp.tool_calls]})
                payload = None
                continue
            if not resp.tool_calls:
                raise _Fallback("no_submit")
            results = []
            for c in resp.tool_calls:
                if n_calls >= self.max_tool_calls:
                    results.append({"id": c.id, "is_error": True,
                                    "content": "tool budget exhausted; call submit_decision now"})
                    continue
                n_calls += 1
                stats["tool_calls"] = n_calls
                args = c.input if isinstance(c.input, dict) else {}
                text, is_err = tools.execute(c.name, args)
                results.append({"id": c.id, "content": text, "is_error": is_err})
                stats["trace"]["tool_calls"].append(
                    {"id": c.id, "name": c.name, "input": args, "result": text, "is_error": is_err})
            messages.append({"role": "assistant", "text": resp.text,
                             "tool_calls": list(resp.tool_calls), "raw": resp.raw})
            messages.append({"role": "tool", "results": results})
        if payload is None:
            raise _Fallback("tool_budget")
        if not isinstance(payload, dict):
            raise _Fallback("malformed:payload")
        action, fix, diag = _parse(payload)
        valid = tuple(c for c in diag.citations if _grounded(c, inp, tools.read_ranges))
        if not valid and not (self.no_fallback and action is Action.OBSERVE):
            raise _Fallback("no_valid_citations")
        diag = dataclasses.replace(diag, citations=valid)
        return Decision(action=action, diagnosis=diag, policy_name=self.name, fix=fix, rule="", meta={})

    @staticmethod
    def _check_submit(payload: Any, inp: PolicyInput, tools: Any) -> Optional[str]:
        """None when the payload parses and has a grounded citation, else the reason."""
        if not isinstance(payload, dict):
            return "the arguments are not a JSON object"
        try:
            _, _, diag = _parse(payload)
        except _Fallback as f:
            return f"malformed ({f})"
        if payload.get("action") == Action.OBSERVE.value:
            return None  # doing nothing needs no evidence
        if not any(_grounded(c, inp, tools.read_ranges) for c in diag.citations):
            return "none of the citations points at a line you were shown"
        return None
