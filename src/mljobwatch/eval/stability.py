"""Offline replay for decision stability (implementation_detail.md, Sections 5C and 6).

Every case is served strictly from what was recorded at decision time; nothing touches a
cluster or a live file.

  harness  decision lines from the audit (`policy_input` with the five-source snapshot and
           bounded file copies; `llm_trace` with the recorded tool results). Replayed through
           a fresh LLMPolicy (no fallback) and the guard. Cases: every decision that acted,
           plus the first decision of each run.
  shell    polls from the trace: the conversation up to the turn that acted (sbatch, scancel,
           escalate), or up to the end of the first poll, with the recorded command outputs.
           The model is asked for its next step; the replayed step is classified as sbatch,
           scancel, escalate, end_poll or inspect.
  script   deterministic code: not replayed (agreement 1 by construction).

Agreement of a case = share of the K replays that give the modal answer. Written to
<out>/replays/<condition>.stability.json; the scorer picks it up.
"""

from __future__ import annotations

import glob
import json
import os
import re
import tempfile
from collections import Counter
from typing import Any, Callable, Optional

from ..llm.client import ToolCall

K = 5


def _agreement(answers: list[str], original: Optional[str]) -> dict:
    c = Counter(answers)
    mode, n = c.most_common(1)[0] if c else (None, 0)
    return {"answers": answers, "mode": mode, "agreement": n / len(answers) if answers else None,
            "unanimous": len(c) == 1, "original": original,
            "agree_with_original": (sum(1 for a in answers if a == original) / len(answers)) if answers else None}


def _summarize(cases: list[dict], k: int, extra: Optional[dict] = None) -> dict:
    ag = [c["agreement"] for c in cases if c["agreement"] is not None]
    wo = [c["agree_with_original"] for c in cases if c["agree_with_original"] is not None]
    return {"k": k, "n_cases": len(cases), "mean_agreement": round(sum(ag) / len(ag), 4) if ag else None,
            "unanimous_rate": round(sum(c["unanimous"] for c in cases) / len(cases), 4) if cases else None,
            "agreement_with_original": round(sum(wo) / len(wo), 4) if wo else None, **(extra or {}),
            "cases": cases}


# --------------------------------------------------------------------------- harness


def _key(d: dict) -> str:
    v = d.get("verdict") or {}
    fx = (v.get("fix") or {}).get("kind") if isinstance(v.get("fix"), dict) else None
    return f"{v.get('action')}" + (f":{fx}" if fx else "")


def replay_harness(out_dir: str, client_factory: Callable[[], Any], k: int = K, condition: str = "harness",
                   max_cases: Optional[int] = None) -> dict:
    from ..guard import apply as guard_apply
    from ..llm.policy import LLMPolicy
    from ..policy_rules import RulePolicy
    from ..replay import _snapshot_tools, replay as replay_file

    cases = []
    for a in sorted(glob.glob(os.path.join(out_dir, condition, "state", "**", "*.audit.jsonl"), recursive=True)):
        lines = []
        with open(a) as f:
            for ln in f:
                try:
                    r = json.loads(ln)
                except ValueError:
                    continue
                if r.get("policy_input") is None or r.get("verdict") is None:
                    continue
                lines.append(r)
        pick = [r for r in lines if (r.get("verdict") or {}).get("action") != "observe"]
        if lines and lines[0] not in pick:
            pick.insert(0, lines[0])
        for r in pick:
            if max_cases is not None and len(cases) >= max_cases:
                break
            with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as tf:
                tf.write(json.dumps(r) + "\n")
                tmp = tf.name
            answers = []
            try:
                for _ in range(k):
                    pol = LLMPolicy(client_factory(), fallback=RulePolicy(), no_fallback=True, repair_turns=1,
                                    tools_factory=_snapshot_tools(r.get("llm_trace")))
                    out = replay_file(tmp, pol, guard_apply=lambda d, i, rd: guard_apply(d, i, rd, fallback_to_rules=False))
                    answers.append(_key(out[0]) if out else "none")
            finally:
                os.unlink(tmp)
            c = _agreement(answers, _key(r))
            c.update(run_id=r.get("run_id"), attempt=r.get("attempt"), ts=r.get("ts"))
            cases.append(c)
    return _summarize(cases, k)


# --------------------------------------------------------------------------- shell

_ACT = re.compile(r"^\s*(?:[A-Z_]+=\S+\s+)*(sbatch|scancel)\b")


def _call_class(name: str, args: dict) -> str:
    if name == "run_command":
        m = _ACT.match(str(args.get("command") or ""))
        return m.group(1) if m else "inspect"
    if name == "end_poll":
        return "end_poll"
    if name == "escalate":
        return "escalate"
    return "other"


def _recorded_class(call: dict) -> str:
    if call.get("name") == "run_command":
        return _call_class("run_command", {"command": call.get("command")})
    return _call_class(call.get("name") or "", {})


def shell_cases(trace_path: str) -> list[tuple[list[dict], str, dict]]:
    """(messages up to the deciding turn, recorded class, poll) for the polls worth replaying."""
    polls = []
    with open(trace_path) as f:
        for ln in f:
            try:
                r = json.loads(ln)
            except ValueError:
                continue
            if r.get("kind") == "poll" and r.get("turns") is not None:
                polls.append(r)
    out = []
    for i, p in enumerate(polls):
        turns = p["turns"]
        decide = None
        for ti, t in enumerate(turns):
            if any(_recorded_class(c) in ("sbatch", "scancel", "escalate") for c in t.get("calls") or []):
                decide = ti
                break
        if decide is None and i != 0:
            continue
        if decide is None:
            decide = len(turns) - 1
        if decide < 0:
            continue
        msgs: list[dict] = [{"role": "user", "content": p["prompt"]}]
        for ti, t in enumerate(turns[:decide]):
            calls = []
            results = []
            for ci, c in enumerate(t.get("calls") or []):
                cid = f"r{ti}_{ci}"
                if c.get("name") == "run_command":
                    calls.append(ToolCall(cid, "run_command", {"command": c.get("command")}))
                    content = f"exit code {c.get('rc')}\n{c.get('output')}" if c.get("output") else \
                        f"exit code {c.get('rc')} (no output)"
                    if c.get("skipped"):
                        content = "command limit reached for this poll; call end_poll"
                    results.append({"id": cid, "content": content, "is_error": False})
            if not calls:
                msgs.append({"role": "assistant", "text": t.get("text") or "", "tool_calls": [], "raw": None})
                msgs.append({"role": "user", "content": "Use the tools: run_command, then end_poll or escalate."})
                continue
            msgs.append({"role": "assistant", "text": t.get("text") or "", "tool_calls": calls, "raw": None})
            msgs.append({"role": "tool", "results": results})
        first = (turns[decide].get("calls") or [{}])[0]
        out.append((msgs, _recorded_class(first), p))
    return out


def _system(trace_path: str) -> str:
    with open(trace_path) as f:
        for ln in f:
            try:
                r = json.loads(ln)
            except ValueError:
                continue
            if r.get("kind") == "system":
                return r["system"]
    raise ValueError(f"{trace_path}: no recorded system prompt")


def replay_shell(out_dir: str, client_factory: Callable[[], Any], k: int = K,
                 max_cases: Optional[int] = None) -> dict:
    from .agents import SHELL_TOOLS

    cases = []
    for tp in sorted(glob.glob(os.path.join(out_dir, "shell", "state", "**", "*.trace.jsonl"), recursive=True)):
        rid = os.path.basename(tp)[: -len(".trace.jsonl")]
        system = _system(tp)
        for msgs, rec, p in shell_cases(tp):
            if max_cases is not None and len(cases) >= max_cases:
                break
            answers = []
            for _ in range(k):
                try:
                    resp = client_factory().complete(system, msgs, SHELL_TOOLS, timeout_s=90)
                    c = resp.tool_calls[0] if resp.tool_calls else None
                    answers.append(_call_class(c.name, c.input if isinstance(c.input, dict) else {}) if c else "no_tool")
                except Exception as e:
                    answers.append(f"error:{type(e).__name__}")
            c = _agreement(answers, rec)
            c.update(run_id=rid, ts=p.get("ts"), attempt=p.get("attempt"))
            cases.append(c)
    return _summarize(cases, k)


def write(out_dir: str, condition: str, result: dict) -> str:
    d = os.path.join(out_dir, "replays")
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, f"{condition}.stability.json")
    with open(p, "w") as f:
        json.dump(result, f, indent=1, sort_keys=True, default=str)
    return p


def script_result() -> dict:
    return {"k": K, "n_cases": 0, "mean_agreement": 1.0, "unanimous_rate": 1.0, "agreement_with_original": 1.0,
            "deterministic": True, "note": "deterministic code: identical inputs give identical actions", "cases": []}
