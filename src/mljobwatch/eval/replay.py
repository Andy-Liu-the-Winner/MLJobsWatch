"""Offline replay engine: re-run recorded decisions through naive, rules, llm (or the recorded
LLM replies) and the shared guard, with no cluster access.

Each decision line's `policy_input` carries the decision-time snapshot of all five sources,
and `llm_trace` the recorded tool calls, so the LLM's tools answer from the recording; an
unrecorded call gets "unavailable". K-repeat mode replays every record K times (default 5)
to measure decision stability.

Output: <out_dir>/replays/<condition>.<policy>.jsonl, one line per replayed decision with
"replay" (0..K-1), "run_id", "attempt", "decision", "verdict".
"""

from __future__ import annotations

import glob
import json
import os
from typing import Any, Optional, Sequence

from ..replay import replay as replay_file

DEFAULT_K = 5


def replay_condition(out_dir: str, condition: str, policy: Any, label: str, k: int = DEFAULT_K,
                     guard_apply: Any = None) -> str:
    """Replay every audit file of one condition K times through `policy` ("recorded" for the
    recorded LLM replies). Returns the output path."""
    d = os.path.join(out_dir, "replays")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"{condition}.{label}.jsonl")
    audits = sorted(glob.glob(os.path.join(out_dir, condition, "state", "*.audit.jsonl")))
    with open(path, "w") as f:
        for i in range(max(1, k)):
            for a in audits:
                for r in replay_file(a, policy, guard_apply=guard_apply):
                    r["replay"] = i
                    r["kind"] = "decision"
                    f.write(json.dumps(r, sort_keys=True, default=str) + "\n")
    return path


def load_replays(out_dir: str, condition: str, label: Optional[str] = None) -> Optional[list[list[dict]]]:
    """Replays grouped by repeat index, for evalkit.score.stability. None if there are none.
    With no label, the condition's own policy is used (its name is the condition)."""
    label = label or condition
    path = os.path.join(out_dir, "replays", f"{condition}.{label}.jsonl")
    if not os.path.exists(path):
        return None
    groups: dict[int, list[dict]] = {}
    with open(path) as f:
        for ln in f:
            try:
                r = json.loads(ln)
            except ValueError:
                continue
            groups.setdefault(int(r.get("replay", 0)), []).append(r)
    return [groups[i] for i in sorted(groups)]


def make_policies(names: Sequence[str], provider: Optional[str] = None, model: Optional[str] = None,
                  llm_client: Any = None) -> dict[str, Any]:
    """Policies by name for replay: naive, rules, llm (live client, or `llm_client` when given),
    recorded (play back the recorded LLM replies)."""
    from ..llm.policy import LLMPolicy
    from ..policy_naive import NaivePolicy
    from ..policy_rules import RulePolicy

    out: dict[str, Any] = {}
    for n in names:
        if n == "rules":
            out[n] = RulePolicy()
        elif n == "naive":
            out[n] = NaivePolicy()
        elif n == "recorded":
            out[n] = "recorded"
        elif n == "llm":
            if llm_client is None:
                from ..llm.client import make_client

                llm_client = make_client(provider, model)
            out[n] = LLMPolicy(llm_client, fallback=RulePolicy())
        else:
            raise ValueError(f"unknown replay policy {n!r}")
    return out
