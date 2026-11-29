"""The scorer-only ground-truth manifest.

    {"runs": {"<run_id>": {
        "fault_type": "hang", "negative_control": false, "condition": "rules",
        "cell": "c07", "trial": 0, "culprit_rank": 0, "culprit_node": "gpua003" | null,
        "injection_step": 150, "position": "after_first_checkpoint",
        "fault_injected_at": 1800000412.25 | null,
        "recoverable": true,
        "expected_actions": ["cancel_and_retry", "observe"],
        "expected_fixes": [null, null],
        "gpus": 1}}}

It lives outside every directory the monitor reads, and nothing in it is passed to the
monitor. `expected_actions[i]` is the expected action after attempt i+1;
`expected_fixes[i]` is the expected fix kind when that action is retry_with_change.
The older form {"<run_id>": {"recoverable", "expected_actions"}} still loads.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Optional


@dataclass
class TruthEntry:
    fault_type: str
    recoverable: bool
    expected_actions: list[str]
    expected_fixes: list[Optional[str]] = field(default_factory=list)
    negative_control: bool = False
    condition: Optional[str] = None
    cell: Optional[str] = None
    trial: Optional[int] = None
    culprit_rank: Optional[int] = None
    culprit_node: Optional[str] = None
    injection_step: Optional[int] = None
    position: Optional[str] = None
    fault_injected_at: Optional[float] = None
    gpus: int = 1


def save(path: str, runs: dict[str, TruthEntry]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"runs": {k: asdict(v) for k, v in sorted(runs.items())}}, f, indent=1, sort_keys=True)
    os.replace(tmp, path)


def load(path: str) -> dict[str, TruthEntry]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    runs = data.get("runs", data)
    out: dict[str, TruthEntry] = {}
    for rid, v in runs.items():
        if "expected_actions" not in v:
            raise ValueError(f"ground truth for {rid!r} lacks expected_actions")
        known = {k: v[k] for k in TruthEntry.__dataclass_fields__ if k in v}
        known.setdefault("fault_type", "unknown")
        known.setdefault("recoverable", True)
        out[rid] = TruthEntry(**known)
    return out


def as_dicts(runs: dict[str, TruthEntry]) -> dict[str, dict[str, Any]]:
    return {k: asdict(v) for k, v in runs.items()}
