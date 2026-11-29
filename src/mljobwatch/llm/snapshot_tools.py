"""LLM tools that answer only from a decision-time snapshot.

Used whenever PolicyInput.snapshot is present: live (so the model sees exactly what the
audit log records) and in offline replay (no cluster, no live files).

- grep_log / read_lines / metrics_tail read the snapshot's bounded file copies, with the
  same arguments, limits and output format as llm.tools.LogTools. A line outside the copies
  gives "unavailable".
- The five source tools (scheduler_status, node_status, training_status, process_status,
  storage_status) return that source's observation and alerts.
- `recorded` (the tool calls of an earlier run of this decision) is consulted first: an
  exact (name, input) match returns the recorded result, so a recorded decision replays
  with identical tool answers.

Every call and its result is kept in `.calls` for the audit log's llm_trace.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Optional, Sequence

from mljobwatch.sources.hub import default_tools
from mljobwatch.types import PolicyInput

from .tools import MAX_GREP_MATCHES, MAX_PATTERN, MAX_READ_LINES, MAX_TAIL, TOOL_SPECS, LogTools

UNAVAILABLE = "unavailable: not in the decision-time snapshot"
_LINE_RE = re.compile(r"^(\d+): ")


def _canon(name: str, args: Any) -> str:
    return name + "|" + json.dumps(args if isinstance(args, dict) else {}, sort_keys=True, default=str)


class SnapshotTools:
    def __init__(self, inp: PolicyInput, recorded: Optional[Sequence[dict[str, Any]]] = None):
        self.inp = inp
        self.snapshot: dict[str, Any] = dict(inp.snapshot or {})
        self.files: dict[str, Any] = dict(self.snapshot.get("files") or {})
        self.source_tools = {t.name: t for t in default_tools()}
        self.metrics_name = inp.run.metrics_path
        self.read_ranges: list[dict[str, Any]] = []
        self.calls: list[dict[str, Any]] = []
        self._recorded: dict[str, dict[str, Any]] = {}
        for c in recorded or ():
            self._recorded.setdefault(_canon(c.get("name", ""), c.get("input")), c)

    # -- same interface as LogTools
    def specs(self) -> list[dict[str, Any]]:
        return list(TOOL_SPECS) + [t.spec() for t in self.source_tools.values()]

    def resolve(self, name: Any) -> Optional[str]:
        if not isinstance(name, str) or not name or "\x00" in name:
            return None
        if name in self.files:
            return name
        real = os.path.realpath(name if os.path.isabs(name) else os.path.join(self.inp.run.run_dir, name))
        for d in self.files:
            dr = os.path.realpath(d if os.path.isabs(d) else os.path.join(self.inp.run.run_dir, d))
            if dr == real:
                return d
        base = [d for d in self.files if os.path.basename(d) == name]
        return base[0] if len(base) == 1 else None

    def execute(self, name: str, args: dict[str, Any]) -> tuple[str, bool]:
        key = _canon(name, args)
        rec = self._recorded.get(key)
        if rec is not None:
            text, err = str(rec.get("result", "")), bool(rec.get("is_error"))
            self._ranges_from_text(name, args, text)
        else:
            try:
                text, err = self._run(name, args)
            except (TypeError, ValueError) as e:
                text, err = f"bad arguments: {e}", True
        self.calls.append({"name": name, "input": args, "result": text, "is_error": err})
        return text, err

    # -- implementation
    def _run(self, name: str, args: dict[str, Any]) -> tuple[str, bool]:
        if name in self.source_tools:
            return self.source_tools[name].run(args, self.snapshot)
        if name == "grep_log":
            return self._grep(args)
        if name == "read_lines":
            return self._read(args)
        if name == "metrics_tail":
            return self._tail(args)
        return f"unknown tool {name!r}", True

    def _refuse(self, name: Any) -> tuple[str, bool]:
        allowed = ", ".join(sorted(self.files))
        return f"refused: {name!r} is not one of this run's files. Allowed: {allowed}", True

    def _lines(self, display: str) -> list[tuple[int, str]]:
        f = self.files.get(display) or {}
        return [(seg["start"] + i, s) for seg in f.get("segments", ()) for i, s in enumerate(seg["lines"])]

    def _record(self, display: str, start: int, end: int) -> None:
        self.read_ranges.append({"file": display, "start_line": start, "end_line": end})

    def _grep(self, args: dict[str, Any]) -> tuple[str, bool]:
        display = self.resolve(args.get("file"))
        if display is None:
            return self._refuse(args.get("file"))
        pat = str(args.get("pattern", ""))
        if not pat or len(pat) > MAX_PATTERN:
            return "bad pattern length", True
        try:
            rx = re.compile(pat)
        except re.error as e:
            return f"bad regex: {e}", True
        limit = max(1, min(int(args.get("max_matches", 20)), MAX_GREP_MATCHES))
        out: list[str] = []
        for i, line in self._lines(display):
            if rx.search(line):
                out.append(LogTools._fmt(i, line))
                self._record(display, i, i)
                if len(out) >= limit:
                    break
        note = "" if not (self.files[display].get("truncated") or self._partial(display)) else \
            "\n[searched the decision-time copy of this file only]"
        return (LogTools._cap(out) + note if out else "no matches" + note), False

    def _partial(self, display: str) -> bool:
        f = self.files[display]
        return sum(len(s["lines"]) for s in f.get("segments", ())) < int(f.get("n_lines") or 0)

    def _read(self, args: dict[str, Any]) -> tuple[str, bool]:
        display = self.resolve(args.get("file"))
        if display is None:
            return self._refuse(args.get("file"))
        start, end = int(args["start"]), int(args["end"])
        start = max(1, start)
        if end < start:
            return "end before start", True
        end = min(end, start + MAX_READ_LINES - 1)
        n = int(self.files[display].get("n_lines") or 0)
        end = min(end, n)
        if start > end:
            return f"file has {n} lines", True
        have = dict(self._lines(display))
        if any(i not in have for i in range(start, end + 1)):
            return UNAVAILABLE + f" (lines {start}-{end} of {display})", True
        out = [LogTools._fmt(i, have[i]) for i in range(start, end + 1)]
        self._record(display, start, end)
        return LogTools._cap(out), False

    def _tail(self, args: dict[str, Any]) -> tuple[str, bool]:
        display = self.resolve(self.metrics_name)
        if display is None:
            return UNAVAILABLE + " (metrics file)", True
        n = max(1, min(int(args.get("n", 20)), MAX_TAIL))
        lines = self._lines(display)
        if not lines:
            return "metrics file is empty", False
        sel = lines[-n:]
        out = [LogTools._fmt(i, s) for i, s in sel]
        self._record(display, sel[0][0], sel[-1][0])
        return LogTools._cap(out), False

    def _ranges_from_text(self, name: str, args: dict[str, Any], text: str) -> None:
        if name not in ("grep_log", "read_lines", "metrics_tail"):
            return
        display = self.resolve(self.metrics_name if name == "metrics_tail" else args.get("file"))
        if display is None:
            return
        for ln in text.splitlines():
            m = _LINE_RE.match(ln)
            if m:
                i = int(m.group(1))
                self._record(display, i, i)
