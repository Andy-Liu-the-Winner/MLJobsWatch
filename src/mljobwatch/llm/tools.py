"""Read-only, bounded log tools restricted to one run's log files and metrics file."""

from __future__ import annotations

import glob
import os
import re
from typing import Any, Optional

from mljobwatch.types import EvidenceRecord, RunConfig

MAX_OUTPUT_CHARS = 8000
MAX_LINE_CHARS = 300
MAX_READ_LINES = 200
MAX_GREP_MATCHES = 50
MAX_TAIL = 50
MAX_PATTERN = 200

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "grep_log",
        "description": "Regex search one of this run's log files. Returns matching lines as 'line: text'.",
        "input_schema": {
            "type": "object",
            "properties": {
                "file": {"type": "string"},
                "pattern": {"type": "string"},
                "max_matches": {"type": "integer"},
            },
            "required": ["file", "pattern"],
        },
    },
    {
        "name": "read_lines",
        "description": f"Read an inclusive 1-based line range (at most {MAX_READ_LINES} lines) of a log file.",
        "input_schema": {
            "type": "object",
            "properties": {
                "file": {"type": "string"},
                "start": {"type": "integer"},
                "end": {"type": "integer"},
            },
            "required": ["file", "start", "end"],
        },
    },
    {
        "name": "metrics_tail",
        "description": f"Last n lines (at most {MAX_TAIL}) of the run's metrics file.",
        "input_schema": {
            "type": "object",
            "properties": {"n": {"type": "integer"}},
            "required": ["n"],
        },
    },
]


class LogTools:
    """Allowed files: files named by evidence excerpts, files matching run.log_glob for this
    job, and run.metrics_path. Anything else is refused (paths are compared after realpath, so
    `..` and symlink escapes do not work). Every line returned to the model is recorded in
    `read_ranges` so the caller can treat it as citable."""

    def __init__(self, run: RunConfig, evidence: EvidenceRecord):
        self.run = run
        self._display_to_real: dict[str, str] = {}
        self._real_to_display: dict[str, str] = {}
        for ex in evidence.excerpts:
            self._allow(ex.file)
        pattern = run.log_glob.replace("{job_id}", evidence.job.job_id)
        for p in sorted(glob.glob(self._abs(pattern))):
            self._allow(p)
        self.metrics_name = run.metrics_path
        self._allow(run.metrics_path)
        self.read_ranges: list[dict[str, Any]] = []

    def _abs(self, p: str) -> str:
        return p if os.path.isabs(p) else os.path.join(self.run.run_dir, p)

    def _allow(self, display: str) -> None:
        real = os.path.realpath(self._abs(display))
        self._display_to_real.setdefault(display, real)
        self._real_to_display.setdefault(real, display)

    def resolve(self, name: Any) -> Optional[str]:
        """Display name for an allowed file, or None if refused."""
        if not isinstance(name, str) or not name or "\x00" in name:
            return None
        if name in self._display_to_real:
            return name
        real = os.path.realpath(self._abs(name))
        if real in self._real_to_display:
            return self._real_to_display[real]
        base = [d for d in self._display_to_real if os.path.basename(d) == name]
        return base[0] if len(base) == 1 else None

    def specs(self) -> list[dict[str, Any]]:
        return list(TOOL_SPECS)

    def _lines(self, display: str) -> list[str]:
        with open(self._display_to_real[display], "r", errors="replace") as f:
            return f.read().splitlines()

    def _record(self, display: str, start: int, end: int) -> None:
        self.read_ranges.append({"file": display, "start_line": start, "end_line": end})

    @staticmethod
    def _fmt(n: int, text: str) -> str:
        if len(text) > MAX_LINE_CHARS:
            text = text[:MAX_LINE_CHARS] + "..."
        return f"{n}: {text}"

    @staticmethod
    def _cap(out: list[str]) -> str:
        s = "\n".join(out)
        return s if len(s) <= MAX_OUTPUT_CHARS else s[:MAX_OUTPUT_CHARS] + "\n[truncated]"

    def execute(self, name: str, args: dict[str, Any]) -> tuple[str, bool]:
        """Returns (text, is_error). Never raises on bad model input."""
        try:
            if name == "grep_log":
                return self._grep(args)
            if name == "read_lines":
                return self._read(args)
            if name == "metrics_tail":
                return self._tail(args)
            return f"unknown tool {name!r}", True
        except OSError as e:
            return f"cannot read file: {type(e).__name__}", True
        except (TypeError, ValueError) as e:
            return f"bad arguments: {e}", True

    def _refuse(self, name: Any) -> tuple[str, bool]:
        allowed = ", ".join(sorted(self._display_to_real))
        return f"refused: {name!r} is not one of this run's files. Allowed: {allowed}", True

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
        for i, line in enumerate(self._lines(display), 1):
            if rx.search(line):
                out.append(self._fmt(i, line))
                self._record(display, i, i)
                if len(out) >= limit:
                    break
        return (self._cap(out) if out else "no matches"), False

    def _read(self, args: dict[str, Any]) -> tuple[str, bool]:
        display = self.resolve(args.get("file"))
        if display is None:
            return self._refuse(args.get("file"))
        start, end = int(args["start"]), int(args["end"])
        start = max(1, start)
        if end < start:
            return "end before start", True
        end = min(end, start + MAX_READ_LINES - 1)
        lines = self._lines(display)
        end = min(end, len(lines))
        if start > end:
            return f"file has {len(lines)} lines", True
        out = [self._fmt(i, lines[i - 1]) for i in range(start, end + 1)]
        self._record(display, start, end)
        return self._cap(out), False

    def _tail(self, args: dict[str, Any]) -> tuple[str, bool]:
        display = self.resolve(self.metrics_name)
        assert display is not None
        n = max(1, min(int(args.get("n", 20)), MAX_TAIL))
        lines = self._lines(display)
        first = max(1, len(lines) - n + 1)
        if not lines:
            return "metrics file is empty", False
        out = [self._fmt(i, lines[i - 1]) for i in range(first, len(lines) + 1)]
        self._record(display, first, len(lines))
        return self._cap(out), False
