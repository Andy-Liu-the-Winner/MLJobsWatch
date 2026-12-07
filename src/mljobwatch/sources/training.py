"""Training logs and metrics source: bounded tails of rank logs and metrics.jsonl on shared
storage. No Slurm calls.

The observation summarizes the evidence record the monitor already built from the same
files. `capture_files` takes the bounded file copies stored in a decision-time snapshot;
the LLM log tools read only those copies, live and in replay.
"""

from __future__ import annotations

import collections
import glob
import os
from typing import Any, Optional, Sequence

from ..audit import scrub
from ..types import EvidenceRecord, JobPhase, RunConfig, Severity
from .base import BaseSource, Observation, Status, Target, alert, observation, unknown

HEAD_LINES = 200
TAIL_LINES = 1800
AROUND_EXCERPT = 50
METRICS_TAIL = 200
MAX_LINE_CHARS = 500
MAX_TOTAL_BYTES = 256 * 1024
MAX_FILES = 16


class TrainingSource(BaseSource):
    name = "training"
    tool_name = "training_status"
    tool_description = ("Training progress for this attempt from metrics.jsonl and rank logs: "
                        "last step, seconds since the last metric, non-finite loss streak, "
                        "checkpoint step and log files.")

    def snapshot(self, targets: Sequence[Target], now: float) -> dict[str, Observation]:
        self._alerts = []
        out: dict[str, Observation] = {}
        for t in targets:
            ev = t.evidence
            if ev is None:
                out[t.run.run_id] = unknown(self.name, t, now, "no evidence this pass")
                continue
            data = {
                "last_step": ev.last_step, "resume_step": ev.resume_step,
                "last_checkpoint_step": ev.last_checkpoint_step,
                "seconds_since_last_metric": ev.seconds_since_last_metric,
                "nonfinite_streak": ev.nonfinite_streak, "last_finite_step": ev.last_finite_step,
                "gpu_util": ev.gpu_util, "first_failing_rank": ev.first_failing_rank,
                "step_time_baseline_s": ev.step_time_baseline_s, "step_time_recent_s": ev.step_time_recent_s,
                "fingerprint_root": ev.fingerprint.root,
                "log_files": sorted({x.file for x in ev.excerpts})[:MAX_FILES],
                "metrics_present": os.path.exists(t.run.metrics_path),
            }
            running = ev.job.phase is JobPhase.RUNNING
            if not data["metrics_present"] and running:
                obs = unknown(self.name, t, now, "metrics file missing while the job is running", data)
            else:
                obs = observation(self.name, t, now, Status.OK, data)
            out[t.run.run_id] = obs
            s = ev.seconds_since_last_metric
            if running and s is not None and s > t.run.stall_seconds:
                self._alerts.append(alert(self.name, t, now, "metrics_stalled", Severity.CRITICAL,
                                          f"no new metric for {s:.0f}s (limit {t.run.stall_seconds}s)"))
            b, r = ev.step_time_baseline_s, ev.step_time_recent_s
            if running and t.run.slowdown_pct > 0 and b and r and r > b * (1 + t.run.slowdown_pct / 100):
                self._alerts.append(alert(self.name, t, now, "step_slowdown", Severity.WARNING,
                                          f"steps take {r:.2f}s now against {b:.2f}s early in this attempt"))
            if ev.nonfinite_streak >= t.run.nan_steps:
                self._alerts.append(alert(self.name, t, now, "nonfinite_loss", Severity.CRITICAL,
                                          f"{ev.nonfinite_streak} consecutive non-finite logged steps"))
        return out


# --------------------------------------------------------------------------- file capture


def allowed_files(run: RunConfig, evidence: EvidenceRecord) -> list[str]:
    """Display names the LLM may read, in the same scheme as llm.tools.LogTools: excerpt
    files, this job's rank logs, and the metrics file."""
    names: list[str] = []
    for ex in evidence.excerpts:
        names.append(ex.file)
    pattern = run.log_glob.replace("{job_id}", evidence.job.job_id)
    if not os.path.isabs(pattern):
        pattern = os.path.join(run.run_dir, pattern)
    names += sorted(glob.glob(pattern))
    names.append(run.metrics_path)
    out, seen = [], set()
    for n in names:
        real = os.path.realpath(n if os.path.isabs(n) else os.path.join(run.run_dir, n))
        if real in seen:
            continue
        seen.add(real)
        out.append(n)
    return out[:MAX_FILES]


def _read_bounded(path: str, keep: set[int], head: int, tail: int) -> tuple[int, dict[int, str]]:
    lines: dict[int, str] = {}
    last: collections.deque = collections.deque(maxlen=tail)
    n = 0
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for n, raw in enumerate(f, 1):
            s = raw.rstrip("\r\n")[:MAX_LINE_CHARS]
            if n <= head or n in keep:
                lines[n] = s
            else:
                last.append((n, s))
    for i, s in last:
        lines[i] = s
    return n, lines


def _segments(lines: dict[int, str]) -> list[dict[str, Any]]:
    segs: list[dict[str, Any]] = []
    for i in sorted(lines):
        if segs and segs[-1]["start"] + len(segs[-1]["lines"]) == i:
            segs[-1]["lines"].append(lines[i])
        else:
            segs.append({"start": i, "lines": [lines[i]]})
    return segs


def capture_files(run: RunConfig, evidence: EvidenceRecord,
                  max_total_bytes: int = MAX_TOTAL_BYTES) -> dict[str, dict[str, Any]]:
    """Bounded, secret-scrubbed copies of the files the LLM may read:
    {display_name: {"n_lines": int, "segments": [{"start": 1-based line, "lines": [...]}]}}.
    Logs keep their head, their tail, and lines around each evidence excerpt; the metrics file
    keeps its tail. A file that cannot be read is recorded with "error"."""
    out: dict[str, dict[str, Any]] = {}
    for name in allowed_files(run, evidence):
        path = name if os.path.isabs(name) else os.path.join(run.run_dir, name)
        is_metrics = os.path.realpath(path) == os.path.realpath(run.metrics_path)
        keep: set[int] = set()
        for ex in evidence.excerpts:
            if ex.file == name:
                keep.update(range(max(1, ex.start_line - AROUND_EXCERPT), ex.end_line + AROUND_EXCERPT + 1))
        try:
            n, lines = _read_bounded(path, keep, 0 if is_metrics else HEAD_LINES,
                                     METRICS_TAIL if is_metrics else TAIL_LINES)
        except OSError as e:
            out[name] = {"n_lines": 0, "segments": [], "error": type(e).__name__}
            continue
        scrubbed = {i: scrub(s) for i, s in lines.items()}
        out[name] = {"n_lines": n, "segments": _segments(scrubbed)}
    _cap_total(out, max_total_bytes)
    return out


def _size(out: dict[str, dict[str, Any]]) -> int:
    return sum(len(s) + 1 for f in out.values() for seg in f["segments"] for s in seg["lines"])


def _cap_total(out: dict[str, dict[str, Any]], limit: int) -> None:
    """Drop lines from the start of the largest file's biggest segment until under limit."""
    while _size(out) > limit:
        name = max(out, key=lambda k: sum(len(s) for seg in out[k]["segments"] for s in seg["lines"]))
        segs = out[name]["segments"]
        if not segs:
            return
        big = max(segs, key=lambda s: len(s["lines"]))
        cut = max(1, len(big["lines"]) // 4)
        big["lines"] = big["lines"][cut:]
        big["start"] += cut
        out[name]["segments"] = [s for s in segs if s["lines"]]
        out[name]["truncated"] = True


def captured_line(files: dict[str, Any], name: str, line: int) -> Optional[str]:
    f = files.get(name)
    if not f:
        return None
    for seg in f.get("segments", ()):
        if seg["start"] <= line < seg["start"] + len(seg["lines"]):
            return seg["lines"][line - seg["start"]]
    return None
