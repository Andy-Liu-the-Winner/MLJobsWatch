"""Readers for the training contract files: metrics JSONL, checkpoint manifest, logs."""

from __future__ import annotations

import glob
import json
import math
import os
import re
from typing import Optional

from .types import Checkpoint, MetricPoint, RunConfig


def _tail_lines(path: str, n: int) -> list[str]:
    """Last n complete-or-torn lines of a file, reading from the end."""
    with open(path, "rb") as f:
        f.seek(0, os.SEEK_END)
        end = f.tell()
        block, data, pos = 65536, b"", end
        while pos > 0 and data.count(b"\n") <= n:
            step = min(block, pos)
            pos -= step
            f.seek(pos)
            data = f.read(step) + data
        lines = data.split(b"\n")
        if pos > 0:
            lines = lines[1:]  # first line may be cut mid-way
    kept = [ln for ln in lines if ln.strip()]
    return [ln.decode("utf-8", errors="replace") for ln in kept[-n:]] if n > 0 else []


def read_metric_rows(path: str, tail: int = 200) -> list[tuple[MetricPoint, Optional[float]]]:
    """Like read_metrics but also returns each line's gpu_util (None when absent)."""
    try:
        lines = _tail_lines(path, tail)
    except OSError:
        return []
    out: list[tuple[MetricPoint, Optional[float]]] = []
    for ln in lines:
        try:
            d = json.loads(ln)
            step = d["step"]
            wall = float(d["wall_time"])
            if isinstance(step, bool) or not isinstance(step, int):
                continue
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
        loss = d.get("loss")
        if loss is not None:
            try:
                loss = float(loss)
            except (TypeError, ValueError):
                loss = None
        if loss is not None and not math.isfinite(loss):
            loss = None
        finite = bool(d.get("finite", loss is not None)) and loss is not None
        g = d.get("gpu_util")
        gpu = float(g) if isinstance(g, (int, float)) and not isinstance(g, bool) else None
        out.append((MetricPoint(step=step, loss=loss, wall_time=wall, finite=finite), gpu))
    return out


def read_metrics(path: str, tail: int = 200) -> list[MetricPoint]:
    """Last `tail` parseable metric points, oldest first. Missing file -> []. A torn
    or otherwise unparseable line is skipped."""
    return [p for p, _g in read_metric_rows(path, tail)]


def read_manifest(path: str) -> list[Checkpoint]:
    """Checkpoints newest first, only those whose file exists and is non-empty.
    Relative checkpoint paths are resolved against the manifest's directory."""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        entries = data["checkpoints"]
    except (OSError, ValueError, KeyError, TypeError):
        return []
    base = os.path.dirname(os.path.abspath(path))
    out: list[Checkpoint] = []
    for e in entries if isinstance(entries, list) else []:
        try:
            step, p = e["step"], e["path"]
            if isinstance(step, bool) or not isinstance(step, int) or not isinstance(p, str):
                continue
            full = p if os.path.isabs(p) else os.path.join(base, p)
            if os.path.isfile(full) and os.path.getsize(full) > 0:
                out.append(Checkpoint(step=step, path=full))
        except (KeyError, TypeError, OSError):
            continue
    out.sort(key=lambda c: -c.step)
    return out


_RANK_RE = re.compile(r"\.rank(\d+)\.log$")


def rank_of(path: str) -> Optional[int]:
    m = _RANK_RE.search(os.path.basename(path))
    return int(m.group(1)) if m else None


def find_logs(run: RunConfig, job_id: str) -> list[str]:
    """Per-rank logs for a job, sorted by rank (rank-less files last)."""
    pattern = run.log_glob.replace("{job_id}", job_id)
    if not os.path.isabs(pattern):
        pattern = os.path.join(run.run_dir, pattern)
    files = [p for p in glob.glob(pattern) if os.path.isfile(p)]
    return sorted(files, key=lambda p: (rank_of(p) is None, rank_of(p) or 0, p))
