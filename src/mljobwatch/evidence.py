"""Build the EvidenceRecord for one attempt. Reads files; no subprocess, no clock."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from . import fingerprint as fp
from .readers import find_logs, rank_of, read_manifest, read_metric_rows
from .types import (EvidenceRecord, JobPhase, LogExcerpt, MetricPoint, RunConfig,
                    SlurmJobInfo)

LOSS_TAIL = 50
METRIC_SCAN = 20000  # metric lines scanned per pass (streak / last finite step)
FAILURE_BEFORE, FAILURE_AFTER, FAILURE_MAX_AFTER = 5, 24, 44  # ~30 lines typical
SAMPLE_BEFORE, SAMPLE_AFTER = 3, 6
TAIL_LINES = 20
MAX_LINE_CHARS = 500
MAX_TOTAL_LINES = 150

_RESUME_RE = re.compile(r"resumed_from_step=(\d+)")
_TRACEBACK_RE = re.compile(r"^Traceback \(most recent call last\)")
_CASCADE_RE = re.compile(
    r"DistNetworkError|DistBackendError|DistStoreError|SIGTERM|"
    r"[Cc]onnection (?:closed|reset) by peer|"
    r"NCCL\s+(?:error|WARN|timeout)|NCCL.*(?:timed out|timeout)|"
    r"ProcessGroupNCCL.*(?:[Tt]imeout|timed out|[Ww]atchdog)|"
    r"[Ww]atchdog caught collective|Socket Timeout|"
    r"terminated with signal")
_ROOT_RE = re.compile(
    r"CUDA out of memory|\bKilled\b|[Ss]egmentation fault|segfault|"
    r"^[A-Za-z_][\w.]*(?:Error|Exception)\b(?::|$)")


@dataclass
class _Log:
    path: str
    rank: Optional[int]
    lines: list[str]  # raw, no trailing newline
    stamps: list[float]  # per-line epoch, inherited; inf when unknown


@dataclass
class _Event:
    ts: float
    rank: int
    line: int  # 0-based index
    log: _Log
    cascade: bool
    end: int  # 0-based index of the last line that belongs to the event


def _read_log(path: str) -> _Log:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            raw = [ln.rstrip("\r\n")[:MAX_LINE_CHARS] for ln in f]
    except OSError:
        raw = []
    stamps, prev = [], float("inf")
    for ln in raw:
        ts, _ = fp.split_timestamp(ln)
        if ts is not None:
            prev = ts
        stamps.append(prev)
    return _Log(path, rank_of(path), raw, stamps)


def _find_events(log: _Log) -> list[_Event]:
    events: list[_Event] = []
    n = len(log.lines)
    rank = log.rank if log.rank is not None else 0
    for i, raw in enumerate(log.lines):
        _ts, text = fp.split_timestamp(raw)
        if text[:1].isspace():
            continue
        if _TRACEBACK_RE.match(text):
            exc_i, exc_text = None, ""
            for j in range(i + 1, min(n, i + 200)):
                t = fp.split_timestamp(log.lines[j])[1]
                if t[:1].isspace() or _TRACEBACK_RE.match(t) or not t.strip():
                    continue
                if t.startswith(("During handling", "The above exception")):
                    continue
                exc_i, exc_text = j, t
                break
            end = exc_i if exc_i is not None else i
            cascade = bool(_CASCADE_RE.search(exc_text))
            events.append(_Event(log.stamps[i], rank, i, log, cascade, end))
        elif _CASCADE_RE.search(text):
            events.append(_Event(log.stamps[i], rank, i, log, True, i))
        elif _ROOT_RE.search(text):
            events.append(_Event(log.stamps[i], rank, i, log, False, i))
    return events


def _excerpt(ev: _Event, role: str, before: int, after: int, max_after: int) -> LogExcerpt:
    n = len(ev.log.lines)
    start = max(0, ev.line - before)
    end = min(n - 1, max(ev.line + after, min(ev.end + 3, ev.line + max_after)))
    return LogExcerpt(
        file=ev.log.path, start_line=start + 1, end_line=end + 1,
        lines=tuple(ev.log.lines[start:end + 1]), rank=ev.log.rank, role=role)


def _tail_excerpt(log: _Log) -> Optional[LogExcerpt]:
    n = len(log.lines)
    if n == 0:
        return None
    start = max(0, n - TAIL_LINES)
    return LogExcerpt(file=log.path, start_line=start + 1, end_line=n,
                      lines=tuple(log.lines[start:]), rank=log.rank, role="tail")


def _key(e: _Event):
    return (e.ts, e.rank, e.line)


def _trim(excerpts: list[LogExcerpt]) -> list[LogExcerpt]:
    """Bound the total to MAX_TOTAL_LINES by shrinking cascade samples then the tail."""
    over = sum(len(e.lines) for e in excerpts) - MAX_TOTAL_LINES
    out = list(excerpts)
    for role in ("cascade", "tail"):
        for i in range(len(out) - 1, -1, -1):
            e = out[i]
            if over <= 0 or e.role != role or (role == "cascade" and i == 0):
                continue
            cut = min(over, max(0, len(e.lines) - 5))
            if cut:
                out[i] = LogExcerpt(e.file, e.start_line, e.end_line - cut,
                                    e.lines[:len(e.lines) - cut], e.rank, e.role)
                over -= cut
    return out


SKIP_WARMUP_INTERVALS = 2  # the first intervals of an attempt include start-up and compilation


def step_times(points: list[MetricPoint], window: int) -> tuple[Optional[float], Optional[float]]:
    """(baseline, recent) median seconds per step of this attempt: the first `window` intervals
    after warm-up, and the newest `window`. None until both windows are full and do not overlap."""
    rates: list[float] = []
    for a, b in zip(points, points[1:]):
        if b.step > a.step and b.wall_time >= a.wall_time:
            rates.append((b.wall_time - a.wall_time) / (b.step - a.step))
    rates = rates[SKIP_WARMUP_INTERVALS:]
    if window < 1 or len(rates) < 2 * window:
        return None, None

    def median(xs: list[float]) -> float:
        s = sorted(xs)
        n = len(s)
        return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2

    return median(rates[:window]), median(rates[-window:])


def build_evidence(run: RunConfig, attempt: int, job: SlurmJobInfo,
                   observed_at: float) -> EvidenceRecord:
    # ---- metrics (only points written by this attempt)
    rows = read_metric_rows(run.metrics_path, tail=METRIC_SCAN)
    if job.phase == JobPhase.PENDING:
        rows = []
    elif job.start_time is not None:
        rows = [r for r in rows if r[0].wall_time >= job.start_time - 5.0]
    points: list[MetricPoint] = [r[0] for r in rows]
    last_step = points[-1].step if points else None
    seconds_since = observed_at - points[-1].wall_time if points else None
    if not points and job.phase == JobPhase.RUNNING and job.start_time is not None:
        # RUNNING but nothing logged by this attempt yet (hang while loading, or before the
        # first metric): measure the silence from the job's start, so the stall detector
        # (which only reads seconds_since_last_metric) still fires.
        seconds_since = observed_at - job.start_time
    gpu_util = next((g for _p, g in reversed(rows) if g is not None), None)
    loss_tail = tuple(points[-LOSS_TAIL:])
    # Streak and last finite step come from all of this attempt's points, not the bounded
    # loss_tail (a NaN run logs every step, so the tail alone would cap the count at 50).
    streak = 0
    for p in reversed(points):
        if p.finite:
            break
        streak += 1
    last_finite = next((p.step for p in reversed(points) if p.finite), None)
    baseline_s, recent_s = step_times(points, run.slowdown_window)

    # ---- checkpoints
    ckpts = read_manifest(run.manifest_path)
    last_ckpt = ckpts[0].step if ckpts else None

    # ---- logs
    logs = [_read_log(p) for p in find_logs(run, job.job_id)]
    rank0 = next((lg for lg in logs if lg.rank == 0), None)
    resume_step: Optional[int] = None
    if rank0:
        for ln in rank0.lines:
            m = _RESUME_RE.search(fp.split_timestamp(ln)[1])
            if m:
                resume_step = int(m.group(1))
                break

    events = [e for lg in logs for e in _find_events(lg)]
    roots = sorted((e for e in events if not e.cascade), key=_key)
    cascades = sorted((e for e in events if e.cascade), key=_key)

    excerpts: list[LogExcerpt] = []
    first_rank: Optional[int] = None
    if roots:
        first = roots[0]
        first_rank = first.rank
        excerpts.append(_excerpt(first, "first_failure", FAILURE_BEFORE, FAILURE_AFTER,
                                 FAILURE_MAX_AFTER))
        pool = cascades
        main_path = first.log.path
    elif cascades:
        excerpts.append(_excerpt(cascades[0], "cascade", FAILURE_BEFORE, FAILURE_AFTER,
                                 FAILURE_MAX_AFTER))
        pool = cascades[1:]
        main_path = cascades[0].log.path
    else:
        pool, main_path = [], None
    seen = {main_path}
    for ev in pool:
        if len(excerpts) >= 3 or ev.log.path in seen:
            continue
        seen.add(ev.log.path)
        excerpts.append(_excerpt(ev, "cascade", SAMPLE_BEFORE, SAMPLE_AFTER, SAMPLE_AFTER))

    tail_log = rank0 or (logs[0] if logs else None)
    tail = _tail_excerpt(tail_log) if tail_log else None
    if tail and not any(e.file == tail.file and e.start_line <= tail.start_line
                        and e.end_line >= tail.end_line for e in excerpts):
        excerpts.append(tail)
    excerpts = _trim(excerpts)

    return EvidenceRecord(
        run_id=run.run_id, attempt=attempt, observed_at=observed_at, job=job,
        resume_step=resume_step, last_step=last_step, last_checkpoint_step=last_ckpt,
        checkpoints=tuple(ckpts), loss_tail=loss_tail, nonfinite_streak=streak,
        seconds_since_last_metric=seconds_since, gpu_util=gpu_util,
        first_failing_rank=first_rank, excerpts=tuple(excerpts),
        fingerprint=fp.derive(excerpts, job), last_finite_step=last_finite,
        step_time_baseline_s=baseline_s, step_time_recent_s=recent_s)
