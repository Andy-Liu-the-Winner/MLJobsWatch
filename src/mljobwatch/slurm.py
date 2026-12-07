"""Slurm access: RealSlurm (subprocess), FakeSlurm (in-memory, for tests), helpers."""

from __future__ import annotations

import os
import re
import subprocess
from datetime import datetime
from itertools import product
from typing import Callable, Optional, Sequence

from .types import (JobPhase, NodeInfo, SlurmClient, SlurmJobInfo, SlurmMaintenance,
                    SlurmUnavailable)

MAINTENANCE_MARKER = "Slurm Maintenance in Progress"
# Lower-case phrases that mean a site wrapper replaced the command with a maintenance notice.
MAINTENANCE_MARKERS = (
    MAINTENANCE_MARKER.lower(),
    "maintenance in progress",
    "scheduled maintenance",
    "system maintenance",
    "slurm is currently unavailable",
)

# A runner executes argv with a timeout and returns (returncode, stdout, stderr).
# It may raise subprocess.TimeoutExpired or OSError; RealSlurm maps those to
# SlurmUnavailable. Tests inject a fake runner so no real command ever runs.
Runner = Callable[[Sequence[str], float], tuple[int, str, str]]


class SlurmSubmitError(RuntimeError):
    """sbatch ran but rejected the submission (not a Slurm outage)."""


def subprocess_runner(argv: Sequence[str], timeout: float) -> tuple[int, str, str]:
    p = subprocess.run(list(argv), capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout, p.stderr


# --------------------------------------------------------------------------- helpers

_TERMINAL = {
    "COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "PREEMPTED", "NODE_FAIL",
    "OUT_OF_MEMORY", "BOOT_FAIL", "DEADLINE", "REVOKED",
}
_RUNNING = {
    "RUNNING", "COMPLETING", "CONFIGURING", "RESIZING", "SIGNALING", "STAGE_OUT",
    "SUSPENDED", "STOPPED",
}
_PENDING = {"PENDING", "REQUEUED", "REQUEUE_HOLD", "REQUEUE_FED", "RESV_DEL_HOLD"}


def normalize_state(raw: str) -> str:
    """First word, upper case, trailing '+' removed: 'CANCELLED by 123' -> 'CANCELLED'."""
    words = raw.strip().split()
    if not words:
        return ""
    return words[0].rstrip("+").upper()


def phase_of(state: str) -> JobPhase:
    s = normalize_state(state)
    if s in _PENDING:
        return JobPhase.PENDING
    if s in _RUNNING:
        return JobPhase.RUNNING
    if s in _TERMINAL:
        return JobPhase.TERMINAL
    return JobPhase.UNKNOWN


def _split_top(s: str) -> list[str]:
    parts, depth, cur = [], 0, []
    for ch in s:
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return [p.strip() for p in parts if p.strip()]


def _expand_one(spec: str) -> list[str]:
    m = re.search(r"\[([^\]]*)\]", spec)
    if not m:
        return [spec]
    prefix, suffix = spec[: m.start()], spec[m.end():]
    values: list[str] = []
    for item in m.group(1).split(","):
        item = item.strip()
        if "-" in item:
            lo, hi = item.split("-", 1)
            width = len(lo)
            values += [str(i).zfill(width) for i in range(int(lo), int(hi) + 1)]
        elif item:
            values.append(item)
    out: list[str] = []
    for v, rest in product(values, _expand_one(suffix)):
        out.append(prefix + v + rest)
    return out


def expand_nodelist(nodelist: str) -> tuple[str, ...]:
    """'gpua[001-003,007]' -> ('gpua001','gpua002','gpua003','gpua007'). Empty and
    placeholders such as 'None assigned' or '(null)' give ()."""
    s = (nodelist or "").strip()
    if not s or s.lower() in {"none assigned", "(null)", "none", "n/a"}:
        return ()
    out: list[str] = []
    for part in _split_top(s):
        out += _expand_one(part)
    return tuple(out)


def parse_exit_code(text: str) -> tuple[Optional[int], Optional[int]]:
    """'1:9' -> (1, 9). Malformed -> (None, None). A signal of 0 means no signal."""
    m = re.fullmatch(r"\s*(\d+):(\d+)\s*", text or "")
    if not m:
        return None, None
    sig = int(m.group(2))
    return int(m.group(1)), (sig if sig else None)


def parse_time(text: str) -> Optional[float]:
    """Slurm local ISO time -> epoch seconds. 'N/A', 'Unknown', 'None' -> None."""
    t = (text or "").strip()
    if not t or t.lower() in {"n/a", "unknown", "none"}:
        return None
    try:
        return datetime.fromisoformat(t).timestamp()
    except ValueError:
        return None


def parse_duration(text: str) -> Optional[int]:
    """Slurm time limit ('1-02:00:00', '30:00', '00:01:00', '45') -> seconds.
    UNLIMITED / Partition_Limit / unparseable -> None."""
    t = (text or "").strip()
    m = re.fullmatch(r"(?:(\d+)-)?(\d+)(?::(\d+))?(?::(\d+))?", t)
    if not m:
        return None
    days = int(m.group(1) or 0)
    nums = [int(x) for x in (m.group(2), m.group(3), m.group(4)) if x is not None]
    if "-" in t:  # D-HH[:MM[:SS]]
        h, mi, s = (nums + [0, 0])[:3]
    elif len(nums) == 1:  # bare number = minutes
        h, mi, s = 0, nums[0], 0
    elif len(nums) == 2:  # MM:SS
        h, mi, s = 0, nums[0], nums[1]
    else:
        h, mi, s = nums
    return days * 86400 + h * 3600 + mi * 60 + s


def is_maintenance_notice(*texts: str) -> bool:
    low = " ".join(t or "" for t in texts).lower()
    return any(m in low for m in MAINTENANCE_MARKERS)


def _check_banner(*texts: str) -> None:
    if is_maintenance_notice(*texts):
        raise SlurmMaintenance("Slurm maintenance in progress")


def parse_mem_gb(text: str) -> Optional[float]:
    """sacct MaxRSS ('123456K', '2.5G', '512M', '1T', '0') -> GB. Empty -> None."""
    t = (text or "").strip()
    m = re.fullmatch(r"([0-9.]+)([KMGTP]?)", t, re.I)
    if not m:
        return None
    scale = {"": 1 / 1024 ** 3, "K": 1 / 1024 ** 2, "M": 1 / 1024, "G": 1.0, "T": 1024.0,
             "P": 1024.0 ** 2}[m.group(2).upper()]
    try:
        return float(m.group(1)) * scale
    except ValueError:
        return None


def _job_sort_key(job_id: str) -> tuple[int, str]:
    m = re.match(r"\d+", job_id)
    return (int(m.group(0)) if m else -1, job_id)


def _match_comment_rows(text: str, comment: str) -> list[str]:
    """Job ids from 'JobID|Comment' lines whose comment equals `comment` exactly."""
    out = []
    for ln in text.splitlines():
        if "|" not in ln:
            continue
        jid, _sep, c = ln.partition("|")
        if jid.strip() and c.strip() == comment:
            out.append(jid.strip())
    return out


# --------------------------------------------------------------------------- RealSlurm

_SQUEUE_FMT = "%T|%r|%N|%V|%S|%l"
_SACCT_FMT = "JobID,State,ExitCode,NodeList,Submit,Start,End,Timelimit"


class RealSlurm(SlurmClient):
    def __init__(self, timeout_s: float = 30.0, runner: Runner = subprocess_runner,
                 sbatch_path: str = "sbatch"):
        self.timeout_s = timeout_s
        self._runner = runner
        self._sbatch = sbatch_path
        self.calls: dict[str, int] = {}  # Slurm commands run, by name (controller load, E2)

    def _run(self, argv: Sequence[str]) -> tuple[int, str, str]:
        name = os.path.basename(str(argv[0])) if argv else "?"
        self.calls[name] = self.calls.get(name, 0) + 1
        try:
            rc, out, err = self._runner(argv, self.timeout_s)
        except subprocess.TimeoutExpired as e:
            raise SlurmUnavailable(f"{argv[0]} timed out after {self.timeout_s}s") from e
        except OSError as e:
            raise SlurmUnavailable(f"{argv[0]} could not run: {e}") from e
        _check_banner(out, err)
        return rc, out, err

    # -- query
    def query(self, job_id: str) -> Optional[SlurmJobInfo]:
        sq = self._query_squeue(job_id)
        if sq is not None and sq.phase != JobPhase.TERMINAL and sq.state != "COMPLETING":
            return sq
        sa = self._query_sacct(job_id)
        # squeue knew a just-finished job but lacks exit code/end time: prefer sacct.
        return sa if sa is not None else sq

    def _query_squeue(self, job_id: str) -> Optional[SlurmJobInfo]:
        rc, out, err = self._run(["squeue", "-h", "-j", job_id, "-o", _SQUEUE_FMT])
        if rc != 0:
            if "Invalid job id" in err or "Invalid job id" in out:
                return None
            raise SlurmUnavailable(f"squeue exit {rc}: {err.strip()[:200]}")
        line = next((ln for ln in out.splitlines() if ln.strip()), "")
        if not line:
            return None
        f = line.split("|")
        if len(f) < 6:
            raise SlurmUnavailable(f"unparseable squeue output: {line[:200]!r}")
        state = normalize_state(f[0])
        phase = phase_of(state)
        reason = f[1].strip()
        return SlurmJobInfo(
            job_id=job_id,
            state=state,
            phase=phase,
            reason=None if reason in ("", "None") else reason,
            node_list=expand_nodelist(f[2]),
            submit_time=parse_time(f[3]),
            # a pending job's StartTime is only Slurm's estimate
            start_time=None if phase == JobPhase.PENDING else parse_time(f[4]),
            time_limit_s=parse_duration(f[5]),
        )

    def _query_sacct(self, job_id: str) -> Optional[SlurmJobInfo]:
        rc, out, err = self._run(
            ["sacct", "-X", "-n", "-P", "-j", job_id, "-o", _SACCT_FMT])
        if rc != 0:
            raise SlurmUnavailable(f"sacct exit {rc}: {err.strip()[:200]}")
        lines = [ln for ln in out.splitlines() if ln.strip()]
        if not lines:
            return None
        rows = [ln.split("|") for ln in lines]
        row = next((r for r in rows if r[0] == job_id), rows[0])
        if len(row) < 8:
            raise SlurmUnavailable(f"unparseable sacct output: {lines[0][:200]!r}")
        state = normalize_state(row[1])
        code, sig = parse_exit_code(row[2])
        return SlurmJobInfo(
            job_id=job_id,
            state=state,
            phase=phase_of(state),
            exit_code=code,
            signal=sig,
            node_list=expand_nodelist(row[3]),
            submit_time=parse_time(row[4]),
            start_time=parse_time(row[5]),
            end_time=parse_time(row[6]),
            time_limit_s=parse_duration(row[7]),
        )

    def query_many(self, job_ids: Sequence[str]) -> dict[str, Optional[SlurmJobInfo]]:
        """One squeue call (and one sacct call for jobs squeue no longer shows) for many
        jobs. Falls back to per-job `query` if the batched command is rejected (for example
        an unknown id in the list on older Slurm). SlurmUnavailable when Slurm is down."""
        ids = sorted({j for j in job_ids if j})
        if not ids:
            return {}
        rc, out, err = self._run(["squeue", "-h", "-j", ",".join(ids), "-o", "%i|" + _SQUEUE_FMT])
        if rc != 0:
            return {j: self.query(j) for j in ids}
        live: dict[str, SlurmJobInfo] = {}
        for ln in out.splitlines():
            f = ln.split("|")
            if len(f) < 7 or f[0].strip() not in ids:
                continue
            jid = f[0].strip()
            state = normalize_state(f[1])
            phase = phase_of(state)
            reason = f[2].strip()
            live[jid] = SlurmJobInfo(
                job_id=jid, state=state, phase=phase,
                reason=None if reason in ("", "None") else reason,
                node_list=expand_nodelist(f[3]), submit_time=parse_time(f[4]),
                start_time=None if phase == JobPhase.PENDING else parse_time(f[5]),
                time_limit_s=parse_duration(f[6]))
        result: dict[str, Optional[SlurmJobInfo]] = {}
        rest = []
        for j in ids:
            sq = live.get(j)
            if sq is not None and sq.phase != JobPhase.TERMINAL and sq.state != "COMPLETING":
                result[j] = sq
            else:
                rest.append(j)
        if rest:
            rc, out, err = self._run(["sacct", "-X", "-n", "-P", "-j", ",".join(rest), "-o", _SACCT_FMT])
            if rc != 0:
                raise SlurmUnavailable(f"sacct exit {rc}: {err.strip()[:200]}")
            rows = {}
            for ln in out.splitlines():
                r = ln.split("|")
                if len(r) >= 8 and r[0] in rest:
                    rows[r[0]] = r
            for j in rest:
                row = rows.get(j)
                if row is None:
                    result[j] = live.get(j)
                    continue
                state = normalize_state(row[1])
                code, sig = parse_exit_code(row[2])
                result[j] = SlurmJobInfo(
                    job_id=j, state=state, phase=phase_of(state), exit_code=code, signal=sig,
                    node_list=expand_nodelist(row[3]), submit_time=parse_time(row[4]),
                    start_time=parse_time(row[5]), end_time=parse_time(row[6]),
                    time_limit_s=parse_duration(row[7]))
        return result

    # -- cluster state (read-only)
    def ping(self) -> bool:
        """`scontrol ping`: True when the controller answers UP."""
        rc, out, err = self._run(["scontrol", "ping"])
        text = (out + " " + err).upper()
        if "UP" in text and "DOWN" not in text:
            return True
        if rc != 0 or "DOWN" in text:
            return False
        raise SlurmUnavailable(f"unparseable scontrol ping output: {out.strip()[:200]!r}")

    def partitions(self) -> list[dict]:
        """`sinfo` partition summary: [{"name", "avail", "nodes", "states": {state: n}}]."""
        rc, out, err = self._run(["sinfo", "-h", "-o", "%P|%a|%D|%T"])
        if rc != 0:
            raise SlurmUnavailable(f"sinfo exit {rc}: {err.strip()[:200]}")
        parts: dict[str, dict] = {}
        for ln in out.splitlines():
            f = ln.split("|")
            if len(f) < 4:
                continue
            name = f[0].strip().rstrip("*")
            p = parts.setdefault(name, {"name": name, "avail": f[1].strip(), "nodes": 0, "states": {}})
            try:
                n = int(f[2])
            except ValueError:
                n = 0
            p["nodes"] += n
            st = f[3].strip().lower()
            p["states"][st] = p["states"].get(st, 0) + n
        return list(parts.values())[:50]

    def nodes(self, names: Sequence[str]) -> dict[str, NodeInfo]:
        """`sinfo -N` state and reason for the given nodes only."""
        names = sorted({n for n in names if n})
        if not names:
            return {}
        rc, out, err = self._run(["sinfo", "-h", "-N", "-n", ",".join(names), "-o", "%N|%T|%E"])
        if rc != 0:
            raise SlurmUnavailable(f"sinfo exit {rc}: {err.strip()[:200]}")
        res: dict[str, NodeInfo] = {}
        for ln in out.splitlines():
            f = ln.split("|", 2)
            if len(f) < 2 or f[0].strip() not in names:
                continue
            reason = f[2].strip() if len(f) > 2 else ""
            res.setdefault(f[0].strip(), NodeInfo(f[0].strip(), f[1].strip().lower(),
                                                  None if reason in ("", "none", "None") else reason))
        return res

    def job_usage(self, job_id: str) -> dict:
        """`sacct` MaxRSS (largest over the job's steps, in GB) and State."""
        rc, out, err = self._run(["sacct", "-n", "-P", "-j", job_id, "-o", "JobID,MaxRSS,State"])
        if rc != 0:
            raise SlurmUnavailable(f"sacct exit {rc}: {err.strip()[:200]}")
        rss: list[float] = []
        state = None
        for ln in out.splitlines():
            f = ln.split("|")
            if len(f) < 3:
                continue
            g = parse_mem_gb(f[1])
            if g is not None:
                rss.append(g)
            if f[0].strip() == job_id:
                state = normalize_state(f[2]) or None
        return {"max_rss_gb": max(rss) if rss else None, "state": state}

    # -- submit / cancel
    def build_submit_argv(self, script: str, env: dict[str, str],
                          extra_args: list[str]) -> list[str]:
        argv = [self._sbatch, "--parsable", *extra_args]
        if env:
            for k, v in env.items():
                if "," in k or "=" in k or "," in str(v):
                    raise ValueError(f"cannot pass {k!r} through --export (comma or '=')")
            argv.append("--export=ALL," + ",".join(f"{k}={v}" for k, v in env.items()))
        argv.append(script)
        return argv

    def submit(self, script: str, env: dict[str, str], extra_args: list[str]) -> str:
        """Raises SlurmUnavailable on timeout/maintenance (the job may or may not exist:
        callers must look for it before resubmitting) and SlurmSubmitError on rejection."""
        rc, out, err = self._run(self.build_submit_argv(script, env, extra_args))
        if rc != 0:
            raise SlurmSubmitError(f"sbatch exit {rc}: {err.strip()[:300]}")
        job_id = out.strip().splitlines()[-1].split(";")[0].strip() if out.strip() else ""
        if not job_id.isdigit():
            raise SlurmSubmitError(f"unexpected sbatch output: {out.strip()[:200]!r}")
        return job_id

    def cancel(self, job_id: str) -> bool:
        rc, _out, _err = self._run(["scancel", job_id])
        return rc == 0

    def find_by_comment(self, comment: str) -> Optional[str]:
        """Newest job id whose --comment equals `comment` exactly, from squeue (live jobs)
        and sacct (last 7 days). None when there is none; SlurmUnavailable on any failure."""
        found: list[str] = []
        rc, out, err = self._run(["squeue", "--me", "-h", "-o", "%i|%k"])
        if rc != 0:
            raise SlurmUnavailable(f"squeue exit {rc}: {err.strip()[:200]}")
        found += _match_comment_rows(out, comment)
        rc, out, err = self._run(
            ["sacct", "-X", "-n", "-P", "--starttime", "now-7days", "-o", "JobID,Comment"])
        if rc != 0:
            raise SlurmUnavailable(f"sacct exit {rc}: {err.strip()[:200]}")
        found += _match_comment_rows(out, comment)
        return max(found, key=_job_sort_key) if found else None


# --------------------------------------------------------------------------- FakeSlurm


class FakeSlurm(SlurmClient):
    """In-memory scriptable Slurm for tests.

    - `set(job_id, SlurmJobInfo)` defines what `query` returns (unknown ids -> None).
    - `submit` records `(script, env, extra_args)` in `.submitted`, takes the id from
      the front of `.next_job_ids` (else auto-generates "9000001", ...), and registers
      the job as PENDING.
    - `cancel` records the id in `.cancelled` and returns True; it does not change state
      (tests call `set` to move the job to CANCELLED when they want that).
    - `submit` also remembers the `--comment=` value in `.comments`; `find_by_comment`
      returns the newest (highest numeric id) job with that exact comment.
    - `.unavailable = True` makes query/submit/cancel/find_by_comment raise SlurmUnavailable;
      `.maintenance = True` makes them raise SlurmMaintenance.
    - `ping`, `partitions`, `nodes` and `job_usage` answer from `.controller_up`,
      `.partition_rows`, `.node_infos` and `.usage`.
    """

    def __init__(self) -> None:
        self.jobs: dict[str, SlurmJobInfo] = {}
        self.submitted: list[tuple[str, dict[str, str], list[str]]] = []
        self.cancelled: list[str] = []
        self.next_job_ids: list[str] = []
        self.unavailable: bool = False
        self.comments: dict[str, str] = {}  # job_id -> its --comment= value
        self._auto = 9000000
        # optional cluster-state answers for the observation sources
        self.controller_up: bool = True
        self.partition_rows: list[dict] = []
        self.node_infos: dict[str, NodeInfo] = {}
        self.usage: dict[str, dict] = {}
        self.maintenance: bool = False

    def set(self, job_id: str, info: SlurmJobInfo) -> None:
        self.jobs[job_id] = info

    def _check(self) -> None:
        if self.maintenance:
            raise SlurmMaintenance("Slurm maintenance in progress")
        if self.unavailable:
            raise SlurmUnavailable("fake slurm unavailable")

    def ping(self) -> bool:
        self._check()
        return self.controller_up

    def partitions(self) -> list[dict]:
        self._check()
        return list(self.partition_rows)

    def nodes(self, names: Sequence[str]) -> dict[str, NodeInfo]:
        self._check()
        return {n: self.node_infos[n] for n in names if n in self.node_infos}

    def job_usage(self, job_id: str) -> dict:
        self._check()
        return dict(self.usage.get(job_id, {"max_rss_gb": None, "state": None}))

    def query(self, job_id: str) -> Optional[SlurmJobInfo]:
        self._check()
        return self.jobs.get(job_id)

    def submit(self, script: str, env: dict[str, str], extra_args: list[str]) -> str:
        self._check()
        if self.next_job_ids:
            job_id = self.next_job_ids.pop(0)
        else:
            self._auto += 1
            job_id = str(self._auto)
        self.submitted.append((script, dict(env), list(extra_args)))
        for a in extra_args:
            if a.startswith("--comment="):
                self.comments[job_id] = a.split("=", 1)[1]
        self.jobs[job_id] = SlurmJobInfo(job_id=job_id, state="PENDING",
                                         phase=JobPhase.PENDING, reason="Priority")
        return job_id

    def cancel(self, job_id: str) -> bool:
        self._check()
        self.cancelled.append(job_id)
        return True

    def find_by_comment(self, comment: str) -> Optional[str]:
        self._check()
        ids = [j for j, c in self.comments.items() if c == comment]
        return max(ids, key=_job_sort_key) if ids else None
