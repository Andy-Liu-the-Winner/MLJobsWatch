"""Adapters: the only places where the sources reach outside commands or the file system.

- SchedulerAdapter: wraps any SlurmClient. RealSlurm and FakeSlurm implement the optional
  read-only methods (query_many, ping, partitions, nodes, job_usage); a client that lacks
  one makes that part of the observation "unknown" instead of failing.
- NodeProbe: on-node checks inside the job's own allocation (`srun --jobid --overlap`).
- FileSystem: free space, quota and checkpoint file checks.

Tests and the simulator swap in fakes; nothing here runs at import time.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import zipfile
from dataclasses import dataclass
from typing import Any, Optional, Protocol, Sequence

from ..slurm import Runner, is_maintenance_notice, subprocess_runner
from ..types import NodeInfo, SlurmClient, SlurmJobInfo, SlurmMaintenance, SlurmUnavailable


class NotSupported(Exception):
    """The backend cannot answer this question (the source reports "unknown")."""


class SchedulerAdapter:
    def __init__(self, client: SlurmClient):
        self.client = client

    def _opt(self, name: str):
        fn = getattr(self.client, name, None)
        if fn is None:
            raise NotSupported(f"{type(self.client).__name__} has no {name}()")
        return fn

    def jobs(self, job_ids: Sequence[str]) -> dict[str, Any]:
        """{job_id: SlurmJobInfo | None | Exception}. Per-id exceptions are kept so one bad
        id does not hide the others."""
        ids = [j for j in dict.fromkeys(job_ids) if j]
        many = getattr(self.client, "query_many", None)
        if many is not None:
            try:
                got = many(ids)
                return {j: got.get(j) for j in ids}
            except SlurmUnavailable as e:
                return {j: e for j in ids}
        out: dict[str, Any] = {}
        for j in ids:
            try:
                out[j] = self.client.query(j)
            except SlurmUnavailable as e:
                out[j] = e
        return out

    def ping(self) -> bool:
        return bool(self._opt("ping")())

    def partitions(self) -> list[dict]:
        return list(self._opt("partitions")())

    def nodes(self, names: Sequence[str]) -> dict[str, NodeInfo]:
        return dict(self._opt("nodes")(list(names)))

    def job_usage(self, job_id: str) -> dict:
        return dict(self._opt("job_usage")(job_id))


# --------------------------------------------------------------------------- node probe


class ProbeError(Exception):
    pass


class NodeProbe(Protocol):
    def probe(self, job_id: str, node: str) -> dict[str, Any]:
        """{"samples": [[{pid, ppid, stat, cpu_s, args}], [...]], "interval_s", "xid": int|None}.
        Two process listings `interval_s` apart, plus the node's XID count when readable."""

    def py_spy(self, job_id: str, node: str, pid: int) -> str:
        """`py-spy dump` of one process, bounded."""


_PROBE_SCRIPT = (
    "ps -eo pid=,ppid=,stat=,times=,args= 2>/dev/null; echo ---SAMPLE---; sleep {interval}; "
    "ps -eo pid=,ppid=,stat=,times=,args= 2>/dev/null; echo ---XID---; "
    "if out=$(dmesg 2>/dev/null); then printf '%s\\n' \"$out\" | grep -c 'NVRM: Xid' || true; "
    "else echo unknown; fi"
)
MAX_PROBE_LINES = 400
MAX_PYSPY_CHARS = 4000


def parse_ps(text: str) -> list[dict[str, Any]]:
    out = []
    for ln in text.splitlines()[:MAX_PROBE_LINES]:
        f = ln.split(None, 4)
        if len(f) < 4 or not f[0].isdigit():
            continue
        try:
            cpu = float(f[3])
        except ValueError:
            continue
        out.append({"pid": int(f[0]), "ppid": int(f[1]) if f[1].isdigit() else None,
                    "stat": f[2], "cpu_s": cpu, "args": (f[4] if len(f) > 4 else "")[:200]})
    return out


def parse_probe_output(text: str) -> dict[str, Any]:
    first, _, rest = text.partition("---SAMPLE---")
    second, _, xid = rest.partition("---XID---")
    x = xid.strip().splitlines()
    xid_n: Optional[int] = int(x[0]) if x and x[0].strip().isdigit() else None
    return {"samples": [parse_ps(first), parse_ps(second)], "xid": xid_n}


class SrunProbe:
    """Runs the probe inside the job's allocation with `srun --jobid=<id> --overlap`."""

    def __init__(self, runner: Runner = subprocess_runner, timeout_s: float = 20.0,
                 interval_s: float = 2.0):
        self.runner, self.timeout_s, self.interval_s = runner, timeout_s, interval_s

    def _srun(self, job_id: str, node: str, cmd: list[str]) -> str:
        argv = ["srun", f"--jobid={job_id}", "--overlap", f"--nodelist={node}", "-N1", "-n1",
                "--quiet", *cmd]
        try:
            rc, out, err = self.runner(argv, self.timeout_s)
        except (subprocess.TimeoutExpired, OSError) as e:
            raise ProbeError(f"srun failed: {type(e).__name__}") from e
        if is_maintenance_notice(out, err):
            raise SlurmMaintenance("Slurm maintenance in progress")
        if rc != 0:
            raise ProbeError(f"srun exit {rc}: {err.strip()[:200]}")
        return out

    def probe(self, job_id: str, node: str) -> dict[str, Any]:
        script = _PROBE_SCRIPT.format(interval=self.interval_s)
        res = parse_probe_output(self._srun(job_id, node, ["bash", "-c", script]))
        res["interval_s"] = self.interval_s
        return res

    def py_spy(self, job_id: str, node: str, pid: int) -> str:
        return self._srun(job_id, node, ["py-spy", "dump", "--pid", str(int(pid))])[:MAX_PYSPY_CHARS]


# --------------------------------------------------------------------------- file system


@dataclass(frozen=True)
class DiskUsage:
    total_gb: float
    free_gb: float


class FileSystem(Protocol):
    def disk_usage(self, path: str) -> DiskUsage: ...

    def quota(self, path: str) -> Optional[dict[str, Any]]:
        """{"used_gb", "limit_gb"} or None when the site has no quota command we can read."""

    def checkpoint_status(self, path: str) -> dict[str, Any]:
        """{"exists", "size", "loadable": "yes"|"no"|"unknown"}."""


_ZIP_MAGIC = b"PK\x03\x04"
_LFS_RE = re.compile(r"^\s*(\S+)\s+(\d+)\*?\s+\d+\s+(\d+)", re.M)


class LocalFileSystem:
    """os/shutil based. Loadability: torch.save writes a zip archive, so a file that starts
    like a zip but is not a complete zip (for example cut short) is not loadable; any other
    format is "unknown"."""

    def __init__(self, runner: Optional[Runner] = None, use_lfs: Optional[bool] = None):
        self.runner = runner or subprocess_runner
        self.use_lfs = shutil.which("lfs") is not None if use_lfs is None else use_lfs

    def disk_usage(self, path: str) -> DiskUsage:
        u = shutil.disk_usage(path)
        return DiskUsage(total_gb=u.total / 1024 ** 3, free_gb=u.free / 1024 ** 3)

    def quota(self, path: str) -> Optional[dict[str, Any]]:
        if not self.use_lfs:
            return None
        user = os.environ.get("USER") or ""
        try:
            rc, out, _err = self.runner(["lfs", "quota", "-q", "-u", user, path], 15.0)
        except (subprocess.TimeoutExpired, OSError):
            return None
        m = _LFS_RE.search(out or "")
        if rc != 0 or not m:
            return None
        used_kb, limit_kb = int(m.group(2)), int(m.group(3))
        return {"used_gb": used_kb / 1024 ** 2, "limit_gb": (limit_kb / 1024 ** 2) or None}

    def checkpoint_status(self, path: str) -> dict[str, Any]:
        try:
            size = os.path.getsize(path)
        except OSError:
            return {"exists": False, "size": None, "loadable": "no"}
        if size == 0:
            return {"exists": True, "size": 0, "loadable": "no"}
        try:
            with open(path, "rb") as f:
                head = f.read(4)
        except OSError:
            return {"exists": True, "size": size, "loadable": "unknown"}
        if head != _ZIP_MAGIC:
            return {"exists": True, "size": size, "loadable": "unknown"}
        return {"exists": True, "size": size, "loadable": "yes" if zipfile.is_zipfile(path) else "no"}


__all__ = [
    "SchedulerAdapter", "NotSupported", "NodeProbe", "SrunProbe", "ProbeError", "parse_ps",
    "parse_probe_output", "FileSystem", "LocalFileSystem", "DiskUsage", "SlurmJobInfo",
]
