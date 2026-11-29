"""Storage and checkpoints source: checkpoint manifest, newest loadable checkpoint, file
sizes, free space and quota (cached), and storage write errors printed in the logs."""

from __future__ import annotations

import json
import os
import re
from typing import Any, Optional, Sequence

from ..types import Severity
from .adapters import FileSystem, LocalFileSystem
from .base import BaseSource, Observation, Status, Target, TTLCache, alert, observation, unknown

DISK_TTL_S = 300.0
CHECK_NEWEST = 3
QUOTA_FRACTION = 0.95
_WRITE_ERROR = re.compile(r"No space left on device|Disk quota exceeded|Read-only file system|"
                          r"\bENOSPC\b|\bEDQUOT\b|\bEROFS\b|Input/output error|Stale file handle")


def _manifest_entries(path: str) -> tuple[Optional[list[dict]], Optional[str]]:
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        return [], None
    except (OSError, ValueError) as e:
        return None, f"manifest unreadable: {type(e).__name__}"
    entries = data.get("checkpoints") if isinstance(data, dict) else None
    if not isinstance(entries, list):
        return None, "manifest has no checkpoints list"
    base = os.path.dirname(os.path.abspath(path))
    out = []
    for e in entries:
        if isinstance(e, dict) and isinstance(e.get("step"), int) and isinstance(e.get("path"), str):
            p = e["path"] if os.path.isabs(e["path"]) else os.path.join(base, e["path"])
            out.append({"step": e["step"], "path": p})
    out.sort(key=lambda e: -e["step"])
    return out, None


class StorageSource(BaseSource):
    name = "storage"
    tool_name = "storage_status"
    tool_description = ("Checkpoints for this run (newest first, with size and whether each "
                        "looks loadable), the newest loadable step, free space and quota.")

    def __init__(self, fs: Optional[FileSystem] = None, disk_ttl_s: float = DISK_TTL_S):
        super().__init__()
        self.fs = fs or LocalFileSystem()
        self._disk = TTLCache(disk_ttl_s)

    def _disk_info(self, path: str, now: float) -> tuple[dict[str, Any], Optional[str]]:
        hit, v = self._disk.get(path, now)
        if hit:
            return v
        err = None
        info: dict[str, Any] = {"free_gb": None, "total_gb": None, "quota": None}
        try:
            u = self.fs.disk_usage(path)
            info["free_gb"], info["total_gb"] = round(u.free_gb, 3), round(u.total_gb, 3)
        except OSError as e:
            err = f"disk usage: {type(e).__name__}"
        try:
            info["quota"] = self.fs.quota(path)
        except OSError:
            info["quota"] = None
        self._disk.put(path, (info, err), now)
        return info, err

    def snapshot(self, targets: Sequence[Target], now: float) -> dict[str, Observation]:
        self._alerts = []
        out: dict[str, Observation] = {}
        for t in targets:
            entries, merr = _manifest_entries(t.run.manifest_path)
            disk, derr = self._disk_info(t.run.run_dir, now)
            ckpts = []
            for e in (entries or [])[:CHECK_NEWEST]:
                try:
                    st = self.fs.checkpoint_status(e["path"])
                except OSError:
                    st = {"exists": None, "size": None, "loadable": "unknown"}
                ckpts.append({**e, **st})
            newest_loadable = next((c["step"] for c in ckpts if c["loadable"] in ("yes", "unknown") and c["exists"]), None)
            write_errors = []
            for ex in (t.evidence.excerpts if t.evidence is not None else ()):
                for i, line in enumerate(ex.lines, ex.start_line):
                    if _WRITE_ERROR.search(line) and len(write_errors) < 3:
                        write_errors.append({"file": ex.file, "line": i, "text": line[:200]})
            data = {"manifest_entries": len(entries or []), "checkpoints": ckpts,
                    "newest_loadable_step": newest_loadable, "write_errors": write_errors, **disk}
            errors = [x for x in (merr, derr) if x]
            obs = unknown(self.name, t, now, "; ".join(errors), data) if errors else observation(self.name, t, now, Status.OK, data)
            out[t.run.run_id] = obs
            if ckpts and ckpts[0]["loadable"] == "no":
                self._alerts.append(alert(self.name, t, now, "checkpoint_unloadable", Severity.CRITICAL,
                                          f"newest checkpoint step {ckpts[0]['step']} is missing, empty or cut short"))
            if write_errors:
                self._alerts.append(alert(self.name, t, now, "storage_write_error", Severity.CRITICAL,
                                          f"storage error in the logs: {write_errors[0]['text']}"))
            free = disk.get("free_gb")
            if free is not None and free < t.run.disk_min_free_gb:
                self._alerts.append(alert(self.name, t, now, "disk_low", Severity.WARNING,
                                          f"{free:.1f} GB free in the run directory (limit {t.run.disk_min_free_gb} GB)"))
            q = disk.get("quota") or {}
            if q.get("limit_gb") and q.get("used_gb") is not None and q["used_gb"] >= QUOTA_FRACTION * q["limit_gb"]:
                self._alerts.append(alert(self.name, t, now, "quota_near", Severity.WARNING,
                                          f"{q['used_gb']:.1f} of {q['limit_gb']:.1f} GB quota used"))
        return out
