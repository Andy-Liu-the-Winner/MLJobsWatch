"""Alerts from outside the monitor (an alert hook, or the evaluation pipeline).

`post_alert` drops one small JSON file into `<state_dir>/alerts.d/`. The next pass that
reaches that run (a periodic pass, or an event-driven `mljobwatch pass --only RUN_ID`) takes
the run's files, adds the alerts to its incident, and deletes them. Alerts are hints: the
pass re-reads all five sources before deciding.

An external alert names one of the five sources, a short snake_case name and a free-text
detail. It must never carry fault labels, case names or expected actions; the evaluation
pipeline's blinding validator checks this.
"""

from __future__ import annotations

import json
import os
import re
import secrets
from typing import Optional

from ..types import Severity
from .base import SOURCE_NAMES, Alert

SPOOL_DIR = "alerts.d"
MAX_PER_RUN = 50
_NAME = re.compile(r"^[a-z][a-z0-9_]{0,39}$")


class BadAlert(ValueError):
    pass


def spool_dir(state_dir: str) -> str:
    return os.path.join(state_dir, SPOOL_DIR)


def post_alert(state_dir: str, run_id: str, source: str, name: str, detail: str = "",
               severity: str = "warning", now: Optional[float] = None, job_id: Optional[str] = None) -> str:
    if source not in SOURCE_NAMES:
        raise BadAlert(f"source must be one of {', '.join(SOURCE_NAMES)}")
    if not _NAME.match(name):
        raise BadAlert("name must be snake_case, at most 40 characters")
    sev = Severity(severity)
    import time

    rec = {"run_id": run_id, "job_id": job_id, "source": source, "name": name, "severity": sev.value,
           "detail": str(detail)[:300], "time": time.time() if now is None else float(now)}
    d = spool_dir(state_dir)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"{run_id}.{int(rec['time'] * 1000)}.{secrets.token_hex(4)}.json")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(rec, f)
    os.replace(tmp, path)
    return path


def take_alerts(state_dir: str, run_id: str, job_id: Optional[str]) -> list[Alert]:
    """Read and delete this run's spooled alerts (oldest first)."""
    d = spool_dir(state_dir)
    try:
        names = sorted(n for n in os.listdir(d) if n.startswith(run_id + ".") and n.endswith(".json"))
    except FileNotFoundError:
        return []
    out: list[Alert] = []
    for n in names[:MAX_PER_RUN]:
        p = os.path.join(d, n)
        try:
            with open(p, encoding="utf-8") as f:
                r = json.load(f)
            if r.get("run_id") == run_id and r.get("source") in SOURCE_NAMES and _NAME.match(str(r.get("name"))):
                out.append(Alert(r["source"], run_id, r.get("job_id") or job_id, float(r["time"]), r["name"],
                                 Severity(r.get("severity", "warning")), str(r.get("detail", ""))[:300],
                                 origin="external"))
        except (OSError, ValueError, KeyError, TypeError):
            pass
        try:
            os.remove(p)
        except OSError:
            pass
    return out
