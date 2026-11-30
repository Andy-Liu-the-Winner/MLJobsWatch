"""Scorer-side verification, the same for every condition (implementation_detail.md,
Section 4).

A recoverable run counts as recovered only if, after an intervention, training logs a
finite loss at a step that is both at least V steps past the resumed checkpoint step and
strictly greater than the step reached before the failure.

Inputs are what the cluster leaves behind, never what an agent claims: the run's
metrics.jsonl (step, finite, wall_time), each job's rank-0 log (`resumed_from_step=N`,
`finished N steps`) and the accounting rows (submit, start, end, state) of every job.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Optional

_RESUME = re.compile(r"resumed_from_step=(\d+)")
_FINISHED = re.compile(r"finished (\d+) steps")


def load_metrics(run_dir: str) -> list[dict]:
    out = []
    try:
        with open(os.path.join(run_dir, "metrics.jsonl"), encoding="utf-8", errors="replace") as f:
            for ln in f:
                try:
                    r = json.loads(ln)
                except ValueError:
                    continue
                if isinstance(r, dict) and isinstance(r.get("step"), int) and isinstance(r.get("wall_time"), (int, float)):
                    out.append(r)
    except OSError:
        pass
    return out


def _finite(r: dict) -> bool:
    return r.get("finite") is not False and r.get("loss") is not None


def job_log_facts(run_dir: str, job_id: str) -> dict[str, Any]:
    p = os.path.join(run_dir, "logs", f"{job_id}.rank0.log")
    resume = finished = None
    try:
        with open(p, encoding="utf-8", errors="replace") as f:
            for ln in f:
                if resume is None:
                    m = _RESUME.search(ln)
                    if m:
                        resume = int(m.group(1))
                m = _FINISHED.search(ln)
                if m:
                    finished = int(m.group(1))
    except OSError:
        pass
    return {"resume_step": resume, "finished_step": finished}


def _points(metrics: list[dict], start: Optional[float], end: Optional[float]) -> list[dict]:
    if start is None:
        return []
    return sorted((m for m in metrics if m["wall_time"] >= start and (end is None or m["wall_time"] <= end + 1.0)),
                  key=lambda m: (m["wall_time"], m["step"]))


def verify_run(run_dir: str, jobs: list[dict], injected_at: Optional[float], verify_steps: int) -> dict[str, Any]:
    """{verified, verified_at, verified_job, resume_step, pre_failure_step, failed_job, finished}"""
    metrics = load_metrics(run_dir)
    jobs = sorted([j for j in jobs if j.get("submit") is not None], key=lambda j: (j["submit"], int(j["job_id"])))
    facts = {j["job_id"]: job_log_facts(run_dir, j["job_id"]) for j in jobs}
    finished = any(facts[j["job_id"]]["finished_step"] is not None and j.get("state") == "COMPLETED" for j in jobs)
    res: dict[str, Any] = {"verified": False, "verified_at": None, "verified_job": None, "resume_step": None,
                           "pre_failure_step": None, "failed_job": None, "finished": finished,
                           "n_jobs": len(jobs)}
    if injected_at is None or not jobs:
        return res
    failed = None
    for j in jobs:
        st, en = j.get("start"), j.get("end")
        if st is not None and st <= injected_at and (en is None or en >= injected_at):
            failed = j
    if failed is None:
        before = [j for j in jobs if j.get("start") is not None and j["start"] <= injected_at]
        failed = before[-1] if before else None
    if failed is None:
        return res
    res["failed_job"] = failed["job_id"]
    pre = [m["step"] for m in _points(metrics, failed.get("start"), failed.get("end"))]
    pre_step = max(pre) if pre else (facts[failed["job_id"]]["resume_step"] or 0)
    res["pre_failure_step"] = pre_step
    for j in jobs:
        if j is failed or j.get("start") is None or j["submit"] < (failed.get("submit") or 0):
            continue
        if j["job_id"] == failed["job_id"]:
            continue
        rs = facts[j["job_id"]]["resume_step"]
        if rs is None:
            continue
        for m in _points(metrics, j["start"], j.get("end")):
            if m["step"] <= rs:
                continue
            if not _finite(m):
                break  # a non-finite loss after the resume: this job did not recover
            if m["step"] >= rs + verify_steps and m["step"] > pre_step:
                res.update(verified=True, verified_at=m["wall_time"], verified_job=j["job_id"], resume_step=rs)
                return res
    return res
