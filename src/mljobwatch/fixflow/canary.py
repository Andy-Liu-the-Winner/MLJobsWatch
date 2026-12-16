"""Canary run (WS-C): a short trial job from the fix branch before a full resubmit.

The canary submits run.sbatch_script with cwd/env pointing at the fix worktree, plus
MLJOBWATCH_MAX_STEPS=<steps> and MLJOBWATCH_CANARY=1 in the env, plus canary.extra_args. It
polls the job until it ends or timeout_s, then reads the metrics it wrote and checks: the job
completed, >= steps steps logged, every loss finite, median step time within
max_slowdown_pct of the baseline (when a baseline is known).

Env contract (what the job sees, on top of the submitting process's env):
  MLJOBWATCH_CANARY=1               this is a trial run
  MLJOBWATCH_MAX_STEPS=<cfg.steps>  cap on training steps
  MLJOBWATCH_RUN_DIR=<canary dir>   fresh run dir under <workdir>/.mljobwatch-canary/; the
                                    training script must write metrics/checkpoints/logs here so
                                    the real run's files are never touched
  MLJOBWATCH_WORKDIR=<workdir>      the fix worktree (Slurm's SLURM_SUBMIT_DIR is the monitor's
                                    cwd, not --chdir, so launchers use this to find the code)
The job is submitted with --chdir=<workdir> followed by cfg.extra_args."""

from __future__ import annotations

import asyncio
import dataclasses
import glob
import os
import tempfile
from typing import Any, Callable, Optional

from ..evidence import SKIP_WARMUP_INTERVALS
from ..readers import _tail_lines, read_metric_rows, rank_of
from ..slurm import SlurmClient
from ..types import JobPhase, MetricPoint, RunConfig, SlurmJobInfo, SlurmUnavailable
from .model import CanaryConfig, CanaryResult

CANARY_ROOT = ".mljobwatch-canary"  # under the worktree; git-ignored by a .gitignore inside
LOG_TAIL_LINES = 40
LOG_TAIL_CHARS = 4000
_METRIC_TAIL = 100_000

CHECK_COMPLETED = "job completed"
CHECK_STEPS = "steps logged"
CHECK_FINITE = "finite loss"
CHECK_SPEED = "step time"


def canary_script(run: RunConfig, workdir: str) -> str:
    """run.sbatch_script rebased into the worktree when it lives inside fix.repo_root."""
    script = run.sbatch_script
    if run.fix is None:
        return script
    root = os.path.realpath(run.fix.repo_root)
    if not os.path.isabs(script):
        return os.path.join(workdir, script)
    real = os.path.realpath(script)
    if os.path.commonpath([root, real]) == root:
        return os.path.join(workdir, os.path.relpath(real, root))
    return script


def _new_canary_dir(workdir: str) -> str:
    top = os.path.join(workdir, CANARY_ROOT)
    os.makedirs(top, exist_ok=True)
    ignore = os.path.join(top, ".gitignore")
    if not os.path.exists(ignore):
        with open(ignore, "w") as f:
            f.write("*\n")  # never let `git add -A` in commit_fix pick up canary output
    return tempfile.mkdtemp(prefix="run-", dir=top)


def _median(xs: list[float]) -> float:
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def median_step_time(points: list[MetricPoint]) -> Optional[float]:
    """Median seconds per step over the logged intervals, skipping warm-up intervals when
    enough remain. None with fewer than two points."""
    rates: list[float] = []
    for a, b in zip(points, points[1:]):
        if b.step > a.step and b.wall_time >= a.wall_time:
            rates.append((b.wall_time - a.wall_time) / (b.step - a.step))
    if len(rates) > SKIP_WARMUP_INTERVALS:
        rates = rates[SKIP_WARMUP_INTERVALS:]
    return _median(rates) if rates else None


def _log_files(run: RunConfig, job_id: str, canary_dir: str, workdir: str) -> list[str]:
    pattern = run.log_glob.replace("{job_id}", job_id)
    run_dir = os.path.abspath(run.run_dir)
    if not os.path.isabs(pattern):
        pattern = os.path.join(canary_dir, pattern)
    elif os.path.commonpath([run_dir, os.path.abspath(pattern)]) == run_dir:
        pattern = os.path.join(canary_dir, os.path.relpath(pattern, run_dir))
    else:
        pattern = ""  # outside the run dir: it would read the real run's logs
    files = [p for p in glob.glob(pattern) if os.path.isfile(p)] if pattern else []
    files.sort(key=lambda p: (rank_of(p) is None, rank_of(p) or 0, p))
    out = os.path.join(workdir, f"slurm-{job_id}.out")  # sbatch --output default under --chdir
    if os.path.isfile(out):
        files.append(out)
    return files


def _log_tail(files: list[str]) -> str:
    parts: list[str] = []
    for p in files[:3]:
        try:
            lines = _tail_lines(p, LOG_TAIL_LINES)
        except OSError:
            continue
        if lines:
            parts.append(f"==> {os.path.basename(p)} <==\n" + "\n".join(lines))
    text = "\n".join(parts)
    return text[-LOG_TAIL_CHARS:]


def _run(run: RunConfig, slurm: SlurmClient, workdir: str, cfg: CanaryConfig, *,
         baseline_step_s: Optional[float], metrics_path: Optional[str],
         clock: Callable[[], float], sleep: Callable[[float], None], poll_s: float,
         extra_env: Optional[dict[str, str]],
         ) -> tuple[CanaryResult, list[tuple[str, bool, str]], float]:
    """Returns (result, [(check name, ok, detail)], elapsed seconds)."""
    workdir = os.path.abspath(workdir)
    canary_dir = _new_canary_dir(workdir)
    env = dict(extra_env or {})
    env.update({
        "MLJOBWATCH_CANARY": "1",
        "MLJOBWATCH_MAX_STEPS": str(cfg.steps),
        "MLJOBWATCH_RUN_DIR": canary_dir,
        "MLJOBWATCH_WORKDIR": workdir,
    })
    args = [f"--chdir={workdir}", *cfg.extra_args]
    script = canary_script(run, workdir)
    t0 = clock()
    try:
        job_id = slurm.submit(script, env, args)
    except Exception as e:  # SlurmUnavailable, SlurmSubmitError, ValueError from --export
        reason = f"submit failed: {type(e).__name__}: {e}"
        return (CanaryResult(ok=False, baseline_step_time_s=baseline_step_s, reasons=[reason]),
                [(CHECK_COMPLETED, False, reason)], clock() - t0)

    info: Optional[SlurmJobInfo] = None
    timed_out = False
    while True:
        try:
            got = slurm.query(job_id)
            info = got if got is not None else info
        except SlurmUnavailable:
            pass  # transient; keep polling until the deadline
        if info is not None and info.phase == JobPhase.TERMINAL:
            break
        remaining = t0 + cfg.timeout_s - clock()
        if remaining <= 0:
            timed_out = True
            try:
                slurm.cancel(job_id)
            except Exception:  # best effort; the reason below still says it timed out
                pass
            break
        sleep(max(0.0, min(poll_s, remaining)))
    # Wall time from submit to end (or cancel), including queue time: conservative for budgets.
    elapsed = clock() - t0
    gpu_hours = run.gpus * elapsed / 3600.0

    mpath = metrics_path or "metrics.jsonl"
    if not os.path.isabs(mpath):
        mpath = os.path.join(canary_dir, mpath)
    points = [p for p, _g in read_metric_rows(mpath, tail=_METRIC_TAIL)]
    steps_run = max((p.step for p in points), default=0)
    finite = all(p.finite for p in points)
    step_time = median_step_time([p for p in points if p.finite])

    checks: list[tuple[str, bool, str]] = []
    if timed_out:
        state = info.state if info is not None else "unknown"
        checks.append((CHECK_COMPLETED, False,
                       f"timed out after {cfg.timeout_s:g}s (last state {state}); job cancelled"))
    elif info is None:
        checks.append((CHECK_COMPLETED, False, "job state unknown"))
    else:
        ok = info.state == "COMPLETED" and info.exit_code in (None, 0)
        detail = f"state {info.state}" + (f", exit {info.exit_code}" if info.exit_code is not None else "")
        checks.append((CHECK_COMPLETED, ok, detail if ok else f"job ended in {detail}"))
    checks.append((CHECK_STEPS, steps_run >= cfg.steps,
                   f"{steps_run} of {cfg.steps} steps logged" if points else
                   f"no metrics at {mpath} (need {cfg.steps} steps)"))
    bad = [p.step for p in points if not p.finite]
    checks.append((CHECK_FINITE, finite,
                   "all logged losses finite" if finite else
                   f"non-finite loss at step(s) {', '.join(map(str, bad[:10]))}"))
    if baseline_step_s is not None and baseline_step_s > 0:
        limit = baseline_step_s * (1 + cfg.max_slowdown_pct / 100.0)
        if step_time is None:
            checks.append((CHECK_SPEED, True, "not measurable (too few logged steps)"))
        else:
            ok = step_time <= limit
            pct = 100.0 * (step_time / baseline_step_s - 1)
            checks.append((CHECK_SPEED, ok,
                           f"median {step_time:.4g}s/step vs baseline {baseline_step_s:.4g}s "
                           f"({pct:+.0f}%, limit +{cfg.max_slowdown_pct}%)"))

    log_tail = ""
    try:
        log_tail = _log_tail(_log_files(run, job_id, canary_dir, workdir))
    except Exception:  # best effort: a bad glob never fails the canary
        log_tail = ""

    reasons = [f"{name}: {detail}" for name, ok, detail in checks if not ok]
    result = CanaryResult(
        ok=not reasons, job_id=job_id, steps_run=steps_run, finite=finite,
        step_time_s=step_time, baseline_step_time_s=baseline_step_s, gpu_hours=gpu_hours,
        reasons=reasons, log_tail=log_tail,
    )
    return result, checks, elapsed


def run_canary(
    run: RunConfig,
    slurm: SlurmClient,
    workdir: str,
    cfg: CanaryConfig,
    *,
    baseline_step_s: Optional[float] = None,
    metrics_path: Optional[str] = None,  # where the canary writes metrics; default: under workdir
    clock: Callable[[], float],
    sleep: Callable[[float], None],
    poll_s: float = 5.0,
    extra_env: Optional[dict[str, str]] = None,
) -> CanaryResult:
    """Submit the canary from `workdir`, wait for it (at most cfg.timeout_s, then cancel) and
    check its metrics. `metrics_path` defaults to <canary run dir>/metrics.jsonl; a relative
    path resolves against the canary run dir. `extra_env` adds env vars (the MLJOBWATCH_*
    ones always win). Never raises for job or Slurm failures: they become `reasons`."""
    result, _checks, _elapsed = _run(run, slurm, workdir, cfg, baseline_step_s=baseline_step_s,
                                     metrics_path=metrics_path, clock=clock, sleep=sleep,
                                     poll_s=poll_s, extra_env=extra_env)
    return result


def as_verifier(run: RunConfig, slurm: SlurmClient, workdir: str, cfg: CanaryConfig, **kw: Any):
    """Adapter for repair.RepairHarness: returns an async callable
    (cluster_changed: bool, budget_s: float) -> repair.verify.VerifyResult.

    `kw` takes run_canary's keyword arguments (clock and sleep default to time.time and
    time.sleep; timeout_s per call is min(cfg.timeout_s, budget_s)).
    Optional `on_result=callable(CanaryResult)` sees every canary result (for cost accounting
    and the ticket); the callable also keeps them in its `.results` list."""
    import time

    from ..repair.verify import Check, VerifyResult

    on_result: Optional[Callable[[CanaryResult], None]] = kw.pop("on_result", None)
    opts: dict[str, Any] = {"baseline_step_s": None, "metrics_path": None, "clock": time.time,
                            "sleep": time.sleep, "poll_s": 5.0, "extra_env": None}
    unknown = set(kw) - set(opts)
    if unknown:
        raise TypeError(f"as_verifier: unexpected keyword(s) {sorted(unknown)}")
    opts.update(kw)
    results: list[CanaryResult] = []

    async def verify(cluster_changed: bool, budget_s: float) -> VerifyResult:
        timeout = min(cfg.timeout_s, budget_s) if budget_s is not None else cfg.timeout_s
        c = dataclasses.replace(cfg, timeout_s=max(0, timeout))
        res, checks, elapsed = await asyncio.to_thread(
            lambda: _run(run, slurm, workdir, c, **opts))
        results.append(res)
        if on_result is not None:
            on_result(res)
        evidence = ""
        if not res.ok:
            evidence = "Canary failed:\n" + "\n".join(f"- {r}" for r in res.reasons)
            if res.log_tail:
                evidence += "\n\nJob log tail:\n" + res.log_tail
        return VerifyResult(ok=res.ok, checks=[Check(n, ok, d) for n, ok, d in checks],
                            job_ids=[res.job_id] if res.job_id else [], elapsed_s=elapsed,
                            evidence=evidence)

    verify.results = results  # type: ignore[attr-defined]
    return verify
