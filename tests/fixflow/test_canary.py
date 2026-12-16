"""Canary runs against a small fake Slurm whose jobs write metrics into the canary run dir."""

from __future__ import annotations

import asyncio
import json
import math
import os
from typing import Optional

import pytest

from mljobwatch.fixflow import canary
from mljobwatch.fixflow.model import CanaryConfig
from mljobwatch.repair.verify import VerifyResult
from mljobwatch.types import FixPolicy, JobPhase, RunConfig, SlurmJobInfo, SlurmUnavailable


class Clock:
    def __init__(self, t: float = 1000.0):
        self.t = t
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.sleeps.append(s)
        self.t += s


class CanarySlurm:
    """submit() writes the scripted metrics into $MLJOBWATCH_RUN_DIR and a rank log; the job
    reports RUNNING for `running_polls` queries, then `final_state` (None: runs forever)."""

    def __init__(self, losses=None, step_s: float = 1.0, final_state: Optional[str] = "COMPLETED",
                 exit_code: Optional[int] = 0, running_polls: int = 2, log_every: int = 1):
        self.losses = losses if losses is not None else [1.0 / (i + 1) for i in range(20)]
        self.step_s = step_s
        self.final_state = final_state
        self.exit_code = exit_code
        self.running_polls = running_polls
        self.log_every = log_every
        self.submitted: list[tuple[str, dict, list]] = []
        self.cancelled: list[str] = []
        self.polls = 0
        self.flaky = 0  # raise SlurmUnavailable on this many queries first

    def submit(self, script, env, extra_args):
        self.submitted.append((script, dict(env), list(extra_args)))
        run_dir = env["MLJOBWATCH_RUN_DIR"]
        os.makedirs(os.path.join(run_dir, "logs"), exist_ok=True)
        with open(os.path.join(run_dir, "metrics.jsonl"), "w") as f:
            for i, loss in enumerate(self.losses):
                step = (i + 1) * self.log_every
                ok = loss is not None and math.isfinite(loss)
                f.write(json.dumps({"step": step, "loss": loss if ok else None, "finite": ok,
                                    "wall_time": 5000.0 + step * self.step_s}) + "\n")
        with open(os.path.join(run_dir, "logs", "77.rank0.log"), "w") as f:
            f.write("starting\nstep 20 loss 0.05\nTraceback: boom\n")
        return "77"

    def query(self, job_id):
        if self.flaky:
            self.flaky -= 1
            raise SlurmUnavailable("blip")
        self.polls += 1
        if self.final_state is None or self.polls <= self.running_polls:
            return SlurmJobInfo(job_id=job_id, state="RUNNING", phase=JobPhase.RUNNING)
        return SlurmJobInfo(job_id=job_id, state=self.final_state, phase=JobPhase.TERMINAL,
                            exit_code=self.exit_code)

    def cancel(self, job_id):
        self.cancelled.append(job_id)
        return True

    def find_by_comment(self, comment):
        return None


@pytest.fixture
def env(tmp_path):
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / "scripts" / "train.sbatch").write_text("#!/bin/bash\n")
    wt = tmp_path / "wt"
    (wt / "scripts").mkdir(parents=True)
    run_dir = tmp_path / "real_run"
    run_dir.mkdir()
    run = RunConfig(
        run_id="r1", sbatch_script=str(repo / "scripts" / "train.sbatch"), run_dir=str(run_dir),
        metrics_path=str(run_dir / "metrics.jsonl"), manifest_path=str(run_dir / "ckpt.json"),
        log_glob=str(run_dir / "logs" / "{job_id}.rank*.log"), gpus=4,
        fix=FixPolicy(repo_root=str(repo)),
    )
    return run, str(wt), run_dir


CFG = CanaryConfig(steps=20, extra_args=("--partition=debug",), timeout_s=600, max_slowdown_pct=50)


def go(run, slurm, wt, cfg=CFG, **kw):
    clock = Clock()
    res = canary.run_canary(run, slurm, wt, cfg, clock=clock, sleep=clock.sleep, poll_s=10, **kw)
    return res, clock


def test_pass_and_submit_contract(env):
    run, wt, run_dir = env
    slurm = CanarySlurm()
    res, clock = go(run, slurm, wt, baseline_step_s=1.0)
    assert res.ok, res.reasons
    assert res.reasons == []
    assert res.job_id == "77" and res.steps_run == 20 and res.finite
    assert res.step_time_s == pytest.approx(1.0)
    assert res.baseline_step_time_s == 1.0
    script, e, args = slurm.submitted[0]
    assert script == os.path.join(wt, "scripts", "train.sbatch")  # rebased into the worktree
    assert args == [f"--chdir={os.path.abspath(wt)}", "--partition=debug"]
    assert e["MLJOBWATCH_MAX_STEPS"] == "20" and e["MLJOBWATCH_CANARY"] == "1"
    assert e["MLJOBWATCH_WORKDIR"] == os.path.abspath(wt)
    cdir = e["MLJOBWATCH_RUN_DIR"]
    assert cdir.startswith(os.path.join(os.path.abspath(wt), canary.CANARY_ROOT) + os.sep)
    assert not os.path.exists(run_dir / "metrics.jsonl")  # real run untouched
    # elapsed = 3 polls * 10 s (2 RUNNING then COMPLETED); 4 GPUs
    assert res.gpu_hours == pytest.approx(4 * 20 / 3600)
    assert "Traceback: boom" in res.log_tail
    with open(os.path.join(wt, canary.CANARY_ROOT, ".gitignore")) as f:
        assert f.read().strip() == "*"


def test_each_canary_gets_a_fresh_dir(env):
    run, wt, _ = env
    s1, s2 = CanarySlurm(), CanarySlurm()
    go(run, s1, wt)
    go(run, s2, wt)
    assert s1.submitted[0][1]["MLJOBWATCH_RUN_DIR"] != s2.submitted[0][1]["MLJOBWATCH_RUN_DIR"]


def test_script_outside_repo_is_used_as_is(env, tmp_path):
    run, wt, _ = env
    other = str(tmp_path / "elsewhere.sbatch")
    from dataclasses import replace
    slurm = CanarySlurm()
    go(replace(run, sbatch_script=other), slurm, wt)
    assert slurm.submitted[0][0] == other
    slurm = CanarySlurm()
    go(replace(run, sbatch_script=other, fix=None), slurm, wt)
    assert slurm.submitted[0][0] == other


def test_nan_loss_fails(env):
    run, wt, _ = env
    losses = [1.0] * 10 + [float("nan")] + [1.0] * 9
    res, _ = go(run, CanarySlurm(losses=losses), wt)
    assert not res.ok and not res.finite
    assert any("finite loss" in r and "11" in r for r in res.reasons)


def test_too_few_steps_fails(env):
    run, wt, _ = env
    res, _ = go(run, CanarySlurm(losses=[1.0] * 5), wt)
    assert not res.ok and res.steps_run == 5
    assert any("5 of 20 steps" in r for r in res.reasons)


def test_sparse_logging_counts_steps_not_lines(env):
    run, wt, _ = env
    res, _ = go(run, CanarySlurm(losses=[1.0, 0.9], log_every=10), wt)  # steps 10 and 20
    assert res.ok, res.reasons
    assert res.steps_run == 20


def test_no_metrics_fails(env):
    run, wt, _ = env
    res, _ = go(run, CanarySlurm(losses=[]), wt)
    assert not res.ok
    assert any("no metrics" in r for r in res.reasons)


def test_slowdown_versus_baseline(env):
    run, wt, _ = env
    res, _ = go(run, CanarySlurm(step_s=2.0), wt, baseline_step_s=1.0)  # +100% > 50%
    assert not res.ok and res.step_time_s == pytest.approx(2.0)
    assert any("step time" in r and "+100%" in r for r in res.reasons)
    ok, _ = go(run, CanarySlurm(step_s=1.4), wt, baseline_step_s=1.0)  # +40% within 50%
    assert ok.ok, ok.reasons
    nobase, _ = go(run, CanarySlurm(step_s=9.0), wt)  # no baseline: speed not checked
    assert nobase.ok


def test_timeout_cancels(env):
    run, wt, _ = env
    slurm = CanarySlurm(final_state=None)
    cfg = CanaryConfig(steps=20, timeout_s=35)
    res, clock = go(run, slurm, wt, cfg)
    assert not res.ok
    assert slurm.cancelled == ["77"]
    assert any("timed out" in r for r in res.reasons)
    assert clock.t - 1000.0 == pytest.approx(35)  # never sleeps past the deadline
    assert res.gpu_hours == pytest.approx(4 * 35 / 3600)


def test_failed_job_state(env):
    run, wt, _ = env
    res, _ = go(run, CanarySlurm(final_state="FAILED", exit_code=1), wt)
    assert not res.ok
    assert any("FAILED" in r and "exit 1" in r for r in res.reasons)


def test_transient_slurm_errors_are_retried(env):
    run, wt, _ = env
    slurm = CanarySlurm()
    slurm.flaky = 2
    res, _ = go(run, slurm, wt)
    assert res.ok, res.reasons


def test_submit_failure_is_a_failed_canary(env):
    run, wt, _ = env

    class Down(CanarySlurm):
        def submit(self, script, env, extra_args):
            raise SlurmUnavailable("controller down")

    res, _ = go(run, Down(), wt)
    assert not res.ok and res.job_id is None
    assert any("submit failed" in r for r in res.reasons)


def test_metrics_path_override(env):
    run, wt, _ = env

    class Elsewhere(CanarySlurm):
        def submit(self, script, env, extra_args):
            jid = super().submit(script, env, extra_args)
            d = env["MLJOBWATCH_RUN_DIR"]
            os.makedirs(os.path.join(d, "sub"))
            os.replace(os.path.join(d, "metrics.jsonl"), os.path.join(d, "sub", "m.jsonl"))
            return jid

    assert not go(run, Elsewhere(), wt)[0].ok
    assert go(run, Elsewhere(), wt, metrics_path="sub/m.jsonl")[0].ok


def test_verifier_adapter(env):
    run, wt, _ = env
    seen = []
    clock = Clock()
    v = canary.as_verifier(run, CanarySlurm(final_state=None), wt, CFG, clock=clock,
                           sleep=clock.sleep, poll_s=10, on_result=seen.append)
    vr = asyncio.run(v(False, 25.0))  # budget below cfg.timeout_s caps the wait
    assert isinstance(vr, VerifyResult)
    assert not vr.ok and vr.job_ids == ["77"]
    assert vr.elapsed_s == pytest.approx(25.0)
    names = {c.name: c for c in vr.checks}
    assert not names[canary.CHECK_COMPLETED].ok and "timed out" in names[canary.CHECK_COMPLETED].detail
    assert names[canary.CHECK_STEPS].ok and names[canary.CHECK_FINITE].ok
    assert "timed out" in vr.evidence and "Traceback: boom" in vr.evidence
    assert len(seen) == 1 and v.results == seen

    clock2 = Clock()
    v2 = canary.as_verifier(run, CanarySlurm(step_s=1.0), wt, CFG, clock=clock2,
                            sleep=clock2.sleep, baseline_step_s=1.0)
    ok = asyncio.run(v2(True, 10_000.0))
    assert ok.ok and ok.evidence == ""
    assert [c.name for c in ok.checks] == [canary.CHECK_COMPLETED, canary.CHECK_STEPS,
                                           canary.CHECK_FINITE, canary.CHECK_SPEED]
    assert all(c.ok for c in ok.checks)


def test_verifier_rejects_unknown_kwargs(env):
    run, wt, _ = env
    with pytest.raises(TypeError):
        canary.as_verifier(run, CanarySlurm(), wt, CFG, bogus=1)
