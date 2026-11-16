"""Closed-loop end-to-end runs: run_pass (real default_deps, RulePolicy, guard) driving the real
workload through LocalSlurm on CPU, with one fault file per row of the spec's fault table.

Time: `now` is the real clock plus an offset, so metric wall times and the fake `now` agree;
tests move the offset only to simulate a long silence (hang)."""

import contextlib
import json
import os
import time

import pytest

from mljobwatch.actions import escalation_path

from .env import Env
from .local_slurm import LocalSlurm, find_torch_python

pytestmark = pytest.mark.slow

PY = find_torch_python()
if PY is None:
    pytestmark = [pytest.mark.slow, pytest.mark.skip(reason="no interpreter with torch")]

STEPS = ["--steps", "60", "--log-every", "5", "--ckpt-every", "10", "--keep", "3"]


class Harness:
    def __init__(self, tmp_path, fault=None, step_sleep=0.0, placement="round_robin", steps_args=None,
                 **run_kw):
        self.env = Env(tmp_path / "w", **{"stall_seconds": 600, **run_kw})
        fault_file = None
        if fault is not None:  # outside the run dir, like the workload contract says
            fault_file = str(tmp_path / "fault.json")
            with open(fault_file, "w") as f:
                json.dump({"marker_dir": str(tmp_path / "markers"), **fault}, f)
        args = (steps_args or STEPS) + (["--step-sleep", str(step_sleep)] if step_sleep else [])
        self.slurm = LocalSlurm(PY, self.env.run_dir, tmp_path / "proc", args, fault_file,
                               placement=placement)
        self.env.slurm = self.slurm
        self.offset = 0.0

    def tick(self, skew=0.0):
        return self.env.tick(time.time() + self.offset + skew)

    def drive(self, done, max_ticks=400, poll=0.3):
        for _ in range(max_ticks):
            rep = self.tick()
            if done(rep):
                return rep
            time.sleep(poll)
        raise AssertionError(f"no convergence; executed={self.env.executed()} state={self.env.state()}")

    def job_state(self):
        st = self.env.state()
        info = self.slurm.query(st.job_id) if st.job_id else None
        return info.state if info else None

    def run_to_end(self, **kw):
        """Pass until the run is escalated or its latest job COMPLETED with nothing owed."""
        def done(rep):
            st = self.env.state()
            return st.escalated or (self.job_state() == "COMPLETED" and not st.retry_owed
                                    and (st.verification or {}).get("status") != "pending")
        rep = self.drive(done, **kw)
        self.tick()  # one more pass: must be a no-op
        return rep

    def seed_checkpoint(self, steps=10):
        import subprocess

        e = {k: v for k, v in os.environ.items() if k not in ("MLJW_FAULT_FILE", "SLURM_JOB_ID")}
        e.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1")
        subprocess.run([PY, str(os.path.join(os.path.dirname(__file__), "..", "..", "workload", "train.py")),
                        "--run-dir", self.env.run_dir, "--steps", str(steps), "--log-every", "5",
                        "--ckpt-every", "10"], env=e, check=True, capture_output=True, timeout=120)


@pytest.fixture
def make(tmp_path):
    made = []

    def mk(**kw):
        h = Harness(tmp_path, **kw)
        made.append(h)
        return h

    yield mk
    for h in made:
        h.slurm.close()


def test_crash(make):
    h = make(fault={"kind": "crash", "step": 25})
    h.run_to_end()
    assert h.env.executed() == ["submit", "retry"]
    assert h.env.verifications() == [True]
    st = h.env.state()
    assert not st.escalated and st.attempt == 2 and st.attempts[0].slurm_state == "FAILED"
    assert st.attempts[0].fingerprint.root == "signal:9"
    assert h.job_state() == "COMPLETED"


def test_exception_escalates_by_budget(make):
    # nodes alternate: no node owns the failure. verify_steps=5: a retry resumed from step 10
    # reaches 15 again (resume + V) and dies there; only "past the failed attempt's step" tells
    # that this is not a recovery.
    h = make(fault={"kind": "exception", "step": 15}, verify_steps=5)
    h.run_to_end()
    # same_root_no_progress=2: two retries are spent, the 3rd identical failure escalates
    assert h.env.executed() == ["submit", "retry", "retry", "escalate"]
    assert h.env.verifications() == [False, False]
    st = h.env.state()
    assert st.escalated and st.attempt == 3
    report = open(escalation_path(h.env.sd, "e2e")).read()
    assert "shape" in report and "same_root_no_progress" in report
    assert all(a.fingerprint.root == st.attempts[0].fingerprint.root for a in st.attempts)


def test_deterministic_bug_on_one_node_excludes_it_once_then_escalates(make):
    h = make(fault={"kind": "exception", "step": 15}, placement="first", verify_steps=5)
    h.run_to_end()
    assert h.env.executed() == ["submit", "retry", "retry_with_change", "escalate"]
    assert h.env.verifications() == [False, False]
    st = h.env.state()
    assert st.escalated and st.attempt == 3
    assert st.attempts[1].fix.kind.value == "exclude_node" and st.attempts[1].fix.value == "nodea001"
    assert [a.node_list for a in st.attempts] == [("nodea001",), ("nodea001",), ("nodeb002",)]
    assert h.slurm.jobs["5000003"].node == "nodeb002"
    assert "--exclude=nodea001" in h.slurm.submitted[-1][2]


def test_corrupt_checkpoint_retries_with_previous_checkpoint(make):
    h = make(fault={"kind": "corrupt_checkpoint", "step": 25})
    h.run_to_end()
    # crash (plain retry), first load error (cannot tell it from a transient one: plain retry),
    # same load error on the same checkpoint -> previous checkpoint
    assert h.env.executed() == ["submit", "retry", "retry", "retry_with_change"]
    st = h.env.state()
    fix = st.attempts[-1].fix
    assert fix.kind.value == "previous_checkpoint" and fix.value.endswith("ckpt_00000010.pt")
    assert "previous_checkpoint" not in st.fixes  # one-shot
    assert h.env.verifications()[-1] is True and not st.escalated
    sub = h.slurm.submitted
    assert sub[-1][1].get("RESUME_FROM", "").endswith("ckpt_00000010.pt")
    assert "RESUME_FROM" not in sub[-2][1]


def test_transient_load_error_is_a_plain_retry(make):
    h = make(fault={"kind": "transient_load_error"})
    h.seed_checkpoint()  # so that attempt 1 has something to load
    h.run_to_end()
    assert h.env.executed() == ["submit", "retry"]
    assert h.env.verifications() == [True]
    assert h.env.state().attempts[0].slurm_state == "FAILED"


def test_hang_is_cancelled_and_retried(make):
    h = make(fault={"kind": "hang", "step": 25})
    h.tick()  # initial submit
    assert h.slurm.wait_for_step(h.env.run.metrics_path, 25)
    time.sleep(1.0)
    h.tick()  # frozen for ~1s real time: no stall yet
    assert h.slurm.cancelled == []
    h.tick(skew=1000)  # a long silence (stall_seconds is 600)
    assert h.slurm.cancelled == ["5000001"]
    h.run_to_end()
    assert h.env.executed() == ["submit", "cancel_and_retry", "owed_submit"]
    assert h.env.verifications() == [True]
    assert h.env.state().attempts[0].slurm_state == "CANCELLED"


def test_nan_persistent_resumes_from_clean_checkpoint_then_escalates_and_cancels(make):
    # Checkpoints every 2 steps, so some are written after the loss went non-finite while the
    # monitor is still waiting for nan_steps points: the newest checkpoint is poisoned.
    h = make(fault={"kind": "nan_persistent", "step": 25}, step_sleep=0.1,
             steps_args=["--steps", "150", "--log-every", "5", "--ckpt-every", "2", "--keep", "100"])
    h.run_to_end()
    ex = h.env.executed()
    st = h.env.state()
    assert ex == ["submit", "cancel_and_retry", "owed_submit", "escalate"]
    assert st.escalated and st.attempt == 2 and st.attempts[0].ended_nonfinite
    # attempt 1: newest checkpoint postdates the last finite loss, so the retry resumes from an older one
    decisions = [r for r in h.env.audit_lines() if r["kind"] == "decision"]
    first = next(r for r in decisions if r["decision"]["rule"] == "nonfinite_first")
    lf = first["policy_input"]["evidence"]["last_finite_step"]
    newest = first["policy_input"]["evidence"]["checkpoints"][0]["step"]
    assert lf is not None and newest > lf
    fix = st.attempts[0].fix
    assert fix.kind.value == "previous_checkpoint"
    clean_step = int(os.path.basename(fix.value)[len("ckpt_"):-len(".pt")])
    assert clean_step <= lf
    assert h.slurm.submitted[1][1]["RESUME_FROM"] == fix.value
    assert "RESUME_FROM" not in h.slurm.submitted[0][1]
    # attempt 2 went non-finite again: escalated, and its still-running job was cancelled
    assert h.slurm.cancelled == ["5000001", "5000002"]
    assert st.needs_attention == "escalated; job cancelled"
    assert h.job_state() == "CANCELLED"
    assert "job cancelled" in open(escalation_path(h.env.sd, "e2e")).read()


def test_nan_once_needs_no_intervention(make):
    h = make(fault={"kind": "nan_once", "step": 25}, step_sleep=0.05)
    h.run_to_end()
    assert h.env.executed() == ["submit"]
    assert h.job_state() == "COMPLETED" and h.env.state().attempt == 1
    pts = [json.loads(x) for x in open(h.env.run.metrics_path)]
    assert sum(1 for p in pts if not p["finite"]) == 1


def test_bad_node_is_excluded(make):
    h = make(fault={"kind": "bad_node", "step": 15, "nodes": ["nodea001"]}, placement="first")
    h.run_to_end()
    assert h.env.executed() == ["submit", "retry", "retry_with_change"]
    st = h.env.state()
    assert st.attempts[-1].fix.kind.value == "exclude_node" and st.attempts[-1].fix.value == "nodea001"
    assert "--exclude=nodea001" in h.slurm.submitted[-1][2]
    assert [a.node_list for a in st.attempts] == [("nodea001",), ("nodea001",)]
    assert h.env.verifications()[-1] is True and h.job_state() == "COMPLETED"
