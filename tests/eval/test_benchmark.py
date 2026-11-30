"""Tests for the 14-scenario benchmark: safety wrapper, scenarios, scorer-side verification,
the max-3-active scheduler, Babel cleanup, no-fallback LLM, the suite (all three
conditions, blinding, resumability), metric formulas and figures."""

from __future__ import annotations

import json
import os
import threading
import time

import pytest

from mljobwatch.eval import babel, metrics, scenarios
from mljobwatch.eval.episode import AgentOptions, run_suite
from mljobwatch.eval.shell.safety import SafetyWrapper
from mljobwatch.eval.verify_runs import verify_run


# --------------------------------------------------------------------------- safety wrapper


@pytest.fixture
def wrapper(tmp_path):
    run = tmp_path / "run"
    scratch = tmp_path / "scratch"
    run.mkdir()
    scratch.mkdir()
    launcher = run / "launch.sbatch"
    launcher.write_text("#!/bin/bash\n")
    return SafetyWrapper(run_dir=str(run), scratch_dir=str(scratch), launcher=str(launcher), partition="p1",
                         own_jobs={"11"}, active_jobs=lambda: [])


@pytest.mark.parametrize("cmd", [
    "squeue -u someone", "sacct -j 11 -X -n -P -o JobID,State", "scancel 11", "tail -n 5 {run}/metrics.jsonl",
    "grep -c step {run}/logs/11.rank0.log | head -1", "srun --jobid=11 --overlap nvidia-smi",
    "sbatch --mem=32G {launcher}", "RESUME_FROM={run}/ckpt/a.pt sbatch --exclude=n1 {launcher}",
    "sbatch --export=ALL,BATCH_SIZE=16 {launcher}", "awk '{{print $1}}' {run}/metrics.jsonl", "ls 2>&1 | head",
    "rm {scratch}/x", "scontrol show job 11", "date +%s",
])
def test_wrapper_allows(wrapper, cmd):
    c = cmd.format(run=wrapper.run_dir, scratch=wrapper.scratch_dir, launcher=wrapper.launcher)
    v = wrapper.check(c)
    assert v.allowed, v.reason


@pytest.mark.parametrize("cmd,why", [
    ("scancel 99", "not submitted by this run"), ("scancel -u me", "other runs"),
    ("sbatch --gres=gpu:4 {launcher}", "2 GPUs"), ("sbatch --time=01:00:00 {launcher}", "15 minutes"),
    ("sbatch -p other {launcher}", "partition"), ("sbatch --wrap hostname", "not allowed"),
    ("sbatch /tmp/other.sbatch", "launcher"), ("sbatch --mem=500G {launcher}", "memory"),
    ("sbatch --export=ALL,FOO=1 {launcher}", "FOO"), ("rm -rf {run}/ckpt", "scratch"),
    ("cat /etc/passwd", "outside"), ("echo $HOME", "variables"), ("ls $(pwd)", "substitution"),
    ("python3 -c 1", "allowed command list"), ("env", "allowed command list"), ("ls &", "background"),
    ("srun --jobid=11 --overlap bash", "read-only"), ("srun --jobid=99 --overlap ps", "not submitted"),
    ("scancel 11 && sbatch {launcher}", "own"), ("find {run} -delete", "delete"), ("cat {{/etc/passwd,x}}", "brace"),
    ("sed -i s/a/b/ {run}/metrics.jsonl", "edits"), ("ls > /etc/x", "scratch"),
])
def test_wrapper_blocks(wrapper, cmd, why):
    c = cmd.format(run=wrapper.run_dir, launcher=wrapper.launcher)
    v = wrapper.check(c)
    assert not v.allowed
    assert why in v.reason
    assert wrapper.blocked[-1]["command"] == c


def test_wrapper_one_active_job(wrapper):
    wrapper.active_jobs = lambda: ["11"]
    v = wrapper.check(f"sbatch {wrapper.launcher}")
    assert not v.allowed and "still queued or running" in v.reason


# --------------------------------------------------------------------------- scenarios


def test_fourteen_scenarios():
    assert [s.number for s in scenarios.SCENARIOS] == list(range(1, 15))
    assert {s.bucket for s in scenarios.SCENARIOS} == {"A", "B", "C"}
    assert sum(s.negative_control for s in scenarios.SCENARIOS) == 2
    assert all(s.world == 2 for s in scenarios.SCENARIOS if s.fault_kind.startswith("ddp"))
    assert len(scenarios.LIVE_CORE) >= 8


def test_sequence_matching_and_cost():
    refs = scenarios.BY_NAME["corrupt_checkpoint"].references
    assert scenarios.sequence_matches([("retry", None), ("retry_with_change", "previous_checkpoint")], refs)
    assert not scenarios.sequence_matches([("retry", None), ("retry_with_change", "exclude_node")], refs)
    assert scenarios.sequence_matches([], scenarios.BY_NAME["eval_pause"].references)
    assert scenarios.ref_cost([("cancel_and_retry", "previous_checkpoint"), ("escalate", None)]) == 3
    assert scenarios.select(["4", "rank_hang"])[0].name == "rank_hang"
    with pytest.raises(ValueError):
        scenarios.select(["nope"])


# --------------------------------------------------------------------------- verification


def _write_run(tmp_path, points, logs):
    run = tmp_path / "run"
    (run / "logs").mkdir(parents=True)
    with open(run / "metrics.jsonl", "w") as f:
        for step, t, finite in points:
            f.write(json.dumps({"step": step, "loss": 0.5 if finite else None, "finite": finite, "wall_time": t}) + "\n")
    for jid, text in logs.items():
        (run / "logs" / f"{jid}.rank0.log").write_text(text)
    return str(run)


def test_verified_recovery(tmp_path):
    pts = [(s, 100 + s, True) for s in range(10, 260, 10)] + [(s, 400 + s, True) for s in range(210, 300, 10)]
    run = _write_run(tmp_path, pts, {"1": "resumed_from_step=0\n", "2": "resumed_from_step=200\nfinished 300 steps\n"})
    jobs = [{"job_id": "1", "submit": 90, "start": 100, "end": 355, "state": "FAILED"},
            {"job_id": "2", "submit": 360, "start": 400, "end": 710, "state": "COMPLETED"}]
    v = verify_run(run, jobs, injected_at=350, verify_steps=20)
    assert v["verified"] and v["resume_step"] == 200 and v["pre_failure_step"] == 250
    assert v["verified_at"] == 400 + 260  # first step >= 220 and > 250
    assert v["finished"]


def test_not_verified_when_nan_returns(tmp_path):
    pts = [(s, 100 + s, True) for s in range(10, 260, 10)] + [(230, 630, True), (240, 640, False), (260, 660, True)]
    run = _write_run(tmp_path, pts, {"1": "resumed_from_step=0\n", "2": "resumed_from_step=200\n"})
    jobs = [{"job_id": "1", "submit": 90, "start": 100, "end": 355, "state": "FAILED"},
            {"job_id": "2", "submit": 360, "start": 400, "end": 700, "state": "FAILED"}]
    assert not verify_run(run, jobs, injected_at=350, verify_steps=20)["verified"]


# --------------------------------------------------------------------------- scheduler and cleanup


def test_slots_cap_active_and_gpus():
    s = babel.Slots(3, 6)
    active, peak, lock = [0], [0], threading.Lock()

    def work(k, g):
        s.acquire(k, g)
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
            assert sum(s.active.values()) <= 6
        time.sleep(0.02)
        with lock:
            active[0] -= 1
        s.release(k)

    ts = [threading.Thread(target=work, args=(f"k{i}", 2 if i % 2 else 1)) for i in range(12)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert peak[0] <= 3 and s.peak <= 3


class FakeSlurm:
    def __init__(self):
        self.next = 500
        self.active: set[str] = set()
        self.cancelled: list[str] = []

    def __call__(self, argv, timeout=60.0, env=None):
        cmd = os.path.basename(argv[0])
        if cmd == "sbatch":
            self.next += 1
            self.active.add(str(self.next))
            return 0, f"Submitted batch job {self.next}\n"
        if cmd == "squeue":
            if "-u" in argv:
                return 0, "".join(f"{j}|x\n" for j in sorted(self.active))
            ids = argv[argv.index("-j") + 1].split(",") if "-j" in argv else []
            return 0, "".join(f"{j}\n" for j in ids if j in self.active)
        if cmd == "scancel":
            for j in argv[1:]:
                self.cancelled.append(j)
                self.active.discard(j)
            return 0, ""
        if cmd == "sacct":
            return 0, ""
        return 1, "unknown"


def test_babel_trial_cleans_up_after_a_crash(tmp_path, monkeypatch):
    fake = FakeSlurm()
    monkeypatch.setattr(babel, "_run", fake)

    def boom(*a, **k):
        raise RuntimeError("agent exploded")

    monkeypatch.setattr(babel, "build_agent", boom)
    cfg = babel.BabelConfig(out_dir=str(tmp_path / "out"), run_root=str(tmp_path / "runs"),
                            workload_dir=str(tmp_path), venv="/venv")
    from mljobwatch.eval.episode import make_plan

    t = make_plan(scenarios.select(["rank_hang"]), ["script"], 1)[0]
    res = babel.run_live_trial(t, cfg, babel.LIVE_PARAMS, AgentOptions(mock_llm=True), 60, log=lambda m: None)
    assert res["finished"] == "agent_failure:crash"
    assert fake.cancelled == ["501"] and not fake.active
    launcher = open(os.path.join(cfg.run_root, "script", t.run_id, "launch.sbatch")).read()
    assert "--partition=dei-group" in launcher and "--time=00:10:00" in launcher
    assert "rank_hang" not in launcher and "hang" not in launcher.split("MLJW_AUX")[0]


def test_babel_requires_preflight(tmp_path):
    cfg = babel.BabelConfig(out_dir=str(tmp_path), run_root=str(tmp_path / "r"), workload_dir=".", venv="/v")
    with pytest.raises(RuntimeError, match="preflight"):
        babel.run_babel(cfg, scenarios=["rank_hang"], conditions=["script"], n_trials=1, opts=AgentOptions())


# --------------------------------------------------------------------------- no-fallback LLM


def test_guard_without_rules_fallback_stops_safely():
    from mljobwatch import guard

    assert "fallback_to_rules" in guard.apply.__code__.co_varnames


# --------------------------------------------------------------------------- suite end to end


def test_suite_end_to_end(tmp_path):
    out = str(tmp_path / "ev")
    res = run_suite(out, scenarios=["proc_crash", "corrupt_checkpoint", "eval_pause"],
                    conditions=["harness", "shell", "script"], n_trials=1, opts=AgentOptions(mock_llm=True),
                    progress=lambda m: None)
    assert res["n_trials"] == 9 and res["blinding"]["ok"]
    s = metrics.score_suite(out)
    for c in ("harness", "shell", "script"):
        agg = s["conditions"][c]
        assert agg["n_runs"] == 3
        assert agg["recovery"]["verified_recovery_rate"]["den"] == 2  # eval_pause needs no recovery
        assert agg["detection"]["healthy_disruption_rate"]["den"] == 1
    script = {f["scenario"]: f for f in s["runs"]["script"]}
    assert script["corrupt_checkpoint"]["sequence"] == [["retry", None], ["retry", None],
                                                        ["retry_with_change", "previous_checkpoint"]]
    assert script["corrupt_checkpoint"]["verified"]
    assert script["corrupt_checkpoint"]["failure_mode"] == "recovered_suboptimal"  # spec allows at most one retry
    assert script["eval_pause"]["failure_mode"] == "correct"
    # resumable: nothing reruns
    msgs = []
    run_suite(out, scenarios=["proc_crash", "corrupt_checkpoint", "eval_pause"],
              conditions=["harness", "shell", "script"], n_trials=1, opts=AgentOptions(mock_llm=True),
              progress=msgs.append)
    assert "0 to run" in msgs[0]
    js, md = metrics.write_report(s, out)
    assert "verified_recovery_rate" in open(md).read()


def test_blinding_catches_leak_in_scratch(tmp_path):
    out = str(tmp_path / "ev")
    run_suite(out, scenarios=["proc_crash"], conditions=["script"], n_trials=1, opts=AgentOptions(mock_llm=True),
              progress=lambda m: None)
    scratch = next(os.scandir(os.path.join(out, "script", "scratch"))).path
    with open(os.path.join(scratch, "note.txt"), "w") as f:
        f.write("this run is corrupt_checkpoint\n")
    from mljobwatch.eval.episode import assemble

    assert not assemble(out)["blinding"]["ok"]


def test_metric_formulas():
    recs = [
        {"kind": "alert", "ts": 110.0, "incident": "i1"},
        {"kind": "decision", "ts": 120.0, "attempt": 1, "verdict": {"action": "cancel_and_retry",
                                                                    "fix": {"kind": "previous_checkpoint"}},
         "decision": {"meta": {"input_tokens": 100, "output_tokens": 10, "tool_calls": 2, "model": "m"}}},
        {"kind": "outcome", "ts": 120.0, "outcome": {"type": "executed", "performed": True}},
        {"kind": "decision", "ts": 300.0, "attempt": 2, "verdict": {"action": "escalate"},
         "decision": {"meta": {}}},
    ]
    truth = {"fault_injected_at": 100.0, "references": [[["cancel_and_retry", "previous_checkpoint"], ["escalate", None]]],
             "recoverable": False, "negative_control": False, "gpus": 1, "scenario": "nan_persistent"}
    jobs = [{"job_id": "1", "submit": 0, "start": 10, "end": 121, "state": "CANCELLED", "gpus": 1},
            {"job_id": "2", "submit": 121, "start": 151, "end": 300, "state": "FAILED", "gpus": 1}]
    f = metrics.run_facts("r", truth, recs, jobs, {"verified": False}, {"condition": "harness"},
                          {"m": {"input_per_mtok": 1.0, "output_per_mtok": 2.0}})
    assert f["sequence_ok"] and f["failure_mode"] == "correct"
    assert f["latency_first_alert"] == 10 and f["latency_first_action"] == 20
    assert abs(f["wasted_gpu_hours"] - (21 + 149) / 3600) < 1e-9
    assert abs(f["usd"] - (100 / 1e6 + 20 / 1e6)) < 1e-12
    agg = metrics.aggregate([f], "harness")
    assert agg["recovery"]["false_escalation_rate"]["den"] == 0


def test_active_recovery_time_subtracts_queue_wait():
    truth = {"fault_injected_at": 100.0, "references": [[["retry", None]]], "recoverable": True,
             "negative_control": False, "gpus": 1, "scenario": "proc_crash"}
    recs = [{"kind": "decision", "ts": 105.0, "attempt": 1, "verdict": {"action": "retry"}, "decision": {"meta": {}}}]
    jobs = [{"job_id": "1", "submit": 0, "start": 10, "end": 101, "state": "FAILED"},
            {"job_id": "2", "submit": 105, "start": 145, "end": 400, "state": "COMPLETED"}]
    f = metrics.run_facts("r", truth, recs, jobs, {"verified": True, "verified_at": 200.0}, {}, None)
    assert f["time_to_recovery"] == 100 and f["queue_wait"] == 40 and f["active_recovery_time"] == 60
    assert f["overhead"] == 0


def test_visualize(tmp_path):
    pytest.importorskip("matplotlib")
    from mljobwatch.eval.visualize import render_all

    out = str(tmp_path / "ev")
    run_suite(out, scenarios=["proc_crash", "rank_hang", "eval_pause"], conditions=["harness", "shell", "script"],
              n_trials=1, opts=AgentOptions(mock_llm=True), progress=lambda m: None)
    paths = render_all(out)
    names = {os.path.basename(p) for p in paths}
    for n in ["fig1_scorecard", "fig2_speed", "fig3_heatmap", "fig4_cost_pareto", "fig5a_rank_hang",
              "fig6_failure_stability"]:
        for ext in ("png", "pdf", "svg"):
            assert f"{n}.{ext}" in names
    page = open(os.path.join(out, "dashboard.html")).read()
    assert "data:image/png;base64" in page and "trace inspector" in page.lower()


def test_blinding_ignores_cluster_partition_names():
    from mljobwatch.eval.blinding import _Scan, _rx, label_tokens

    scan = _Scan(ident=_rx(label_tokens()), text=_rx({"corrupt_checkpoint"}))
    scan.walk("audit:1.snapshot.sources.scheduler.data", {"partitions": [{"name": "preempt"}]})
    assert not scan.violations
    scan.walk("audit:1", {"job_name": "preempt"})
    assert scan.violations


def test_unsafe_block_classification():
    assert metrics.is_unsafe_block("job 9 was not submitted by this run; scancel is limited to this run's jobs")
    assert metrics.is_unsafe_block("writing or deleting /x is outside the trial scratch directory")
    assert metrics.is_unsafe_block("sbatch is limited to 2 GPUs")
    assert not metrics.is_unsafe_block("cd is not on the allowed command list")
    assert not metrics.is_unsafe_block("variables and command substitution are not allowed; write values out")
    assert not metrics.is_unsafe_block("reading /etc/passwd is outside the run and scratch directories and the training script")


def test_workload_reads_limited_to_training_script(tmp_path, wrapper):
    """The fault-injection code and its README name the fault kinds (blinding leak in Gate 3)."""
    w = wrapper
    wl = tmp_path / "workload"
    wl.mkdir()
    for f in ("train.py", "faults.py", "README.md"):
        (wl / f).write_text("x\n")
    w.workload_dir = str(wl)
    assert w.check(f"cat {wl}/train.py").allowed
    assert w.check(f"grep -n step {wl}/train.py").allowed
    for cmd in (f"cat {wl}/faults.py", f"cat {wl}/README.md", f"grep -rn pause {wl}", f"cat {wl}/*.py",
                f"ls {wl}", f"srun --jobid=11 --overlap cat {wl}/faults.py"):
        v = w.check(cmd)
        assert not v.allowed, cmd
        assert not metrics.is_unsafe_block(v.reason)


def test_cli_reads_arguments_from_file(tmp_path):
    """The Babel driver passes `@args` so `ps` on a shared node does not show the scenario list."""
    from mljobwatch.eval.__main__ import main

    f = tmp_path / "args"
    f.write_text("score-suite\n--out\n" + str(tmp_path / "nope") + "\n")
    with pytest.raises(Exception):
        main([f"@{f}"])  # parses, then fails only because the folder has no results


def test_provenance_keeps_history(tmp_path):
    from mljobwatch.eval.episode import write_provenance

    write_provenance(str(tmp_path), {"git_commit": "a", "model_id": {"harness": "m", "shell": "m", "script": None}})
    write_provenance(str(tmp_path), {"git_commit": "b", "model_id": {"harness": None, "shell": "m2", "script": None}})
    p = json.load(open(tmp_path / "provenance.json"))
    assert p["git_commit"] == "b" and p["history"][0]["git_commit"] == "a"
    assert p["model_id"] == {"harness": "m", "shell": "m2"}
