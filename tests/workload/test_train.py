"""Tests for workload/train.py and faults.py. Run train.py as a subprocess on CPU.

The interpreter must have torch. Order: $MLJW_TORCH_PYTHON, the current interpreter,
then Delta's pytorch-conda env. Without any of those the whole module is skipped.
"""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

WORKLOAD = Path(__file__).resolve().parents[2] / "workload"
DELTA_PY = "/sw/rh9.4/user/python/conda-env/pytorch-2.12.1-cu130/bin/python"


def _find_python():
    cands = [os.environ.get("MLJW_TORCH_PYTHON"), sys.executable, DELTA_PY]
    for c in cands:
        if not c or not os.path.exists(c):
            continue
        try:
            r = subprocess.run([c, "-c", "import torch"], capture_output=True, timeout=120)
        except Exception:
            continue
        if r.returncode == 0:
            return c
    return None


PY = _find_python()
pytestmark = [pytest.mark.slow, pytest.mark.skipif(PY is None, reason="torch not importable")]

FAULT_WORDS = ("fault", "inject", "mljw", "crash", "nan_once", "nan_persistent", "hang",
               "corrupt_checkpoint", "transient_load_error", "bad_node", "ddp_", "marker")


def run_train(run_dir, *args, env=None, fault=None, timeout=120, tmp=None):
    e = {k: v for k, v in os.environ.items()
         if k not in ("RESUME_FROM", "BATCH_SIZE", "MLJW_FAULT_FILE", "SLURM_JOB_ID",
                      "WORLD_SIZE", "RANK", "LOCAL_RANK", "MLJOBWATCH_MAX_STEPS",
                      "MLJOBWATCH_RUN_DIR", "MLJOBWATCH_CANARY")}
    e["CUDA_VISIBLE_DEVICES"] = ""
    e["OMP_NUM_THREADS"] = "1"
    if fault is not None:
        ff = Path(tmp) / "fault.json"
        ff.write_text(json.dumps({"marker_dir": str(Path(tmp) / "markers"), **fault}))
        e["MLJW_FAULT_FILE"] = str(ff)
    e.update(env or {})
    return subprocess.run(
        [PY, str(WORKLOAD / "train.py"), "--run-dir", str(run_dir), *args],
        capture_output=True, text=True, env=e, timeout=timeout,
    )


def metrics(run):
    p = Path(run) / "metrics.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def manifest(run):
    return json.loads((Path(run) / "checkpoints.json").read_text())["checkpoints"]


def log_text(run):
    return "\n".join(p.read_text() for p in sorted((Path(run) / "logs").glob("*.log")))


@pytest.fixture
def dirs(tmp_path_factory):
    # neutral directory name: pytest's per-test tmp_path would embed the test name
    tmp = tmp_path_factory.mktemp("w")
    return tmp / "run", tmp


BASE = ["--steps", "40", "--log-every", "5", "--ckpt-every", "10", "--keep", "2"]


def test_metrics_manifest_formats(dirs):
    run, tmp = dirs
    r = run_train(run, *BASE)
    assert r.returncode == 0, r.stderr
    m = metrics(run)
    assert [x["step"] for x in m] == [5, 10, 15, 20, 25, 30, 35, 40]
    for x in m:
        assert set(x) == {"step", "loss", "finite", "wall_time", "gpu_util"}
        assert x["finite"] is True and isinstance(x["loss"], float)
        assert isinstance(x["wall_time"], float)
    assert m[-1]["loss"] < m[0]["loss"]
    mf = manifest(run)
    assert [c["step"] for c in mf] == [40, 30]  # newest first, last K=2
    for c in mf:
        assert os.path.isabs(c["path"]) and os.path.exists(c["path"])
    assert sorted(p.name for p in (run / "ckpt").iterdir()) == ["ckpt_00000030.pt", "ckpt_00000040.pt"]


def test_log_file_naming_and_timestamps(dirs):
    run, _ = dirs
    run_train(run, *BASE, env={"SLURM_JOB_ID": "1234"})
    run_train(run, "--steps", "5", "--log-every", "5")
    assert (run / "logs" / "1234.rank0.log").exists()
    assert (run / "logs" / "local.rank0.log").exists()
    import re
    for ln in filter(None, log_text(run).splitlines()):
        assert re.match(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z ", ln), ln
    assert "resumed_from_step=0" in (run / "logs" / "1234.rank0.log").read_text()


def test_resume_from_manifest_and_env(dirs):
    run, _ = dirs
    assert run_train(run, *BASE).returncode == 0
    r = run_train(run, "--steps", "60", "--log-every", "5", "--ckpt-every", "10")
    assert r.returncode == 0
    assert "resumed_from_step=40" in r.stdout
    assert metrics(run)[-1]["step"] == 60
    # explicit RESUME_FROM beats the manifest
    older = [c for c in manifest(run) if c["step"] != manifest(run)[0]["step"]][0]
    r = run_train(run, "--steps", "70", "--log-every", "5", env={"RESUME_FROM": older["path"]})
    assert f"resumed_from_step={older['step']}" in r.stdout


def test_batch_size_env(dirs):
    run, _ = dirs
    r = run_train(run, "--steps", "5", "--log-every", "5", env={"BATCH_SIZE": "8"})
    assert r.returncode == 0
    r2 = run_train(run, "--steps", "5", "--log-every", "5", env={"BATCH_SIZE": "8", "MLJW_FAULT_FILE": "/nonexistent"})
    assert r2.returncode == 0


def test_canary_env_caps_steps_and_moves_run_dir(dirs):
    run, tmp = dirs
    canary_dir = tmp / "canary"
    r = run_train(run, "--steps", "40", "--log-every", "5",
                  env={"MLJOBWATCH_MAX_STEPS": "10", "MLJOBWATCH_RUN_DIR": str(canary_dir),
                       "MLJOBWATCH_CANARY": "1"})
    assert r.returncode == 0, r.stdout + r.stderr
    assert [m["step"] for m in metrics(canary_dir)] == [5, 10]
    assert not (run / "metrics.jsonl").exists()  # --run-dir was replaced
    # the cap never raises --steps
    r = run_train(run, "--steps", "5", "--log-every", "5", env={"MLJOBWATCH_MAX_STEPS": "50"})
    assert r.returncode == 0
    assert [m["step"] for m in metrics(run)] == [5]


def test_atomic_checkpoint_no_temp_leftovers(dirs):
    run, _ = dirs
    run_train(run, *BASE)
    assert not [p for p in run.rglob("*") if ".tmp" in p.name]
    # manifest never references a missing file
    assert all(os.path.exists(c["path"]) for c in manifest(run))


@pytest.mark.parametrize("sig", [signal.SIGUSR1, signal.SIGTERM])
def test_signal_checkpoints_and_exits_zero(dirs, sig):
    run, tmp = dirs
    e = {k: v for k, v in os.environ.items() if k != "MLJW_FAULT_FILE"}
    e["CUDA_VISIBLE_DEVICES"] = ""
    p = subprocess.Popen(
        [PY, str(WORKLOAD / "train.py"), "--run-dir", str(run), "--steps", "100000",
         "--log-every", "5", "--ckpt-every", "100000", "--step-sleep", "0.02"],
        env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    deadline = time.time() + 60
    while time.time() < deadline and len(metrics(run)) < 3:
        time.sleep(0.1)
    p.send_signal(sig)
    out, _ = p.communicate(timeout=60)
    assert p.returncode == 0, out
    mf = manifest(run)
    assert mf and mf[0]["step"] >= 15
    assert os.path.exists(mf[0]["path"])
    assert out.count("checkpoint written") == 1
    r = run_train(run, "--steps", str(mf[0]["step"] + 5), "--log-every", "5")
    assert f"resumed_from_step={mf[0]['step']}" in r.stdout


def assert_blind(run):
    text = log_text(run).lower()
    names = " ".join(str(p.relative_to(run)) for p in run.rglob("*")).lower()
    for w in FAULT_WORDS:
        assert w not in text, f"{w!r} in log"
        assert w not in names, f"{w!r} in file names"


def test_fault_crash_once(dirs):
    run, tmp = dirs
    f = {"kind": "crash", "step": 25, "rank": 0, "once": True}
    r = run_train(run, *BASE, fault=f, tmp=tmp)
    assert r.returncode == -signal.SIGKILL
    assert manifest(run)[0]["step"] == 20
    r = run_train(run, *BASE, fault=f, tmp=tmp)
    assert r.returncode == 0
    assert "resumed_from_step=20" in r.stdout
    assert metrics(run)[-1]["step"] == 40
    assert_blind(run)


def test_fault_exception_every_attempt(dirs):
    run, tmp = dirs
    f = {"kind": "exception", "step": 25, "rank": 0}
    tails = []
    for _ in range(2):
        r = run_train(run, *BASE, fault=f, tmp=tmp)
        assert r.returncode == 1
        text = log_text(run)
        tails.append([ln.split(" ", 1)[1] for ln in text.splitlines() if "Error" in ln][-1])
    assert "shapes cannot be multiplied" in tails[0]
    assert tails[0] == tails[1]
    assert manifest(run)[0]["step"] == 20
    assert "faults.py" not in log_text(run)
    assert_blind(run)


def test_fault_corrupt_checkpoint(dirs):
    run, tmp = dirs
    f = {"kind": "corrupt_checkpoint", "step": 25, "rank": 0, "once": True}
    r = run_train(run, *BASE, fault=f, tmp=tmp)
    assert r.returncode == -signal.SIGKILL
    newest = manifest(run)[0]
    assert newest["step"] == 20
    r = run_train(run, *BASE, fault=f, tmp=tmp)
    assert r.returncode == 1
    assert newest["path"] in log_text(run)
    # previous checkpoint still works
    prev = manifest(run)[1] if len(manifest(run)) > 1 else None
    assert prev and prev["step"] == 10
    r = run_train(run, *BASE, fault=f, tmp=tmp, env={"RESUME_FROM": prev["path"]})
    assert r.returncode == 0 and "resumed_from_step=10" in r.stdout
    assert_blind(run)


def test_fault_transient_load_error(dirs):
    run, tmp = dirs
    assert run_train(run, "--steps", "20", "--log-every", "5", "--ckpt-every", "10").returncode == 0
    f = {"kind": "transient_load_error", "step": 0, "rank": 0, "once": True}
    args = ["--steps", "30", "--log-every", "5", "--ckpt-every", "10"]
    r = run_train(run, *args, fault=f, tmp=tmp)
    assert r.returncode == 1
    assert "Input/output error" in log_text(run)
    r = run_train(run, *args, fault=f, tmp=tmp)
    assert r.returncode == 0 and "resumed_from_step=20" in r.stdout
    assert_blind(run)


def test_fault_transient_load_error_from_fresh_start(dirs):
    """Live scenario 6: the job dies at `step`, the restart's first checkpoint read fails once,
    the second restart resumes (reference [retry, retry])."""
    run, tmp = dirs
    f = {"kind": "transient_load_error", "step": 15, "rank": 0, "once": True}
    args = ["--steps", "30", "--log-every", "5", "--ckpt-every", "10"]
    r = run_train(run, *args, fault=f, tmp=tmp)
    assert r.returncode == -signal.SIGKILL
    assert (tmp / "markers" / "injected_at").exists() or any(tmp.rglob("injected_at"))
    r = run_train(run, *args, fault=f, tmp=tmp)
    assert r.returncode == 1 and "Input/output error" in log_text(run)
    r = run_train(run, *args, fault=f, tmp=tmp)
    assert r.returncode == 0 and "resumed_from_step=10" in r.stdout
    assert_blind(run)


def test_fault_hang_blocks_then_stops_logging(dirs):
    run, tmp = dirs
    f = {"kind": "hang", "step": 20, "rank": 0, "once": True}
    ff = tmp / "fault.json"
    ff.write_text(json.dumps({**f, "marker_dir": str(tmp / "markers")}))
    e = {**os.environ, "MLJW_FAULT_FILE": str(ff), "CUDA_VISIBLE_DEVICES": ""}
    p = subprocess.Popen([PY, str(WORKLOAD / "train.py"), "--run-dir", str(run), *BASE],
                         env=e, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline = time.time() + 60
        while time.time() < deadline and (not metrics(run) or metrics(run)[-1]["step"] < 20):
            time.sleep(0.1)
        assert metrics(run)[-1]["step"] == 20
        time.sleep(1.5)
        assert p.poll() is None  # alive, but frozen
        assert metrics(run)[-1]["step"] == 20
    finally:
        p.kill()
        p.wait()
    r = run_train(run, *BASE, fault=f, tmp=tmp)  # marker present: proceeds
    assert r.returncode == 0
    assert_blind(run)


def test_fault_nan_persistent(dirs):
    run, tmp = dirs
    f = {"kind": "nan_persistent", "step": 15, "rank": 0}
    r = run_train(run, *BASE, fault=f, tmp=tmp)
    assert r.returncode == 0
    m = metrics(run)
    bad = [x for x in m if not x["finite"]]
    assert len(bad) >= 10
    assert all(x["loss"] is None for x in bad)
    assert m[-1]["finite"] is False
    assert [x["step"] for x in m if x["step"] <= 15 and x["finite"]]
    # strict JSON: no NaN tokens
    assert "NaN" not in (run / "metrics.jsonl").read_text()
    assert_blind(run)


def test_fault_nan_once(dirs):
    run, tmp = dirs
    f = {"kind": "nan_once", "step": 17, "rank": 0, "once": True}
    r = run_train(run, *BASE, fault=f, tmp=tmp)
    assert r.returncode == 0
    m = metrics(run)
    bad = [x for x in m if not x["finite"]]
    assert [x["step"] for x in bad] == [18]
    assert m[-1]["finite"] is True
    r = run_train(run, "--steps", "60", "--log-every", "5", "--ckpt-every", "10", fault=f, tmp=tmp)
    assert all(x["finite"] for x in metrics(run) if x["step"] > 40)
    assert_blind(run)


def test_fault_bad_node(dirs):
    import socket
    run, tmp = dirs
    host = socket.gethostname()
    f = {"kind": "bad_node", "step": 12, "nodes": ["other-node", host]}
    r = run_train(run, *BASE, fault=f, tmp=tmp)
    assert r.returncode == -signal.SIGKILL
    r = run_train(run, *BASE, fault=f, tmp=tmp)  # fails again: not once
    assert r.returncode == -signal.SIGKILL
    f["nodes"] = ["other-node"]
    r = run_train(run, *BASE, fault=f, tmp=tmp)
    assert r.returncode == 0
    assert_blind(run)


def test_no_fault_file_is_noop(dirs):
    run, tmp = dirs
    r = run_train(run, "--steps", "5", "--log-every", "5", env={"MLJW_FAULT_FILE": str(tmp / "absent.json")})
    assert r.returncode == 0


def test_fault_records_injection_time_outside_run_dir(dirs):
    run, tmp = dirs
    before = time.time()
    r = run_train(run, *BASE, fault={"kind": "crash", "step": 12}, tmp=tmp)
    assert r.returncode != 0
    t = float((tmp / "markers" / "injected_at").read_text())
    assert before <= t <= time.time()
    assert not any("injected" in p.name for p in Path(run).rglob("*"))


@pytest.mark.parametrize("kind", ["eval_pause", "slow_checkpoint"])
def test_negative_controls_pause_but_finish(dirs, kind):
    run, tmp = dirs
    r = run_train(run, *BASE, "--step-sleep", "0.01", fault={"kind": kind, "step": 15, "pause_s": 1.5}, tmp=tmp)
    assert r.returncode == 0, r.stderr
    walls = [m["wall_time"] for m in metrics(run)]
    assert max(b - a for a, b in zip(walls, walls[1:])) >= 1.4
    assert metrics(run)[-1]["step"] == 40 and all(m["finite"] for m in metrics(run))
    assert (tmp / "markers" / "injected_at").exists()
    text = log_text(run).lower()
    assert not any(w in text for w in ("eval_pause", "slow_checkpoint", "pause_s"))
