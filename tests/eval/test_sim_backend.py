"""The simulated cluster: queue wait vs run time, placement, resume, maintenance, node failure."""

import json
import os

import pytest

from mljobwatch.eval.sim_backend import NODE_DOWN_AFTER_S, NODE_FAIL_AFTER_S, SimCluster, SimFault, SimRunSpec
from mljobwatch.types import JobPhase, SlurmMaintenance

T0 = 1_800_000_000.0


def cluster(tmp_path, fault=None, **kw):
    c = SimCluster(T0, seed=1, queue_wait=(10.0, 10.0), **kw)
    c.add_run(SimRunSpec(run_id="r", run_dir=str(tmp_path / "r"), steps=120, ckpt_every=50, fault=fault))
    return c


def metrics(tmp_path):
    with open(tmp_path / "r" / "metrics.jsonl") as f:
        return [json.loads(x) for x in f]


def test_queue_wait_then_run_to_completion_with_checkpoints(tmp_path):
    c = cluster(tmp_path)
    jid = c.submit("x.sbatch", {}, ["--comment=c1", "--job-name=n1"])
    c.advance(T0 + 5)
    assert c.query(jid).phase is JobPhase.PENDING and c.query(jid).reason == "Priority"
    c.advance(T0 + 11)
    info = c.query(jid)
    assert info.phase is JobPhase.RUNNING and info.start_time - info.submit_time == 10.0
    c.advance(T0 + 400)
    info = c.query(jid)
    assert info.state == "COMPLETED" and info.end_time > info.start_time
    assert metrics(tmp_path)[-1]["step"] == 120
    man = json.load(open(tmp_path / "r" / "checkpoints.json"))["checkpoints"]
    assert [e["step"] for e in man] == [120, 100, 50]
    assert c.find_by_comment("c1") == jid


def test_crash_resume_from_checkpoint_and_spread_placement(tmp_path):
    c = cluster(tmp_path, SimFault("crash", step=75))
    j1 = c.submit("x", {}, [])
    c.advance(T0 + 200)
    assert c.query(j1).state == "FAILED" and c.query(j1).signal == 9
    j2 = c.submit("x", {}, ["--exclude=gpua003"])
    c.advance(T0 + 500)
    assert c.query(j2).state == "COMPLETED"
    assert c.jobs[j1].node != c.jobs[j2].node
    log = open(tmp_path / "r" / "logs" / f"{j2}.rank0.log").read()
    assert "resumed_from_step=50" in log


def test_maintenance_window_raises_maintenance(tmp_path):
    c = cluster(tmp_path)
    c.maintenance.append((T0 + 100, T0 + 160))
    jid = c.submit("x", {}, [])
    c.advance(T0 + 120)
    with pytest.raises(SlurmMaintenance):
        c.query(jid)
    c.advance(T0 + 161)
    c.query(jid)  # answers again
    walls = [m["wall_time"] for m in metrics(tmp_path)]
    assert any(T0 + 100 <= w < T0 + 160 for w in walls)  # training went on during the window


def test_node_failure_cascade_timing(tmp_path):
    c = cluster(tmp_path, SimFault("node_loss", step=30))
    jid = c.submit("x", {}, [])
    c.advance(T0 + 60)
    t_fail = c.injected_at["r"]
    node = c.jobs[jid].node
    assert c.query(jid).phase is JobPhase.RUNNING
    c.advance(t_fail + NODE_DOWN_AFTER_S + 1)
    assert c.nodes([node])[node].unhealthy and c.query(jid).phase is JobPhase.RUNNING
    assert c.events and c.events[0]["type"] == "node_down"
    c.advance(t_fail + NODE_FAIL_AFTER_S + 1)
    assert c.query(jid).state == "NODE_FAIL"
    j2 = c.submit("x", {}, [])
    c.advance(t_fail + 200)
    assert c.jobs[j2].node != node  # Slurm does not place on a down node


def test_oom_needs_more_memory(tmp_path):
    c = cluster(tmp_path, SimFault("mem_overrun", step=20))
    j1 = c.submit("x", {}, [])
    c.advance(T0 + 100)
    assert c.query(j1).state == "OUT_OF_MEMORY" and c.job_usage(j1)["max_rss_gb"] == 16
    j2 = c.submit("x", {}, ["--mem=32G"])
    c.advance(T0 + 400)
    assert c.query(j2).state == "COMPLETED"


def test_probe_sees_hung_worker_idle_and_agent(tmp_path):
    c = SimCluster(T0, seed=1, queue_wait=(1.0, 1.0))
    c.add_run(SimRunSpec(run_id="r", run_dir=str(tmp_path / "r"), world=2, fault=SimFault("ddp_collective_mismatch", 20, 1)))
    jid = c.submit("x", {}, [])
    c.advance(T0 + 40)
    p = c.probe.probe(jid, c.jobs[jid].node)
    args = [r["args"] for r in p["samples"][0]]
    assert any("torchrun" in a for a in args)
    workers = [r for r in p["samples"][1] if "train.py" in r["args"] and "torchrun" not in r["args"]]
    assert len(workers) == 2 and all(w["stat"] == "S" for w in workers)
