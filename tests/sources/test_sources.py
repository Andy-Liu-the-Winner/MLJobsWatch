"""The five observation sources: failure -> unknown (never ok), maintenance -> unavailable,
caching, alerts, and the shared observation fields."""

import json
import os
import subprocess
import zipfile

import pytest

from mljobwatch.slurm import FakeSlurm, RealSlurm
from mljobwatch.sources.adapters import DiskUsage, LocalFileSystem, SchedulerAdapter, parse_probe_output
from mljobwatch.sources.base import SOURCE_NAMES, Status, Target
from mljobwatch.sources.hub import ObservationHub, default_tools
from mljobwatch.sources.process import ProbeLedger, ProcessSource
from mljobwatch.sources.resources import ResourcesSource
from mljobwatch.sources.scheduler import SchedulerSource
from mljobwatch.sources.storage import StorageSource
from mljobwatch.sources.training import TrainingSource, capture_files
from mljobwatch.types import (EvidenceRecord, JobPhase, LogExcerpt, NodeInfo, RunConfig, SlurmJobInfo,
                              SlurmUnavailable)

NOW = 1_800_000_000.0


@pytest.fixture
def run(tmp_path):
    d = tmp_path / "run"
    (d / "logs").mkdir(parents=True)
    (d / "heartbeat").mkdir()
    return RunConfig(run_id="r1", sbatch_script="s", run_dir=str(d), metrics_path=str(d / "metrics.jsonl"),
                     manifest_path=str(d / "checkpoints.json"), log_glob=str(d / "logs" / "{job_id}.rank*.log"),
                     heartbeat_glob=str(d / "heartbeat" / "{job_id}.rank*.json"), mem_gb=16,
                     stall_seconds=300, heartbeat_stale_s=120, process_probe=True)


def running(job_id="7", nodes=("gpua001",)):
    return SlurmJobInfo(job_id=job_id, state="RUNNING", phase=JobPhase.RUNNING, node_list=tuple(nodes),
                        submit_time=NOW - 500, start_time=NOW - 400)


def evidence(job, **kw):
    base = dict(run_id="r1", attempt=1, observed_at=NOW, job=job, resume_step=0, last_step=100,
                last_checkpoint_step=50, seconds_since_last_metric=10.0)
    base.update(kw)
    return EvidenceRecord(**base)


def target(run, job=None, ev=None, prior=None):
    job = job or running()
    return Target(run=run, job_id=job.job_id, job=job, evidence=ev, prior=prior or {})


def assert_fields(obs, source, run_id="r1", job_id="7"):
    assert obs.source == source and obs.run_id == run_id and obs.job_id == job_id
    assert obs.observation_time == NOW


# --------------------------------------------------------------------------- scheduler


class Runner:
    """Fake subprocess runner: maps argv[0] to (rc, out, err) or an exception; counts calls."""

    def __init__(self, answers):
        self.answers, self.calls = answers, []

    def __call__(self, argv, timeout):
        self.calls.append(list(argv))
        a = self.answers.get(argv[0]) or self.answers.get(" ".join(argv[:2]))
        if isinstance(a, BaseException):
            raise a
        if callable(a):
            return a(argv)
        return a if a is not None else (0, "", "")


def test_query_many_one_squeue_one_sacct():
    def squeue(argv):
        return 0, "7|RUNNING|None|gpua[001-002]|2026-11-13T10:00:00|2026-11-13T10:01:00|1:00:00\n", ""

    def sacct(argv):
        assert argv[argv.index("-j") + 1] == "8"
        return 0, "8|FAILED|1:0|gpua003|2026-11-13T09:00:00|2026-11-13T09:01:00|2026-11-13T09:05:00|1:00:00\n", ""

    r = Runner({"squeue": squeue, "sacct": sacct})
    got = RealSlurm(runner=r).query_many(["7", "8"])
    assert got["7"].phase is JobPhase.RUNNING and got["7"].node_list == ("gpua001", "gpua002")
    assert got["8"].state == "FAILED" and got["8"].exit_code == 1
    assert [c[0] for c in r.calls] == ["squeue", "sacct"]


def test_query_many_falls_back_to_per_job_query_when_batch_rejected():
    calls = []

    def squeue(argv):
        calls.append(argv)
        if "," in argv[argv.index("-j") + 1]:
            return 1, "", "slurm_load_jobs error: Invalid job id specified"
        return 0, "RUNNING|None|n1|N/A|N/A|10:00\n", ""

    r = Runner({"squeue": squeue})
    got = RealSlurm(runner=r).query_many(["1", "2"])
    assert set(got) == {"1", "2"} and got["1"].phase is JobPhase.RUNNING


def test_maintenance_wrapper_is_unavailable_not_a_job_failure(run):
    r = Runner({"squeue": (0, "Slurm Maintenance in Progress. Please try later.\n", ""),
                "scontrol": (0, "Scheduled maintenance until 18:00\n", ""),
                "sinfo": (0, "Scheduled maintenance until 18:00\n", "")})
    src = SchedulerSource(SchedulerAdapter(RealSlurm(runner=r)))
    src.begin_pass(["7"], NOW)
    with pytest.raises(SlurmUnavailable):
        src.job("7")
    obs = src.snapshot([Target(run=run, job_id="7")], NOW)["r1"]
    assert obs.status is Status.UNAVAILABLE
    names = [a.name for a in src.alerts()]
    assert names == ["scheduler_unavailable"] and "job_failed" not in names


def test_failed_scheduler_query_is_unknown_never_ok(run):
    r = Runner({"squeue": subprocess.TimeoutExpired("squeue", 30), "scontrol": (1, "", "Connection refused"),
                "sinfo": (1, "", "boom")})
    src = SchedulerSource(SchedulerAdapter(RealSlurm(runner=r)))
    src.begin_pass(["7"], NOW)
    obs = src.snapshot([Target(run=run, job_id="7")], NOW)["r1"]
    assert obs.status is Status.UNKNOWN and obs.error
    assert_fields(obs, "scheduler")


def test_ping_and_partitions_are_cached(run):
    r = Runner({"scontrol": (0, "Slurmctld(primary) at ctl1 is UP\n", ""),
                "sinfo": (0, "gpuA40x4*|up|10|mixed\ngpuA40x4*|up|2|drained\n", "")})
    src = SchedulerSource(SchedulerAdapter(RealSlurm(runner=r)), ping_ttl_s=30, partitions_ttl_s=60)
    t = target(run)
    for dt in (0, 10, 20):
        obs = src.snapshot([t], NOW + dt)["r1"]
    assert sum(1 for c in r.calls if c[0] == "scontrol") == 1
    assert obs.status is Status.OK and obs.data["controller_up"] is True
    assert obs.data["partitions"][0]["states"] == {"mixed": 10, "drained": 2}
    src.snapshot([t], NOW + 31)
    assert sum(1 for c in r.calls if c[0] == "scontrol") == 2


def test_job_failed_and_queue_wait(run):
    src = SchedulerSource(SchedulerAdapter(FakeSlurm()))
    job = SlurmJobInfo(job_id="7", state="NODE_FAIL", phase=JobPhase.TERMINAL, submit_time=NOW - 100,
                       start_time=NOW - 40, end_time=NOW)
    obs = src.snapshot([target(run, job)], NOW)["r1"]
    assert obs.status is Status.OK and obs.data["job"]["queue_wait_s"] == 60
    assert [a.name for a in src.alerts()] == ["job_failed"]


# --------------------------------------------------------------------------- resources


def test_drained_node_alert_and_node_cache(run):
    fs = FakeSlurm()
    fs.node_infos = {"gpua001": NodeInfo("gpua001", "drained", "Xid 79 GPU fell off bus")}
    calls = []
    orig = fs.nodes
    fs.nodes = lambda names: calls.append(list(names)) or orig(names)
    src = ResourcesSource(SchedulerAdapter(fs), node_ttl_s=60)
    t = target(run)
    obs = src.snapshot([t], NOW)["r1"]
    src.snapshot([t], NOW + 30)
    assert len(calls) == 1
    assert obs.data["nodes"]["gpua001"]["unhealthy"] and obs.status is Status.OK
    assert [a.name for a in src.alerts()] == ["node_unhealthy"]


def test_node_query_failure_is_unknown(run):
    fs = FakeSlurm()
    fs.unavailable = True
    src = ResourcesSource(SchedulerAdapter(fs))
    obs = src.snapshot([target(run)], NOW)["r1"]
    assert obs.status is Status.UNKNOWN
    assert_fields(obs, "resources")


def test_backend_without_node_info_is_unknown(run):
    class Bare:
        def query(self, job_id):
            return None

    obs = ResourcesSource(SchedulerAdapter(Bare())).snapshot([target(run)], NOW)["r1"]
    assert obs.status is Status.UNKNOWN


def test_out_of_memory_from_sacct(run):
    fs = FakeSlurm()
    fs.node_infos = {"gpua001": NodeInfo("gpua001", "mixed")}
    fs.usage = {"7": {"max_rss_gb": 15.9, "state": "OUT_OF_MEMORY"}}
    src = ResourcesSource(SchedulerAdapter(fs))
    src.snapshot([target(run)], NOW)
    assert "memory_exhausted" in [a.name for a in src.alerts()]


# --------------------------------------------------------------------------- training


def test_training_alerts_and_unknown_when_metrics_missing(run):
    src = TrainingSource()
    job = running()
    obs = src.snapshot([target(run, job, evidence(job, seconds_since_last_metric=900, nonfinite_streak=5))], NOW)["r1"]
    assert obs.status is Status.UNKNOWN  # metrics file does not exist while RUNNING
    assert {a.name for a in src.alerts()} == {"metrics_stalled", "nonfinite_loss"}
    with open(run.metrics_path, "w") as f:
        f.write('{"step": 1, "loss": 1.0, "wall_time": 1}\n')
    obs = src.snapshot([target(run, job, evidence(job))], NOW)["r1"]
    assert obs.status is Status.OK and src.alerts() == []
    assert_fields(obs, "training")


def test_capture_files_is_bounded_scrubbed_and_keeps_excerpt_lines(run):
    log = os.path.join(run.run_dir, "logs", "7.rank0.log")
    with open(log, "w") as f:
        for i in range(1, 5001):
            f.write(f"line {i}\n" if i != 2500 else "export API_KEY=sk-abcdefghijklmnopqrstuvwxyz\n")
    job = running()
    ex = LogExcerpt(log, 2490, 2510, tuple(f"l{i}" for i in range(21)), rank=0, role="first_failure")
    files = capture_files(run, evidence(job, excerpts=(ex,)))
    f = files[log]
    kept = {seg["start"] + i: s for seg in f["segments"] for i, s in enumerate(seg["lines"])}
    assert f["n_lines"] == 5000 and 1 in kept and 5000 in kept and 2450 in kept
    assert 1000 not in kept  # between head and tail, not near an excerpt
    assert "sk-abcdef" not in kept[2500] and "[REDACTED]" in kept[2500]


# --------------------------------------------------------------------------- process


def beat(run, rank, t, pid=100, host="gpua001", job="7"):
    p = os.path.join(run.run_dir, "heartbeat", f"{job}.rank{rank}.json")
    with open(p, "w") as f:
        json.dump({"rank": rank, "host": host, "pid": pid, "step": 10, "time": t}, f)


class FakeProbe:
    def __init__(self, samples, xid=0):
        self.samples, self.xid, self.calls = samples, xid, []

    def probe(self, job_id, node):
        self.calls.append((job_id, node))
        return {"samples": self.samples, "xid": self.xid, "interval_s": 2}

    def py_spy(self, job_id, node, pid):
        return "Thread 1 (idle): wait (dist.py:12)"


def ps(pid, ppid, stat, cpu, args):
    return {"pid": pid, "ppid": ppid, "stat": stat, "cpu_s": cpu, "args": args}


def test_heartbeat_fresh_ok_and_no_heartbeats_unknown(run):
    beat(run, 0, NOW - 5)
    src = ProcessSource()
    obs = src.snapshot([target(run)], NOW)["r1"]
    assert obs.status is Status.OK and obs.data["heartbeats"][0]["stale"] is False
    assert_fields(obs, "process")
    bare = RunConfig(**{**run.__dict__, "heartbeat_glob": None})
    assert ProcessSource().snapshot([target(bare)], NOW)["r1"].status is Status.UNKNOWN


def test_stale_heartbeat_probe_tells_worker_from_agent(run):
    beat(run, 0, NOW - 600, pid=101)
    s1 = [ps(100, 1, "S", 5.0, "torchrun --nproc_per_node=2 train.py"), ps(101, 100, "S", 50.0, "python -u train.py"),
          ps(102, 100, "S", 51.0, "python -u train.py")]
    s2 = [ps(100, 1, "S", 5.0, "torchrun --nproc_per_node=2 train.py"), ps(101, 100, "S", 50.0, "python -u train.py")]
    probe = FakeProbe([s1, s2], xid=2)
    src = ProcessSource(probe, ProbeLedger())
    obs = src.snapshot([target(run)], NOW)["r1"]
    procs = obs.data["probe"]["nodes"]["gpua001"]["processes"]
    roles = {p["pid"]: (p["role"], p["state"]) for p in procs}
    assert roles == {101: ("worker", "idle"), 100: ("agent", "alive")}
    assert {a.name for a in src.alerts()} == {"heartbeat_stale", "process_idle"}
    assert obs.data["probe"]["xid"] == 2


def test_probe_finds_dead_worker_from_heartbeat_pid(run):
    beat(run, 0, NOW - 600, pid=101)
    s = [ps(100, 1, "S", 5.0, "torchrun train.py")]
    src = ProcessSource(FakeProbe([s, s]), ProbeLedger())
    src.snapshot([target(run)], NOW)
    assert "process_dead" in {a.name for a in src.alerts()}


def test_probe_off_by_default_and_capped(run):
    beat(run, 0, NOW - 600)
    off = RunConfig(**{**run.__dict__, "process_probe": False})
    probe = FakeProbe([[], []])
    src = ProcessSource(probe, ProbeLedger(), max_probes_per_pass=1, probe_window_s=300)
    obs = src.snapshot([target(off)], NOW)["r1"]
    assert obs.data["probe_skipped"] == "process_probe is off for this run" and probe.calls == []
    src.begin_pass()
    src.snapshot([target(run)], NOW)
    src.snapshot([target(run)], NOW + 10)  # same pass: cap reached; also inside the window
    src.begin_pass()
    obs = src.snapshot([target(run)], NOW + 100)["r1"]
    assert len(probe.calls) == 1 and "window" in obs.data["probe_skipped"]
    src.begin_pass()
    src.snapshot([target(run)], NOW + 400)
    assert len(probe.calls) == 2


def test_parse_probe_output():
    text = (" 100     1 S    5 torchrun train.py\n 101   100 R   50 python train.py\n---SAMPLE---\n"
            " 100     1 S    5 torchrun train.py\n 101   100 R   52 python train.py\n---XID---\n3\n")
    p = parse_probe_output(text)
    assert p["xid"] == 3 and p["samples"][1][1]["cpu_s"] == 52.0
    assert parse_probe_output("---SAMPLE---\n---XID---\nunknown\n")["xid"] is None


# --------------------------------------------------------------------------- storage


class FakeFS(LocalFileSystem):
    def __init__(self, free_gb=100.0, quota=None, fail=False):
        super().__init__(use_lfs=False)
        self.free_gb, self._quota, self.fail, self.calls = free_gb, quota, fail, 0

    def disk_usage(self, path):
        self.calls += 1
        if self.fail:
            raise OSError("statvfs failed")
        return DiskUsage(total_gb=1000.0, free_gb=self.free_gb)

    def quota(self, path):
        return self._quota


def write_manifest(run, entries):
    with open(run.manifest_path, "w") as f:
        json.dump({"checkpoints": entries}, f)


def test_truncated_checkpoint_is_unloadable(run):
    good = os.path.join(run.run_dir, "a.pt")
    with zipfile.ZipFile(good, "w") as z:
        z.writestr("data.pkl", b"x" * 1000)
    bad = os.path.join(run.run_dir, "b.pt")
    data = open(good, "rb").read()
    open(bad, "wb").write(data[: len(data) // 2])
    write_manifest(run, [{"step": 200, "path": bad}, {"step": 100, "path": good}])
    src = StorageSource(FakeFS())
    obs = src.snapshot([target(run)], NOW)["r1"]
    assert [c["loadable"] for c in obs.data["checkpoints"]] == ["no", "yes"]
    assert obs.data["newest_loadable_step"] == 100
    assert [a.name for a in src.alerts()] == ["checkpoint_unloadable"]
    assert_fields(obs, "storage")


def test_unknown_checkpoint_format_is_not_an_alert(run):
    p = os.path.join(run.run_dir, "c.pt")
    open(p, "wb").write(b"x" * 16)
    write_manifest(run, [{"step": 10, "path": p}])
    src = StorageSource(FakeFS())
    obs = src.snapshot([target(run)], NOW)["r1"]
    assert obs.data["checkpoints"][0]["loadable"] == "unknown" and src.alerts() == []


def test_disk_low_quota_near_and_disk_cache(run):
    fs = FakeFS(free_gb=0.5, quota={"used_gb": 99.0, "limit_gb": 100.0})
    src = StorageSource(fs, disk_ttl_s=300)
    src.snapshot([target(run)], NOW)
    src.snapshot([target(run)], NOW + 60)
    assert fs.calls == 1
    assert {a.name for a in src.alerts()} == {"disk_low", "quota_near"}


def test_disk_failure_is_unknown(run):
    obs = StorageSource(FakeFS(fail=True)).snapshot([target(run)], NOW)["r1"]
    assert obs.status is Status.UNKNOWN


# --------------------------------------------------------------------------- hub and tools


def test_hub_observes_all_five_sources_with_common_fields(run):
    fs = FakeSlurm()
    job = running()
    fs.set("7", job)
    fs.node_infos = {"gpua001": NodeInfo("gpua001", "mixed")}
    hub = ObservationHub(fs, fs=FakeFS())
    hub.begin_pass(["7"], NOW)
    info = hub.job("7")
    ro = hub.observe(run, "7", info, evidence(info), NOW)
    assert set(ro.observations) == set(SOURCE_NAMES)
    for name, obs in ro.observations.items():
        assert_fields(obs, name)
    snap = hub.decision_snapshot(ro, run, evidence(info), NOW)
    assert set(snap) == {"sources", "alerts", "files", "taken_at"}
    json.dumps(snap)


def test_source_tools_read_only_the_snapshot():
    tools = {t.name: t for t in default_tools()}
    assert set(tools) == {"scheduler_status", "node_status", "training_status", "process_status", "storage_status"}
    snap = {"sources": {"scheduler": {"status": "ok", "data": {"job": {"state": "RUNNING"}}}},
            "alerts": [{"source": "scheduler", "name": "job_failed"}]}
    text, err = tools["scheduler_status"].run({}, snap)
    assert not err and "RUNNING" in text and "job_failed" in text
    text, err = tools["storage_status"].run({}, snap)
    assert err and text.startswith("unavailable")
