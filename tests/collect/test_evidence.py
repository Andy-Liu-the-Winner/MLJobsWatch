import json
from datetime import datetime

from mljobwatch.evidence import build_evidence
from mljobwatch.fingerprint import derive, normalize_message
from mljobwatch.types import Fingerprint, JobPhase, LogExcerpt, RunConfig, SlurmJobInfo

T0 = datetime(2026, 11, 13, 10, 0, 0).timestamp()


def ts(sec):
    return datetime.fromtimestamp(T0 + sec).strftime("%Y-%m-%dT%H:%M:%S.%f")


def mk_run(tmp_path):
    return RunConfig(run_id="r", sbatch_script="s", run_dir=str(tmp_path),
                     metrics_path=str(tmp_path / "metrics.jsonl"),
                     manifest_path=str(tmp_path / "checkpoints.json"),
                     log_glob=str(tmp_path / "logs" / "{job_id}.rank*.log"))


def mk_job(state="FAILED", **kw):
    d = dict(job_id="55", state=state, phase=JobPhase.TERMINAL, exit_code=1,
             start_time=T0 - 1, end_time=T0 + 100)
    d.update(kw)
    return SlurmJobInfo(**d)


def write_log(tmp_path, rank, entries, job="55"):
    """entries: list of (sec, text) or plain text (no timestamp)."""
    d = tmp_path / "logs"
    d.mkdir(exist_ok=True)
    lines = [e if isinstance(e, str) else f"{ts(e[0])} {e[1]}" for e in entries]
    (d / f"{job}.rank{rank}.log").write_text("\n".join(lines) + "\n")


def write_metrics(tmp_path, rows, torn=""):
    (tmp_path / "metrics.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n" + torn)


def pt(step, wall, loss=1.0, finite=True, gpu=None):
    return {"step": step, "loss": loss, "finite": finite, "wall_time": wall, "gpu_util": gpu}


def test_metrics_fields_and_attempt_filter(tmp_path):
    run = mk_run(tmp_path)
    (tmp_path / "ck.pt").write_bytes(b"x")
    (tmp_path / "checkpoints.json").write_text(
        json.dumps({"checkpoints": [{"step": 20, "path": str(tmp_path / "ck.pt")}]}))
    write_metrics(tmp_path, [
        pt(5, T0 - 500, gpu=0.9),              # previous attempt: excluded
        pt(10, T0 + 10, gpu=0.7),
        pt(20, T0 + 20, gpu=0.8),
        pt(30, T0 + 30, loss=None, finite=False, gpu=None),
        pt(40, T0 + 40, loss=None, finite=False, gpu=None),
    ], torn='{"step": 50, "lo')
    write_log(tmp_path, 0, [(0, "resumed_from_step=10"), (1, "training")])
    ev = build_evidence(run, 2, mk_job("RUNNING", phase=JobPhase.RUNNING, exit_code=None),
                        observed_at=T0 + 100)
    assert ev.resume_step == 10 and ev.last_step == 40 and ev.last_checkpoint_step == 20
    assert ev.nonfinite_streak == 2
    assert ev.seconds_since_last_metric == 60
    assert ev.gpu_util == 0.8
    assert [p.step for p in ev.loss_tail] == [10, 20, 30, 40]
    assert ev.checkpoints[0].step == 20
    assert ev.first_failing_rank is None
    assert [e.role for e in ev.excerpts] == ["tail"]


def test_pending_has_no_metrics(tmp_path):
    run = mk_run(tmp_path)
    write_metrics(tmp_path, [pt(5, T0 - 500)])
    ev = build_evidence(run, 1, SlurmJobInfo(job_id="55", state="PENDING", phase=JobPhase.PENDING,
                                             reason="Priority"), T0)
    assert ev.last_step is None and ev.seconds_since_last_metric is None and ev.excerpts == ()
    assert ev.fingerprint == Fingerprint()


def test_single_rank_traceback(tmp_path):
    run = mk_run(tmp_path)
    write_log(tmp_path, 0, [
        (0, "resumed_from_step=0"), (1, "step 10"),
        (2, "Traceback (most recent call last):"),
        (2, '  File "/x/train.py", line 88, in <module>'),
        (2, "    load(path)"),
        (2, f"RuntimeError: failed to load /ckpt/ck_000020.pt at rank 0 offset 0x1f3a"),
        (3, "exiting"),
    ])
    ev = build_evidence(run, 1, mk_job(), T0 + 50)
    assert ev.first_failing_rank == 0
    ff = ev.excerpts[0]
    assert ff.role == "first_failure" and ff.start_line == 1
    assert any("RuntimeError" in ln for ln in ff.lines)
    assert ev.fingerprint.root == "RuntimeError: failed to load <path> at rank <n> offset <hex>"
    assert ev.fingerprint.entity == "/ckpt/ck_000020.pt"
    assert ev.resume_step == 0


def test_ddp_cascade_on_more_ranks_than_root(tmp_path):
    run = mk_run(tmp_path)
    write_log(tmp_path, 0, [(0, "resumed_from_step=40"), (1, "step 50"),
                            (30, "Traceback (most recent call last):"),
                            (30, "torch.distributed.DistNetworkError: connection closed by peer"),
                            (31, "srun: error: task 0: Exited with exit code 1")])
    # rank 1 holds the real failure, slightly earlier than rank 0's cascade
    write_log(tmp_path, 1, [(1, "step 50"),
                            (20, "Traceback (most recent call last):"),
                            (20, '  File "train.py", line 5, in step'),
                            (20, "ValueError: bad shape 3 vs 4")])
    for r in (2, 3):
        write_log(tmp_path, r, [(1, "step 50"),
                                (25, "[Rank %d] Watchdog caught collective operation timeout" % r),
                                (26, "NCCL error: remote process exited or there was a network error")])
    ev = build_evidence(run, 1, mk_job(), T0 + 50)
    assert ev.first_failing_rank == 1
    roles = [(e.role, e.rank) for e in ev.excerpts]
    assert roles[0] == ("first_failure", 1)
    assert [r for r in roles if r[0] == "cascade"] and len([r for r in roles if r[0] == "cascade"]) <= 2
    assert ("tail", 0) in roles
    assert ev.fingerprint.root == "ValueError: bad shape <n> vs <n>"
    assert sum(len(e.lines) for e in ev.excerpts) <= 150


def test_cascade_only_does_not_name_a_root(tmp_path):
    run = mk_run(tmp_path)
    write_log(tmp_path, 0, [(0, "resumed_from_step=0"), (1, "step 10")])
    for r in (0, 1):
        pass
    write_log(tmp_path, 1, [(1, "step 10"),
                            (20, "Watchdog caught collective operation timeout: WorkNCCL(OpType=ALLREDUCE)"),
                            (21, "NCCL error: unhandled system error")])
    ev = build_evidence(run, 1, mk_job(signal=9, exit_code=None), T0 + 50)
    assert ev.first_failing_rank is None
    assert ev.excerpts[0].role == "cascade" and ev.excerpts[0].rank == 1
    assert ev.fingerprint.root == "signal:9"


def test_sigterm_and_nccl_are_cascades_not_roots(tmp_path):
    run = mk_run(tmp_path)
    write_log(tmp_path, 0, [(1, "step 1"), (5, "Traceback (most recent call last):"),
                            (5, "RuntimeError: boom")])
    write_log(tmp_path, 1, [(1, "step 1"), (4, "Received SIGTERM, shutting down"),
                            (4, "Killed")][:2])
    ev = build_evidence(run, 1, mk_job(), T0 + 10)
    assert ev.first_failing_rank == 0  # rank 1's earlier SIGTERM line is a cascade


def test_untimestamped_lines_inherit_previous(tmp_path):
    run = mk_run(tmp_path)
    write_log(tmp_path, 0, [(0, "start"), (9, "info"), "    plain continuation",
                            "Traceback (most recent call last):", "RuntimeError: x"])
    write_log(tmp_path, 1, [(5, "info"), (8, "Traceback (most recent call last):"),
                            (8, "RuntimeError: y")])
    ev = build_evidence(run, 1, mk_job(), T0 + 50)
    assert ev.first_failing_rank == 1  # rank 0's untimestamped traceback inherits t=9s


def test_excerpt_line_numbers_resolve(tmp_path):
    run = mk_run(tmp_path)
    entries = [(i, f"line {i}") for i in range(60)]
    entries += [(61, "Traceback (most recent call last):"), (61, "KeyError: 'a'")]
    entries += [(62 + i, f"after {i}") for i in range(40)]
    write_log(tmp_path, 0, entries)
    ev = build_evidence(run, 1, mk_job(), T0 + 200)
    path = ev.excerpts[0].file
    all_lines = open(path).read().splitlines()
    for e in ev.excerpts:
        assert all_lines[e.start_line - 1 : e.end_line] == list(e.lines)
    assert ev.excerpts[-1].role == "tail" and len(ev.excerpts[-1].lines) == 20


def test_no_logs_at_all(tmp_path):
    ev = build_evidence(mk_run(tmp_path), 1, mk_job("TIMEOUT"), T0)
    assert ev.excerpts == () and ev.resume_step is None
    assert ev.fingerprint == Fingerprint(root="slurm:TIMEOUT")


# ---- fingerprint


def ex(lines, role="first_failure"):
    return LogExcerpt("f", 1, len(lines), tuple(lines), 0, role)


def test_normalize_masks_volatile_parts():
    a = normalize_message("CUDA error at /scratch/u/run1/ck_20.pt rank 3 step 120 addr 0xdeadbeef")
    b = normalize_message("CUDA error at /scratch/u/run2/ck_40.pt rank 1 step 9 addr 0x1234")
    assert a == b


def test_derive_priority_and_completed():
    job = mk_job(signal=9)
    assert derive([ex([f"{ts(0)} RuntimeError: oops 5"])], job).root == "RuntimeError: oops <n>"
    assert derive([], job).root == "signal:9"
    assert derive([], mk_job("NODE_FAIL")).root == "slurm:NODE_FAIL"
    assert derive([], mk_job("COMPLETED", exit_code=0)).root is None
    assert derive([ex(["RuntimeError: x"], role="cascade")], mk_job("RUNNING")).root is None


def test_derive_oom_and_node_entity():
    job = mk_job(node_list=("gpua012",))
    fpr = derive([ex([f"{ts(0)} CUDA out of memory. Tried to allocate 2.00 GiB on gpua012"])], job)
    assert fpr.root == "OutOfMemoryError: CUDA out of memory"
    assert fpr.entity == "gpua012"
    tb = derive([ex(["Traceback (most recent call last):", '  File "/x/train.py", line 3',
                     "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 20.00 MiB"])], mk_job())
    assert tb.root == "OutOfMemoryError: CUDA out of memory. Tried to allocate <n> MiB"
    assert tb.entity is None  # train.py is not a checkpoint


def test_nonfinite_streak_is_not_capped_and_last_finite_step(tmp_path):
    run = mk_run(tmp_path)
    rows = [pt(5, T0 - 500), pt(10, T0 + 1), pt(20, T0 + 2)]
    rows += [pt(21 + i, T0 + 3 + i * 0.001, loss=None, finite=False) for i in range(120)]
    write_metrics(tmp_path, rows)
    write_log(tmp_path, 0, [(0, "resumed_from_step=0")])
    ev = build_evidence(run, 1, mk_job("RUNNING", phase=JobPhase.RUNNING, exit_code=None), observed_at=T0 + 100)
    assert ev.nonfinite_streak == 120 and len(ev.loss_tail) == 50
    assert ev.last_finite_step == 20 and ev.last_step == 140


def test_streak_ignores_previous_attempt_points(tmp_path):
    run = mk_run(tmp_path)
    old = [pt(250 + i * 10, T0 - 500 + i, loss=None, finite=False) for i in range(8)]
    write_metrics(tmp_path, old + [pt(210, T0 + 5)])
    write_log(tmp_path, 0, [(0, "resumed_from_step=200")])
    ev = build_evidence(run, 2, mk_job("RUNNING", phase=JobPhase.RUNNING, exit_code=None), observed_at=T0 + 100)
    assert ev.nonfinite_streak == 0 and ev.last_finite_step == 210


def test_last_finite_step_none_without_points(tmp_path):
    run = mk_run(tmp_path)
    ev = build_evidence(run, 1, mk_job("RUNNING", phase=JobPhase.RUNNING, exit_code=None), observed_at=T0 + 100)
    assert ev.last_finite_step is None
