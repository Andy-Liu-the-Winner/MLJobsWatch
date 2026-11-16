import json

from mljobwatch.readers import find_logs, rank_of, read_manifest, read_metrics
from mljobwatch.types import BudgetLimits, RunConfig


def mk_run(tmp_path, glob="logs/{job_id}.rank*.log"):
    return RunConfig(run_id="r", sbatch_script="s", run_dir=str(tmp_path),
                     metrics_path=str(tmp_path / "metrics.jsonl"),
                     manifest_path=str(tmp_path / "checkpoints.json"),
                     log_glob=str(tmp_path / glob))


def test_metrics_missing_and_torn(tmp_path):
    p = tmp_path / "m.jsonl"
    assert read_metrics(str(p)) == []
    lines = [json.dumps({"step": i, "loss": 1.0 / (i + 1), "finite": True,
                         "wall_time": 100.0 + i, "gpu_util": 0.5}) for i in range(5)]
    lines.insert(2, "{not json")
    p.write_text("\n".join(lines) + '\n{"step": 5, "lo')  # torn last line
    pts = read_metrics(str(p))
    assert [x.step for x in pts] == [0, 1, 2, 3, 4]
    assert pts[0].wall_time == 100.0 and pts[0].finite


def test_metrics_null_loss_and_tail(tmp_path):
    p = tmp_path / "m.jsonl"
    rows = [{"step": i, "loss": 1.0, "finite": True, "wall_time": float(i), "gpu_util": None}
            for i in range(1000)]
    rows.append({"step": 1000, "loss": None, "finite": False, "wall_time": 1000.0, "gpu_util": None})
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    pts = read_metrics(str(p), tail=200)
    assert len(pts) == 200 and pts[0].step == 801 and pts[-1].step == 1000
    assert pts[-1].loss is None and pts[-1].finite is False


def test_manifest_filters_missing_and_empty(tmp_path):
    (tmp_path / "a.pt").write_bytes(b"x")
    (tmp_path / "empty.pt").write_bytes(b"")
    m = {"checkpoints": [{"step": 30, "path": str(tmp_path / "gone.pt")},
                         {"step": 20, "path": str(tmp_path / "empty.pt")},
                         {"step": 10, "path": str(tmp_path / "a.pt")}]}
    (tmp_path / "c.json").write_text(json.dumps(m))
    cks = read_manifest(str(tmp_path / "c.json"))
    assert [c.step for c in cks] == [10]
    assert read_manifest(str(tmp_path / "nope.json")) == []
    (tmp_path / "bad.json").write_text('{"checkpoints": [')
    assert read_manifest(str(tmp_path / "bad.json")) == []


def test_manifest_newest_first(tmp_path):
    for n in (10, 20):
        (tmp_path / f"{n}.pt").write_bytes(b"x")
    m = {"checkpoints": [{"step": 10, "path": str(tmp_path / "10.pt")},
                         {"step": 20, "path": str(tmp_path / "20.pt")}]}
    (tmp_path / "c.json").write_text(json.dumps(m))
    assert [c.step for c in read_manifest(str(tmp_path / "c.json"))] == [20, 10]


def test_find_logs_and_rank_of(tmp_path):
    (tmp_path / "logs").mkdir()
    for name in ("55.rank1.log", "55.rank0.log", "55.rank10.log", "56.rank0.log"):
        (tmp_path / "logs" / name).write_text("x\n")
    found = find_logs(mk_run(tmp_path), "55")
    assert [rank_of(f) for f in found] == [0, 1, 10]
    assert rank_of("/a/b/local.rank3.log") == 3
    assert rank_of("/a/b/other.log") is None
    assert find_logs(mk_run(tmp_path), "99") == []
