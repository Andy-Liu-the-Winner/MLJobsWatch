import pytest

from mljobwatch import verify
from mljobwatch.config import ConfigError, load_run, load_runs
from mljobwatch.types import FixKind, MetricPoint
from conftest import make_run

GOOD = """
run_id: demo
sbatch_script: train.sbatch
run_dir: rd
metrics_path: metrics.jsonl
manifest_path: checkpoints.json
log_glob: "logs/{job_id}.rank*.log"
team_priority: 3
allowed_fixes: [exclude_node, halve_batch]
batch_size: 32
budgets: {job_no_progress: 5}
"""


def test_load_run_ok(tmp_path):
    p = tmp_path / "run.yaml"
    p.write_text(GOOD)
    r = load_run(str(p))
    assert r.run_id == "demo" and r.team_priority == 3
    assert r.metrics_path == str(tmp_path / "rd" / "metrics.jsonl")
    assert r.sbatch_script == str(tmp_path / "train.sbatch")
    assert r.allowed_fixes == (FixKind.EXCLUDE_NODE, FixKind.HALVE_BATCH)
    assert r.budgets.job_no_progress == 5 and r.budgets.same_root_no_progress == 2


@pytest.mark.parametrize("edit,msg", [
    (lambda t: t.replace("run_id: demo\n", ""), "missing required"),
    (lambda t: t + "bogus: 1\n", "unknown field"),
    (lambda t: t.replace("exclude_node", "nuke"), "unknown fix"),
    (lambda t: t.replace("batch_size: 32\n", ""), "halve_batch needs batch_size"),
    (lambda t: t.replace("run_id: demo", "run_id: a/b"), "run_id"),
    (lambda t: t.replace("team_priority: 3", "team_priority: high"), "integer"),
    (lambda t: t.replace("job_no_progress", "nope"), "unknown budget"),
])
def test_load_run_errors(tmp_path, edit, msg):
    p = tmp_path / "run.yaml"
    p.write_text(edit(GOOD))
    with pytest.raises(ConfigError, match=msg):
        load_run(str(p))


def test_load_runs_duplicate(tmp_path):
    (tmp_path / "a.yaml").write_text(GOOD)
    (tmp_path / "b.yaml").write_text(GOOD)
    with pytest.raises(ConfigError, match="appears in both"):
        load_runs(str(tmp_path))


def pts(*specs):
    return [MetricPoint(step=s, loss=None if not f else 1.0, wall_time=0.0, finite=f) for s, f in specs]


def test_verify():
    run = make_run(verify_steps=50)
    assert verify.check(run, 100, pts((110, True))) is None
    assert verify.check(run, 100, pts((110, True), (150, True))) is True
    assert verify.check(run, 100, pts((110, True), (150, True)), ended=True) is True
    assert verify.check(run, 100, pts((110, True)), ended=True) is False
    assert verify.check(run, 100, pts((110, False), (160, True))) is False
    assert verify.check(run, 100, pts((90, False), (160, True))) is True  # before resume: ignored
    assert verify.check(run, None, []) is None


def test_verify_must_pass_step():
    run = make_run(verify_steps=50)
    # resumed from 200, failed attempt reached 250: a point at 250 is not enough
    p = pts((210, True), (250, True))
    assert verify.check(run, 200, p) is True  # old rule
    assert verify.check(run, 200, p, must_pass_step=250) is None
    assert verify.check(run, 200, p, must_pass_step=250, ended=True) is False
    assert verify.check(run, 200, pts((210, True), (250, True), (260, True)), must_pass_step=250) is True
    assert verify.check(run, 200, p, must_pass_step=None) is True  # unknown: current rule
    assert verify.check(run, 200, p, must_pass_step=240) is True
    # non-finite still fails regardless
    assert verify.check(run, 200, pts((210, False), (300, True)), must_pass_step=250) is False


def test_mem_gb_is_loaded(tmp_path):
    p = tmp_path / "run.yaml"
    p.write_text(GOOD + "mem_gb: 24\nmax_mem_gb: 96\n")
    r = load_run(str(p))
    assert (r.mem_gb, r.max_mem_gb) == (24, 96)
    p.write_text(GOOD + "mem_gb: 0\n")
    with pytest.raises(ConfigError, match="mem_gb"):
        load_run(str(p))
