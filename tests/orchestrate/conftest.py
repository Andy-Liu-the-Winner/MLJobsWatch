import os

import pytest

from mljobwatch.types import RunConfig, FixKind

import orch_stubs as S


def make_run(run_id="r1", prio=0, **kw):
    # decide on the first pass that sees a change (these tests predate incident grouping)
    kw.setdefault("debounce_s", 0)
    kw.setdefault("decision_window_s", 0)
    return RunConfig(
        run_id=run_id, sbatch_script="/x/train.sbatch", run_dir="/x", metrics_path="/x/m.jsonl",
        manifest_path="/x/c.json", log_glob="/x/{job_id}.log", team_priority=prio,
        allowed_fixes=tuple(FixKind), batch_size=64, max_walltime_s=86400, max_mem_gb=64, **kw,
    )


@pytest.fixture
def sd(tmp_path):
    return str(tmp_path / "state")


@pytest.fixture
def world():
    return S.World()


@pytest.fixture
def deps(world):
    return S.make_deps(world)
