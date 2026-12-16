import os

import pytest

from mljobwatch.config import ConfigError, load_run
from mljobwatch.types import CanaryConfig, IncidentBudget, Tier

BASE = "run_id: r1\nsbatch_script: s.sh\nrun_dir: .\nmetrics_path: m\nmanifest_path: c\nlog_glob: l\n"

SPEC_EXAMPLE = """
fix:
  repo_root: repo
  max_tier: 2
  max_auto_tier: 1
  config_file: configs/train.yaml
  frozen_keys: [model.name, data.path]
  bounds: {lr: [1.0e-6, 1.0e-2], batch_size: [1, 512], warmup: [null, 100]}
  frozen_files: [data/, eval/]
  canary: {steps: 20, extra_args: ["--partition=debug"], timeout_s: 900, max_slowdown_pct: 50}
  budget: {gpu_hours: 2.0, llm_tokens: 2000000, rounds: 3, wall_s: 3600}
  recipes_dir: state/recipes
"""


def write(tmp_path, extra: str) -> str:
    p = tmp_path / "run.yaml"
    p.write_text(BASE + extra)
    return str(p)


def test_no_fix_section_is_none(tmp_path):
    assert load_run(write(tmp_path, "")).fix is None


def test_spec_example_parses(tmp_path):
    run = load_run(write(tmp_path, SPEC_EXAMPLE))
    fx = run.fix
    assert fx.repo_root == os.path.join(str(tmp_path), "repo")
    assert fx.max_tier is Tier.CODE and fx.max_auto_tier is Tier.CONFIG
    assert fx.config_file == "configs/train.yaml"
    assert fx.frozen_keys == ("model.name", "data.path") and fx.frozen_files == ("data/", "eval/")
    assert fx.bounds == {"lr": (1e-6, 1e-2), "batch_size": (1.0, 512.0), "warmup": (None, 100.0)}
    assert fx.canary == CanaryConfig(steps=20, extra_args=("--partition=debug",), timeout_s=900, max_slowdown_pct=50)
    assert fx.budget == IncidentBudget(gpu_hours=2.0, llm_tokens=2_000_000, rounds=3, wall_s=3600.0)
    assert fx.recipes_dir == os.path.join(str(tmp_path), "state", "recipes")


def test_minimal_fix_defaults(tmp_path):
    fx = load_run(write(tmp_path, "fix: {repo_root: /abs/repo}\n")).fix
    assert fx.repo_root == "/abs/repo" and fx.max_tier is Tier.CODE and fx.max_auto_tier is Tier.CONFIG
    assert fx.canary == CanaryConfig() and fx.budget == IncidentBudget() and fx.recipes_dir is None


def test_max_auto_tier_defaults_below_max_tier(tmp_path):
    fx = load_run(write(tmp_path, "fix: {repo_root: r, max_tier: 0}\n")).fix
    assert fx.max_tier is Tier.INFRA and fx.max_auto_tier is Tier.INFRA


@pytest.mark.parametrize("fix,field", [
    ("fix: {max_tier: 1}", "fix.repo_root"),
    ("fix: [a]", "fix must be a mapping"),
    ("fix: {repo_root: r, max_tier: 3}", "fix.max_tier"),
    ("fix: {repo_root: r, max_tier: -1}", "fix.max_tier"),
    ("fix: {repo_root: r, max_tier: true}", "fix.max_tier"),
    ("fix: {repo_root: r, max_auto_tier: 2}", "fix.max_auto_tier"),
    ("fix: {repo_root: r, max_tier: 0, max_auto_tier: 1}", "fix.max_auto_tier (1) must be <= fix.max_tier (0)"),
    ("fix: {repo_root: r, bounds: {lr: 3}}", "fix.bounds.lr"),
    ("fix: {repo_root: r, bounds: {lr: [1]}}", "fix.bounds.lr"),
    ("fix: {repo_root: r, bounds: {lr: [a, 1]}}", "fix.bounds.lr"),
    ("fix: {repo_root: r, bounds: {lr: [2, 1]}}", "lo > hi"),
    ("fix: {repo_root: r, bounds: [1, 2]}", "fix.bounds"),
    ("fix: {repo_root: r, frozen_keys: model.name}", "fix.frozen_keys"),
    ("fix: {repo_root: r, frozen_files: [1, 2]}", "fix.frozen_files"),
    ("fix: {repo_root: r, canary: {steps: 0}}", "fix.canary.steps"),
    ("fix: {repo_root: r, canary: {steps: 2.5}}", "fix.canary.steps"),
    ("fix: {repo_root: r, canary: {stepz: 3}}", "unknown key(s) in fix.canary: stepz"),
    ("fix: {repo_root: r, canary: {extra_args: --x}}", "fix.canary.extra_args"),
    ("fix: {repo_root: r, budget: {gpu_hours: -1}}", "fix.budget.gpu_hours"),
    ("fix: {repo_root: r, budget: {usd: 3}}", "unknown key(s) in fix.budget: usd"),
    ("fix: {repo_root: r, budget: 5}", "fix.budget must be a mapping"),
    ("fix: {repo_root: r, config_file: ../x.yaml}", "fix.config_file"),
    ("fix: {repo_root: r, config_file: /etc/x.yaml}", "fix.config_file"),
    ("fix: {repo_root: r, colour: red}", "unknown key(s) in fix: colour"),
])
def test_fix_errors_name_file_and_field(tmp_path, fix, field):
    path = write(tmp_path, fix + "\n")
    with pytest.raises(ConfigError) as ei:
        load_run(path)
    msg = str(ei.value)
    assert msg.startswith(path) and field in msg


def test_budget_ints_and_floats(tmp_path):
    fx = load_run(write(tmp_path, "fix: {repo_root: r, budget: {gpu_hours: 1, wall_s: 60}}\n")).fix
    assert fx.budget.gpu_hours == 1.0 and isinstance(fx.budget.gpu_hours, float) and fx.budget.wall_s == 60.0
