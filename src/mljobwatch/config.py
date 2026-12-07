"""Load and validate run.yaml into a RunConfig."""

from __future__ import annotations

import os
import re
from typing import Any

import yaml

from .types import BudgetLimits, FixKind, RunConfig


class ConfigError(ValueError):
    """run.yaml is missing, unreadable, or invalid. The message names the file and field."""


_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_REQUIRED = ("run_id", "sbatch_script", "run_dir", "metrics_path", "manifest_path", "log_glob")
_INT_FIELDS = {
    "team_priority": None,  # any int
    "batch_size": 1,
    "mem_gb": 1,
    "max_walltime_s": 1,
    "max_mem_gb": 1,
    "verify_steps": 1,
    "stall_seconds": 1,
    "nan_steps": 1,
    "gpus": 1,
    "debounce_s": 0,
    "decision_window_s": 0,
    "llm_calls_per_hour": 0,
    "heartbeat_stale_s": 1,
    "disk_min_free_gb": 0,
    "slowdown_pct": 0,
    "slowdown_window": 3,
}
_BOOL_FIELDS = ("process_probe", "py_spy")
_KNOWN = set(_REQUIRED) | set(_INT_FIELDS) | set(_BOOL_FIELDS) | {"allowed_fixes", "budgets", "heartbeat_glob"}


def _int(path: str, name: str, value: Any, minimum: int | None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{path}: {name} must be an integer, got {value!r}")
    if minimum is not None and value < minimum:
        raise ConfigError(f"{path}: {name} must be >= {minimum}, got {value}")
    return value


def load_run(path: str) -> RunConfig:
    """Parse and validate one run.yaml.

    Relative `run_dir` and `sbatch_script` resolve against the yaml file's directory;
    relative `metrics_path`, `manifest_path`, `log_glob` and `heartbeat_glob` resolve against
    `run_dir`.
    """
    path = str(path)
    try:
        with open(path) as fh:
            data = yaml.safe_load(fh)
    except OSError as e:
        raise ConfigError(f"{path}: cannot read: {e}") from e
    except yaml.YAMLError as e:
        raise ConfigError(f"{path}: invalid YAML: {e}") from e
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    missing = [k for k in _REQUIRED if k not in data]
    if missing:
        raise ConfigError(f"{path}: missing required field(s): {', '.join(missing)}")
    unknown = sorted(set(data) - _KNOWN)
    if unknown:
        raise ConfigError(f"{path}: unknown field(s): {', '.join(unknown)}")
    for k in _REQUIRED:
        if not isinstance(data[k], str) or not data[k].strip():
            raise ConfigError(f"{path}: {k} must be a non-empty string")
    if not _RUN_ID.match(data["run_id"]):
        raise ConfigError(
            f"{path}: run_id {data['run_id']!r} must match {_RUN_ID.pattern} (used in file names and sbatch comments)"
        )
    base = os.path.dirname(os.path.abspath(path))
    run_dir = os.path.normpath(os.path.join(base, data["run_dir"]))

    def under_run(p: str) -> str:
        return os.path.normpath(os.path.join(run_dir, p))

    kwargs: dict[str, Any] = {
        "run_id": data["run_id"],
        "sbatch_script": os.path.normpath(os.path.join(base, data["sbatch_script"])),
        "run_dir": run_dir,
        "metrics_path": under_run(data["metrics_path"]),
        "manifest_path": under_run(data["manifest_path"]),
        "log_glob": under_run(data["log_glob"]),
    }
    for name, minimum in _INT_FIELDS.items():
        if data.get(name) is not None:
            kwargs[name] = _int(path, name, data[name], minimum)
    for name in _BOOL_FIELDS:
        if data.get(name) is not None:
            if not isinstance(data[name], bool):
                raise ConfigError(f"{path}: {name} must be true or false, got {data[name]!r}")
            kwargs[name] = data[name]
    hb = data.get("heartbeat_glob")
    if hb is not None:
        if not isinstance(hb, str) or not hb.strip():
            raise ConfigError(f"{path}: heartbeat_glob must be a non-empty string")
        kwargs["heartbeat_glob"] = under_run(hb)
    fixes = data.get("allowed_fixes") or []
    if not isinstance(fixes, list):
        raise ConfigError(f"{path}: allowed_fixes must be a list")
    parsed = []
    for f in fixes:
        try:
            parsed.append(FixKind(f))
        except ValueError:
            valid = ", ".join(k.value for k in FixKind)
            raise ConfigError(f"{path}: unknown fix {f!r} (valid: {valid})") from None
    kwargs["allowed_fixes"] = tuple(dict.fromkeys(parsed))
    if FixKind.HALVE_BATCH in kwargs["allowed_fixes"] and kwargs.get("batch_size") is None:
        raise ConfigError(f"{path}: halve_batch needs batch_size")
    if FixKind.MORE_WALLTIME in kwargs["allowed_fixes"] and kwargs.get("max_walltime_s") is None:
        raise ConfigError(f"{path}: more_walltime needs max_walltime_s")
    if FixKind.MORE_MEMORY in kwargs["allowed_fixes"] and kwargs.get("max_mem_gb") is None:
        raise ConfigError(f"{path}: more_memory needs max_mem_gb")
    budgets = data.get("budgets")
    if budgets is not None:
        if not isinstance(budgets, dict):
            raise ConfigError(f"{path}: budgets must be a mapping")
        valid_b = set(BudgetLimits.__dataclass_fields__)
        bad = sorted(set(budgets) - valid_b)
        if bad:
            raise ConfigError(f"{path}: unknown budget(s): {', '.join(bad)}")
        kwargs["budgets"] = BudgetLimits(**{k: _int(path, f"budgets.{k}", v, 0) for k, v in budgets.items()})
    return RunConfig(**kwargs)


def load_runs(directory: str) -> list[RunConfig]:
    """Load every *.yaml / *.yml in a directory (sorted). Duplicate run_ids are an error."""
    try:
        names = sorted(n for n in os.listdir(directory) if n.endswith((".yaml", ".yml")))
    except OSError as e:
        raise ConfigError(f"{directory}: cannot list: {e}") from e
    runs: list[RunConfig] = []
    seen: dict[str, str] = {}
    for n in names:
        r = load_run(os.path.join(directory, n))
        if r.run_id in seen:
            raise ConfigError(f"{directory}: run_id {r.run_id!r} appears in both {seen[r.run_id]} and {n}")
        seen[r.run_id] = n
        runs.append(r)
    return runs
