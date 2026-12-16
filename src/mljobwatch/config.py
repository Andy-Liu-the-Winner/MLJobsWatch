"""Load and validate run.yaml into a RunConfig."""

from __future__ import annotations

import os
import re
from typing import Any

import yaml

from .types import BudgetLimits, CanaryConfig, FixKind, FixPolicy, IncidentBudget, RunConfig, Tier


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
_KNOWN = set(_REQUIRED) | set(_INT_FIELDS) | set(_BOOL_FIELDS) | {"allowed_fixes", "budgets", "heartbeat_glob", "fix"}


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
    if data.get("fix") is not None:
        kwargs["fix"] = _parse_fix(path, base, data["fix"])
    return RunConfig(**kwargs)


# --------------------------------------------------------------------------- fix: (tiered fixing)

_FIX_KEYS = {"repo_root", "max_tier", "max_auto_tier", "config_file", "frozen_keys", "bounds", "frozen_files",
             "canary", "budget", "recipes_dir", "max_changed_bytes", "branch_prefix"}
# sub-key -> integer only
_CANARY_KEYS = {"steps": True, "timeout_s": True, "max_slowdown_pct": True}
_BUDGET_KEYS = {"gpu_hours": False, "llm_tokens": True, "rounds": True, "wall_s": False}


def _num(path: str, name: str, value: Any, integer: bool) -> Any:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or (integer and not isinstance(value, int)):
        kind = "an integer" if integer else "a number"
        raise ConfigError(f"{path}: {name} must be {kind}, got {value!r}")
    if value != value or value in (float("inf"), float("-inf")):
        raise ConfigError(f"{path}: {name} must be finite, got {value!r}")
    return value


def _positive(path: str, name: str, value: Any, integer: bool) -> Any:
    v = _num(path, name, value, integer)
    if v <= 0:
        raise ConfigError(f"{path}: {name} must be > 0, got {v}")
    return v


def _str_list(path: str, name: str, value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or not all(isinstance(x, str) and x.strip() for x in value):
        raise ConfigError(f"{path}: {name} must be a list of non-empty strings, got {value!r}")
    return tuple(value)


def _tier(path: str, name: str, value: Any, hi: int) -> Tier:
    v = _num(path, name, value, True)
    if not 0 <= v <= hi:
        raise ConfigError(f"{path}: {name} must be between 0 and {hi}, got {v}")
    return Tier(v)


def _sub(path: str, name: str, value: Any, keys: dict[str, bool], extra: frozenset = frozenset()) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigError(f"{path}: {name} must be a mapping")
    bad = sorted(str(k) for k in set(value) - set(keys) - set(extra))
    if bad:
        raise ConfigError(f"{path}: unknown key(s) in {name}: {', '.join(bad)} "
                          f"(valid: {', '.join(sorted(set(keys) | set(extra)))})")
    return {k: _positive(path, f"{name}.{k}", v, keys[k]) for k, v in value.items() if k in keys}


def _repo_rel(path: str, name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{path}: {name} must be a non-empty string")
    norm = os.path.normpath(value)
    if os.path.isabs(value) or norm == ".." or norm.startswith(".." + os.sep):
        raise ConfigError(f"{path}: {name} must be a path inside fix.repo_root, got {value!r}")
    return norm


def _parse_fix(path: str, base: str, fx: Any) -> FixPolicy:
    """The optional `fix:` mapping (docs/fix_tiers_spec.md). Relative repo_root and recipes_dir
    resolve against the yaml file's directory; config_file is repo-relative."""
    if not isinstance(fx, dict):
        raise ConfigError(f"{path}: fix must be a mapping")
    bad = sorted(str(k) for k in set(fx) - _FIX_KEYS)
    if bad:
        raise ConfigError(f"{path}: unknown key(s) in fix: {', '.join(bad)}")
    root = fx.get("repo_root")
    if not isinstance(root, str) or not root.strip():
        raise ConfigError(f"{path}: fix.repo_root is required (path to a git repository)")
    kw: dict[str, Any] = {"repo_root": os.path.normpath(os.path.join(base, root))}
    max_tier = _tier(path, "fix.max_tier", fx["max_tier"], 2) if fx.get("max_tier") is not None else Tier.CODE
    kw["max_tier"] = max_tier
    if fx.get("max_auto_tier") is not None:
        auto = _tier(path, "fix.max_auto_tier", fx["max_auto_tier"], 1)
        if auto > max_tier:
            raise ConfigError(f"{path}: fix.max_auto_tier ({int(auto)}) must be <= fix.max_tier ({int(max_tier)})")
    else:
        auto = min(Tier.CONFIG, max_tier)
    kw["max_auto_tier"] = Tier(auto)
    if fx.get("config_file") is not None:
        kw["config_file"] = _repo_rel(path, "fix.config_file", fx["config_file"])
    kw["frozen_keys"] = _str_list(path, "fix.frozen_keys", fx.get("frozen_keys"))
    kw["frozen_files"] = _str_list(path, "fix.frozen_files", fx.get("frozen_files"))
    bounds = fx.get("bounds")
    if bounds is not None:
        if not isinstance(bounds, dict):
            raise ConfigError(f"{path}: fix.bounds must be a mapping of key -> [lo, hi]")
        parsed: dict[str, tuple[Any, Any]] = {}
        for k, v in bounds.items():
            name = f"fix.bounds.{k}"
            if not isinstance(k, str) or not k.strip():
                raise ConfigError(f"{path}: fix.bounds keys must be non-empty strings, got {k!r}")
            if not isinstance(v, list) or len(v) != 2:
                raise ConfigError(f"{path}: {name} must be [lo, hi] (null for no limit), got {v!r}")
            lo, hi = (None if x is None else float(_num(path, name, x, False)) for x in v)
            if lo is not None and hi is not None and lo > hi:
                raise ConfigError(f"{path}: {name} has lo > hi ({lo} > {hi})")
            parsed[k] = (lo, hi)
        kw["bounds"] = parsed
    if fx.get("canary") is not None:
        c = _sub(path, "fix.canary", fx["canary"], _CANARY_KEYS, frozenset({"extra_args"}))
        if "extra_args" in fx["canary"]:
            c["extra_args"] = _str_list(path, "fix.canary.extra_args", fx["canary"]["extra_args"])
        kw["canary"] = CanaryConfig(**c)
    if fx.get("budget") is not None:
        b = _sub(path, "fix.budget", fx["budget"], _BUDGET_KEYS)
        kw["budget"] = IncidentBudget(**{k: (v if _BUDGET_KEYS[k] else float(v)) for k, v in b.items()})
    if fx.get("recipes_dir") is not None:
        rd = fx["recipes_dir"]
        if not isinstance(rd, str) or not rd.strip():
            raise ConfigError(f"{path}: fix.recipes_dir must be a non-empty string")
        kw["recipes_dir"] = os.path.normpath(os.path.join(base, rd))
    if fx.get("max_changed_bytes") is not None:
        kw["max_changed_bytes"] = _positive(path, "fix.max_changed_bytes", fx["max_changed_bytes"], True)
    if fx.get("branch_prefix") is not None:
        bp = fx["branch_prefix"]
        if not isinstance(bp, str) or not bp.strip() or any(ch.isspace() for ch in bp):
            raise ConfigError(f"{path}: fix.branch_prefix must be a non-empty string without spaces")
        kw["branch_prefix"] = bp
    return FixPolicy(**kw)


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
