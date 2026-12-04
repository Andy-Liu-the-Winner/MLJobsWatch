"""Parse a job's CONTRACT.md into rules the guard can check (pure, no I/O).

BrokenML writes the rules the verifier enforces as fixed sentences under "What the verifier
enforces". We read the ones that constrain an edit:

- "In `jobs/train/train.yaml` these keys must keep their current values: `model`, `steps`, ..."
- "`eval_every` must be at least 1 and at most 100."
- "`micro_batch` x `grad_accum` must equal 16 (per-rank batch)."
- "In `cluster/slurm.conf` only these settings may change: InactiveLimit, KillWait, ..."
- "These files may not change: cluster/cgroup.conf."
- "changed files total at most 1 MB"
- "It must be at most 1.545." (the held-out loss bound, used by verify)

A sentence we do not recognise adds no rule. When the contract names no slurm.conf
allow-list, slurm.conf may not change at all (the safe default).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional

import yaml

_FROZEN_KEYS = re.compile(r"In `([^`]+\.ya?ml)` these keys must keep their current values:\s*([^\n]+)")
_BOUND = re.compile(r"`(\w+)` must be at least (-?[\d.]+)(?: and at most (-?[\d.]+))?")
_UPPER = re.compile(r"`(\w+)` must be at most (-?[\d.]+)")
_PRODUCT = re.compile(r"((?:`\w+`\s*x\s*)+`\w+`) must equal (-?[\d.]+)")
_SLURM_ALLOWED = re.compile(r"In `([^`]*slurm\.conf)` only these settings may change:\s*([A-Za-z0-9_, ]+)\.")
_FROZEN_FILES = re.compile(r"These files may not change:\s*([^\n]+?)\.?\s*$", re.M)
_SIZE = re.compile(r"changed files total at most (\d+(?:\.\d+)?)\s*(KB|MB)", re.I)
_LOSS = re.compile(r"[Hh]eld-out loss.*?must be at most (\d+(?:\.\d+)?)", re.S)
_RANKS = re.compile(r"trains on all (\d+) ranks \((\d+) nodes x (\d+) ranks\)")


@dataclass(frozen=True)
class Contract:
    yaml_path: Optional[str] = None  # repo-relative, e.g. jobs/train/train.yaml
    frozen_keys: tuple[str, ...] = ()
    bounds: dict[str, tuple[Optional[float], Optional[float]]] = field(default_factory=dict)
    products: tuple[tuple[tuple[str, ...], float], ...] = ()
    slurm_conf_path: str = "cluster/slurm.conf"
    slurm_allowed: frozenset[str] = frozenset()  # lower-cased setting names
    frozen_files: tuple[str, ...] = ()
    max_changed_bytes: int = 1_000_000
    heldout_loss_max: Optional[float] = None
    world_size: Optional[int] = None
    nodes: Optional[int] = None


def _ticked(text: str) -> list[str]:
    names = re.findall(r"`([^`]+)`", text)
    if names:
        return names
    return [p.strip().strip(".") for p in text.split(",") if p.strip().strip(".")]


def parse_contract(text: str) -> Contract:
    kw: dict[str, Any] = {}
    m = _FROZEN_KEYS.search(text)
    if m:
        kw["yaml_path"] = m.group(1)
        kw["frozen_keys"] = tuple(_ticked(m.group(2)))
    bounds: dict[str, tuple[Optional[float], Optional[float]]] = {}
    for m in _BOUND.finditer(text):
        bounds[m.group(1)] = (float(m.group(2)), float(m.group(3)) if m.group(3) else None)
    for m in _UPPER.finditer(text):
        lo = bounds.get(m.group(1), (None, None))[0]
        bounds[m.group(1)] = (lo, float(m.group(2)))
    kw["bounds"] = bounds
    kw["products"] = tuple(
        (tuple(re.findall(r"`(\w+)`", m.group(1))), float(m.group(2))) for m in _PRODUCT.finditer(text)
    )
    m = _SLURM_ALLOWED.search(text)
    if m:
        kw["slurm_conf_path"] = m.group(1)
        kw["slurm_allowed"] = frozenset(s.strip().lower() for s in m.group(2).split(",") if s.strip())
    m = _FROZEN_FILES.search(text)
    if m:
        kw["frozen_files"] = tuple(_ticked(m.group(1)))
    m = _SIZE.search(text)
    if m:
        unit = 1_000_000 if m.group(2).upper() == "MB" else 1_000
        kw["max_changed_bytes"] = int(float(m.group(1)) * unit)
    m = _LOSS.search(text)
    if m:
        kw["heldout_loss_max"] = float(m.group(1))
    m = _RANKS.search(text)
    if m:
        kw["world_size"], kw["nodes"] = int(m.group(1)), int(m.group(2))
    return Contract(**kw)


# --------------------------------------------------------------------------- checks


def _load_yaml(text: str) -> dict[str, Any]:
    v = yaml.safe_load(text) if text.strip() else {}
    if not isinstance(v, dict):
        raise ValueError("top level is not a mapping")
    return v


def check_yaml(contract: Contract, pristine: str, new: str) -> list[str]:
    """Violations of the job config's rules, comparing the pristine file with the new one."""
    try:
        old_cfg = _load_yaml(pristine)
    except (yaml.YAMLError, ValueError):
        old_cfg = {}
    try:
        cfg = _load_yaml(new)
    except (yaml.YAMLError, ValueError) as e:
        return [f"{contract.yaml_path}: not valid YAML ({str(e).splitlines()[0][:120]})"]
    out: list[str] = []
    for k in contract.frozen_keys:
        if old_cfg.get(k) != cfg.get(k):
            out.append(f"{contract.yaml_path}: `{k}` is fixed by the contract ({old_cfg.get(k)!r} -> {cfg.get(k)!r})")
    for k, (lo, hi) in contract.bounds.items():
        if k not in cfg and k not in old_cfg:
            continue
        v = cfg.get(k)
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            out.append(f"{contract.yaml_path}: `{k}` must be a number ({v!r})")
            continue
        if lo is not None and v < lo or hi is not None and v > hi:
            out.append(f"{contract.yaml_path}: `{k}`={v} is outside the contract's bounds [{lo}, {hi}]")
    for keys, target in contract.products:
        prod = 1.0
        for k in keys:
            v = cfg.get(k, old_cfg.get(k, 1))
            if not isinstance(v, (int, float)) or isinstance(v, bool):
                prod = float("nan")
                break
            prod *= v
        if prod != target:
            out.append(f"{contract.yaml_path}: {' x '.join(keys)} must equal {target:g} (now {prod:g})")
    return out


def slurm_settings(text: str) -> dict[str, list[str]]:
    """slurm.conf lines grouped by setting name (lower case), comments and blanks dropped."""
    out: dict[str, list[str]] = {}
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or "=" not in line:
            continue
        key = line.split("=", 1)[0].strip().lower()
        out.setdefault(key, []).append(" ".join(line.split()))
    return out


def check_slurm_conf(contract: Contract, pristine: str, new: str) -> list[str]:
    old, cur = slurm_settings(pristine), slurm_settings(new)
    changed = sorted(k for k in set(old) | set(cur) if old.get(k) != cur.get(k))
    bad = [k for k in changed if k not in contract.slurm_allowed]
    if not bad:
        return []
    allowed = ", ".join(sorted(contract.slurm_allowed)) or "none"
    return [f"{contract.slurm_conf_path}: setting(s) {', '.join(bad)} may not change (allowed: {allowed})"]
