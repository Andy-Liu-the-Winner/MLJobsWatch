"""Tier classification and limits (WS-B). See docs/fix_tiers_spec.md, "Tiers"."""

from __future__ import annotations

import posixpath
from typing import Any, Iterable, Optional

import yaml

from .model import FileEdit, FixPolicy, Tier

_MISSING = object()


def _norm(path: str) -> str:
    p = posixpath.normpath(str(path).replace("\\", "/"))
    return p[2:] if p.startswith("./") else p


def classify(path: str, policy: FixPolicy) -> Tier:
    """Tier of a change to one repo-relative path: CONFIG for policy.config_file, else CODE."""
    if policy.config_file and _norm(path) == _norm(policy.config_file):
        return Tier.CONFIG
    return Tier.CODE


def classify_edits(edits: Iterable[FileEdit], policy: FixPolicy) -> Tier:
    """Highest tier among the edits' paths (INFRA when there are no edits)."""
    return max((classify(e.path, policy) for e in edits), default=Tier.INFRA)


def _frozen_file(path: str, prefixes: Iterable[str]) -> Optional[str]:
    p = _norm(path)
    for pre in prefixes:
        q = _norm(pre)
        if p == q or p.startswith(q.rstrip("/") + "/"):
            return pre
    return None


def _apply(text: Optional[str], edits: list[FileEdit]) -> Optional[str]:
    """Apply exact-text edits to one file's text; None when an edit does not apply."""
    for e in edits:
        if e.old is None:
            text = e.new
        elif text is None or text.count(e.old) != 1:
            return None
        else:
            text = text.replace(e.old, e.new, 1)
    return text


def check_limits(edits: Iterable[FileEdit], policy: FixPolicy,
                 current: Optional[dict[str, Optional[str]]] = None) -> list[str]:
    """Reasons the edits are not allowed (empty = allowed): above max_tier, a frozen file prefix,
    a path outside the repo, too many changed bytes, and (when `current`, repo-relative path ->
    current text, holds the config file) a frozen key changed or a bound broken in config_file
    (see `check_config`)."""
    edits = list(edits)
    reasons: list[str] = []
    tier = classify_edits(edits, policy)
    if tier > policy.max_tier:
        reasons.append(f"tier {int(tier)} ({tier.name.lower()}) is above fix.max_tier {int(policy.max_tier)}")
    for e in edits:
        p = _norm(e.path)
        if p.startswith("/") or p == ".." or p.startswith("../"):
            reasons.append(f"{e.path}: path is outside the repository")
            continue
        pre = _frozen_file(p, policy.frozen_files)
        if pre is not None:
            reasons.append(f"{e.path}: frozen file (fix.frozen_files {pre!r})")
    changed = sum(len(e.new.encode()) + len((e.old or "").encode()) for e in edits)
    if changed > policy.max_changed_bytes:
        reasons.append(f"edits change {changed} bytes, above fix.max_changed_bytes {policy.max_changed_bytes}")
    if policy.config_file and current is not None:
        cfg = _norm(policy.config_file)
        mine = [e for e in edits if _norm(e.path) == cfg]
        if mine:
            old = current.get(policy.config_file, current.get(cfg))
            new = _apply(old, mine)
            if new is None:
                reasons.append(f"{policy.config_file}: edits do not apply to the current text")
            else:
                reasons += check_config(policy, old or "", new)
    return reasons


def _get(data: Any, dotted: str) -> Any:
    cur = data
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return _MISSING
        cur = cur[part]
    return cur


def check_config(policy: FixPolicy, old_text: str, new_text: str) -> list[str]:
    """Frozen keys and bounds for the config file (dotted keys into nested YAML)."""
    name = policy.config_file or "config"
    try:
        old = yaml.safe_load(old_text) if old_text.strip() else {}
    except yaml.YAMLError as e:
        old = _MISSING
        old_err = str(e).splitlines()[0] if str(e) else "parse error"
    try:
        new = yaml.safe_load(new_text) if new_text.strip() else {}
    except yaml.YAMLError as e:
        return [f"{name}: new text is not valid YAML ({str(e).splitlines()[0] if str(e) else 'parse error'})"]
    reasons: list[str] = []
    if old is _MISSING:
        if policy.frozen_keys:
            reasons.append(f"{name}: current text is not valid YAML ({old_err}); cannot check frozen keys")
        old = {}
    for key in policy.frozen_keys:
        a, b = _get(old, key), _get(new, key)
        if a != b:
            show = lambda v: "(absent)" if v is _MISSING else repr(v)  # noqa: E731
            reasons.append(f"{name}: frozen key {key} changed from {show(a)} to {show(b)}")
    for key, (lo, hi) in sorted(policy.bounds.items()):
        v = _get(new, key)
        if v is _MISSING or v is None:
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            reasons.append(f"{name}: {key} = {v!r} is not a number (bounded by fix.bounds)")
            continue
        if v != v or (lo is not None and v < lo) or (hi is not None and v > hi):
            lo_s = "-inf" if lo is None else f"{lo:g}"
            hi_s = "inf" if hi is None else f"{hi:g}"
            reasons.append(f"{name}: {key} = {v!r} is outside bounds [{lo_s}, {hi_s}]")
    return reasons


def auto_applicable(tier: Tier, policy: FixPolicy) -> bool:
    """True only when tier <= policy.max_auto_tier and tier <= Tier.CONFIG (CODE is never automatic)."""
    return int(tier) <= int(policy.max_auto_tier) and int(tier) <= int(Tier.CONFIG)


def eligible(failure_domain: Any, fingerprint_root: Optional[str], policy: Optional[FixPolicy]) -> bool:
    """Should an escalation open a ticket? Needs a policy and failure_domain == "workload"
    (infrastructure problems stay with the tier-0 menu and people)."""
    if policy is None:
        return False
    fd = getattr(failure_domain, "value", failure_domain)
    return str(fd) == "workload"
