"""Tier classification and limits (WS-B). See docs/fix_tiers_spec.md, "Tiers"."""

from __future__ import annotations

from typing import Iterable, Optional

from .model import FileEdit, FixPolicy, Tier


def classify(path: str, policy: FixPolicy) -> Tier:
    """Tier of a change to one repo-relative path: CONFIG for policy.config_file, else CODE."""
    raise NotImplementedError


def classify_edits(edits: Iterable[FileEdit], policy: FixPolicy) -> Tier:
    """Highest tier among the edits' paths."""
    raise NotImplementedError


def check_limits(edits: Iterable[FileEdit], policy: FixPolicy) -> list[str]:
    """Reasons the edits are not allowed (empty = allowed): above max_tier, a frozen file prefix,
    a frozen key changed or a bound broken in config_file (needs the current text: see
    `check_config`)."""
    raise NotImplementedError


def check_config(policy: FixPolicy, old_text: str, new_text: str) -> list[str]:
    """Frozen keys and bounds for the config file (dotted keys into nested YAML)."""
    raise NotImplementedError


def auto_applicable(tier: Tier, policy: FixPolicy) -> bool:
    """True only when tier <= policy.max_auto_tier and tier <= Tier.CONFIG (CODE is never automatic)."""
    raise NotImplementedError


def eligible(failure_domain: str, fingerprint_root: Optional[str], policy: Optional[FixPolicy]) -> bool:
    """Should an escalation open a ticket? Needs a policy and failure_domain == "workload"
    (infrastructure problems stay with the tier-0 menu and people)."""
    raise NotImplementedError
