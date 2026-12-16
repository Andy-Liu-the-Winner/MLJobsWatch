"""Process one ticket end to end (integration). See docs/fix_tiers_spec.md, "Flow"."""

from __future__ import annotations

import time
from typing import Any, Callable

from ..slurm import SlurmClient
from ..types import RunConfig
from .model import FixTicket


def process_ticket(
    state_dir: str,
    ticket_id: str,
    run: RunConfig,
    slurm: SlurmClient,
    client: Any,  # LLM client for repair.RepairHarness; None = recipes only (no LLM)
    *,
    clock: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
) -> FixTicket:
    """queued -> running -> awaiting_approval | approved | escalated | failed. Saves the ticket."""
    raise NotImplementedError
