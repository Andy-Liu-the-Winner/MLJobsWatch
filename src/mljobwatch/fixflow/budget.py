"""Per-incident budget (WS-D): GPU-hours, LLM tokens, rounds, wall time."""

from __future__ import annotations

from typing import Any, Optional

from .model import IncidentBudget


class BudgetTracker:
    def __init__(self, limits: IncidentBudget, started_at: float, spent: Optional[dict[str, float]] = None):
        """`spent` resumes from FixTicket.cost."""
        raise NotImplementedError

    def charge(self, *, gpu_hours: float = 0.0, llm_tokens: int = 0, rounds: int = 0, usd: float = 0.0) -> None:
        raise NotImplementedError

    def exceeded(self, now: float) -> Optional[str]:
        """The first limit reached, as a human sentence (e.g. "GPU-hours 2.10 >= 2.00"), else None."""
        raise NotImplementedError

    def remaining(self, now: float) -> dict[str, float]:
        raise NotImplementedError

    def to_cost(self, now: float) -> dict[str, float]:
        """For FixTicket.cost: gpu_hours, llm_tokens, rounds, usd, wall_s."""
        raise NotImplementedError

    def repair_limits(self, now: float) -> dict[str, Any]:
        """RepairConfig overrides that keep one harness run inside what is left:
        max_rounds, max_input_tokens, budget_s."""
        raise NotImplementedError
