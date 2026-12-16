"""Per-incident budget (WS-D): GPU-hours, LLM tokens, rounds, wall time.

Spending is charged as it happens; wall time is always measured from the ticket's start
(`started_at`), so a tracker rebuilt from FixTicket.cost resumes with the same clock.
A limit counts as reached when what was spent is >= the limit.
"""

from __future__ import annotations

from typing import Any, Optional

from .model import IncidentBudget

# Margin left out of the wall time handed to one repair-harness run, so the worker still has
# time to record the outcome and escalate before the incident's wall budget runs out.
WALL_MARGIN_S = 60.0


class BudgetTracker:
    def __init__(self, limits: IncidentBudget, started_at: float, spent: Optional[dict[str, float]] = None):
        """`spent` resumes from FixTicket.cost. Its wall_s (if any) is ignored: wall time is
        recomputed from `started_at`."""
        self.limits = limits
        self.started_at = float(started_at)
        spent = spent or {}
        self._gpu_hours = float(spent.get("gpu_hours", 0.0) or 0.0)
        self._llm_tokens = int(spent.get("llm_tokens", 0) or 0)
        self._rounds = int(spent.get("rounds", 0) or 0)
        self._usd = float(spent.get("usd", 0.0) or 0.0)

    def charge(self, *, gpu_hours: float = 0.0, llm_tokens: int = 0, rounds: int = 0, usd: float = 0.0) -> None:
        if min(gpu_hours, llm_tokens, rounds, usd) < 0:
            raise ValueError("budget charges cannot be negative")
        self._gpu_hours += float(gpu_hours)
        self._llm_tokens += int(llm_tokens)
        self._rounds += int(rounds)
        self._usd += float(usd)

    def wall_s(self, now: float) -> float:
        """Seconds since started_at (0 if `now` is earlier)."""
        return max(0.0, float(now) - self.started_at)

    def exceeded(self, now: float) -> Optional[str]:
        """The first limit reached, as a human sentence (e.g. "GPU-hours 2.10 >= 2.00"), else None.

        Checked in the order gpu_hours, llm_tokens, rounds, wall_s."""
        lim = self.limits
        if self._gpu_hours >= lim.gpu_hours:
            return f"GPU-hours {self._gpu_hours:.2f} >= {lim.gpu_hours:.2f}"
        if self._llm_tokens >= lim.llm_tokens:
            return f"LLM tokens {self._llm_tokens:,} >= {lim.llm_tokens:,}"
        if self._rounds >= lim.rounds:
            return f"rounds {self._rounds} >= {lim.rounds}"
        wall = self.wall_s(now)
        if wall >= lim.wall_s:
            return f"wall time {wall:.0f}s >= {lim.wall_s:.0f}s"
        return None

    def remaining(self, now: float) -> dict[str, float]:
        """What is left of each limit, floored at 0: gpu_hours, llm_tokens, rounds, wall_s."""
        lim = self.limits
        return {
            "gpu_hours": max(0.0, lim.gpu_hours - self._gpu_hours),
            "llm_tokens": max(0, int(lim.llm_tokens) - self._llm_tokens),
            "rounds": max(0, int(lim.rounds) - self._rounds),
            "wall_s": max(0.0, lim.wall_s - self.wall_s(now)),
        }

    def to_cost(self, now: float) -> dict[str, float]:
        """For FixTicket.cost: gpu_hours, llm_tokens, rounds, usd, wall_s."""
        return {
            "gpu_hours": self._gpu_hours,
            "llm_tokens": self._llm_tokens,
            "rounds": self._rounds,
            "usd": self._usd,
            "wall_s": self.wall_s(now),
        }

    def repair_limits(self, now: float) -> dict[str, Any]:
        """RepairConfig overrides that keep one harness run inside what is left:
        max_rounds, max_input_tokens, budget_s (remaining wall time minus a 60 s margin)."""
        rem = self.remaining(now)
        return {
            "max_rounds": int(rem["rounds"]),
            "max_input_tokens": int(rem["llm_tokens"]),
            "budget_s": max(0.0, float(rem["wall_s"]) - WALL_MARGIN_S),
        }
