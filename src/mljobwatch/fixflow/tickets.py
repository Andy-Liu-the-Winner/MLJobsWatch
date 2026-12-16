"""Ticket store (WS-B): one JSON file per ticket under <state_dir>/fixes/, written atomically."""

from __future__ import annotations

from typing import Optional

from .model import FixTicket, TicketStatus


class TransitionError(ValueError):
    pass


def tickets_dir(state_dir: str) -> str:
    raise NotImplementedError


def save(state_dir: str, t: FixTicket) -> str:
    raise NotImplementedError


def load(state_dir: str, ticket_id: str) -> FixTicket:
    raise NotImplementedError


def list_tickets(state_dir: str, run_id: Optional[str] = None,
                 status: Optional[TicketStatus] = None) -> list[FixTicket]:
    raise NotImplementedError


def open_for_run(state_dir: str, run_id: str) -> Optional[FixTicket]:
    """The run's non-terminal ticket, if any (at most one at a time)."""
    raise NotImplementedError


def transition(t: FixTicket, to: TicketStatus, now: float, by: str = "harness", note: str = "") -> FixTicket:
    """Check model.TRANSITIONS (raise TransitionError), set status, append to history. No I/O."""
    raise NotImplementedError
