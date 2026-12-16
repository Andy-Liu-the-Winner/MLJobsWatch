"""Ticket store (WS-B): one JSON file per ticket under <state_dir>/fixes/, written atomically.

The `fixes/` directory sits next to the per-run state files; `state.list_states` only reads
`<state_dir>/*.json`, so it never mistakes a ticket for run state."""

from __future__ import annotations

import json
import os
import re
import secrets
from typing import Optional

from ..state import atomic_write_text
from .model import TERMINAL, TRANSITIONS, FixTicket, TicketStatus

FIXES_DIR = "fixes"
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class TransitionError(ValueError):
    pass


class TicketError(ValueError):
    """A ticket is missing, unreadable or has a bad id."""


def tickets_dir(state_dir: str) -> str:
    return os.path.join(state_dir, FIXES_DIR)


def new_ticket_id(run_id: str, attempt: int) -> str:
    """`<run_id>-a<attempt>-<6 hex>`; also the fix branch suffix."""
    return f"{run_id}-a{int(attempt)}-{secrets.token_hex(3)}"


def ticket_path(state_dir: str, ticket_id: str) -> str:
    if not _ID.match(ticket_id or ""):
        raise TicketError(f"bad ticket id {ticket_id!r}")
    return os.path.join(tickets_dir(state_dir), f"{ticket_id}.json")


def save(state_dir: str, t: FixTicket) -> str:
    path = ticket_path(state_dir, t.ticket_id)
    atomic_write_text(path, json.dumps(t.to_json(), indent=1, sort_keys=True, allow_nan=False))
    return path


def load(state_dir: str, ticket_id: str) -> FixTicket:
    path = ticket_path(state_dir, ticket_id)
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except FileNotFoundError:
        raise TicketError(f"no ticket {ticket_id!r} in {tickets_dir(state_dir)}") from None
    except (OSError, ValueError) as e:
        raise TicketError(f"{path}: unreadable ticket: {e}") from e
    try:
        t = FixTicket.from_json(data)
    except (KeyError, TypeError, ValueError) as e:
        raise TicketError(f"{path}: not a ticket: {e}") from e
    if t.ticket_id != ticket_id:
        raise TicketError(f"{path}: holds ticket {t.ticket_id!r}, not {ticket_id!r}")
    return t


def list_tickets(state_dir: str, run_id: Optional[str] = None,
                 status: Optional[TicketStatus] = None) -> list[FixTicket]:
    """Tickets, oldest first. Raises TicketError on an unreadable ticket file."""
    try:
        names = sorted(n for n in os.listdir(tickets_dir(state_dir)) if n.endswith(".json"))
    except FileNotFoundError:
        return []
    out = []
    for n in names:
        t = load(state_dir, n[:-5])
        if run_id is not None and t.run_id != run_id:
            continue
        if status is not None and t.status is not TicketStatus(status):
            continue
        out.append(t)
    out.sort(key=lambda t: (t.created_at, t.ticket_id))
    return out


def open_for_run(state_dir: str, run_id: str) -> Optional[FixTicket]:
    """The run's non-terminal ticket, if any (at most one at a time; the newest if the store
    somehow holds more)."""
    live = [t for t in list_tickets(state_dir, run_id=run_id) if t.status not in TERMINAL]
    return live[-1] if live else None


def transition(t: FixTicket, to: TicketStatus, now: float, by: str = "harness", note: str = "") -> FixTicket:
    """Check model.TRANSITIONS (raise TransitionError), set status, append to history. No I/O."""
    to = TicketStatus(to)
    allowed = TRANSITIONS.get(t.status, frozenset())
    if to not in allowed:
        valid = ", ".join(sorted(s.value for s in allowed)) or "none (terminal)"
        raise TransitionError(f"ticket {t.ticket_id}: {t.status.value} -> {to.value} is not allowed "
                              f"(from {t.status.value}: {valid})")
    t.history.append({"t": now, "from": t.status.value, "to": to.value, "by": by, "note": note})
    t.status = to
    return t
