"""Shared types for tiered fixing. Frozen: change only with a note in the PR (spec, "Components").

Config types (Tier, FixPolicy, CanaryConfig, IncidentBudget) live in mljobwatch.types because
RunConfig holds them; they are re-exported here."""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Any, Optional

from ..types import CanaryConfig, FixPolicy, IncidentBudget, Tier  # noqa: F401 (re-export)


class TicketStatus(str, enum.Enum):
    QUEUED = "queued"
    RUNNING = "running"
    AWAITING_APPROVAL = "awaiting_approval"
    APPROVED = "approved"
    REJECTED = "rejected"
    APPLIED = "applied"
    VERIFIED = "verified"
    ROLLED_BACK = "rolled_back"
    ESCALATED = "escalated"  # budget breach or the repair harness gave up
    FAILED = "failed"  # internal error (bad repo, git failure); details in notes


TERMINAL = frozenset({TicketStatus.REJECTED, TicketStatus.VERIFIED, TicketStatus.ROLLED_BACK,
                      TicketStatus.ESCALATED, TicketStatus.FAILED})

TRANSITIONS: dict[TicketStatus, frozenset[TicketStatus]] = {
    TicketStatus.QUEUED: frozenset({TicketStatus.RUNNING, TicketStatus.REJECTED}),
    TicketStatus.RUNNING: frozenset({TicketStatus.AWAITING_APPROVAL, TicketStatus.APPROVED,
                                     TicketStatus.ESCALATED, TicketStatus.FAILED}),
    TicketStatus.AWAITING_APPROVAL: frozenset({TicketStatus.APPROVED, TicketStatus.REJECTED}),
    TicketStatus.APPROVED: frozenset({TicketStatus.APPLIED, TicketStatus.FAILED}),
    TicketStatus.APPLIED: frozenset({TicketStatus.VERIFIED, TicketStatus.ROLLED_BACK,
                                     TicketStatus.FAILED}),  # FAILED: the revert itself failed
}


@dataclass
class FileEdit:
    """One exact-text edit (same meaning as repair.guard.Edit; old=None creates the file)."""

    path: str  # repo-relative
    new: str
    old: Optional[str] = None
    note: str = ""

    def to_json(self) -> dict[str, Any]:
        return dict(self.__dict__)

    @staticmethod
    def from_json(d: dict[str, Any]) -> "FileEdit":
        return FileEdit(path=d["path"], new=d["new"], old=d.get("old"), note=d.get("note", ""))


@dataclass
class CanaryResult:
    ok: bool
    job_id: Optional[str] = None
    steps_run: int = 0
    finite: bool = True  # every logged loss was finite
    step_time_s: Optional[float] = None  # median step time in the canary
    baseline_step_time_s: Optional[float] = None
    gpu_hours: float = 0.0
    reasons: list[str] = field(default_factory=list)  # why it failed (empty when ok)
    log_tail: str = ""

    def to_json(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass
class FixTicket:
    ticket_id: str  # "<run_id>-<attempt>-<short hash>"; also the branch suffix
    run_id: str
    attempt: int  # the attempt that escalated
    fingerprint_root: Optional[str]
    created_at: float
    status: TicketStatus = TicketStatus.QUEUED
    escalation_path: Optional[str] = None  # the monitor's ESCALATED.md (evidence for the LLM)
    evidence_text: str = ""  # bounded excerpt of logs/diagnosis at escalation time
    diagnosis: str = ""
    tier: Optional[int] = None  # tier of the proposed fix (max over files)
    edits: list[FileEdit] = field(default_factory=list)
    files_changed: list[str] = field(default_factory=list)
    branch: Optional[str] = None
    base_commit: Optional[str] = None
    commit: Optional[str] = None  # fix commit on the branch
    applied_commit: Optional[str] = None  # commit on the main branch after apply (revert target)
    patch_path: Optional[str] = None
    canary: Optional[dict[str, Any]] = None  # CanaryResult.to_json()
    recipe_id: Optional[str] = None  # set when the fix came from a recipe
    cost: dict[str, float] = field(default_factory=dict)  # gpu_hours, llm_tokens, usd, rounds, wall_s
    approved_by: Optional[str] = None  # "auto" or the person's name
    history: list[dict[str, Any]] = field(default_factory=list)  # {"t", "from", "to", "by", "note"}
    notes: list[str] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        d = dict(self.__dict__)
        d["status"] = self.status.value
        d["edits"] = [e.to_json() for e in self.edits]
        return d

    @staticmethod
    def from_json(d: dict[str, Any]) -> "FixTicket":
        d = dict(d)
        d["status"] = TicketStatus(d["status"])
        d["edits"] = [FileEdit.from_json(e) for e in d.get("edits", [])]
        known = FixTicket.__dataclass_fields__
        return FixTicket(**{k: v for k, v in d.items() if k in known})
