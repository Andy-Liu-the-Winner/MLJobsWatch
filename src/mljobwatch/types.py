"""Shared vocabulary for mljobwatch. THE CONTRACT: every module builds against this file.

Rules:
- Everything here is a frozen dataclass or a str-Enum and must stay JSON round-trippable
  through `to_jsonable` / `from_jsonable`.
- This module imports nothing from the rest of the package and does no I/O.
- Do not change a field or signature here without updating PLAN.md and every user.
"""

from __future__ import annotations

import dataclasses
import enum
import types as _pytypes
import typing
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol, runtime_checkable

# --------------------------------------------------------------------------- enums


class Action(str, enum.Enum):
    OBSERVE = "observe"
    RETRY = "retry"
    RETRY_WITH_CHANGE = "retry_with_change"
    CANCEL_AND_RETRY = "cancel_and_retry"
    ESCALATE = "escalate"


class FixKind(str, enum.Enum):
    EXCLUDE_NODE = "exclude_node"  # value: comma-separated node names
    PREVIOUS_CHECKPOINT = "previous_checkpoint"  # value: checkpoint path to resume from
    MORE_WALLTIME = "more_walltime"  # value: seconds, as a string
    MORE_MEMORY = "more_memory"  # value: GB, as a string
    HALVE_BATCH = "halve_batch"  # value: new batch size, as a string


class FailureDomain(str, enum.Enum):
    WORKLOAD = "workload"
    INFRASTRUCTURE = "infrastructure"
    UNKNOWN = "unknown"


class RetryOutlook(str, enum.Enum):
    MAY_RECOVER = "may_recover"
    CANNOT_RECOVER = "cannot_recover"
    UNKNOWN = "unknown"


class EvidenceStatus(str, enum.Enum):
    ESTABLISHED = "established"
    SUPPORTED = "supported"
    HYPOTHESIS = "hypothesis"


class Progress(str, enum.Enum):
    ADVANCED = "advanced"
    SAME = "same"
    REGRESSED = "regressed"
    UNKNOWN = "unknown"


class JobPhase(str, enum.Enum):
    PENDING = "pending"
    RUNNING = "running"
    TERMINAL = "terminal"
    UNKNOWN = "unknown"  # Slurm could not tell us. Never treat as "gone".


class Severity(str, enum.Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


# --------------------------------------------------------------------------- slurm


@dataclass(frozen=True)
class SlurmJobInfo:
    job_id: str
    state: str  # raw Slurm state, upper case, first word only: "FAILED", "TIMEOUT", ...
    phase: JobPhase
    exit_code: Optional[int] = None
    signal: Optional[int] = None
    reason: Optional[str] = None  # pending reason, e.g. "Priority"
    node_list: tuple[str, ...] = ()  # expanded host names
    submit_time: Optional[float] = None  # epoch seconds
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    time_limit_s: Optional[int] = None


class SlurmUnavailable(Exception):
    """Slurm did not answer (timeout, maintenance, controller down)."""


@runtime_checkable
class SlurmClient(Protocol):
    def query(self, job_id: str) -> Optional[SlurmJobInfo]:
        """Current info from squeue, falling back to sacct. None when neither knows the
        job yet. Raises SlurmUnavailable when Slurm cannot be reached."""

    def submit(self, script: str, env: dict[str, str], extra_args: list[str]) -> str:
        """sbatch the script with extra env vars and extra sbatch args. Returns job id."""

    def cancel(self, job_id: str) -> bool:
        """scancel. True if the command was accepted."""

    def find_by_comment(self, comment: str) -> Optional[str]:
        """Job id of the newest job carrying this exact --comment, searching both
        squeue and sacct. None when no such job exists. Raises SlurmUnavailable."""


# --------------------------------------------------------------------------- run config


@dataclass(frozen=True)
class BudgetLimits:
    same_root_no_progress: int = 2
    same_root_entity_no_progress: int = 1
    job_no_progress: int = 3
    unknown_progress: int = 3


@dataclass(frozen=True)
class RunConfig:
    """One registered run, loaded from run.yaml."""

    run_id: str
    sbatch_script: str
    run_dir: str
    metrics_path: str  # metrics JSONL
    manifest_path: str  # checkpoint manifest JSON
    log_glob: str  # may contain "{job_id}"; matches per-rank stdout/stderr files
    team_priority: int = 0
    allowed_fixes: tuple[FixKind, ...] = ()
    batch_size: Optional[int] = None  # current batch size, needed for HALVE_BATCH
    mem_gb: Optional[int] = None  # memory the sbatch script requests, base for MORE_MEMORY
    max_walltime_s: Optional[int] = None  # cap for MORE_WALLTIME
    max_mem_gb: Optional[int] = None  # cap for MORE_MEMORY
    verify_steps: int = 50  # V: steps past the resume step to call a recovery verified
    stall_seconds: int = 900
    nan_steps: int = 3  # consecutive non-finite logged steps before it counts
    budgets: BudgetLimits = field(default_factory=BudgetLimits)


# --------------------------------------------------------------------------- evidence


@dataclass(frozen=True)
class MetricPoint:
    step: int
    loss: Optional[float]  # None when the logged value was NaN/inf (JSON has no NaN)
    wall_time: float  # epoch seconds
    finite: bool = True


@dataclass(frozen=True)
class Checkpoint:
    step: int
    path: str


@dataclass(frozen=True)
class Citation:
    file: str
    line: int  # 1-based


@dataclass(frozen=True)
class LogExcerpt:
    file: str
    start_line: int  # 1-based, inclusive
    end_line: int  # inclusive
    lines: tuple[str, ...]
    rank: Optional[int] = None
    role: str = "tail"  # "first_failure" | "cascade" | "tail"


@dataclass(frozen=True)
class Fingerprint:
    root: Optional[str] = None  # normalized exception/signal/slurm state; None = unknown
    entity: Optional[str] = None  # checkpoint path, node, data shard; None = unknown

    def same_root(self, other: "Fingerprint") -> bool:
        return self.root is not None and self.root == other.root

    def same_root_and_entity(self, other: "Fingerprint") -> bool:
        return self.same_root(other) and self.entity is not None and self.entity == other.entity


@dataclass(frozen=True)
class EvidenceRecord:
    """Everything observed about one attempt. Identical input for every policy."""

    run_id: str
    attempt: int  # 1-based
    observed_at: float
    job: SlurmJobInfo
    resume_step: Optional[int]  # step this attempt started from (0 for a fresh start)
    last_step: Optional[int]
    last_checkpoint_step: Optional[int]
    checkpoints: tuple[Checkpoint, ...] = ()  # newest first
    loss_tail: tuple[MetricPoint, ...] = ()  # oldest first, bounded
    nonfinite_streak: int = 0  # trailing non-finite points of this attempt (not capped by loss_tail)
    seconds_since_last_metric: Optional[float] = None
    gpu_util: Optional[float] = None  # 0..1 when the workload logs it
    first_failing_rank: Optional[int] = None
    excerpts: tuple[LogExcerpt, ...] = ()
    fingerprint: Fingerprint = field(default_factory=Fingerprint)
    last_finite_step: Optional[int] = None  # newest step of this attempt with a finite loss


@dataclass(frozen=True)
class Finding:
    name: str  # "stall" | "nonfinite_loss" | "restart_storm" | "stalled_progress" | "pending_blocked"
    severity: Severity
    detail: str


# --------------------------------------------------------------------------- history


@dataclass(frozen=True)
class Fix:
    kind: FixKind
    value: Optional[str] = None


@dataclass(frozen=True)
class AttemptSummary:
    """A finished (or superseded) attempt, as policies and budgets see it."""

    attempt: int
    job_id: str
    slurm_state: str
    fingerprint: Fingerprint
    resume_step: Optional[int]
    last_step: Optional[int]
    last_checkpoint_step: Optional[int]
    node_list: tuple[str, ...] = ()
    progress: Progress = Progress.UNKNOWN  # relative to the previous attempt
    action_taken: Optional[Action] = None  # what the monitor did after this attempt
    fix: Optional[Fix] = None
    verified: Optional[bool] = None  # None = not yet known
    ended_nonfinite: bool = False  # loss was non-finite for >= run.nan_steps at the end
    start_time: Optional[float] = None
    end_time: Optional[float] = None


@dataclass(frozen=True)
class BudgetState:
    same_root_no_progress: int = 0
    same_root_entity_no_progress: int = 0
    job_no_progress: int = 0
    unknown_progress: int = 0
    limits: BudgetLimits = field(default_factory=BudgetLimits)
    exhausted: tuple[str, ...] = ()  # names of exhausted ledgers; empty = may retry


# --------------------------------------------------------------------------- decision


@dataclass(frozen=True)
class Diagnosis:
    failure_domain: FailureDomain = FailureDomain.UNKNOWN
    retry_outlook: RetryOutlook = RetryOutlook.UNKNOWN
    evidence_status: EvidenceStatus = EvidenceStatus.HYPOTHESIS
    summary: str = ""
    citations: tuple[Citation, ...] = ()


@dataclass(frozen=True)
class PolicyInput:
    evidence: EvidenceRecord
    history: tuple[AttemptSummary, ...]  # earlier attempts, oldest first; excludes current
    budget: BudgetState
    findings: tuple[Finding, ...]
    run: RunConfig


@dataclass(frozen=True)
class Decision:
    action: Action
    diagnosis: Diagnosis
    policy_name: str
    fix: Optional[Fix] = None
    rule: str = ""  # which rule fired, or "" for the LLM
    meta: dict[str, Any] = field(default_factory=dict)  # latency_s, tokens, fallback, ...


@dataclass(frozen=True)
class GuardVerdict:
    action: Action  # what will actually be executed
    fix: Optional[Fix]
    overridden: bool
    reasons: tuple[str, ...]
    original: Decision


@runtime_checkable
class Policy(Protocol):
    name: str

    def decide(self, inp: PolicyInput) -> Decision: ...


# --------------------------------------------------------------------------- JSON


def to_jsonable(obj: Any) -> Any:
    """Dataclasses, enums, tuples -> plain JSON types. Non-finite floats -> None."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_jsonable(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, enum.Enum):
        return obj.value
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, float) and (obj != obj or obj in (float("inf"), float("-inf"))):
        return None
    return obj


def from_jsonable(tp: Any, data: Any) -> Any:
    """Inverse of to_jsonable for the types in this module."""
    if data is None:
        return None
    origin = typing.get_origin(tp)
    if origin is typing.Union or origin is _pytypes.UnionType:
        args = [a for a in typing.get_args(tp) if a is not type(None)]
        return from_jsonable(args[0], data)
    if origin is tuple:
        (elem, *_rest) = typing.get_args(tp)
        return tuple(from_jsonable(elem, x) for x in data)
    if origin is list:
        (elem,) = typing.get_args(tp)
        return [from_jsonable(elem, x) for x in data]
    if origin is dict or tp is Any:
        return data
    if isinstance(tp, type) and issubclass(tp, enum.Enum):
        return tp(data)
    if dataclasses.is_dataclass(tp):
        hints = typing.get_type_hints(tp)
        kwargs = {
            f.name: from_jsonable(hints[f.name], data[f.name])
            for f in dataclasses.fields(tp)
            if f.name in data
        }
        return tp(**kwargs)
    if tp is float and isinstance(data, int):
        return float(data)
    return data
