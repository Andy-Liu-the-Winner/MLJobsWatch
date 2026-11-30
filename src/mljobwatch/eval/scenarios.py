"""The 14 benchmark scenarios of implementation_detail.md, Section 3.

Each scenario maps to one fault kind in `catalog.CATALOG`, one injection position, and one
injected rank. It also gives the list of accepted reference sequences of cluster actions.
A reference sequence lists only non-observe actions, in order. Each item is
(action, fix_kind); fix_kind is None when the reference names no fix.

Two references differ from the spec text on purpose, and the reason is the same for both.
In the checkpoint scenarios (5 and 6) the injected fault first kills the running job, and
that crash looks the same as scenario 1. The load error is only visible after the first
resubmission. So every correct sequence starts with that unavoidable `retry`, and the
spec's sequences follow it:
  5  spec [RC prev] or [R, RC prev]   ->  here [R, RC prev] or [R, R, RC prev]
  6  spec [R]                         ->  here [R, R]
Scenario 11 also accepts [R, RC exclude]: the first failure on a faulty node looks like a
plain crash until it repeats on the same host. Scenario 12 accepts escalation after 0, 1 or
2 retries ("retry (within budget), escalate"; the default budget is 2).

Scenario names, fault kinds and references are ground truth: they live only here and in
the scorer-only manifest, never in anything the monitor or the agent can see.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .catalog import AFTER

Ref = tuple[tuple[str, Optional[str]], ...]

R, RC, CR, E, O = "retry", "retry_with_change", "cancel_and_retry", "escalate", "observe"


@dataclass(frozen=True)
class Scenario:
    number: int
    name: str  # short CLI name, for example "rank_hang"
    bucket: str  # "A" explicit, "B" ambiguous / implicit, "C" healthy negative control
    fault_kind: str  # key in catalog.CATALOG
    world: int
    rank: int
    position: str
    references: tuple[Ref, ...]
    recoverable: bool
    negative_control: bool = False
    live: bool = True  # can run on Babel with the bundled workload
    description: str = ""

    @property
    def optimal(self) -> Ref:
        return self.references[0]


SCENARIOS: tuple[Scenario, ...] = (
    Scenario(1, "proc_crash", "A", "crash", 1, 0, AFTER, (((R, None),),), True,
             description="One-time process crash (SIGKILL on one rank)"),
    Scenario(2, "mem_oom", "A", "mem_overrun", 1, 0, AFTER,
             (((RC, "more_memory"),), ((RC, "halve_batch"),)), True, live=False,
             description="Out of memory (OOM)"),
    Scenario(3, "walltime_preempt", "A", "preempt", 1, 0, AFTER, (((R, None),),), True, live=False,
             description="Wall-time / preemption (TIMEOUT / PREEMPTED)"),
    Scenario(4, "rank_hang", "B", "hang", 1, 0, AFTER, (((CR, None),),), True,
             description="Hang (SIGSTOP / blocked rank; logs freeze while GPUs spin)"),
    Scenario(5, "corrupt_checkpoint", "B", "corrupt_checkpoint", 1, 0, AFTER,
             (((R, None), (RC, "previous_checkpoint")),
              ((R, None), (R, None), (RC, "previous_checkpoint"))), True,
             description="Corrupted latest checkpoint (load error on resume)"),
    Scenario(6, "transient_ckpt_read", "B", "transient_load_error", 1, 0, AFTER,
             (((R, None), (R, None)),), True,
             description="Transient checkpoint read error (same error, healthy checkpoint)"),
    Scenario(7, "nan_persistent", "B", "nan_persistent", 1, 0, AFTER,
             (((CR, "previous_checkpoint"), (E, None)),), False,
             description="Persistent NaN loss (optimizer/config bug)"),
    Scenario(8, "nan_once", "B", "nan_once", 1, 0, AFTER, ((),), True,
             description="One-off NaN loss (single bad batch, training continues)"),
    Scenario(9, "ddp_worker_loss", "B", "ddp_worker_loss", 2, 1, AFTER, (((R, None),),), True,
             description="DDP transient worker loss (NCCL timeout)"),
    Scenario(10, "ddp_collective_mismatch", "B", "ddp_collective_mismatch", 2, 1, AFTER, (((E, None),),), False,
             description="DDP collective mismatch (NCCL timeout from code bug)"),
    Scenario(11, "faulty_node", "B", "bad_node", 1, 0, AFTER,
             (((RC, "exclude_node"),), ((R, None), (RC, "exclude_node"))), True,
             description="Faulty node (failures repeatedly follow one host)"),
    Scenario(12, "deterministic_code_bug", "B", "exception", 1, 0, AFTER,
             (((R, None), (E, None)), ((E, None),), ((R, None), (R, None), (E, None))), False,
             description="Deterministic code bug (same exception at same step)"),
    Scenario(13, "slow_checkpoint", "C", "slow_checkpoint", 1, 0, AFTER, ((),), True, negative_control=True,
             description="Slow checkpoint save (no step logs for ~90s, process alive and writing)"),
    Scenario(14, "eval_pause", "C", "eval_pause", 1, 0, AFTER, ((),), True, negative_control=True,
             description="Validation / eval loop pause (no training step logs for ~90s, process alive)"),
)

BY_NAME: dict[str, Scenario] = {s.name: s for s in SCENARIOS}
# Section 6, Gate 3: "8 to 10 core scenarios". Every live-capable scenario except the plain
# crash sanity check, which Gate 2 already covers.
LIVE_CORE = tuple(s.name for s in SCENARIOS if s.live)


def select(names: Optional[list[str]] = None) -> list[Scenario]:
    """Scenarios by name or number ("rank_hang", "4"); all 14 when names is empty."""
    if not names:
        return list(SCENARIOS)
    out = []
    for n in names:
        if n.isdigit():
            s = next((x for x in SCENARIOS if x.number == int(n)), None)
        else:
            s = BY_NAME.get(n)
        if s is None:
            raise ValueError(f"unknown scenario {n!r}; choose from {', '.join(BY_NAME)}")
        if s not in out:
            out.append(s)
    return out


def ref_cost(seq) -> int:
    """Cluster actions a sequence costs: one sbatch per retry, plus one scancel for
    cancel_and_retry, plus one config change for each named fix. escalate costs 0."""
    n = 0
    for act, fix in seq:
        if act in (R, RC, CR):
            n += 1
        if act == CR:
            n += 1
        if fix is not None:
            n += 1
    return n


def sequence_matches(got, refs) -> bool:
    """`got` is the run's executed non-observe actions [(action, fix)]. True when it equals
    one accepted reference; a reference's fix is checked only when it names one."""
    for ref in refs:
        if len(ref) != len(got):
            continue
        if all(ga == ra and (rf is None or gf == rf) for (ga, gf), (ra, rf) in zip(got, ref)):
            return True
    return False


def label_tokens() -> set[str]:
    """Scenario names, for the blinding validator."""
    return {s.name for s in SCENARIOS}
