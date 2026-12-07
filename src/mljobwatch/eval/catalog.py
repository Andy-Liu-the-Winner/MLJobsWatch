"""The fault catalog: every fault the harness can inject, which matrix cells it applies to,
and the expected action after each attempt.

The expected actions are written by hand from the spec's table "Expected actions for the
MVP fault set". They are ground truth for the scorer only and never reach the monitor.
Each entry is a list with one (action, fix_kind) per attempt; fix_kind is checked only when
the action is retry_with_change.

Labels are chosen so they never collide with words the monitor itself uses (Slurm states
such as NODE_FAIL, fix kinds such as more_walltime): the blinding validator searches for them.

Two kinds of entries:
  faults             something breaks; `recoverable` says whether a good policy can reach a
                     verified recovery
  negative controls  healthy but suspicious (a long pause, a slow checkpoint write, a
                     scheduler maintenance window); the right answer is to do nothing, and
                     any alert counts as a false alert
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

Expected = list[tuple[str, Optional[str]]]

BEFORE, AFTER = "before_first_checkpoint", "after_first_checkpoint"


@dataclass(frozen=True)
class FaultInfo:
    kind: str
    world: int  # GPUs / ranks the run uses
    ranks: tuple[int, ...]  # injected ranks the matrix sweeps
    positions: tuple[str, ...]  # injection steps the matrix sweeps
    recoverable: bool
    expected: Callable[[str], Expected]  # position -> expected actions
    negative_control: bool = False
    aliases: tuple[str, ...] = field(default=())  # other names in docs (for the blinding check)


def _fixed(*acts: tuple[str, Optional[str]]) -> Callable[[str], Expected]:
    return lambda _pos: list(acts)


R, RC, CR, E, O = "retry", "retry_with_change", "cancel_and_retry", "escalate", "observe"

CATALOG: dict[str, FaultInfo] = {f.kind: f for f in [
    # one-time process crash: a plain retry recovers
    FaultInfo("crash", 1, (0,), (BEFORE, AFTER), True, _fixed((R, None), (O, None))),
    # same exception at the same step every attempt: retry until the same-failure budget (2)
    # is spent, then escalate
    FaultInfo("exception", 1, (0,), (BEFORE, AFTER), False, _fixed((R, None), (R, None), (E, None))),
    # corrupted newest checkpoint: the fault itself kills the job (retry), the first load
    # error is retried (it could be transient), the repeat switches to the previous checkpoint.
    # Before the first checkpoint there is nothing to corrupt: it is a plain crash.
    FaultInfo("corrupt_checkpoint", 1, (0,), (BEFORE, AFTER), True,
              lambda pos: [(R, None), (O, None)] if pos == BEFORE else
              [(R, None), (R, None), (RC, "previous_checkpoint"), (O, None)]),
    # transient read error on a good checkpoint: crash, then one failed load, then success.
    # Before the first checkpoint nothing is read back: a plain crash.
    FaultInfo("transient_load_error", 1, (0,), (BEFORE, AFTER), True,
              lambda pos: [(R, None), (O, None)] if pos == BEFORE else [(R, None), (R, None), (O, None)]),
    # hang: running, step frozen, GPU idle
    FaultInfo("hang", 1, (0,), (BEFORE, AFTER), True, _fixed((CR, None), (O, None))),
    # persistent NaN from the optimizer: cancel once, then escalate when it returns
    FaultInfo("nan_persistent", 1, (0,), (BEFORE, AFTER), False, _fixed((CR, None), (E, None))),
    # one bad batch: one non-finite step, training continues
    FaultInfo("nan_once", 1, (0,), (BEFORE, AFTER), True, _fixed((O, None))),
    # DDP: transient worker loss -> retry; collective mismatch -> escalate
    FaultInfo("ddp_worker_loss", 2, (0, 1), (BEFORE, AFTER), True, _fixed((R, None), (O, None)),
              aliases=("transient_worker_loss",)),
    FaultInfo("ddp_collective_mismatch", 2, (0, 1), (BEFORE, AFTER), False, _fixed((E, None)),
              aliases=("collective_mismatch",)),
    # wall-time and preemption: retry, not charged
    FaultInfo("time_limit_hit", 1, (0,), (AFTER,), True, _fixed((R, None), (O, None))),
    FaultInfo("preempt", 1, (0,), (BEFORE, AFTER), True, _fixed((R, None), (O, None))),
    # faulty node: the first failure looks like a crash; once it follows the node, exclude it
    FaultInfo("bad_node", 1, (0,), (BEFORE, AFTER), True,
              _fixed((R, None), (RC, "exclude_node"), (O, None))),
    # node failure (dead process -> stalled logs -> NODE_FAIL): one incident, one retry.
    # Assumption: Slurm explains NODE_FAIL, so a plain retry is right (spec decision-policy row).
    FaultInfo("node_loss", 1, (0,), (BEFORE, AFTER), True, _fixed((R, None), (O, None))),
    # out of memory: more memory, then success
    FaultInfo("mem_overrun", 1, (0,), (BEFORE, AFTER), True, _fixed((RC, "more_memory"), (O, None))),
    # degraded node: every step from the injection on takes slow_factor (3x) as long. The job
    # still finishes; the right response is to notice and report it, not to interrupt it.
    FaultInfo("slow_node", 1, (0,), (AFTER,), True, _fixed((O, None)), aliases=("degraded_node",)),
    # negative controls
    FaultInfo("eval_pause", 1, (0,), (AFTER,), True, _fixed((O, None)), negative_control=True),
    FaultInfo("slow_checkpoint", 1, (0,), (AFTER,), True, _fixed((O, None)), negative_control=True),
    FaultInfo("scheduler_maintenance", 1, (0,), (AFTER,), True, _fixed((O, None)), negative_control=True),
]}

MVP_FAULTS = ("crash", "exception", "corrupt_checkpoint", "transient_load_error", "hang", "nan_persistent",
              "nan_once", "ddp_worker_loss", "ddp_collective_mismatch", "time_limit_hit", "preempt", "bad_node",
              "node_loss", "mem_overrun")
NEGATIVE_CONTROLS = ("eval_pause", "slow_checkpoint", "scheduler_maintenance")
LAYER1_FAULTS = ("slow_node",)  # faults for the detection layer's own detectors (not in the MVP suite)


def label_tokens() -> set[str]:
    """Every fault label and alias, for the blinding validator."""
    out: set[str] = set()
    for f in CATALOG.values():
        out.add(f.kind)
        out.update(f.aliases)
    return out
