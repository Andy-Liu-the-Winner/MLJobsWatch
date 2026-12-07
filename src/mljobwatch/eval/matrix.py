"""The evaluation matrix: fault type x injected rank x injection step x trials, per condition.

Cells that make no sense are skipped (a non-zero rank on a one-GPU run, a step before the
first checkpoint for wall-time). Every trial gets a random run id, so nothing in the
monitor's view names the cell, the fault or the trial.
"""

from __future__ import annotations

import secrets
from dataclasses import dataclass
from typing import Optional, Sequence

from .catalog import AFTER, BEFORE, CATALOG, MVP_FAULTS, NEGATIVE_CONTROLS

CONDITIONS = ("naive", "rules", "llm")


@dataclass(frozen=True)
class SimParams:
    steps: int = 300
    step_time_s: float = 1.0
    log_every: int = 10
    ckpt_every: int = 100
    keep: int = 3
    mem_gb: int = 16
    max_mem_gb: int = 64
    time_limit_s: int = 3600
    walltime_limit_s: int = 180  # the time_limit_hit fault runs with this limit
    stall_seconds: int = 120
    heartbeat_stale_s: int = 60
    verify_steps: int = 20
    nan_steps: int = 3
    pass_interval_s: float = 15.0
    horizon_s: float = 4 * 3600.0
    pause_fraction: float = 0.75  # negative controls pause for this share of stall_seconds
    maintenance_s: float = 90.0
    slowdown_window: int = 5  # metric intervals per slowdown window (runs here are 300 steps, 30 intervals)
    slow_factor: float = 3.0  # the slow_node fault makes every step this many times slower

    def injection_step(self, position: str) -> int:
        return self.ckpt_every // 2 if position == BEFORE else int(2.5 * self.ckpt_every)


@dataclass(frozen=True)
class Cell:
    cell_id: str
    fault_type: str
    rank: int
    position: str
    world: int


@dataclass(frozen=True)
class Trial:
    run_id: str
    cell: Cell
    trial: int
    condition: str
    seed: int


def build_cells(faults: Optional[Sequence[str]] = None, ranks: Optional[Sequence[int]] = None,
                positions: Optional[Sequence[str]] = None, negative_controls: bool = True) -> list[Cell]:
    kinds = list(faults) if faults else list(MVP_FAULTS)
    if negative_controls and not faults:
        kinds += list(NEGATIVE_CONTROLS)
    cells: list[Cell] = []
    for kind in kinds:
        info = CATALOG[kind]
        for rank in info.ranks:
            if ranks is not None and rank not in ranks:
                continue
            for pos in info.positions:
                if positions is not None and pos not in positions:
                    continue
                cells.append(Cell(f"c{len(cells):03d}", kind, rank, pos, info.world))
    return cells


def build_trials(cells: Sequence[Cell], conditions: Sequence[str] = CONDITIONS, n_trials: int = 5,
                 seed: int = 0) -> list[Trial]:
    out = []
    for cond in conditions:
        for cell in cells:
            for i in range(n_trials):
                out.append(Trial(run_id="r-" + secrets.token_hex(5), cell=cell, trial=i, condition=cond,
                                 seed=seed * 1_000_003 + i * 7919 + int(cell.cell_id[1:]) * 104729))
    return out


__all__ = ["CONDITIONS", "SimParams", "Cell", "Trial", "build_cells", "build_trials", "AFTER", "BEFORE"]
