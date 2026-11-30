"""Fault injection for the test workload.

Driven by $MLJW_FAULT_FILE, a JSON file that lives OUTSIDE the run directory:
  {"kind": str, "step": int, "rank": int|null, "once": bool|null,
   "marker_dir": str, "nodes": [str, ...], "pause_s": float}

When a fault first fires, the time is written to <marker_dir>/injected_at (epoch seconds),
also outside the run directory. Only the evaluation scorer reads it.

Negative controls (healthy but suspicious): "eval_pause" pauses training for pause_s at
`step` (a long evaluation); "slow_checkpoint" makes the first checkpoint write at or after
`step` take pause_s longer.

Nothing in here logs or raises with a message that names the fault. Faults that should
look like ordinary bugs (wrong-shaped batch, NaN in data, a read error) are expressed as
small mutations that the normal training code then trips over, so tracebacks only ever
show training/model code. Hooks return values rather than raising from this module.

"step" is the number of completed steps when the fault fires (fires at the top of the
iteration that would run step index `step`). "once" faults drop a marker file in
marker_dir and fire only on the first attempt.
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
import socket
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

KINDS = (
    "crash",
    "exception",
    "corrupt_checkpoint",
    "transient_load_error",
    "hang",
    "nan_persistent",
    "nan_once",
    "ddp_worker_loss",
    "ddp_collective_mismatch",
    "bad_node",
    "eval_pause",
    "slow_checkpoint",
)

_DEFAULT_ONCE = {
    "crash": True,
    "exception": False,
    "corrupt_checkpoint": True,
    "transient_load_error": True,
    "hang": True,
    "nan_persistent": False,
    "nan_once": True,
    "ddp_worker_loss": True,
    "ddp_collective_mismatch": False,
    "bad_node": False,
    "eval_pause": True,
    "slow_checkpoint": True,
}

_DEFAULT_RANK = {"ddp_worker_loss": 1, "ddp_collective_mismatch": 1}


@dataclass
class Spec:
    kind: str
    step: int = 0
    rank: Optional[int] = None
    once: bool = False
    marker_dir: Optional[str] = None
    nodes: list[str] = field(default_factory=list)
    pause_s: float = 0.0


def load_spec(path: Optional[str] = None) -> Optional[Spec]:
    path = path or os.environ.get("MLJW_FAULT_FILE") or os.environ.get("MLJW_AUX")
    if not path or not os.path.exists(path):
        return None
    with open(path) as f:
        d = json.load(f)
    kind = d.get("kind")
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}")
    once = d.get("once")
    rank = d.get("rank")
    if rank is None:
        rank = _DEFAULT_RANK.get(kind, 0 if kind != "bad_node" else None)
    return Spec(
        kind=kind,
        step=int(d.get("step", 0)),
        rank=rank,
        once=_DEFAULT_ONCE[kind] if once is None else bool(once),
        marker_dir=d.get("marker_dir") or os.path.join(os.path.dirname(os.path.abspath(path)), "markers"),
        nodes=[n.split(".")[0] for n in d.get("nodes") or []],
        pause_s=float(d.get("pause_s") or 0.0),
    )


def _die() -> None:
    os.kill(os.getpid(), signal.SIGKILL)
    time.sleep(60)  # SIGKILL is not catchable; never reached


class Hooks:
    """What train.py calls. With no fault configured every hook is a cheap no-op."""

    def __init__(self, spec: Optional[Spec], rank: int):
        self.spec = spec
        self.rank = rank

    # -- helpers
    def _mine(self) -> bool:
        s = self.spec
        return s is not None and (s.rank is None or s.rank == self.rank)

    def _injected(self) -> None:
        """Record the first time any fault fired (scorer only; outside the run directory)."""
        s = self.spec
        if s is None or not s.marker_dir:
            return
        os.makedirs(s.marker_dir, exist_ok=True)
        try:
            fd = os.open(os.path.join(s.marker_dir, "injected_at"), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return
        with os.fdopen(fd, "w") as f:
            f.write(f"{time.time():.6f}\n")

    def _claim(self, part: str = "") -> bool:
        """True if the fault should fire now. once-faults fire for one process, one time.

        `part` names one stage of a two-stage fault, so each stage fires once."""
        s = self.spec
        if not s.once:
            self._injected()
            return True
        os.makedirs(s.marker_dir, exist_ok=True)
        key = [s.kind, s.step, s.rank] + ([part] if part else [])
        tag = hashlib.sha1(json.dumps(key).encode()).hexdigest()[:12]
        try:
            fd = os.open(os.path.join(s.marker_dir, tag), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return False
        os.close(fd)
        self._injected()
        return True

    # -- hooks
    def step_start(self, step: int, optimizer, newest_checkpoint: Callable[[], Optional[str]]) -> None:
        s = self.spec
        if s is None:
            return
        k = s.kind
        if k == "nan_persistent":
            if step >= s.step:
                self._injected()
                for g in optimizer.param_groups:
                    g["lr"] = 1e30
            return
        if k == "bad_node":
            # SLURMD_NODENAME is what slurmd sets inside a real job; it also lets a local
            # harness give the process a fake node name.
            host = (os.environ.get("SLURMD_NODENAME") or socket.gethostname()).split(".")[0]
            nodes = s.nodes
            if "@first" in nodes and step >= s.step:
                # On a real cluster the node is not known in advance: whichever node the
                # first attempt lands on becomes the bad one, recorded in marker_dir.
                os.makedirs(s.marker_dir, exist_ok=True)
                p = os.path.join(s.marker_dir, "bad_node")
                try:
                    with open(p, "x") as f:
                        f.write(host)
                except FileExistsError:
                    pass
                with open(p) as f:
                    nodes = [f.read().strip()]
            if host in nodes and step >= s.step and (s.rank is None or s.rank == self.rank):
                self._injected()
                _die()
            return
        if step != s.step or not self._mine():
            return
        if k in ("crash", "ddp_worker_loss"):
            if self._claim():
                _die()
        elif k == "transient_load_error":
            # Stage 1: the process dies at `step`, so the restart has to load a checkpoint.
            # Stage 2 (read_error): that first load fails once with an I/O error.
            if self._claim("crash"):
                _die()
        elif k == "corrupt_checkpoint":
            if self._claim():
                p = newest_checkpoint()
                if p and os.path.exists(p):
                    size = os.path.getsize(p)
                    with open(p, "r+b") as f:
                        f.truncate(max(1, size // 2))
                _die()
        elif k == "hang":
            if self._claim():
                while True:
                    time.sleep(3600)
        elif k == "eval_pause":
            if self._claim():
                time.sleep(s.pause_s)

    def before_checkpoint(self, step: int) -> None:
        """Negative control: the first checkpoint write at or after `step` is slow."""
        s = self.spec
        if s is not None and s.kind == "slow_checkpoint" and step >= s.step and self._mine() and self._claim():
            time.sleep(s.pause_s)

    def edit_batch(self, step: int, x, y):
        s = self.spec
        if s is None or step != s.step or not self._mine():
            return x, y
        if s.kind == "exception":
            self._injected()
            return x[:, :-1], y  # trailing feature missing: the model rejects the shape
        if s.kind == "nan_once" and self._claim():
            x = x.clone()
            x[0, :] = float("nan")
        return x, y

    def read_error(self) -> bool:
        """True if the next checkpoint read should fail with an I/O error."""
        s = self.spec
        return s is not None and s.kind == "transient_load_error" and self._mine() and self._claim("read")

    def skip_collective(self, step: int) -> bool:
        s = self.spec
        return s is not None and s.kind == "ddp_collective_mismatch" and self._mine() and step >= s.step
