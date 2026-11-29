"""ObservationHub: runs the five sources for the monitor (and the evaluation harness).

Per pass:
  hub.begin_pass(job_ids, now)       batched scheduler query for every tracked job
  hub.job(job_id)                    that job's Slurm info (falls back to slurm.query)
  hub.observe(run, job, evidence, now) -> RunObservation   the other sources, in order
  hub.decision_snapshot(obs, run, evidence) -> dict        stored in PolicyInput.snapshot
  hub.end_pass()                     saves the probe ledger
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from ..types import EvidenceRecord, RunConfig, SlurmClient, SlurmJobInfo
from .adapters import FileSystem, LocalFileSystem, NodeProbe, SchedulerAdapter, SrunProbe
from .base import SOURCE_NAMES, Alert, Observation, SourceTool, Target, status_tool
from .process import ProbeLedger, ProcessSource
from .resources import ResourcesSource
from .scheduler import SchedulerSource
from .storage import StorageSource
from .training import TrainingSource, capture_files

LEDGER_FILE = "probes.json"
# Order matters: later sources may read earlier ones (process reads training; resources
# reads the process probe's XID count).
ORDER = ("scheduler", "training", "process", "resources", "storage")


@dataclass
class RunObservation:
    run_id: str
    observations: dict[str, Observation] = field(default_factory=dict)
    alerts: list[Alert] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return {"sources": {k: v.to_json() for k, v in self.observations.items()},
                "alerts": [a.to_json() for a in self.alerts]}


class ObservationHub:
    def __init__(self, slurm: SlurmClient, *, probe: Optional[NodeProbe] = None,
                 fs: Optional[FileSystem] = None, state_dir: Optional[str] = None,
                 sources: Optional[dict[str, Any]] = None):
        self.slurm = slurm
        self.state_dir = state_dir
        adapter = SchedulerAdapter(slurm)
        self.ledger = ProbeLedger(self._load_ledger())
        built: dict[str, Any] = {
            "scheduler": SchedulerSource(adapter),
            "resources": ResourcesSource(adapter),
            "training": TrainingSource(),
            "process": ProcessSource(probe, self.ledger),
            "storage": StorageSource(fs or LocalFileSystem()),
        }
        built.update(sources or {})
        self.sources = built

    # -- ledger persistence
    def _ledger_path(self) -> Optional[str]:
        return os.path.join(self.state_dir, LEDGER_FILE) if self.state_dir else None

    def _load_ledger(self) -> dict:
        p = self._ledger_path()
        if not p:
            return {}
        try:
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
            return d if isinstance(d, dict) else {}
        except (OSError, ValueError):
            return {}

    def end_pass(self) -> None:
        p = self._ledger_path()
        if p and self.ledger.data:
            from ..state import atomic_write_text

            atomic_write_text(p, json.dumps(self.ledger.data, sort_keys=True))

    # -- pass
    def begin_pass(self, job_ids: Sequence[str], now: float) -> None:
        self.sources["scheduler"].begin_pass(job_ids, now)
        proc = self.sources["process"]
        if hasattr(proc, "begin_pass"):
            proc.begin_pass()

    def job(self, job_id: str) -> Optional[SlurmJobInfo]:
        found, info = self.sources["scheduler"].job(job_id)
        if found:
            return info
        info = self.slurm.query(job_id)
        self.sources["scheduler"].remember(job_id, info)
        return info

    def observe(self, run: RunConfig, job_id: Optional[str], job: Optional[SlurmJobInfo],
                evidence: Optional[EvidenceRecord], now: float) -> RunObservation:
        ro = RunObservation(run.run_id)
        for name in ORDER:
            src = self.sources[name]
            t = Target(run=run, job_id=job_id, job=job, evidence=evidence, prior=dict(ro.observations))
            ro.observations[name] = src.snapshot([t], now)[run.run_id]
            ro.alerts += src.alerts()
        return ro

    def tools(self) -> list[SourceTool]:
        return default_tools(self.sources)

    def decision_snapshot(self, ro: RunObservation, run: RunConfig,
                          evidence: Optional[EvidenceRecord], now: float) -> dict[str, Any]:
        snap = ro.to_json()
        snap["taken_at"] = now
        snap["files"] = capture_files(run, evidence) if evidence is not None else {}
        return snap


def default_tools(sources: Optional[dict[str, Any]] = None) -> list[SourceTool]:
    """The five source tools. They read only the snapshot, so replay needs no live source."""
    if sources is not None:
        return [tool for name in SOURCE_NAMES for tool in sources[name].tools()]
    classes = {"scheduler": SchedulerSource, "resources": ResourcesSource, "training": TrainingSource,
               "process": ProcessSource, "storage": StorageSource}
    return [status_tool(classes[n].name, classes[n].tool_name, classes[n].tool_description)
            for n in SOURCE_NAMES]


def default_hub(slurm: SlurmClient, state_dir: Optional[str] = None) -> ObservationHub:
    """The hub the CLI uses: on-node probes through srun only for the real Slurm client."""
    from ..slurm import RealSlurm

    probe = SrunProbe(slurm._runner) if isinstance(slurm, RealSlurm) else None
    return ObservationHub(slurm, probe=probe, state_dir=state_dir)
