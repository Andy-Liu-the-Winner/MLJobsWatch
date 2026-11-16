"""Local stubs for workstream E tests: fake Slurm, scripted policy, stub pipeline deps."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Optional

from mljobwatch.runner import Deps
from mljobwatch.types import (
    Action,
    AttemptSummary,
    BudgetState,
    Decision,
    Diagnosis,
    EvidenceRecord,
    Finding,
    Fingerprint,
    GuardVerdict,
    JobPhase,
    SlurmJobInfo,
    SlurmUnavailable,
)

NOW = 1_000_000.0
PHASE = {
    "PENDING": JobPhase.PENDING,
    "RUNNING": JobPhase.RUNNING,
    "UNKNOWN": JobPhase.UNKNOWN,
}


def job(job_id: str, state: str, start: Optional[float] = 0.0, end: Optional[float] = None, nodes=()) -> SlurmJobInfo:
    return SlurmJobInfo(
        job_id=job_id, state=state, phase=PHASE.get(state, JobPhase.TERMINAL),
        start_time=start, end_time=end, node_list=tuple(nodes),
    )


class FakeSlurm:
    """In-memory SlurmClient WITHOUT find_by_comment (the bare contract)."""

    def __init__(self):
        self.jobs: dict[str, SlurmJobInfo] = {}
        self.submitted: list[tuple[str, dict, list]] = []
        self.cancelled: list[str] = []
        self.comments: dict[str, str] = {}
        self.ids = (str(1000 + i) for i in itertools.count())
        self.unavailable = False
        self.crash_after_submit = False
        self.cancel_ok = True

    def query(self, job_id):
        if self.unavailable:
            raise SlurmUnavailable("down")
        return self.jobs.get(job_id)

    def submit(self, script, env, extra_args):
        if self.unavailable:
            raise SlurmUnavailable("down")
        jid = next(self.ids)
        self.submitted.append((script, dict(env), list(extra_args)))
        self.jobs[jid] = job(jid, "PENDING")
        for a in extra_args:
            if a.startswith("--comment="):
                self.comments[a.split("=", 1)[1]] = jid
        if self.crash_after_submit:
            raise RuntimeError("monitor died after sbatch")
        return jid

    def cancel(self, job_id):
        if self.unavailable:
            raise SlurmUnavailable("down")
        self.cancelled.append(job_id)
        return self.cancel_ok

    def set(self, jid, state, **kw):
        self.jobs[jid] = job(jid, state, **kw)


class FindableSlurm(FakeSlurm):
    """FakeSlurm plus the optional find_by_comment extension."""

    def find_by_comment(self, comment: str) -> Optional[str]:
        if self.unavailable:
            raise SlurmUnavailable("down")
        return self.comments.get(comment)


class ScriptedPolicy:
    """Returns queued Decisions in order (repeating the last); counts calls."""

    def __init__(self, *decisions: Decision, name="scripted"):
        self.name = name
        self.decisions = list(decisions)
        self.calls = 0

    def decide(self, inp):
        d = self.decisions[min(self.calls, len(self.decisions) - 1)]
        self.calls += 1
        return d


def decision(action: Action, fix=None, summary="", citations=(), **dg) -> Decision:
    return Decision(action=action, diagnosis=Diagnosis(summary=summary, citations=tuple(citations), **dg),
                    policy_name="scripted", fix=fix, rule="r")


@dataclass
class World:
    last_step: dict = field(default_factory=dict)  # job_id -> step
    resume_step: dict = field(default_factory=dict)  # job_id -> step
    metrics: list = field(default_factory=list)
    findings: dict = field(default_factory=dict)  # job_id -> tuple[Finding]
    excerpts: tuple = ()


def make_deps(world: World) -> Deps:
    def build_evidence(run, attempt, jobinfo, observed_at):
        return EvidenceRecord(
            run_id=run.run_id, attempt=attempt, observed_at=observed_at, job=jobinfo,
            resume_step=world.resume_step.get(jobinfo.job_id, 0),
            last_step=world.last_step.get(jobinfo.job_id), last_checkpoint_step=None,
            excerpts=world.excerpts, fingerprint=Fingerprint(root=f"slurm:{jobinfo.state}"),
        )

    def summarize(evidence, prev, nan_steps=3):
        return AttemptSummary(
            attempt=evidence.attempt, job_id=evidence.job.job_id, slurm_state=evidence.job.state,
            fingerprint=evidence.fingerprint, resume_step=evidence.resume_step,
            last_step=evidence.last_step, last_checkpoint_step=evidence.last_checkpoint_step,
        )

    def guard_apply(dec, inp, rule_dec):
        return GuardVerdict(action=dec.action, fix=dec.fix, overridden=False, reasons=(), original=dec)

    return Deps(
        read_metrics=lambda path, tail=200: list(world.metrics),
        build_evidence=build_evidence,
        summarize=summarize,
        compute_budget=lambda history, evidence, limits: BudgetState(limits=limits),
        run_detectors=lambda ev, history, run, now: world.findings.get(ev.job.job_id, ()),
        guard_apply=guard_apply,
    )


def finding(name: str, severity=None) -> Finding:
    from mljobwatch.types import Severity

    return Finding(name=name, severity=severity or Severity.WARNING, detail=name)


def critical(name: str) -> Finding:
    from mljobwatch.types import Severity

    return finding(name, Severity.CRITICAL)
