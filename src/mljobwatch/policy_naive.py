"""Naive baseline: retry every terminal failure, observe everything else."""

from __future__ import annotations

from .types import Action, Decision, Diagnosis, JobPhase, PolicyInput


class NaivePolicy:
    name = "naive"

    def decide(self, inp: PolicyInput) -> Decision:
        job = inp.evidence.job
        if job.phase == JobPhase.TERMINAL and job.state != "COMPLETED":
            return Decision(Action.RETRY, Diagnosis(), self.name, rule="naive_retry")
        return Decision(Action.OBSERVE, Diagnosis(), self.name, rule="naive_observe")
