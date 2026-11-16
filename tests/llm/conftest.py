import pytest

from mljobwatch.types import (
    Action, BudgetState, Decision, Diagnosis, EvidenceRecord, Fingerprint, FixKind, JobPhase,
    LogExcerpt, PolicyInput, RunConfig, SlurmJobInfo,
)


@pytest.fixture
def logdir(tmp_path):
    d = tmp_path / "logs"
    d.mkdir()
    lines = [f"line {i}" for i in range(1, 101)]
    lines[49] = "RuntimeError: boom at step 12"
    (d / "123.rank0.log").write_text("\n".join(lines) + "\n")
    (tmp_path / "secret.txt").write_text("top secret\n")
    (tmp_path / "metrics.jsonl").write_text('{"step": 1}\n{"step": 2}\n')
    return tmp_path


@pytest.fixture
def inp(logdir):
    run = RunConfig(
        run_id="r", sbatch_script="x.sbatch", run_dir=str(logdir),
        metrics_path=str(logdir / "metrics.jsonl"), manifest_path=str(logdir / "m.json"),
        log_glob=str(logdir / "logs" / "{job_id}.rank*.log"),
        allowed_fixes=(FixKind.EXCLUDE_NODE,),
    )
    f = str(logdir / "logs" / "123.rank0.log")
    ev = EvidenceRecord(
        run_id="r", attempt=1, observed_at=0.0,
        job=SlurmJobInfo(job_id="123", state="FAILED", phase=JobPhase.TERMINAL, exit_code=1),
        resume_step=0, last_step=12, last_checkpoint_step=10,
        excerpts=(LogExcerpt(f, 40, 60, tuple(f"x{i}" for i in range(40, 61)), rank=0, role="first_failure"),),
        fingerprint=Fingerprint(root="RuntimeError: boom"),
    )
    return PolicyInput(evidence=ev, history=(), budget=BudgetState(), findings=(), run=run)


class StubFallback:
    name = "stub"

    def decide(self, inp):
        return Decision(Action.RETRY, Diagnosis(), "stub", rule="stub_rule")
