import json

from mljobwatch.types import (
    Action,
    Citation,
    Decision,
    Diagnosis,
    EvidenceRecord,
    Fingerprint,
    Fix,
    FixKind,
    GuardVerdict,
    JobPhase,
    LogExcerpt,
    MetricPoint,
    RunConfig,
    SlurmJobInfo,
    from_jsonable,
    to_jsonable,
)


def _evidence() -> EvidenceRecord:
    return EvidenceRecord(
        run_id="r1",
        attempt=2,
        observed_at=10.0,
        job=SlurmJobInfo("123", "FAILED", JobPhase.TERMINAL, exit_code=1, node_list=("gpua001",)),
        resume_step=100,
        last_step=140,
        last_checkpoint_step=100,
        loss_tail=(MetricPoint(140, None, 9.0, finite=False),),
        excerpts=(LogExcerpt("a.log", 3, 4, ("x", "y"), rank=1, role="first_failure"),),
        fingerprint=Fingerprint("RuntimeError:foo", "/ckpt/100.pt"),
    )


def test_round_trip_evidence():
    ev = _evidence()
    blob = json.dumps(to_jsonable(ev))
    assert from_jsonable(EvidenceRecord, json.loads(blob)) == ev


def test_round_trip_verdict_and_config():
    d = Decision(
        Action.RETRY_WITH_CHANGE,
        Diagnosis(citations=(Citation("a.log", 3),)),
        "rules",
        fix=Fix(FixKind.PREVIOUS_CHECKPOINT, "/ckpt/50.pt"),
        meta={"latency_s": 0.1},
    )
    v = GuardVerdict(Action.RETRY, None, True, ("fix not allowed",), d)
    assert from_jsonable(GuardVerdict, json.loads(json.dumps(to_jsonable(v)))) == v
    rc = RunConfig("r", "s.sbatch", "/d", "/d/m.jsonl", "/d/c.json", "/d/log.{job_id}.*",
                   allowed_fixes=(FixKind.EXCLUDE_NODE,))
    assert from_jsonable(RunConfig, json.loads(json.dumps(to_jsonable(rc)))) == rc


def test_null_fingerprints_never_match():
    a, b = Fingerprint(), Fingerprint()
    assert not a.same_root(b)
    assert not Fingerprint("x").same_root_and_entity(Fingerprint("x"))
    assert Fingerprint("x", "e").same_root_and_entity(Fingerprint("x", "e"))


def test_old_evidence_record_json_without_last_finite_step_loads():
    from mljobwatch.types import EvidenceRecord, SlurmJobInfo, JobPhase, to_jsonable, from_jsonable
    ev = EvidenceRecord("r", 1, 0.0, SlurmJobInfo("1", "RUNNING", JobPhase.RUNNING), 0, 5, None, last_finite_step=4)
    d = to_jsonable(ev)
    assert from_jsonable(EvidenceRecord, d).last_finite_step == 4
    del d["last_finite_step"]
    assert from_jsonable(EvidenceRecord, d).last_finite_step is None
