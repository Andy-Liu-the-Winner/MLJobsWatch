from mljobwatch.policy_naive import NaivePolicy
from mljobwatch.types import Action, Diagnosis


def test_naive(f):
    p = NaivePolicy()
    assert p.name == "naive"
    d = p.decide(f.inp(f.evidence(state="FAILED")))
    assert d.action == Action.RETRY and d.fix is None and d.diagnosis == Diagnosis()
    assert d.policy_name == "naive"
    for state in ["RUNNING", "PENDING", "COMPLETED"]:
        assert p.decide(f.inp(f.evidence(state=state))).action == Action.OBSERVE
    assert p.decide(f.inp(f.evidence(state="RUNNING", seconds_since_last_metric=99999))).action == Action.OBSERVE
    assert p.decide(f.inp(f.evidence(state="TIMEOUT"))).action == Action.RETRY
