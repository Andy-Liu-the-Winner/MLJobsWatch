import json

from mljobwatch.evalkit.score import load_ground_truth, score, stability
from mljobwatch.replay import replay
from mljobwatch.types import Action, Decision, Diagnosis, GuardVerdict, to_jsonable

from .conftest import StubFallback


def write_audit(path, inp):
    d = Decision(Action.RETRY, Diagnosis(), "rules", rule="r")
    rows = [
        {"ts": 1, "run_id": "r", "attempt": 1, "policy_input": to_jsonable(inp),
         "decision": to_jsonable(d), "rule_decision": to_jsonable(d),
         "verdict": {"action": "retry"}, "executed": {}, "outcome": None},
        {"ts": 2, "run_id": "r", "attempt": 1, "outcome": {"verified": True}},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n{torn")


def test_replay_uses_stub_guard(tmp_path, inp):
    p = tmp_path / "a.jsonl"
    write_audit(p, inp)
    seen = []

    def guard(decision, i, rule):
        seen.append((i, rule))
        return GuardVerdict(decision.action, decision.fix, False, (), decision)

    out = replay(str(p), StubFallback(), guard_apply=guard)
    assert len(out) == 1 and out[0]["verdict"]["action"] == "retry"
    assert out[0]["decision"]["policy_name"] == "stub"
    assert seen[0][0] == inp and seen[0][1].rule == "r"
    assert out[0]["original"]["verdict"] == {"action": "retry"}


def dec(run, att, act, pol="rules", overridden=False, meta=None, pre=None):
    return {"run_id": run, "attempt": att,
            "decision": {"action": pre or act, "policy_name": pol, "meta": meta or {}},
            "verdict": {"action": act, "overridden": overridden}}


def test_score(tmp_path):
    gt = tmp_path / "gt.json"
    gt.write_text(json.dumps({"runs": {
        "a": {"recoverable": True, "expected_actions": ["retry", "retry"]},
        "b": {"recoverable": False, "expected_actions": ["retry", "escalate"]},
        "c": {"recoverable": True, "expected_actions": ["retry"]},
    }}))
    truth = load_ground_truth(str(gt))
    recs = [
        dec("a", 1, "observe"), dec("a", 1, "retry"), dec("a", 2, "retry"),
        {"run_id": "a", "attempt": 2, "outcome": {"verified": True}},
        dec("b", 1, "retry"), dec("b", 2, "retry", overridden=True, pre="escalate"),  # wrong: retried
        dec("c", 1, "escalate", pol="llm", meta={"fallback": "timeout", "latency_s": 2.0,
                                                   "input_tokens": 10, "output_tokens": 4}),
    ]
    s = score(recs, truth)
    assert s["n_scored"] == 5
    assert s["action_accuracy"] == 3 / 5
    assert s["policy_action_accuracy"] == 4 / 5
    assert s["unnecessary_retries"] == 1
    assert s["false_escalation_rate"] == 0.5  # c escalated, a not
    assert s["verified_recovery_rate"] == 0.5
    assert s["guard_override_rate"] == 1 / 6
    assert s["fallback_rate"] == 1.0
    assert s["mean_latency_s"] == 2.0 and s["mean_input_tokens"] == 10


def test_score_empty():
    s = score([], {})
    assert s["action_accuracy"] is None and s["fallback_rate"] is None


def test_stability():
    r1 = [dec("a", 1, "retry")]
    r2 = [dec("a", 1, "retry")]
    r3 = [dec("a", 1, "escalate")]
    s = stability([r1, r2, r3])
    assert abs(s["mean_agreement"] - 2 / 3) < 1e-9 and s["unanimous_rate"] == 0.0
    assert stability([r1, r2])["unanimous_rate"] == 1.0
