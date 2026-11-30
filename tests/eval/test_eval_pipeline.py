"""Closed loop on the simulated cluster: fault -> alerts -> incident -> policy -> guard -> action
-> restart and verify -> audit, for naive, rules and a mocked llm; then replay, score and
report. Also the blinding validator, the scorer on hand-made records, and the live preparation."""

import json
import os

import pytest

from mljobwatch.config import load_run
from mljobwatch.eval import blinding, manifest, scorer
from mljobwatch.eval.__main__ import main as eval_main
from mljobwatch.eval.catalog import AFTER, CATALOG
from mljobwatch.eval.live import collect, prepare
from mljobwatch.eval.mock_llm import MockLLMClient
from mljobwatch.eval.replay import load_replays, make_policies, replay_condition
from mljobwatch.eval.report import write
from mljobwatch.eval.runner import run_matrix
from mljobwatch.llm.policy import LLMPolicy
from mljobwatch.policy_naive import NaivePolicy
from mljobwatch.policy_rules import RulePolicy

FAULTS = ["crash", "hang", "node_loss", "exception", "corrupt_checkpoint", "eval_pause", "slow_checkpoint"]


def factory(condition):
    rules = RulePolicy()
    if condition == "naive":
        return NaivePolicy(), rules
    if condition == "llm":
        return LLMPolicy(MockLLMClient(), fallback=rules), rules
    return rules, rules


@pytest.fixture(scope="module")
def evaluated(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("ev"))
    res = run_matrix(out, faults=FAULTS, conditions=["naive", "rules", "llm"], n_trials=1, positions=[AFTER],
                     policy_factory=factory)
    for c in ("naive", "rules", "llm"):
        pol = make_policies([c], llm_client=MockLLMClient())[c]
        replay_condition(out, c, pol, c, k=5)
    result = scorer.score_all(out)
    write(result, out)
    return out, res, result


def test_every_trial_ran_without_pass_errors(evaluated):
    out, res, _ = evaluated
    assert len(res.trials) == 3 * len(FAULTS)
    assert all(t.errors == [] for t in res.trials), [t.errors for t in res.trials if t.errors]
    assert res.blinding_report["ok"] and res.blinding_report["scanned_files"] > 50


def test_ground_truth_is_scorer_only_and_has_injection_times(evaluated):
    out, res, _ = evaluated
    truth = manifest.load(os.path.join(out, "scorer", "ground_truth.json"))
    assert set(truth) == {t.run_id for t in res.trials}
    for t in truth.values():
        assert t.fault_injected_at is not None, t.fault_type
        assert t.expected_actions == [a for a, _ in CATALOG[t.fault_type].expected(AFTER)]
    for c in ("naive", "rules", "llm"):
        assert not os.path.exists(os.path.join(out, c, "ground_truth.json"))


def test_rules_recover_and_match_expected_actions(evaluated):
    _, _, result = evaluated
    rules = result["conditions"]["rules"]
    assert rules["primary"]["verified_recovery_rate"] == 1.0
    assert rules["primary"]["action_accuracy"] == 1.0
    assert rules["primary"]["false_escalation_rate"] == 0.0
    assert result["conditions"]["naive"]["primary"]["wasted_gpu_hours"] >= rules["primary"]["wasted_gpu_hours"]


def test_node_failure_is_one_incident_and_one_decision(evaluated):
    out, res, _ = evaluated
    trial = next(t for t in res.trials if t.fault_type == "node_loss" and t.condition == "rules")
    lines = [json.loads(x) for x in open(os.path.join(out, "rules", "state", trial.run_id + ".audit.jsonl"))]
    a1 = [x for x in lines if x.get("attempt") == 1]
    alerts = [x for x in a1 if x["kind"] == "alert"]
    acts = [x for x in a1 if x["kind"] == "decision" and x["verdict"]["action"] != "observe"]
    assert {a["alert"]["name"] for a in alerts} >= {"node_unhealthy", "job_failed"}
    assert len({a["incident"] for a in alerts}) == 1
    assert len(acts) == 1 and acts[0]["verdict"]["action"] == "retry"
    assert any(a["alert"]["origin"] == "external" for a in alerts)  # event-driven pass from the health feed


def test_every_metric_is_populated(evaluated):
    out, _, result = evaluated
    for c in ("naive", "rules", "llm"):
        m = result["conditions"][c]
        p, d, s = m["primary"], m["detection"], m["secondary"]
        for k in ("verified_recovery_rate", "action_accuracy", "false_escalation_rate", "unnecessary_retries",
                  "wasted_gpu_hours"):
            assert p[k] is not None, (c, k)
        assert d["detection_latency_to_first_alert_s"]["n"] > 0 and d["detection_latency_to_decision_s"]["n"] > 0
        for k in ("missed_faults", "false_alerts", "alerts_per_incident"):
            assert d[k] is not None, (c, k)
        assert d["false_alerts"] > 0  # the negative controls raise alerts
        assert s["time_to_verified_recovery_s"]["n"] > 0 and s["queue_wait_s"]["n"] > 0
        assert s["diagnosis_latency_s"]["n"] > 0
        assert s["guard_override_rate"] and s["decision_stability"]["n_replays"] == 5
        assert s["decision_stability"]["mean_agreement"] == 1.0
    llm = result["conditions"]["llm"]["secondary"]
    assert llm["token_cost_per_decision"]["input_tokens"] > 0 and llm["llm_fallback_rate"] is not None
    assert llm["llm_timeout_rate"] == 0.0
    md = open(os.path.join(out, "report.md")).read()
    for h in ("## Primary", "## Detection", "## Secondary", "## Action accuracy by fault", "## Definitions"):
        assert h in md
    summary = json.load(open(os.path.join(out, "summary.json")))
    assert summary["provenance"]["prompt_hash"] and summary["provenance"]["git_commit"]
    assert summary["provenance"]["model_id"]["llm"] == "mock-llm"


def test_recorded_llm_replays_identically(evaluated):
    out, _, _ = evaluated
    path = replay_condition(out, "llm", "recorded", "recorded", k=2)
    reps = load_replays(out, "llm", "recorded")
    orig = {}
    for n in os.listdir(os.path.join(out, "llm", "state")):
        if n.endswith(".audit.jsonl"):
            for ln in open(os.path.join(out, "llm", "state", n)):
                r = json.loads(ln)
                if r["kind"] == "decision":
                    orig.setdefault((r["run_id"], r["ts"]), r["verdict"]["action"])
    for rep in reps:
        assert {(r["run_id"], r["ts"]): r["verdict"]["action"] for r in rep} == orig
    assert os.path.exists(path)


def test_blinding_validator_catches_leaks(evaluated, tmp_path):
    import shutil

    out, res, _ = evaluated
    copy = str(tmp_path / "copy")
    shutil.copytree(out, copy)
    truth = manifest.load(os.path.join(copy, "scorer", "ground_truth.json"))
    assert blinding.validate(copy, truth=truth)["ok"]
    rid = next(t.run_id for t in res.trials if t.condition == "rules")
    logs = os.path.join(copy, "rules", "runs", rid, "logs")
    with open(os.path.join(logs, os.listdir(logs)[0]), "a") as f:
        f.write("2026-11-13T10:00:00.000Z injecting corrupt_checkpoint now\n")
    with pytest.raises(blinding.BlindingViolation) as e:
        blinding.validate(copy, truth=truth)
    assert e.value.report["violations"][0]["token"] == "corrupt_checkpoint"
    # a one-word label in an identifier (a path), and a ground-truth field name in an alert
    os.makedirs(os.path.join(copy, "rules", "runs", rid, "hang"))
    audit = os.path.join(copy, "rules", "state", rid + ".audit.jsonl")
    with open(audit, "a") as f:
        f.write(json.dumps({"kind": "alert", "alert": {"name": "x", "detail": "fault_injected_at=12"}}) + "\n")
    rep = blinding.validate(copy, truth=truth, raise_on_leak=False)
    tokens = {v["token"] for v in rep["violations"]}
    assert {"corrupt_checkpoint", "hang", "fault_injected_at"} <= tokens
    # an ordinary word in free text is not a leak
    clean = str(tmp_path / "clean")
    shutil.copytree(out, clean)
    with open(os.path.join(clean, "rules", "runs", rid, "logs", os.listdir(logs)[0]), "a") as f:
        f.write("2026-11-13T10:00:00.000Z worker did not hang; no crash\n")
    assert blinding.validate(clean, truth=truth)["ok"]


def test_cli_smoke(tmp_path):
    out = str(tmp_path / "cli")
    assert eval_main(["run", "--out", out, "--faults", "crash,hang", "--conditions", "rules,llm", "--trials", "1",
                      "--positions", AFTER, "--mock-llm"]) == 0
    assert eval_main(["replay", "--out", out, "--k", "2", "--mock-llm"]) == 0
    assert eval_main(["score", "--out", out]) == 0
    assert eval_main(["validate", "--out", out]) == 0
    assert os.path.exists(os.path.join(out, "summary.json")) and os.path.exists(os.path.join(out, "report.md"))


# --------------------------------------------------------------------------- scorer units


def test_scorer_definitions_on_hand_made_records():
    t = manifest.TruthEntry(fault_type="bad_node", recoverable=True,
                            expected_actions=["retry", "retry_with_change", "observe"],
                            expected_fixes=[None, "exclude_node", None], fault_injected_at=100.0, gpus=2)

    def dec(ts, att, act, fix=None, root="signal:9"):
        return {"kind": "decision", "ts": ts, "attempt": att, "policy_input": {"evidence": {"fingerprint": {"root": root}}},
                "decision": {"action": act, "policy_name": "rules", "meta": {"latency_s": 0.01}, "fix": fix},
                "verdict": {"action": act, "fix": fix, "overridden": False}}

    recs = [
        {"kind": "alert", "ts": 90.0, "attempt": 1, "incident": "1.1", "alert": {"name": "x"}},  # before injection
        {"kind": "alert", "ts": 110.0, "attempt": 1, "incident": "1.2", "alert": {"name": "job_failed"}},
        dec(115.0, 1, "retry"),
        dec(300.0, 2, "retry_with_change", {"kind": "halve_batch"}),  # wrong fix kind
        dec(500.0, 3, "observe"),
        {"kind": "outcome", "ts": 600.0, "attempt": 2, "outcome": {"type": "verification", "verified": True}},
    ]
    jobs = [{"run_id": "r", "job_id": "1", "state": "FAILED", "submit": 0.0, "start": 10.0, "end": 112.0, "gpus": 2},
            {"run_id": "r", "job_id": "2", "state": "FAILED", "submit": 120.0, "start": 150.0, "end": 290.0, "gpus": 2},
            {"run_id": "r", "job_id": "3", "state": "COMPLETED", "submit": 310.0, "start": 330.0, "end": 700.0, "gpus": 2}]
    f = scorer.run_facts("r", recs, t, jobs)
    assert [s["correct"] for s in f["scored"]] == [True, False, True]
    assert f["latency_first_alert"] == 10.0 and f["latency_decision"] == 15.0
    assert f["false_alerts"] == 1 and f["time_to_recovery"] == 500.0 and f["verified"]
    assert f["queue_waits"] == [30.0, 20.0]
    assert f["wasted_gpu_hours"] == pytest.approx(2 * (12 + 140) / 3600)
    assert f["unnecessary_retries"] == 1  # the repeated retry with the wrong fix
    agg = scorer.aggregate([f])
    assert agg["primary"]["action_accuracy"] == pytest.approx(2 / 3, abs=1e-4)
    assert agg["detection"]["alerts_per_incident"] == 1.0 and agg["detection"]["missed_faults"] == 0


# --------------------------------------------------------------------------- live preparation


def test_live_prepare_is_blinded_and_loadable(tmp_path):
    out, runs = str(tmp_path / "out"), str(tmp_path / "shared")
    tpl = os.path.join(os.path.dirname(__file__), "..", "..", "workload", "train.sbatch")
    truth = prepare(out, runs, tpl, "/opt/workload", faults=["crash", "hang"], conditions=["rules"], n_trials=2)
    assert len(truth) == 8  # 2 faults x 2 positions x 2 trials
    ydir = os.path.join(out, "rules", "runs.d")
    for n in os.listdir(ydir):
        run = load_run(os.path.join(ydir, n))
        assert run.heartbeat_glob and os.path.isabs(run.sbatch_script)
        assert "scorer" not in run.sbatch_script
        script = open(run.sbatch_script).read()
        assert script.startswith("#!/bin/bash") and "export MLJW_FAULT_FILE=" in script
        assert script.index("#SBATCH --time") < script.index("export RUN_DIR")
    assert blinding.validate(out, truth=truth)["ok"]

    # pretend the runs happened: one fault fired, the monitor submitted one job
    rid = sorted(truth)[0]
    markers = json.load(open(os.path.join(out, "scorer", "live", "markers.json")))
    os.makedirs(markers[rid])
    open(os.path.join(markers[rid], "injected_at"), "w").write("1800000123.5\n")
    from mljobwatch.state import load_state

    st = load_state(os.path.join(out, "rules", "state"), rid)
    st.attempt, st.job_id = 1, "555"
    st.save()

    def sacct(argv, timeout):
        return 0, "555|mljw-x-1|mljw:x:1:n|FAILED|2026-11-13T10:00:00|2026-11-13T10:01:00|2026-11-13T10:05:00|billing=4,cpu=4,gres/gpu=1,mem=16G\n", ""

    assert collect(out, runner=sacct) == 1
    t2 = manifest.load(os.path.join(out, "scorer", "ground_truth.json"))
    assert t2[rid].fault_injected_at == 1800000123.5
    row = json.loads(open(os.path.join(out, "scorer", "accounting.jsonl")).read())
    assert row["gpus"] == 1 and row["run_id"] == rid and row["end"] - row["start"] == 240


def test_labels_do_not_collide_with_monitor_vocabulary():
    """A label that is also an ordinary monitor word would be flagged on clean runs."""
    from mljobwatch.eval.catalog import label_tokens
    from mljobwatch.slurm import _PENDING, _RUNNING, _TERMINAL
    from mljobwatch.types import Action, FixKind, RunConfig
    import re

    vocab = {s.lower() for s in _PENDING | _RUNNING | _TERMINAL} | {a.value for a in Action} | \
        {k.value for k in FixKind} | set(RunConfig.__dataclass_fields__)
    words = {w for v in vocab for w in re.split(r"[^a-z0-9_]+", v)}
    pieces = {p for w in words for p in [w] + w.split("_")}
    assert not (label_tokens() & (words | pieces))


def test_live_prepare_cli_positions(tmp_path):
    from mljobwatch.eval.__main__ import main
    from mljobwatch.eval import manifest

    out = str(tmp_path / "out")
    tpl = os.path.join(os.path.dirname(__file__), "..", "..", "workload", "train.sbatch")
    assert main(["live-prepare", "--out", out, "--run-root", str(tmp_path / "shared"), "--sbatch-template", tpl,
                 "--workload-dir", "/opt/workload", "--faults", "hang,corrupt_checkpoint",
                 "--positions", "after_first_checkpoint", "--trials", "1"]) == 0
    truth = manifest.load(os.path.join(out, "scorer", "ground_truth.json"))
    assert len(truth) == 6  # 2 faults x 1 position x 3 conditions x 1 trial
    assert {t.position for t in truth.values()} == {"after_first_checkpoint"}
