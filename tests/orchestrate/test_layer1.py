"""Phase 2 (Layer 1 detection): per-job slowdown baseline, cross-run node correlation, Slurm
trigger events, and Slurm call counting."""

import subprocess

from mljobwatch import fleet as fleet_mod
from mljobwatch.cli import main
from mljobwatch.detectors import run_detectors
from mljobwatch.evidence import step_times
from mljobwatch.policy_rules import RulePolicy
from mljobwatch.runner import run_pass
from mljobwatch.slurm import RealSlurm
from mljobwatch.state import list_states
from mljobwatch.types import (Action, BudgetLimits, BudgetState, EvidenceRecord, Fingerprint,
                              JobPhase, MetricPoint, PolicyInput, SlurmJobInfo)
import orch_stubs as S
from orch_stubs import FakeSlurm, ScriptedPolicy, decision, NOW
from conftest import make_run

# ----------------------------------------------------------------- slowdown baseline


def _points(dts, start=1000.0):
    pts, t = [MetricPoint(0, 1.0, start)], start
    for i, dt in enumerate(dts, 1):
        t += dt
        pts.append(MetricPoint(i, 1.0, t))
    return pts


def test_step_times_skip_warmup_and_need_two_full_windows():
    assert step_times(_points([1.0] * 10), 5) == (None, None)  # 8 usable intervals < 2 x 5
    b, r = step_times(_points([30.0, 30.0] + [1.0] * 20 + [3.0] * 20), 20)
    assert (b, r) == (1.0, 3.0)  # the two slow warm-up intervals are skipped


def _ev(baseline, recent, phase=JobPhase.RUNNING):
    job = SlurmJobInfo("1", "RUNNING" if phase is JobPhase.RUNNING else "COMPLETED", phase)
    return EvidenceRecord("r1", 1, NOW, job, 0, 100, None, step_time_baseline_s=baseline,
                          step_time_recent_s=recent)


def test_slowdown_finding_and_rules_observe():
    run = make_run()
    f = run_detectors(_ev(1.0, 2.5), (), run, NOW)
    assert [x.name for x in f] == ["slowdown"] and "150% slower" in f[0].detail
    assert run_detectors(_ev(1.0, 1.9), (), run, NOW) == ()  # under the 100% default
    assert run_detectors(_ev(1.0, 2.5), (), make_run(slowdown_pct=0), NOW) == ()  # turned off
    inp = PolicyInput(evidence=_ev(1.0, 2.5), history=(), budget=BudgetState(limits=BudgetLimits()),
                      findings=f, run=run)
    d = RulePolicy().decide(inp)
    assert d.action is Action.OBSERVE and d.rule == "slowdown" and "slower than its own baseline" in d.diagnosis.summary


def test_slowdown_fields_load_from_run_yaml(tmp_path):
    from mljobwatch.config import ConfigError, load_run

    y = tmp_path / "run.yaml"
    base = "run_id: r1\nsbatch_script: s.sh\nrun_dir: .\nmetrics_path: m\nmanifest_path: c\nlog_glob: l\n"
    y.write_text(base + "slowdown_pct: 50\nslowdown_window: 10\n")
    run = load_run(str(y))
    assert (run.slowdown_pct, run.slowdown_window) == (50, 10)
    y.write_text(base + "slowdown_window: 1\n")
    try:
        load_run(str(y))
        raise AssertionError("slowdown_window below 3 must be rejected")
    except ConfigError:
        pass


# ----------------------------------------------------------------- fleet record


def test_suspects_need_two_runs_or_a_trigger():
    fl = fleet_mod.Fleet([], [])
    fl.record_failure("a", ["c1", "c2"], "node_error", NOW)
    assert fl.suspects(NOW) == {}
    fl.record_failure("a", ["c1", "c2"], "node_error", NOW)  # same run again: still one run
    assert fl.suspects(NOW) == {}
    fl.record_failure("b", ["c2"], "stall", NOW)
    assert set(fl.suspects(NOW)) == {"c2"}
    fl.record_event("c9", "drain", NOW, "Kill task failed")
    sus = fl.suspects(NOW)
    assert set(sus) == {"c2", "c9"} and "drain" in sus["c9"]
    assert fl.suspects(NOW + fleet_mod.WINDOW_S + 1) == {}  # outside the window
    f = fl.finding_for(["c2", "c3"], NOW)
    assert f.name == "shared_node_failure" and f.entities == ("c2",)
    assert fl.finding_for(["c2"], NOW, events_only=True) is None  # c2 is suspect from failures only
    assert fl.finding_for(["c9"], NOW, events_only=True).entities == ("c9",)


def test_fleet_record_does_not_look_like_a_run_state(tmp_path):
    sd = str(tmp_path)
    fl = fleet_mod.Fleet([], [])
    fl.record_failure("a", ["c1"], "node_fail", NOW)
    fleet_mod.save(sd, fl)
    assert list_states(sd) == []
    assert fleet_mod.load(sd).failures[0]["run_id"] == "a"


def _nccl_deps(world):
    deps = S.make_deps(world)
    base = deps.build_evidence

    def build_evidence(run, attempt, jobinfo, observed_at):
        ev = base(run, attempt, jobinfo, observed_at)
        root = ("RuntimeError: NCCL error: unhandled system error" if jobinfo.state == "FAILED"
                else f"slurm:{jobinfo.state}")
        return EvidenceRecord(**{**ev.__dict__, "fingerprint": Fingerprint(root=root)})

    import dataclasses
    return dataclasses.replace(deps, build_evidence=build_evidence)


def _start(sd, slurm, deps, run, job_id, nodes, state="FAILED"):
    run_pass([run], slurm, ScriptedPolicy(decision(Action.OBSERVE)), ScriptedPolicy(decision(Action.OBSERVE)),
             sd, True, NOW, deps=deps)
    slurm.set(job_id, state, nodes=tuple(nodes))


def test_node_failing_two_runs_is_excluded_on_their_first_failure(tmp_path):
    sd = str(tmp_path / "state")
    world = S.World()
    deps = _nccl_deps(world)
    slurm = FakeSlurm()
    a, b = make_run("ra"), make_run("rb")
    _start(sd, slurm, deps, a, "1000", ["c1", "c2"])
    _start(sd, slurm, deps, b, "1001", ["c2", "c3"])
    rules = RulePolicy()
    rep = run_pass([a, b], slurm, rules, rules, sd, True, NOW + 60, deps=deps)
    assert rep.suspect_nodes.keys() == {"c2"}
    # both runs retry without c2, including the one observed before the other's failure was recorded
    retries = [args for _s, _e, args in slurm.submitted[2:]]
    assert len(retries) == 2 and all("--exclude=c2" in a for a in retries)
    assert {r.action for r in rep.runs} == {"retry_with_change"}


def test_code_exceptions_on_a_shared_node_do_not_implicate_it(tmp_path):
    sd = str(tmp_path / "state")
    world = S.World()
    deps = S.make_deps(world)  # fingerprint root "slurm:FAILED": no node-like error
    slurm = FakeSlurm()
    a, b = make_run("ra"), make_run("rb")
    _start(sd, slurm, deps, a, "1000", ["c1"])
    _start(sd, slurm, deps, b, "1001", ["c1"])
    rules = RulePolicy()
    rep = run_pass([a, b], slurm, rules, rules, sd, True, NOW + 60, deps=deps)
    assert rep.suspect_nodes == {}


def test_node_event_cli_feeds_the_next_pass(tmp_path, capsys):
    sd = str(tmp_path / "state")
    assert main(["node-event", "--state-dir", sd, "--event", "drain", "--nodes", "c[1-2],gpu7",
                 "--detail", "Kill task failed"]) == 0
    slurm, run = FakeSlurm(), make_run()
    world = S.World()
    deps = S.make_deps(world)
    _start(sd, slurm, deps, run, "1000", ["c2"], state="RUNNING")
    rep = run_pass([run], slurm, ScriptedPolicy(decision(Action.OBSERVE)), ScriptedPolicy(decision(Action.OBSERVE)),
                   sd, True, NOW + 60, deps=deps)
    assert set(rep.suspect_nodes) == {"c1", "c2", "gpu7"} and "drain" in rep.suspect_nodes["c2"]
    assert fleet_mod.take_node_events(sd, fleet_mod.Fleet([], [])) == 0  # the spool was emptied


def test_triggers_command_prints_valid_shell(tmp_path, capsys):
    assert main(["triggers", "--state-dir", str(tmp_path / "state")]) == 0
    text = capsys.readouterr().out
    assert text.count("strigger --set --node") == 3 and "--drained" in text and "--flags=PERM" in text
    r = subprocess.run(["bash", "-n"], input=text, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


# ----------------------------------------------------------------- slurm call counting


def test_real_slurm_counts_calls_per_pass(tmp_path):
    def runner(argv, timeout):
        if argv[0] == "squeue":
            return 0, "", ""
        if argv[0] == "sacct":
            return 0, "1000|COMPLETED|0:0|||||||\n", ""
        if argv[:2] == ["scontrol", "ping"]:
            return 0, "Slurmctld(primary) at ctl is UP\n", ""
        return 0, "", ""

    slurm = RealSlurm(runner=runner)
    slurm.query_many(["1000"])
    slurm.ping()
    assert slurm.calls["squeue"] == 1 and slurm.calls["scontrol"] == 1
    sd = str(tmp_path / "state")
    run = make_run()
    rep = run_pass([run], slurm, ScriptedPolicy(decision(Action.OBSERVE)), ScriptedPolicy(decision(Action.OBSERVE)),
                   sd, False, NOW, deps=S.make_deps(S.World()))
    assert isinstance(rep.slurm_calls, dict)
    assert all(v > 0 for v in rep.slurm_calls.values())
