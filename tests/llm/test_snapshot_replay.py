"""Decision-time snapshots and recorded tool calls: replay with no live files, unrecorded
calls give "unavailable", and a recorded LLM decision replays exactly."""

import os
import shutil

from mljobwatch.audit import audit_path
from mljobwatch.llm.client import LLMResponse, ToolCall
from mljobwatch.llm.policy import LLMPolicy
from mljobwatch.llm.snapshot_tools import SnapshotTools
from mljobwatch.replay import replay
from mljobwatch.types import PolicyInput

from e2e.env import T0, TRACEBACK, Env

from .test_llm import FakeClient, submit, tool


def failed_run(env):
    env.tick(T0)
    env.manifest([10])
    env.job("9000001", "RUNNING", start=T0 + 10)
    path = env.log("9000001", [f"step {i} loss 0.5" for i in range(60)] + TRACEBACK + ["done"])
    env.metrics([(10, 0.5, T0 + 12), (12, 0.4, T0 + 13)])
    env.job("9000001", "FAILED", start=T0 + 10, end=T0 + 20, exit_code=1)
    return path


def decision_lines(env):
    return [r for r in env.audit_lines() if r["kind"] == "decision"]


def test_llm_decision_records_snapshot_and_trace_then_replays_without_files(tmp_path):
    env = Env(tmp_path)
    path = failed_run(env)
    client = FakeClient([
        tool("read_lines", file=path, start=1, end=5),
        tool("node_status"),
        submit(path, 2, action="escalate", failure_domain="workload", retry_outlook="cannot_recover",
               evidence_status="established"),
    ])
    env.tick(T0 + 30, policy=LLMPolicy(client, env.rules))
    rec = decision_lines(env)[-1]
    snap = rec["policy_input"]["snapshot"]
    assert set(snap["sources"]) == {"scheduler", "resources", "training", "process", "storage"}
    assert path in snap["files"]
    trace = rec["llm_trace"]
    assert [c["name"] for c in trace["tool_calls"]] == ["read_lines", "node_status"]
    assert trace["tool_calls"][0]["result"].startswith("1: ")
    assert len(trace["responses"]) == 3
    assert "trace" not in rec["decision"]["meta"]

    shutil.rmtree(env.run_dir)  # replay must not need the run's files
    out = replay(audit_path(env.sd, "e2e"), "recorded")
    assert len(out) == len(decision_lines(env))
    r = out[-1]
    assert r["decision"]["action"] == rec["decision"]["action"]
    assert r["decision"]["diagnosis"] == rec["decision"]["diagnosis"]
    assert "fallback" not in r["decision"]["meta"]
    assert r["llm_trace"]["tool_calls"] == trace["tool_calls"]


def test_new_model_in_replay_gets_snapshot_answers_and_unavailable_outside(tmp_path):
    env = Env(tmp_path)
    path = failed_run(env)
    env.tick(T0 + 30)  # rules decide; the snapshot is recorded anyway
    shutil.rmtree(env.run_dir)
    client = FakeClient([
        tool("read_lines", file=path, start=61, end=64),
        tool("read_lines", file="/etc/passwd", start=1, end=2),
        submit(path, 62),
    ])
    pol = LLMPolicy(client, env.rules)
    out = replay(audit_path(env.sd, "e2e"), pol)
    tc = out[-1]["llm_trace"]["tool_calls"]
    assert tc[0]["is_error"] is False and "Traceback" in tc[0]["result"]
    assert tc[1]["is_error"] is True and tc[1]["result"].startswith("refused")
    assert out[-1]["decision"]["action"] == "retry" and "fallback" not in out[-1]["decision"]["meta"]


def snapshot_input(inp, files):
    return PolicyInput(**{**inp.__dict__, "snapshot": {"sources": {}, "alerts": [], "files": files}})


def test_unrecorded_lines_are_unavailable_and_recorded_calls_win(inp):
    f = inp.evidence.excerpts[0].file
    files = {f: {"n_lines": 100, "segments": [{"start": 1, "lines": [f"x{i}" for i in range(1, 11)]}]}}
    t = SnapshotTools(snapshot_input(inp, files))
    text, err = t.execute("read_lines", {"file": f, "start": 50, "end": 55})
    assert err and text.startswith("unavailable")
    text, err = t.execute("read_lines", {"file": f, "start": 2, "end": 3})
    assert not err and text == "2: x2\n3: x3"
    rec = [{"name": "read_lines", "input": {"file": f, "start": 50, "end": 51}, "result": "50: boom\n51: bang",
            "is_error": False}]
    t2 = SnapshotTools(snapshot_input(inp, files), recorded=rec)
    text, err = t2.execute("read_lines", {"file": f, "start": 50, "end": 51})
    assert text == "50: boom\n51: bang" and not err
    assert t2.read_ranges == [{"file": f, "start_line": 50, "end_line": 50}, {"file": f, "start_line": 51, "end_line": 51}]
    assert t2.calls[0]["result"] == "50: boom\n51: bang"


def test_recorded_client_out_of_replies_falls_back(inp):
    from mljobwatch.replay import recorded_policy

    d = recorded_policy({"responses": []}).decide(snapshot_input(inp, {}))
    assert d.meta["fallback"].startswith("api_error") and d.policy_name == "llm"
