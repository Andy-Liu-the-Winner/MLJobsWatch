"""Phase 3: the adaptive tool library (propose, validate, register, use, approve, promote, prune)."""

from __future__ import annotations

import asyncio
import json

import pytest

from mljobwatch.cli import main
from mljobwatch.library import LibraryError, ToolEntry, ToolLibrary, run_detector
from mljobwatch.repair.loop import RepairConfig, RepairHarness
from mljobwatch.runner import PassReport, _detector_alerts
from mljobwatch.types import FixKind, RunConfig

from .test_loop import FIX, INSTRUCTION, FakeWorkstation, ScriptedLLM, _try, submit

EV = {"file": "evidence/repo", "line": 1}
TOOL = {"name": "shard_index_range", "description": "Prints the index range each data shard is read with, to spot "
        "off-by-one reads past the shard end.", "script": "#!/bin/bash\ngrep -rn 'range(' src | head -20\n",
        "args": [{"name": "path", "description": "directory to scan"}], "example_args": ["src"],
        "expect": ["range(n + 1)"]}


class LibWorkstation(FakeWorkstation):
    """Answers sandbox commands; `outputs` maps a command substring to (exit code, output)."""

    def __init__(self, outputs=None, restore=()):
        super().__init__()
        self.outputs = dict(outputs or {})
        self.restore = list(restore)

    async def run(self, command: str, timeout_s: int = 60):
        if command.startswith("rm -rf /tmp/mljw-sandbox /tmp/mljw-ops-ref"):
            return 0, "sandbox ready\n"
        if "filecmp" in command:
            return 0, json.dumps(self.restore) + "\n"
        if "timeout -k 5" in command:
            self.commands.append(command)
            for key, res in self.outputs.items():
                if key in command:
                    return res
            return 0, ""
        return await super().run(command, timeout_s)


def harness(ws, llm, tmp_path, lib, mode, **cfg):
    h = RepairHarness(ws, llm, RepairConfig(**cfg), audit_path=tmp_path / "audit.jsonl", library=lib,
                      library_mode=mode, task_id="task-a")
    return h, asyncio.run(h.run(INSTRUCTION))


# ---------------------------------------------------------------- proposals


def test_proposal_checks():
    e, _s, problems = ToolLibrary.check_proposal(TOOL)
    assert e is not None and problems == [] and e.status == "active"
    bad = dict(TOOL, name="X", expect=[], example_args=[])
    e, _s, problems = ToolLibrary.check_proposal(bad)
    assert e is None and len(problems) == 3
    w, _s, _p = ToolLibrary.check_proposal(dict(TOOL, level="write"))
    assert w.status == "pending_approval"
    _e, _s, p = ToolLibrary.check_proposal(dict(TOOL, level="detector"))
    assert any("promoted by a person" in x for x in p)


def test_validation_rules():
    e, _s, _p = ToolLibrary.check_proposal(TOOL)
    assert ToolLibrary.validation_problems(e, 0, "x range(n + 1) y", False) == []
    assert len(ToolLibrary.validation_problems(e, 1, "nothing", True)) == 3
    w, _s, _p = ToolLibrary.check_proposal(dict(TOOL, level="write"))
    assert ToolLibrary.validation_problems(w, 0, "range(n + 1)\nnot json", False)


def test_library_lifecycle(tmp_path):
    lib = ToolLibrary(str(tmp_path / "lib"))
    e, script, _p = ToolLibrary.check_proposal(TOOL)
    lib.add(e, script)
    with pytest.raises(LibraryError):
        lib.add(e, script)
    assert [x.name for x in lib.usable()] == ["shard_index_range"]
    lib.record_trial({"shard_index_range": (3, 1)}, solved=True)
    got = lib.entries()["shard_index_range"]
    assert (got.uses, got.calls, got.failed_calls, got.solved_uses) == (1, 3, 1, 1)
    lib.promote("shard_index_range", "alice", source="training", severity="critical")
    got = lib.entries()["shard_index_range"]
    assert (got.level, got.approved_by, got.severity) == ("detector", "alice", "critical")
    w, ws, _p = ToolLibrary.check_proposal(dict(TOOL, name="fix_shard_range", level="write"))
    lib.add(w, ws)
    assert "fix_shard_range" not in {x.name for x in lib.usable()}  # waits for a person
    with pytest.raises(LibraryError):
        lib.promote("fix_shard_range", "alice")
    lib.approve("fix_shard_range", "bob")
    assert "fix_shard_range" in {x.name for x in lib.usable()}


def test_prune_retires_unhelpful_and_failing_tools(tmp_path):
    lib = ToolLibrary(str(tmp_path / "lib"))
    for n in ("never_helps", "often_fails", "good_tool"):
        e, s, _p = ToolLibrary.check_proposal(dict(TOOL, name=n))
        lib.add(e, s)
    for _ in range(5):
        lib.record_trial({"never_helps": (1, 0)}, solved=False)
        lib.record_trial({"often_fails": (2, 2), "good_tool": (1, 0)}, solved=True)
    assert sorted(lib.prune(min_uses=5)) == ["never_helps", "often_fails"]
    assert [x.name for x in lib.usable()] == ["good_tool"]


# ---------------------------------------------------------------- harness: learn


def test_learn_mode_saves_a_validated_tool(tmp_path):
    lib = ToolLibrary(str(tmp_path / "lib"))
    ws = LibWorkstation({"candidate-shard_index_range.sh": (0, "src/trainer/data.py:2: range(n + 1)\n")})
    llm = ScriptedLLM([
        [_try([FIX])],
        [("save_tool", TOOL)],
        [submit([], cites=[EV])],
    ])
    h, out = harness(ws, llm, tmp_path, lib, "learn")
    assert out.verified and out.tools_saved == ["shard_index_range"]
    assert "Saved shard_index_range" in llm.seen[2][-1]["results"][0]["content"]
    saved = lib.entries()["shard_index_range"]
    assert saved.source_task == "task-a" and lib.script("shard_index_range") == TOOL["script"]
    assert "save_tool" in llm.offered[0]


def test_tool_that_fails_validation_is_not_saved(tmp_path):
    lib = ToolLibrary(str(tmp_path / "lib"))
    ws = LibWorkstation({"candidate-shard_index_range.sh": (0, "nothing found\n")})
    llm = ScriptedLLM([[_try([FIX])], [("save_tool", TOOL)], [submit([], cites=[EV])]])
    h, out = harness(ws, llm, tmp_path, lib, "learn")
    assert out.tools_saved == [] and lib.entries() == {}
    assert "does not contain" in llm.seen[2][-1]["results"][0]["content"]


def test_tool_that_writes_ops_is_not_saved(tmp_path):
    lib = ToolLibrary(str(tmp_path / "lib"))
    ws = LibWorkstation({"candidate-shard_index_range.sh": (0, "range(n + 1)\n")},
                        restore=[["changed", "src/trainer/data.py", "restored"]])
    llm = ScriptedLLM([[_try([FIX])], [("save_tool", TOOL)], [submit([], cites=[EV])]])
    h, out = harness(ws, llm, tmp_path, lib, "learn")
    assert out.tools_saved == [] and "changed the real /ops" in llm.seen[2][-1]["results"][0]["content"]


# ---------------------------------------------------------------- harness: use


def _lib_with(tmp_path, **over):
    lib = ToolLibrary(str(tmp_path / "lib"))
    e, s, _p = ToolLibrary.check_proposal(dict(TOOL, **over))
    lib.add(e, s)
    return lib


def test_use_mode_offers_tools_runs_them_and_counts_use(tmp_path):
    lib = _lib_with(tmp_path)
    ws = LibWorkstation({"/tmp/mljw-lib/shard_index_range.sh": (0, "src/trainer/data.py:2: range(n + 1)\n")})
    llm = ScriptedLLM([
        [("lib_shard_index_range", {"path": "src"})],
        [submit([FIX], cites=[{"file": "probe/1", "line": 1}])],
    ])
    h, out = harness(ws, llm, tmp_path, lib, "use")
    assert "lib_shard_index_range" in llm.offered[0] and "save_tool" not in llm.offered[0]
    shown = llm.seen[1][-1]["results"][0]["content"]
    assert "range(n + 1)" in shown and "cite as probe/1" in shown
    assert any("bash /tmp/mljw-lib/shard_index_range.sh src" in c for c in ws.commands)
    assert out.verified and out.lib_calls == 1
    e = lib.entries()["shard_index_range"]
    assert (e.uses, e.calls, e.solved_uses) == (1, 1, 1)
    assert "lib_shard_index_range" in llm.seen[0][0]["content"]  # listed in the prompt


def test_off_mode_offers_nothing(tmp_path):
    lib = _lib_with(tmp_path)
    llm = ScriptedLLM([[submit([FIX], cites=[EV])]])
    harness(FakeWorkstation(), llm, tmp_path, lib, "off")
    assert not any(n.startswith("lib_") or n == "save_tool" for n in llm.offered[0])


def test_approved_write_tool_goes_through_try_fix(tmp_path):
    lib = _lib_with(tmp_path, name="fix_shard_range", level="write")
    edits = json.dumps([{"kind": "code_edit", "path": "/ops/src/trainer/data.py", "old_text": "range(n + 1)",
                         "new_text": "range(n)"}])
    ws = LibWorkstation({"/tmp/mljw-lib/fix_shard_range.sh": (0, f"found it\n{edits}\n")})
    llm = ScriptedLLM([[submit([FIX], cites=[EV])]])
    harness(ws, llm, tmp_path, lib, "use")
    assert "lib_fix_shard_range" not in llm.offered[0]  # not approved yet
    lib.approve("fix_shard_range", "bob")
    ws = LibWorkstation({"/tmp/mljw-lib/fix_shard_range.sh": (0, f"found it\n{edits}\n")})
    llm = ScriptedLLM([[("lib_fix_shard_range", {"path": "src"})], [submit([], cites=[EV])]])
    h, out = harness(ws, llm, tmp_path, lib, "use")
    assert ws.fixed() and out.verified and out.tries == 1
    assert "sent through try_fix" in llm.seen[1][-1]["results"][0]["content"]


# ---------------------------------------------------------------- monitor detectors


def _run(tmp_path) -> RunConfig:
    return RunConfig(run_id="r1", sbatch_script="/x/s.sbatch", run_dir=str(tmp_path), metrics_path=str(tmp_path / "m.jsonl"),
                     manifest_path=str(tmp_path / "c.json"), log_glob=str(tmp_path / "{job_id}.log"),
                     allowed_fixes=tuple(FixKind))


def test_promoted_detector_raises_monitor_alerts(tmp_path):
    lib = ToolLibrary(str(tmp_path / "lib"))
    script = ('#!/bin/bash\nif grep -q NaN "$METRICS_PATH" 2>/dev/null; then '
              'echo "{\\"alert\\": true, \\"detail\\": \\"NaN in $JOB_ID\\"}"; else echo "{\\"alert\\": false}"; fi\n')
    e = ToolEntry(name="nan_in_metrics", description="Flags NaN values written to the metrics file of a run.")
    lib.add(e, script)
    run = _run(tmp_path)
    (tmp_path / "m.jsonl").write_text('{"step": 1, "loss": NaN}\n')
    rep = PassReport()
    assert _detector_alerts(lib, run, "42", 0.0, rep) == []  # not promoted: not run
    lib.promote("nan_in_metrics", "alice", source="training", severity="critical")
    alerts = _detector_alerts(lib, run, "42", 0.0, rep)
    assert [(a.name, a.severity.value, a.detail, a.origin) for a in alerts] == \
        [("tool_nan_in_metrics", "critical", "NaN in 42", "detector")]
    (tmp_path / "m.jsonl").write_text('{"step": 1, "loss": 0.5}\n')
    assert _detector_alerts(lib, run, "42", 0.0, rep) == [] and rep.errors == []


def test_broken_detector_is_reported_not_raised(tmp_path):
    lib = ToolLibrary(str(tmp_path / "lib"))
    lib.add(ToolEntry(name="broken_check", description="A detector whose output is not the JSON contract."),
            "#!/bin/bash\necho hello\n")
    lib.promote("broken_check", "alice")
    res, err = run_detector(lib, lib.entries()["broken_check"], {})
    assert res is None and "JSON" in err
    rep = PassReport()
    assert _detector_alerts(lib, _run(tmp_path), "1", 0.0, rep) == []
    assert rep.errors and "broken_check" in rep.errors[0]


# ---------------------------------------------------------------- CLI


def test_tools_cli(tmp_path, capsys):
    lib = _lib_with(tmp_path)
    d = lib.root
    assert main(["tools", "list", "--library", d]) == 0
    assert "shard_index_range" in capsys.readouterr().out
    assert main(["tools", "promote", "shard_index_range", "--library", d, "--by", "alice"]) == 0
    assert "level=detector" in capsys.readouterr().out
    assert main(["tools", "show", "shard_index_range", "--library", d]) == 0
    assert "grep -rn" in capsys.readouterr().out
    assert main(["tools", "retire", "shard_index_range", "--library", d]) == 0
    assert main(["tools", "approve", "missing_tool", "--library", d]) == 3


def test_brokenml_run_gives_the_library_to_the_harness_only(tmp_path, monkeypatch):
    import subprocess

    from mljobwatch.eval.brokenml import run_matrix

    seen = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, cwd, env, check: seen.append((cmd, env)))
    (tmp_path / "runs" / "jobs").mkdir(parents=True)
    run_matrix(str(tmp_path), ["t1"], "m", "e3", 20.0, ".env", ["harness", "shell"], 0.22, 0.66,
               log=lambda m: None, library_dir=str(tmp_path / "lib"), library_mode="use")
    by_agent = {cmd[cmd.index("--agent") + 1]: env for cmd, env in seen}
    harness_env = by_agent["mljobwatch.repair.harbor_agent:MLJobsWatchRepairAgent"]
    assert harness_env["MLJW_LIBRARY_MODE"] == "use" and harness_env["MLJW_LIBRARY_DIR"].endswith("lib")
    assert "MLJW_LIBRARY_DIR" not in by_agent["terminus-2"]
