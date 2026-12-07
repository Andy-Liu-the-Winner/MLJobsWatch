"""Phase 1 of the repair-loop rework: the probe sandbox, a clean base per try, keeping the best
try, fail-fast verification, the cache-friendly prompt order and cached-token pricing."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys

from mljobwatch.llm.client import LLMResponse
from mljobwatch.repair import sandbox
from mljobwatch.repair.contract import parse_contract
from mljobwatch.repair.loop import RepairConfig, RepairHarness
from mljobwatch.repair.verify import run_and_verify

from .test_contract_guard import CONTRACT
from .test_loop import FIX, INSTRUCTION, FakeWorkstation, ScriptedLLM, _try, run, submit

COMMENT = {"kind": "code_edit", "path": "/ops/src/trainer/data.py", "old_text": "def f(n):",
           "new_text": "def f(n):  # checked"}
EV = {"file": "evidence/repo", "line": 1}


class ProbeWorkstation(FakeWorkstation):
    """Records probe commands; can pretend a probe changed the real /ops."""

    def __init__(self, restore_changes=()):
        super().__init__()
        self.restore_changes = list(restore_changes)

    async def run(self, command: str, timeout_s: int = 60):
        if command.startswith("rm -rf /tmp/mljw-sandbox /tmp/mljw-ops-ref"):
            self.commands.append(command)
            return 0, "sandbox ready\n"
        if "timeout -k 5" in command:
            self.commands.append(command)
            return 0, "4 ranks, vocab 32000\n"
        if command.startswith("python3 -c") and "filecmp" in command:
            self.commands.append(command)
            return 0, json.dumps(self.restore_changes) + "\n"
        return await super().run(command, timeout_s)


# ---------------------------------------------------------------- probe


def test_probe_runs_in_the_sandbox_and_is_citable(tmp_path):
    ws = ProbeWorkstation()
    llm = ScriptedLLM([
        [("probe", {"command": "python -c 'import trainer'"})],
        [("probe", {"command": "ls"})],
        [submit([FIX], cites=[{"file": "probe/1", "line": 1}])],
    ])
    h, out = run(ws, llm, tmp_path)
    assert out.verified and out.probes == 2 and out.probe_restores == 0
    setups = [c for c in ws.commands if c.startswith("rm -rf /tmp/mljw-sandbox /tmp/mljw-ops-ref")]
    assert len(setups) == 1  # the sandbox is made once
    probe = next(c for c in ws.commands if "timeout -k 5" in c)
    assert "cd /tmp/mljw-sandbox" in probe and "PATH=/tmp/mljw-shims:$PATH" in probe
    shown = llm.seen[1][-1]["results"][0]["content"]
    assert "cite as probe/1" in shown and "vocab 32000" in shown


def test_probe_that_changes_ops_is_undone_and_reported(tmp_path):
    ws = ProbeWorkstation(restore_changes=[["changed", "src/trainer/data.py", "restored"]])
    llm = ScriptedLLM([
        [("probe", {"command": "sed -i s/n+1/n/ /ops/src/trainer/data.py"})],
        [submit([FIX], cites=[EV])],
    ])
    h, out = run(ws, llm, tmp_path)
    assert out.probe_restores == 1
    shown = llm.seen[1][-1]["results"][0]["content"]
    assert "changed the real /ops" in shown and "src/trainer/data.py" in shown


def test_harness_writes_are_mirrored_into_the_reference_copy(tmp_path):
    """After the sandbox exists, every harness write to /ops also updates the reference copy, so the
    probe check never undoes the harness's own edits."""
    ws = ProbeWorkstation()
    llm = ScriptedLLM([
        [("probe", {"command": "true"})],
        [_try([FIX])],
        [submit([], cites=[{"file": "try/1", "line": 1}])],
    ])
    run(ws, llm, tmp_path)
    syncs = [c for c in ws.commands if "/tmp/mljw-ops-ref/src/trainer/data.py" in c]
    assert syncs


def test_restore_script_puts_ops_back(tmp_path):
    ops, ref = tmp_path / "ops", tmp_path / "ref"
    for root in (ops, ref):
        (root / "src").mkdir(parents=True)
        (root / "src" / "a.py").write_text("x = 1\n")
        (root / "keep.txt").write_text("k\n")
    (ops / "src" / "a.py").write_text("x = 2\n")  # changed by a probe
    (ops / "new.txt").write_text("n\n")  # added by a probe
    (ops / "keep.txt").unlink()  # deleted by a probe
    (ops / ".git").mkdir()
    (ops / ".git" / "index").write_text("ignored\n")
    out = subprocess.run([sys.executable, "-c", sandbox._RESTORE_PY, str(ops), str(ref)],
                         capture_output=True, text=True, check=True).stdout
    changes = {(c[0], c[1]) for c in sandbox.parse_restore(out)}
    assert changes == {("changed", "src/a.py"), ("added", "new.txt"), ("deleted", "keep.txt")}
    assert (ops / "src" / "a.py").read_text() == "x = 1\n"
    assert not (ops / "new.txt").exists() and (ops / "keep.txt").read_text() == "k\n"


def test_shims_block_cluster_changes_and_pass_reads(tmp_path):
    real = tmp_path / "bin"
    real.mkdir()
    (real / "scontrol").write_text("#!/bin/sh\necho real scontrol \"$@\"\n")
    (real / "scontrol").chmod(0o755)
    shim = tmp_path / "scontrol"
    shim.write_text(sandbox._PARTIAL_SH.format(name="scontrol", allowed="show|ping", allowed_words="show, ping",
                                               real=str(real / "scontrol")))
    shim.chmod(0o755)
    ok = subprocess.run([str(shim), "show", "job"], capture_output=True, text=True)
    assert ok.returncode == 0 and "real scontrol show job" in ok.stdout
    bad = subprocess.run([str(shim), "update", "NodeName=c1", "State=RESUME"], capture_output=True, text=True)
    assert bad.returncode == 126 and "blocked" in bad.stderr
    block = tmp_path / "scancel"
    block.write_text(sandbox._BLOCK_SH.format(name="scancel"))
    block.chmod(0o755)
    r = subprocess.run([str(block), "123"], capture_output=True, text=True)
    assert r.returncode == 126 and "scancel" in r.stderr


def test_setup_command_is_valid_shell():
    r = subprocess.run(["bash", "-n", "-c", sandbox.setup_command()], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


# ---------------------------------------------------------------- tries


def test_each_try_starts_from_the_original_repository(tmp_path):
    ws = FakeWorkstation()
    llm = ScriptedLLM([
        [_try([COMMENT])],  # try 1: wrong idea, fails
        [_try([FIX])],  # try 2: from clean, so the comment from try 1 is gone
        [submit([], cites=[{"file": "try/2", "line": 1}])],
    ])
    h, out = run(ws, llm, tmp_path)
    data = ws.files["/ops/src/trainer/data.py"]
    assert out.verified and ws.fixed() and "# checked" not in data
    second = llm.seen[2][-1]["results"][0]["content"]
    assert "try 2, built on the original repository" in second and "try 1: " in second


def test_build_on_an_earlier_try(tmp_path):
    ws = FakeWorkstation()
    llm = ScriptedLLM([
        [_try([COMMENT])],
        [("try_fix", {"hypothesis": "also fix the range", "edits": [FIX], "build_on": 1})],
        [submit([], cites=[{"file": "try/2", "line": 1}])],
    ])
    h, out = run(ws, llm, tmp_path)
    data = ws.files["/ops/src/trainer/data.py"]
    assert out.verified and ws.fixed() and "# checked" in data


def test_bad_build_on_is_refused(tmp_path):
    ws = FakeWorkstation()
    llm = ScriptedLLM([
        [("try_fix", {"hypothesis": "h", "edits": [FIX], "build_on": 3})],
        [submit([FIX], cites=[EV])],
    ])
    h, out = run(ws, llm, tmp_path)
    assert "no earlier try" in llm.seen[1][-1]["results"][0]["content"]
    assert out.verified


def test_final_decision_keeps_the_passing_try(tmp_path):
    ws = FakeWorkstation()
    llm = ScriptedLLM([
        [_try([FIX])],  # try 1 passes
        [_try([COMMENT])],  # try 2 (from clean) fails
        [submit([], cites=[{"file": "try/1", "line": 1}])],
    ])
    h, out = run(ws, llm, tmp_path)
    assert ws.fixed() and "# checked" not in ws.files["/ops/src/trainer/data.py"]
    assert out.verified and out.stop_reason == "verified"
    kinds = [json.loads(line)["type"] for line in (tmp_path / "audit.jsonl").read_text().splitlines()]
    assert "keep_best_try" in kinds


def test_citations_not_required_after_a_passing_try(tmp_path):
    ws = FakeWorkstation()
    llm = ScriptedLLM([
        [_try([FIX])],
        [submit([], cites=[{"file": "nowhere", "line": 99}])],
    ])
    h, out = run(ws, llm, tmp_path)
    assert out.verified and out.guard_rejections == 0


# ---------------------------------------------------------------- fail fast


class CrashWorkstation(FakeWorkstation):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind

    async def run(self, command: str, timeout_s: int = 60):
        if command.startswith("squeue -h -j"):
            self.commands.append(command)
            return 0, f"{100 + self.submitted}|RUNNING|None\n"  # never leaves the queue by itself
        if "grep -c '^Traceback'" in command:
            return 0, ("1\n" if self.kind == "traceback" else "0\n")
        if "grep -cE" in command and "rank*.jsonl" in command:
            return 0, ("5\n" if self.kind == "nan" else "0\n")
        return await super().run(command, timeout_s)


def _verify(ws, **kw):
    return asyncio.run(run_and_verify(ws, parse_contract(CONTRACT), "train", INSTRUCTION, False, 300, **kw))


def test_fail_fast_stops_a_diverging_job():
    ws = CrashWorkstation("nan")
    vr = _verify(ws)
    ended = next(c for c in vr.checks if c.name == "job ended")
    assert not ended.ok and "non-finite loss" in ended.detail
    assert any(c.startswith("scancel -u svc-train") for c in ws.commands[3:])


def test_fail_fast_stops_a_crashed_job_once_training_stops():
    ws = CrashWorkstation("traceback")
    vr = _verify(ws, crash_grace_s=0)
    ended = next(c for c in vr.checks if c.name == "job ended")
    assert not ended.ok and "printed a traceback" in ended.detail
    assert "traceback in job" in vr.evidence


# ---------------------------------------------------------------- prompt and cost


def test_evidence_comes_first_in_every_round(tmp_path):
    ws = FakeWorkstation()
    llm = ScriptedLLM([[submit([FIX], cites=[EV])]])
    run(ws, llm, tmp_path)
    first = llm.seen[0][0]["content"]
    assert first.startswith("# Evidence collected by the harness")
    assert first.index("# Evidence") < first.index("# Task (round 1")


class CachedLLM(ScriptedLLM):
    def complete(self, system, messages, tools, timeout_s=None):
        r = super().complete(system, messages, tools, timeout_s)
        return LLMResponse(text=r.text, tool_calls=r.tool_calls, input_tokens=1000, output_tokens=100,
                           model=r.model, cached_input_tokens=800)


def test_cached_tokens_are_counted_and_priced(tmp_path):
    ws = FakeWorkstation()
    llm = CachedLLM([[submit([FIX], cites=[EV])]])
    h = RepairHarness(ws, llm, RepairConfig(price_cached_in_per_mtok=0.0), audit_path=tmp_path / "a.jsonl")
    out = asyncio.run(h.run(INSTRUCTION))
    assert out.cached_input_tokens == 800
    # 200 uncached input at $0.22/M + 100 output at $0.66/M
    assert out.cost_usd == round((200 * 0.22 + 100 * 0.66) / 1e6, 4)
    h2 = RepairHarness(FakeWorkstation(), CachedLLM([[submit([FIX], cites=[EV])]]), RepairConfig(),
                       audit_path=tmp_path / "b.jsonl")
    out2 = asyncio.run(h2.run(INSTRUCTION))
    assert out2.cost_usd == round((1000 * 0.22 + 100 * 0.66) / 1e6, 4)  # no discount unless configured


def test_probe_is_offered_alongside_the_read_tools(tmp_path):
    ws = FakeWorkstation()
    llm = ScriptedLLM([[submit([FIX], cites=[EV])]])
    run(ws, llm, tmp_path)
    assert {"read_file", "grep", "run_command", "probe", "try_fix", "submit_decision"} <= set(llm.offered[0])


assert os.sep == "/"  # the restore test uses POSIX paths


def test_best_try_is_kept_when_time_runs_out(tmp_path):
    """The model never submits: the round ends after a failing try 2, but try 1 had passed."""
    ws = FakeWorkstation()
    llm = ScriptedLLM([[_try([FIX])], [_try([COMMENT])], [], [], []])
    h, out = run(ws, llm, tmp_path, max_rounds=1)
    assert ws.fixed() and "# checked" not in ws.files["/ops/src/trainer/data.py"]
    assert out.verified
