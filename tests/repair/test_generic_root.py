"""Repair mode outside BrokenML: a custom repository root, with evidence, contract and verifier
given by the caller (the fix worker)."""

from __future__ import annotations

import asyncio
import json
import shlex
import subprocess
import sys

from mljobwatch.repair import sandbox
from mljobwatch.repair.contract import Contract
from mljobwatch.repair.executor import LocalExecutor
from mljobwatch.repair.guard import Edit, EditKind, check_edits
from mljobwatch.repair.loop import _SNAPSHOT_PY, RepairConfig, RepairHarness
from mljobwatch.repair.sources import Evidence
from mljobwatch.repair.verify import Check, VerifyResult

from .test_loop import ScriptedLLM

BUGGY = "def batches(n):\n    return list(range(n + 1))\n"
FIXED = "def batches(n):\n    return list(range(n))\n"
CONFIG = "lr: 0.001\nbatch_size: 32\n"
TRACE = "Traceback (most recent call last):\n  File \"src/data.py\", line 2\nIndexError: index out of range\n"
DIAG = {
    "failure_domain": "code", "evidence_status": "established",
    "mechanism": "batches() returns n + 1 indices, so the loader indexes one past the end of the shard.",
    "principle": "Indices must stay inside the data they index.",
    "evidence": "IndexError in the training log",
    "citations": [{"file": "evidence/training", "line": 3}],
}


class RecordingExecutor(LocalExecutor):
    def __init__(self):
        self.commands: list[str] = []

    async def run(self, command: str, timeout_s: int = 60):
        self.commands.append(command)
        return await super().run(command, timeout_s)


class SystemRecordingLLM(ScriptedLLM):
    def __init__(self, turns):
        super().__init__(turns)
        self.systems: list[str] = []
        self.tool_texts: list[str] = []

    def complete(self, system, messages, tools, timeout_s=None):
        self.systems.append(system)
        self.tool_texts.append(json.dumps(tools))
        return super().complete(system, messages, tools, timeout_s)


def make_repo(tmp_path):
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "configs").mkdir()
    (repo / "src" / "data.py").write_text(BUGGY)
    (repo / "configs" / "train.yaml").write_text(CONFIG)
    for cmd in (["git", "init", "-q"], ["git", "add", "-A"],
                ["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "init"]):
        subprocess.run(cmd, cwd=repo, check=True, capture_output=True)
    return repo


def evidence():
    return Evidence.from_sections("train", {"scheduler": "job 7 FAILED exit 1:0", "training": TRACE})


def canary(repo, calls):
    async def verify(cluster_changed: bool, budget_s: float) -> VerifyResult:
        calls.append((cluster_changed, budget_s))
        ok = (repo / "src" / "data.py").read_text() == FIXED
        return VerifyResult(ok=ok, checks=[Check("canary", ok, "20 steps" if ok else "IndexError")],
                            job_ids=["c1"], elapsed_s=1.0, evidence="" if ok else TRACE)
    return verify


def test_evidence_from_sections():
    ev = evidence()
    assert ev.job_name == "train" and ev.latest_job is None
    assert [s.name for s in ev.sections] == ["scheduler", "training"]
    assert ev.get("training").n_lines == 3 and "evidence/training" in ev.render()


def test_harness_edits_a_custom_root_with_injected_evidence_contract_and_verifier(tmp_path):
    repo = make_repo(tmp_path)
    root = str(repo)
    ex = RecordingExecutor()
    calls: list[tuple[bool, float]] = []
    fix = {"kind": "code_edit", "path": f"{root}/src/data.py", "old_text": "range(n + 1)", "new_text": "range(n)"}
    new_file = {"kind": "config_edit", "path": "configs/extra.yaml", "old_text": "", "new_text": "seed: 1\n"}
    llm = SystemRecordingLLM([
        [("read_file", {"path": f"{root}/src/data.py"})],
        [("submit_decision", {"action": "edit_and_rerun", **DIAG, "edits": [fix, new_file]})],
    ])
    h = RepairHarness(ex, llm, RepairConfig(repo_root=root, analysis_file=None),
                      audit_path=tmp_path / "audit.jsonl")
    out = asyncio.run(h.run("Fix the training job.", evidence=evidence(), contract=Contract(),
                            verifier=canary(repo, calls)))

    assert out.verified and out.stop_reason == "verified", out.stop_reason
    assert (repo / "src" / "data.py").read_text() == FIXED
    assert (repo / "configs" / "extra.yaml").read_text() == "seed: 1\n"
    assert not (repo / "ANALYSIS.md").exists()
    assert calls and calls[0][0] is False
    assert out.final_edits == [
        {"path": "configs/extra.yaml", "old": None, "new": "seed: 1\n"},
        {"path": "src/data.py", "old": BUGGY, "new": FIXED},
    ]
    assert out.files_changed == ["configs/extra.yaml", "src/data.py"]
    assert out.rounds == 1 and out.input_tokens == 2000 and out.output_tokens == 200 and out.cost_usd > 0
    # Nothing BrokenML-specific ran: no evidence collection, no CONTRACT.md, no ocb or Slurm commands.
    joined = "\n".join(ex.commands)
    for word in ("/ops", "CONTRACT.md", "ocb ", "scancel", "squeue", "sinfo"):
        assert word not in joined, word
    assert root in llm.systems[0] and "/ops" not in llm.systems[0]
    assert "/ops" not in llm.tool_texts[0]


def test_try_fix_uses_the_verifier_and_keeps_the_passing_try(tmp_path):
    repo = make_repo(tmp_path)
    root = str(repo)
    calls: list[tuple[bool, float]] = []
    wrong = {"kind": "code_edit", "path": "src/data.py", "old_text": "def batches(n):",
             "new_text": "def batches(n):  # checked"}
    fix = {"kind": "code_edit", "path": "src/data.py", "old_text": "range(n + 1)", "new_text": "range(n)"}
    llm = ScriptedLLM([
        [("try_fix", {"hypothesis": "a comment", "edits": [wrong]})],
        [("try_fix", {"hypothesis": "off by one", "edits": [fix]})],
        [("submit_decision", {"action": "edit_and_rerun", **DIAG, "edits": []})],
    ])
    h = RepairHarness(LocalExecutor(), llm, RepairConfig(repo_root=root))
    out = asyncio.run(h.run("Fix it.", evidence=evidence(), contract=Contract(), verifier=canary(repo, calls)))

    assert len(calls) == 2 and out.tries == 2 and out.tries_passed == 1
    assert out.verified and (repo / "src" / "data.py").read_text() == FIXED
    assert out.final_edits == [{"path": "src/data.py", "old": BUGGY, "new": FIXED}]
    # The analysis is written by default but is not part of the fix.
    assert (repo / "ANALYSIS.md").exists()
    shown = llm.seen[1][-1]["results"][0]["content"]
    assert "Some checks FAILED" in shown and "[FAIL] canary" in shown


def test_check_edits_rejects_paths_outside_a_custom_root():
    root = "/srv/train-repo"
    current = {"src/a.py": "x = 1\n"}

    def check(path):
        return check_edits([Edit(path, EditKind.CODE, old="x = 1", new="x = 2")], current, current, Contract(),
                           repo_root=root)

    assert check(f"{root}/src/a.py").ok
    assert check("src/a.py").ok
    for bad in ("/ops/src/a.py", "/srv/other/src/a.py", f"{root}/../etc/a.py"):
        r = check(bad)
        assert not r.ok and any(f"outside {root}" in x for x in r.reasons), (bad, r.reasons)


class FakeExecutor:
    def __init__(self):
        self.commands: list[str] = []
        self.files: dict[str, str] = {}

    async def run(self, command: str, timeout_s: int = 60):
        self.commands.append(command)
        if command.startswith("python3 -c") and "getsize(p) > 400000" in command:
            return 0, json.dumps({"src/a.py": "x = 1\n"})
        return 0, ""

    async def write_file(self, path: str, text: str) -> None:
        self.files[path] = text


def test_snapshot_diff_and_writes_use_the_custom_root(tmp_path):
    root = "/work/repo"
    ex = FakeExecutor()
    llm = ScriptedLLM([[("submit_decision", {"action": "escalate", **DIAG})]])

    async def never(cluster_changed, budget_s):
        raise AssertionError("an escalation re-runs nothing")

    h = RepairHarness(ex, llm, RepairConfig(repo_root=root + "/"))
    out = asyncio.run(h.run("Fix it.", evidence=evidence(), contract=Contract(), verifier=never))
    assert out.escalated and out.final_edits == []
    snap = next(c for c in ex.commands if "getsize(p) > 400000" in c)
    assert snap.endswith(f" {root}")
    assert any(c.startswith(f"git -C {root} diff 2>&1") for c in ex.commands)
    assert any(c.startswith(f"git -C {root} diff --stat") for c in ex.commands)
    assert list(ex.files) == [f"{root}/ANALYSIS.md"]
    assert not any("/ops" in c for c in ex.commands)


def test_snapshot_script_reads_the_given_root(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "m.py").write_text("y = 2\n")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "HEAD").write_text("ref\n")
    out = subprocess.run([sys.executable, "-c", _SNAPSHOT_PY, str(tmp_path)], capture_output=True, text=True,
                         check=True).stdout
    assert json.loads(out) == {"pkg/m.py": "y = 2\n"}


def test_sandbox_commands_use_the_custom_root():
    root = "/work/my repo"
    q = shlex.quote(root)
    assert f"cp -a {q} {sandbox.SANDBOX}" in sandbox.setup_command(root)
    assert f"cp -a {q} {sandbox.REF}" in sandbox.setup_command(root)
    assert f"cp -a {q} {sandbox.SANDBOX}" in sandbox.reset_command(root)
    assert sandbox.restore_command(root).endswith(f"{q} {sandbox.REF}")
    assert shlex.quote(f"{root}/src/a.py") in sandbox.sync_ref_command(["src/a.py"], root)
    # The BrokenML defaults are unchanged.
    assert "cp -a /ops /tmp/mljw-sandbox" in sandbox.setup_command()
    assert sandbox.restore_command().endswith("/ops /tmp/mljw-ops-ref")
