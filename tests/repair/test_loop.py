"""The repair loop end to end against a fake workstation and a scripted LLM."""

from __future__ import annotations

import asyncio
import json
import re
import shlex

from mljobwatch.llm.client import LLMResponse, ToolCall
from mljobwatch.repair.loop import RepairConfig, RepairHarness

from .test_contract_guard import CONTRACT, PRISTINE

INSTRUCTION = ("The training job `train` (`/ops/jobs/train/`) should train for 500 steps on 2 nodes x 2 ranks, "
               "finish in about a minute, and export a model whose held-out loss is at most 1.545.")
FIXED = "def f(n):\n    return list(range(n))\n"


class FakeWorkstation:
    def __init__(self):
        self.files = {f"/ops/{k}": v for k, v in PRISTINE.items()}
        self.files["/ops/jobs/train/CONTRACT.md"] = CONTRACT
        self.commands: list[str] = []
        self.submitted = 0
        self.polls = 0

    def fixed(self) -> bool:
        return "range(n))" in self.files["/ops/src/trainer/data.py"]

    async def run(self, command: str, timeout_s: int = 60):
        self.commands.append(command)
        c = command
        if c.startswith("python3 -c") and "os.walk('/ops')" in c:
            rel = {k[5:]: v for k, v in self.files.items() if not k.endswith("CONTRACT.md")}
            return 0, json.dumps(rel)
        if c.startswith("python3 -c") and "rank*.jsonl" in c:
            good = self.fixed()
            ranks = {str(r): {"last_step": 499 if good else 120, "finite": 50 if good else 12,
                              "val_steps": [0, 100, 200, 300, 400, 499] if good else [0, 100]}
                     for r in range(4)}
            return 0, json.dumps(ranks)
        m = re.match(r"test -f (\S+) && python3 -c", c)
        if m:
            p = shlex.split(m.group(1))[0]
            return (0, self.files[p]) if p in self.files else (1, "")
        m = re.match(r"cat (/ops/\S+)$", c)
        if m:
            p = m.group(1)
            return (0, self.files[p]) if p in self.files else (1, "No such file")
        if c.startswith("scontrol show job -o 2>"):
            return 0, "JobId=7 JobName=train UserId=svc-train(2000) JobState=FAILED ExitCode=1:0\n"
        m = re.match(r"scontrol show job -o (\d+)", c)
        if m:
            state = "COMPLETED ExitCode=0:0" if self.fixed() else "FAILED ExitCode=1:0"
            return 0, f"JobId={m.group(1)} JobName=train JobState={state}\n"
        if c == "date +%s":
            return 0, "1000\n"
        if c.startswith("stat -c %Y"):
            return 0, ("2000\n" if self.fixed() else "")
        if c.startswith("sed -n"):
            p = shlex.split(c)[3]
            lines = self.files.get(p, "").splitlines()
            return 0, "".join(f"{i:5d}| {line}\n" for i, line in enumerate(lines, 1))
        if c.startswith("bash -n"):
            return 0, ""
        if c.startswith("ocb submit"):
            self.submitted += 1
            self.polls = 0
            return 0, f"Submitted batch job {100 + self.submitted}\n"
        if c.startswith("squeue -h -j"):
            self.polls += 1
            return 0, (f"{100 + self.submitted}|RUNNING|None\n" if self.polls == 1 else "")
        if c.startswith("ocb score"):
            return (0, "held-out loss 1.4990 (positions 2+)\n") if self.fixed() else (1, "no export\n")
        if c.startswith("sinfo -h -N"):
            return 0, "c1 idle none\nc2 idle none\n"
        if c.startswith("git -C /ops diff"):
            return 0, ""
        return 0, ""

    async def write_file(self, path: str, text: str) -> None:
        self.files[path] = text


class ScriptedLLM:
    model = "scripted"

    def __init__(self, turns):
        self.turns = list(turns)
        self.seen: list[list] = []

    def complete(self, system, messages, tools, timeout_s=None):
        self.seen.append(list(messages))
        calls = self.turns.pop(0)
        return LLMResponse(text="", tool_calls=tuple(ToolCall(f"c{i}", n, a) for i, (n, a) in enumerate(calls)),
                           input_tokens=1000, output_tokens=100, model=self.model)


def submit(edits, cites=({"file": "/ops/src/trainer/data.py", "line": 2},)):
    return ("submit_decision", {
        "action": "edit_and_rerun", "failure_domain": "code", "evidence_status": "established",
        "mechanism": "The shuffle uses randperm(len + 1), an off-by-one that indexes past the shard end.",
        "principle": "Indices must stay inside the data they index.",
        "evidence": "IndexError in the producer", "citations": list(cites), "edits": edits,
    })


FIX = {"kind": "code_edit", "path": "/ops/src/trainer/data.py", "old_text": "range(n + 1)",
       "new_text": "range(n)", "why": "drop the extra index"}


def run(ws, llm, tmp_path, **cfg):
    h = RepairHarness(ws, llm, RepairConfig(**cfg), audit_path=tmp_path / "audit.jsonl")
    return h, asyncio.run(h.run(INSTRUCTION))


def test_one_round_fix_verified(tmp_path):
    ws = FakeWorkstation()
    llm = ScriptedLLM([
        [("read_file", {"path": "/ops/src/trainer/data.py"})],
        [submit([FIX])],
    ])
    h, out = run(ws, llm, tmp_path)
    assert out.verified and out.rounds == 1 and out.stop_reason == "verified"
    assert out.code_edits == 1 and out.config_edits == 0
    assert out.files_changed == ["src/trainer/data.py"]
    assert ws.fixed()
    assert "# Analysis" in ws.files["/ops/ANALYSIS.md"] and "off-by-one" in ws.files["/ops/ANALYSIS.md"]
    kinds = [json.loads(line)["type"] for line in (tmp_path / "audit.jsonl").read_text().splitlines()]
    assert kinds[0] == "collect" and "verify" in kinds and kinds[-1] == "final"


def test_ungrounded_and_contract_breaking_decisions_go_back(tmp_path):
    ws = FakeWorkstation()
    bad_steps = {"kind": "config_edit", "path": "/ops/jobs/train/train.yaml", "old_text": "steps: 500",
                 "new_text": "steps: 100"}
    llm = ScriptedLLM([
        [submit([FIX], cites=[{"file": "/ops/src/trainer/data.py", "line": 2}])],  # not read yet: ungrounded
        [submit([bad_steps], cites=[{"file": "evidence/repo", "line": 1}])],  # breaks the contract
        [submit([FIX], cites=[{"file": "evidence/repo", "line": 1}])],
    ])
    h, out = run(ws, llm, tmp_path)
    assert out.guard_rejections == 2
    assert out.verified
    assert "steps: 500" in ws.files["/ops/jobs/train/train.yaml"]
    reject = [json.loads(line) for line in (tmp_path / "audit.jsonl").read_text().splitlines()
              if json.loads(line)["type"] == "guard_reject"]
    assert "citations" in reject[0]["reasons"] and "`steps` is fixed" in reject[1]["reasons"]


def test_failed_verification_feeds_next_round(tmp_path):
    ws = FakeWorkstation()
    harmless = {"kind": "code_edit", "path": "/ops/src/trainer/data.py", "old_text": "def f(n):",
                "new_text": "def f(n):  # checked"}
    second_fix = {"kind": "code_edit", "path": "/ops/src/trainer/data.py", "old_text": "range(n + 1)",
                  "new_text": "range(n)"}
    llm = ScriptedLLM([
        [submit([harmless], cites=[{"file": "evidence/repo", "line": 1}])],
        [submit([second_fix], cites=[{"file": "evidence/round1", "line": 1}])],
    ])
    h, out = run(ws, llm, tmp_path)
    # the round-1 edit did not fix the job; round 2 saw evidence/round1 and fixed it
    assert out.rounds == 2 and ws.submitted == 2
    second_prompt = llm.seen[1][0]["content"]
    assert "evidence/round1" in second_prompt and "FAIL" in second_prompt
    assert ws.files["/ops/src/trainer/data.py"] == "def f(n):  # checked\n    return list(range(n))\n"


def test_read_only_tool_refuses_writes(tmp_path):
    ws = FakeWorkstation()
    llm = ScriptedLLM([
        [("run_command", {"command": "ocb submit train"})],
        [("submit_decision", {"action": "escalate", "failure_domain": "infrastructure",
                              "evidence_status": "hypothesis",
                              "mechanism": "Node c1 is broken in a way no file in /ops can change, see resources.",
                              "principle": "Hardware faults are fixed by the site team.", "citations": [{"file": "evidence/resources", "line": 1}]})],
    ])
    h, out = run(ws, llm, tmp_path)
    assert out.escalated and not out.verified and ws.submitted == 0
    tool = [json.loads(line) for line in (tmp_path / "audit.jsonl").read_text().splitlines()
            if json.loads(line)["type"] == "tool"][0]
    assert tool["is_error"] and tool["output"].startswith("refused")
    assert "Escalated" in ws.files["/ops/ANALYSIS.md"]


def test_latest_job_found_without_accounting(tmp_path):
    ws = FakeWorkstation()
    llm = ScriptedLLM([[("submit_decision", {
        "action": "escalate", "failure_domain": "unknown", "evidence_status": "hypothesis",
        "mechanism": "The scheduler shows the job failed and nothing in /ops explains it yet.",
        "principle": "Escalate when the fix is outside the repository.", "citations": [{"file": "evidence/scheduler", "line": 1}]})]])
    run(ws, llm, tmp_path)
    collect = json.loads((tmp_path / "audit.jsonl").read_text().splitlines()[0])
    assert collect["latest_job"] == "7"
    assert any(c.startswith("ocb logs 7") for c in ws.commands)


def test_placeholder_diagnosis_sent_back(tmp_path):
    ws = FakeWorkstation()
    lazy = ("submit_decision", {"action": "escalate", "failure_domain": "unknown", "evidence_status": "hypothesis",
                                "mechanism": "placeholder", "principle": "placeholder",
                                "citations": [{"file": "evidence/repo", "line": 1}]})
    llm = ScriptedLLM([[lazy], [submit([FIX], cites=[{"file": "evidence/repo", "line": 1}])]])
    h, out = run(ws, llm, tmp_path)
    assert out.guard_rejections == 1 and out.verified


def test_dead_round_starts_a_fresh_round(tmp_path):
    """A round where the model stops calling tools changes nothing; the next round gets a note and can fix."""
    ws = FakeWorkstation()
    llm = ScriptedLLM([
        [], [], [],  # three empty replies: round 1 has no decision
        [("read_file", {"path": "/ops/src/trainer/data.py"})],
        [submit([FIX])],
    ])
    h, out = run(ws, llm, tmp_path)
    assert out.verified and out.rounds == 2 and out.dead_rounds == 1 and out.stop_reason == "verified"
    first_round2 = llm.seen[3][0]["content"]
    assert "Round 1 ended without a usable decision" in first_round2


def test_tool_budget_warning(tmp_path):
    ws = FakeWorkstation()
    llm = ScriptedLLM([
        [("read_file", {"path": "/ops/src/trainer/data.py"})] * 3,
        [submit([FIX])],
    ])
    h, out = run(ws, llm, tmp_path, max_tool_calls=5)
    assert out.verified
    tool_msg = llm.seen[1][-1]
    assert "2 read-only tool calls left" in tool_msg["results"][-1]["content"]


def _try(edits, hypothesis="The shuffle indexes one past the end of the shard."):
    return ("try_fix", {"hypothesis": hypothesis, "edits": edits})


def test_try_fix_shows_the_result_and_allows_a_second_step(tmp_path):
    """The model tries a wrong fix, sees the failed checks, tries the right one, sees them pass, submits."""
    ws = FakeWorkstation()
    wrong = {"kind": "code_edit", "path": "/ops/src/trainer/data.py", "old_text": "def f(n):",
             "new_text": "def f(n):  # checked"}
    llm = ScriptedLLM([
        [_try([wrong])],
        [_try([FIX])],
        [submit([], cites=[{"file": "try/2", "line": 1}])],
    ])
    h, out = run(ws, llm, tmp_path)
    assert out.verified and out.stop_reason == "verified" and out.rounds == 1
    assert out.tries == 2 and out.tries_passed == 1 and ws.fixed()
    first = llm.seen[0][0]["content"]
    assert "# Time limit" in first and "minutes for this round" in first
    after_first = llm.seen[1][-1]["results"][0]["content"]
    assert "Some checks FAILED" in after_first and "time left this round" in after_first
    after_second = llm.seen[2][-1]["results"][0]["content"]
    assert "ALL CHECKS PASSED" in after_second
    assert ws.submitted == 2  # one job re-run per try_fix, none after the final decision
    assert "# Analysis" in ws.files["/ops/ANALYSIS.md"]


def test_try_fix_is_guard_checked(tmp_path):
    ws = FakeWorkstation()
    bad_steps = {"kind": "config_edit", "path": "/ops/jobs/train/train.yaml", "old_text": "steps: 500",
                 "new_text": "steps: 100"}
    llm = ScriptedLLM([
        [_try([bad_steps])],
        [_try([FIX])],
        [submit([], cites=[{"file": "try/1", "line": 1}])],
    ])
    h, out = run(ws, llm, tmp_path)
    assert "rejected by the guard" in llm.seen[1][-1]["results"][0]["content"]
    assert "steps: 500" in ws.files["/ops/jobs/train/train.yaml"]
    assert out.verified and out.tries == 1 and out.guard_rejections == 1


def test_empty_decision_without_try_is_sent_back(tmp_path):
    ws = FakeWorkstation()
    llm = ScriptedLLM([
        [submit([], cites=[{"file": "evidence/repo", "line": 1}])],
        [submit([FIX], cites=[{"file": "evidence/repo", "line": 1}])],
    ])
    h, out = run(ws, llm, tmp_path)
    assert out.guard_rejections == 1 and out.verified
