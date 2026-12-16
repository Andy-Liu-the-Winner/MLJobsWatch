"""The fix worker end to end: a real git repository, a fake Slurm whose canary jobs train well or
diverge depending on the fix branch's files, and a scripted LLM."""

from __future__ import annotations

import json
import math
import os
import subprocess
from dataclasses import replace

import pytest
import yaml

from mljobwatch.fixflow import gitops, recipes, tickets, worker
from mljobwatch.fixflow.model import FileEdit, FixTicket, TicketStatus
from mljobwatch.types import (CanaryConfig, FixPolicy, IncidentBudget, JobPhase, RunConfig, SlurmJobInfo, Tier)

from repair.test_loop import ScriptedLLM

CONFIG = "model:\n  name: tiny\nlr: 5.0\nbatch_size: 32\n"
CODE = "def loss_scale():\n    return 1.0\n"
ROOT = "FloatingPointError: loss is nan"


class Clock:
    def __init__(self, t: float = 1000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.t += s


class FixAwareSlurm:
    """A canary trains well only when the worktree's config has lr <= 0.01 and its code returns a
    finite loss scale; otherwise the loss is NaN."""

    def __init__(self):
        self.submitted: list[tuple[str, dict, list]] = []
        self.cancelled: list[str] = []

    def submit(self, script, env, extra_args):
        self.submitted.append((script, dict(env), list(extra_args)))
        wd, run_dir = env["MLJOBWATCH_WORKDIR"], env["MLJOBWATCH_RUN_DIR"]
        cfg = yaml.safe_load(open(os.path.join(wd, "configs", "train.yaml")))
        code = open(os.path.join(wd, "src", "scale.py")).read()
        good = cfg["lr"] <= 0.01 and "nan" not in code
        os.makedirs(run_dir, exist_ok=True)
        with open(os.path.join(run_dir, "metrics.jsonl"), "w") as f:
            for step in range(1, 21):
                loss = 1.0 / step if good else float("nan")
                ok = math.isfinite(loss)
                f.write(json.dumps({"step": step, "loss": loss if ok else None, "finite": ok,
                                    "wall_time": 5000.0 + step}) + "\n")
        return str(100 + len(self.submitted))

    def query(self, job_id):
        return SlurmJobInfo(job_id=job_id, state="COMPLETED", phase=JobPhase.TERMINAL, exit_code=0)

    def cancel(self, job_id):
        self.cancelled.append(job_id)
        return True

    def find_by_comment(self, comment):
        return None


def git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    (r / "configs").mkdir(parents=True)
    (r / "src").mkdir()
    (r / "configs" / "train.yaml").write_text(CONFIG)
    (r / "src" / "scale.py").write_text(CODE)
    (r / "train.sbatch").write_text("#!/bin/bash\npython train.py\n")
    git(r, "init", "-q")
    git(r, "add", "-A")
    git(r, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "init")
    return r


def make_run(repo, tmp_path, **fix):
    pol = FixPolicy(repo_root=str(repo), config_file="configs/train.yaml", frozen_keys=("model.name",),
                    bounds={"lr": (1e-6, 1e-2)}, canary=CanaryConfig(steps=20, timeout_s=300),
                    budget=IncidentBudget(gpu_hours=5.0, llm_tokens=1_000_000, rounds=3, wall_s=3600), **fix)
    rd = tmp_path / "run"
    rd.mkdir(exist_ok=True)
    return RunConfig(run_id="r1", sbatch_script=str(repo / "train.sbatch"), run_dir=str(rd),
                     metrics_path=str(rd / "metrics.jsonl"), manifest_path=str(rd / "ckpt.json"),
                     log_glob=str(rd / "{job_id}.log"), fix=pol)


def open_ticket(sd, root=ROOT):
    t = FixTicket(ticket_id=tickets.new_ticket_id("r1", 1), run_id="r1", attempt=1, fingerprint_root=root,
                  created_at=1000.0, evidence_text="rank0: step 12 loss nan\nFloatingPointError: loss is nan")
    tickets.save(sd, t)
    return t.ticket_id


DIAG = {"failure_domain": "code", "evidence_status": "established",
        "mechanism": "The learning rate 5.0 makes the loss diverge to NaN within a few steps.",
        "principle": "Keep the learning rate in a stable range.", "evidence": "loss is nan at step 12",
        "citations": [{"file": "evidence/monitor", "line": 2}]}


def submit(edits):
    return ("submit_decision", {"action": "edit_and_rerun", **DIAG, "edits": edits})


LR_FIX = {"kind": "config_edit", "path": "configs/train.yaml", "old_text": "lr: 5.0", "new_text": "lr: 0.001"}


def go(sd, tid, run, llm, clock=None):
    clock = clock or Clock()
    slurm = FixAwareSlurm()
    t = worker.process_ticket(sd, tid, run, slurm, llm, clock=clock, sleep=clock.sleep)
    return t, slurm


def test_config_fix_passes_canary_and_is_auto_approved(tmp_path, repo):
    sd = str(tmp_path / "state")
    run = make_run(repo, tmp_path)
    tid = open_ticket(sd)
    head = gitops.head(str(repo))
    t, slurm = go(sd, tid, run, ScriptedLLM([[submit([LR_FIX])]]))

    assert t.status is TicketStatus.APPROVED and t.approved_by == "auto", t.notes
    assert t.tier == int(Tier.CONFIG) and t.files_changed == ["configs/train.yaml"]
    assert t.canary and t.canary["ok"] and slurm.submitted
    # the user's checkout is untouched; the fix lives on its branch and as a patch
    assert gitops.head(str(repo)) == head and (repo / "configs" / "train.yaml").read_text() == CONFIG
    assert git(repo, "show", f"{t.branch}:configs/train.yaml") == CONFIG.replace("lr: 5.0", "lr: 0.001").strip()
    assert os.path.exists(t.patch_path) and "lr: 0.001" in open(t.patch_path).read()
    assert not os.path.exists(os.path.join(tickets.tickets_dir(sd), "worktrees", tid))
    assert t.cost["llm_tokens"] > 0 and "gpu_hours" in t.cost  # the fake job ends at once: 0 GPU-hours
    assert tickets.load(sd, tid).status is TicketStatus.APPROVED
    # what the monitor does with an approved ticket
    gitops.apply_to_main(str(repo), t.commit)
    assert "lr: 0.001" in (repo / "configs" / "train.yaml").read_text()


def test_code_fix_waits_for_a_person(tmp_path, repo):
    (repo / "src" / "scale.py").write_text("def loss_scale():\n    return float('nan')\n")
    git(repo, "commit", "-qam", "bug")
    (repo / "configs" / "train.yaml").write_text(CONFIG.replace("lr: 5.0", "lr: 0.001"))
    git(repo, "commit", "-qam", "lr")
    sd = str(tmp_path / "state")
    run = make_run(repo, tmp_path)
    tid = open_ticket(sd)
    code_fix = {"kind": "code_edit", "path": "src/scale.py", "old_text": "float('nan')", "new_text": "1.0"}
    t, _ = go(sd, tid, run, ScriptedLLM([[submit([code_fix])]]))

    assert t.status is TicketStatus.AWAITING_APPROVAL and t.approved_by is None, t.notes
    assert t.tier == int(Tier.CODE) and t.commit and "fix approve" in t.history[-1]["note"]


def test_frozen_dotted_key_change_escalates(tmp_path, repo):
    sd = str(tmp_path / "state")
    run = make_run(repo, tmp_path)
    tid = open_ticket(sd)
    bad = {"kind": "config_edit", "path": "configs/train.yaml", "old_text": "name: tiny\nlr: 5.0",
           "new_text": "name: big\nlr: 0.001"}
    t, _ = go(sd, tid, run, ScriptedLLM([[submit([bad])]]))
    assert t.status is TicketStatus.ESCALATED and "model.name" in t.history[-1]["note"]


def test_harness_that_cannot_fix_escalates(tmp_path, repo):
    sd = str(tmp_path / "state")
    run = make_run(repo, tmp_path)
    tid = open_ticket(sd)
    give_up = ("submit_decision", {"action": "escalate", **DIAG, "edits": []})
    t, _ = go(sd, tid, run, ScriptedLLM([[give_up]]))
    assert t.status is TicketStatus.ESCALATED and t.commit is None


def test_approved_recipe_skips_the_llm(tmp_path, repo):
    sd = str(tmp_path / "state")
    run = make_run(repo, tmp_path)
    book = recipes.RecipeBook(os.path.join(sd, "recipes"))
    learned = FixTicket(ticket_id="old-1", run_id="r1", attempt=1, fingerprint_root=ROOT, created_at=1.0,
                        tier=1, edits=[FileEdit("configs/train.yaml", "lr: 0.001", "lr: 5.0")])
    rid = book.add_from_ticket(learned, 1.0).recipe_id
    book.approve(rid, by="andy")
    tid = open_ticket(sd)
    t, slurm = go(sd, tid, run, None)  # no LLM client at all
    assert t.status is TicketStatus.APPROVED and t.recipe_id == rid and len(slurm.submitted) == 1


def test_no_recipe_and_no_llm_escalates(tmp_path, repo):
    sd = str(tmp_path / "state")
    tid = open_ticket(sd)
    t, slurm = go(sd, tid, make_run(repo, tmp_path), None)
    assert t.status is TicketStatus.ESCALATED and not slurm.submitted


def test_spent_budget_escalates_before_any_work(tmp_path, repo):
    sd = str(tmp_path / "state")
    run = make_run(repo, tmp_path)
    run = replace(run, fix=replace(run.fix, budget=IncidentBudget(gpu_hours=1.0, llm_tokens=10, rounds=3)))
    tid = open_ticket(sd)
    t = tickets.load(sd, tid)
    t.cost = {"llm_tokens": 50}
    tickets.save(sd, t)
    t, slurm = go(sd, tid, run, ScriptedLLM([]))
    assert t.status is TicketStatus.ESCALATED and "LLM tokens" in t.history[-1]["note"] and not slurm.submitted


def test_dirty_checkout_fails_the_ticket(tmp_path, repo):
    (repo / "src" / "scale.py").write_text("# local edit\n" + CODE)
    sd = str(tmp_path / "state")
    tid = open_ticket(sd)
    t, _ = go(sd, tid, make_run(repo, tmp_path), ScriptedLLM([]))
    assert t.status is TicketStatus.FAILED and "uncommitted" in t.history[-1]["note"]


def test_only_queued_tickets_run(tmp_path, repo):
    sd = str(tmp_path / "state")
    run = make_run(repo, tmp_path)
    tid = open_ticket(sd)
    go(sd, tid, run, ScriptedLLM([[submit([LR_FIX])]]))
    with pytest.raises(ValueError):
        go(sd, tid, run, ScriptedLLM([]))
