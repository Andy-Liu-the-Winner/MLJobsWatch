"""Monitor side of tiered fixing: tickets opened on escalation, applied, verified, rolled back."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "orchestrate"))

import orch_stubs as S  # noqa: E402
from orch_stubs import NOW, FindableSlurm, ScriptedPolicy, decision  # noqa: E402

from mljobwatch import audit  # noqa: E402
from mljobwatch.cli import main  # noqa: E402
from mljobwatch.fixflow import gitops, handoff, recipes, tickets  # noqa: E402
from mljobwatch.fixflow.model import TicketStatus  # noqa: E402
from mljobwatch.runner import run_pass  # noqa: E402
from mljobwatch.state import load_state  # noqa: E402
from mljobwatch.types import (  # noqa: E402
    Action, Citation, FailureDomain, FixKind, FixPolicy, LogExcerpt, MetricPoint, RunConfig,
)


def make_run(repo=None, run_id="r1", **kw):
    kw.setdefault("debounce_s", 0)
    kw.setdefault("decision_window_s", 0)
    return RunConfig(
        run_id=run_id, sbatch_script="/x/train.sbatch", run_dir="/x", metrics_path="/x/m.jsonl",
        manifest_path="/x/c.json", log_glob="/x/{job_id}.log", allowed_fixes=tuple(FixKind), batch_size=64,
        max_walltime_s=86400, max_mem_gb=64,
        fix=FixPolicy(repo_root=repo, config_file="configs/train.yaml") if repo else None, **kw,
    )


@pytest.fixture
def sd(tmp_path):
    return str(tmp_path / "state")


@pytest.fixture
def world():
    return S.World()


@pytest.fixture
def deps(world):
    return S.make_deps(world)


class FakeBook:
    instances: list = []

    def __init__(self, directory):
        self.directory = directory
        self.added, self.outcomes = [], []
        FakeBook.instances.append(self)

    def add_from_ticket(self, ticket, now):
        self.added.append(ticket.ticket_id)

    def record_outcome(self, recipe_id, ok):
        self.outcomes.append((recipe_id, ok))


@pytest.fixture
def git(monkeypatch):
    calls = {"apply": [], "revert": []}

    def apply_to_main(repo, commit):
        calls["apply"].append((repo, commit))
        return "main-" + commit

    def revert(repo, commit):
        calls["revert"].append((repo, commit))
        return "reverted"

    monkeypatch.setattr(gitops, "apply_to_main", apply_to_main)
    monkeypatch.setattr(gitops, "revert", revert)
    FakeBook.instances = []
    monkeypatch.setattr(recipes, "RecipeBook", FakeBook)
    return calls


def go(runs, slurm, policy, sd, deps, act=True, now=NOW):
    return run_pass(runs, slurm, policy, policy, sd, act, now, deps=deps)


def mp(step):
    return MetricPoint(step=step, loss=1.0, wall_time=NOW, finite=True)


ESC = decision(Action.ESCALATE, summary="KeyError in model.py: 'hidden'", citations=[Citation("/x/1000.log", 2)],
               failure_domain=FailureDomain.WORKLOAD)
OBS = decision(Action.OBSERVE)


def escalate(sd, slurm, world, deps, run, act=True, esc=ESC):
    world.excerpts = (LogExcerpt("/x/1000.log", 1, 3, ("start", "KeyError: 'hidden'", "token=ghp_abcdefghijklmnopqrstuvwxyz0123")),)
    go([run], slurm, ScriptedPolicy(OBS), sd, deps)  # attempt 1 = job 1000
    slurm.set("1000", "FAILED")
    return go([run], slurm, ScriptedPolicy(esc), sd, deps, act=act)


def worker_done(sd, tid, status=TicketStatus.AWAITING_APPROVAL, commit="c0ffee", recipe_id=None):
    """What fixflow.worker would do: queued -> running -> awaiting_approval/approved."""
    t = tickets.load(sd, tid)
    handoff.move(sd, t, TicketStatus.RUNNING, NOW)
    t.commit, t.tier, t.recipe_id = commit, 2, recipe_id
    if status is TicketStatus.APPROVED:
        t.approved_by = "auto"
    handoff.move(sd, t, status, NOW)
    return t


def fix_lines(sd, rid="r1"):
    return [l for l in audit.read(audit.audit_path(sd, rid)) if l["kind"] == "fix"]


# ----------------------------------------------------------------- opening


def test_workload_escalation_opens_ticket(sd, tmp_path, world, deps):
    slurm, run = FindableSlurm(), make_run(str(tmp_path / "repo"))
    rep = escalate(sd, slurm, world, deps, run)
    assert rep.escalated == ["r1"] and len(rep.fix_tickets) == 1
    tid = rep.fix_tickets[0]
    assert tid.startswith("r1-a1-") and f"fix ticket {tid} opened" in rep.runs[0].note
    t = tickets.load(sd, tid)
    assert t.status is TicketStatus.QUEUED and t.attempt == 1 and t.fingerprint_root == "slurm:FAILED"
    assert t.escalation_path == os.path.join(sd, "r1.ESCALATED.md") and os.path.exists(t.escalation_path)
    assert "KeyError in model.py" in t.diagnosis and "KeyError in model.py" in t.evidence_text
    assert "/x/1000.log:2  KeyError: 'hidden'" in t.evidence_text
    assert "ghp_abc" not in t.evidence_text and audit.REDACTED in t.evidence_text
    lines = fix_lines(sd)
    assert len(lines) == 1 and lines[0]["fix"]["event"] == "opened" and lines[0]["fix"]["ticket_id"] == tid


def test_infrastructure_escalation_opens_no_ticket(sd, tmp_path, world, deps):
    esc = decision(Action.ESCALATE, summary="node died", failure_domain=FailureDomain.INFRASTRUCTURE)
    rep = escalate(sd, FindableSlurm(), world, deps, make_run(str(tmp_path / "repo")), esc=esc)
    assert rep.escalated == ["r1"] and rep.fix_tickets == [] and tickets.list_tickets(sd) == []


def test_run_without_fix_is_unchanged(sd, world, deps):
    slurm = FindableSlurm()
    rep = escalate(sd, slurm, world, deps, make_run(None))
    assert rep.escalated == ["r1"] and rep.fix_tickets == [] and rep.exit_code == 2
    assert not os.path.exists(os.path.join(sd, "fixes")) and fix_lines(sd) == []
    assert rep.runs[0].note == ""
    rep = go([make_run(None)], slurm, ScriptedPolicy(OBS), sd, deps)
    assert rep.runs[0].note == "escalated; no further actions" and len(slurm.submitted) == 1


def test_evidence_text_is_bounded(sd, tmp_path, world, deps):
    world_lines = tuple(f"line {i} " + "x" * 200 for i in range(500))
    slurm, run = FindableSlurm(), make_run(str(tmp_path / "repo"))
    go([run], slurm, ScriptedPolicy(OBS), sd, deps)
    slurm.set("1000", "FAILED")
    world.excerpts = (LogExcerpt("/x/1000.log", 1, 500, world_lines),)
    rep = go([run], slurm, ScriptedPolicy(ESC), sd, deps)
    t = tickets.load(sd, rep.fix_tickets[0])
    assert len(t.evidence_text) <= handoff.EVIDENCE_MAX_CHARS and t.evidence_text.endswith("[... truncated ...]")


def test_one_open_ticket_per_run(sd, tmp_path, world, deps):
    slurm, run = FindableSlurm(), make_run(str(tmp_path / "repo"))
    rep = escalate(sd, slurm, world, deps, run)
    st = load_state(sd, "r1")
    from mljobwatch.types import GuardVerdict

    v = GuardVerdict(Action.ESCALATE, None, False, (), ESC)
    assert handoff.maybe_open_ticket(sd, run, st, v, None, NOW) is None
    tickets.transition(t := tickets.load(sd, rep.fix_tickets[0]), TicketStatus.REJECTED, NOW)
    tickets.save(sd, t)
    assert handoff.maybe_open_ticket(sd, run, st, v, None, NOW) is not None


# ----------------------------------------------------------------- apply, verify, roll back


def approved(sd, tmp_path, world, deps, recipe_id=None):
    slurm, run = FindableSlurm(), make_run(str(tmp_path / "repo"))
    tid = escalate(sd, slurm, world, deps, run).fix_tickets[0]
    worker_done(sd, tid, recipe_id=recipe_id)
    assert main(["fix", "approve", tid, "--state-dir", sd, "--by", "alice"]) == 0
    return slurm, run, tid


def test_end_to_end_approve_resubmit_verify(sd, tmp_path, world, deps, git):
    slurm, run, tid = approved(sd, tmp_path, world, deps, recipe_id="rec-1")
    assert tickets.load(sd, tid).approved_by == "alice"
    rep = go([run], slurm, ScriptedPolicy(OBS), sd, deps)
    assert git["apply"] == [(str(tmp_path / "repo"), "c0ffee")]
    t = tickets.load(sd, tid)
    assert t.status is TicketStatus.APPLIED and t.applied_commit == "main-c0ffee"
    assert rep.submitted == ["r1"] and rep.escalated == [] and len(slurm.submitted) == 2
    assert f"fix ticket {tid} applied" in rep.runs[0].note
    st = load_state(sd, "r1")
    assert not st.escalated and st.attempt == 2 and st.job_id == "1001"
    assert st.verification["status"] == "pending" and st.retry_owed is None
    assert "RESUME_FROM" not in slurm.submitted[1][1]  # a plain retry: the workload resumes from its latest checkpoint

    world.resume_step["1001"] = 100
    slurm.set("1001", "RUNNING")
    world.metrics = [mp(155)]
    rep = go([run], slurm, ScriptedPolicy(OBS), sd, deps)
    t = tickets.load(sd, tid)
    assert t.status is TicketStatus.VERIFIED and f"fix ticket {tid} verified" in rep.runs[0].note
    book = FakeBook.instances[-1]
    assert book.directory == os.path.join(sd, "recipes") and book.added == [tid] and book.outcomes == [("rec-1", True)]
    assert [l["fix"]["to"] for l in fix_lines(sd)] == ["queued", "running", "awaiting_approval", "approved",
                                                       "applied", "verified"]
    assert tickets.open_for_run(sd, "r1") is None


def test_auto_approved_ticket_is_applied(sd, tmp_path, world, deps, git):
    slurm, run = FindableSlurm(), make_run(str(tmp_path / "repo"))
    tid = escalate(sd, slurm, world, deps, run).fix_tickets[0]
    worker_done(sd, tid, status=TicketStatus.APPROVED)
    go([run], slurm, ScriptedPolicy(OBS), sd, deps)
    assert tickets.load(sd, tid).status is TicketStatus.APPLIED and len(slurm.submitted) == 2


def test_rollback_on_same_root(sd, tmp_path, world, deps, git):
    slurm, run, tid = approved(sd, tmp_path, world, deps, recipe_id="rec-1")
    go([run], slurm, ScriptedPolicy(OBS), sd, deps)
    slurm.set("1001", "FAILED")  # dies again, same root, no progress
    pol = ScriptedPolicy(decision(Action.RETRY))
    rep = go([run], slurm, pol, sd, deps)
    t = tickets.load(sd, tid)
    assert t.status is TicketStatus.ROLLED_BACK and git["revert"] == [(str(tmp_path / "repo"), "main-c0ffee")]
    assert rep.escalated == ["r1"] and rep.exit_code == 2 and "rolled back" in rep.runs[0].note
    assert pol.calls == 0 and len(slurm.submitted) == 2  # escalated before any decision
    st = load_state(sd, "r1")
    assert st.escalated and st.summary_for(2).action_taken is Action.ESCALATE
    assert "rolled back" in open(os.path.join(sd, "r1.ESCALATED.md")).read()
    assert FakeBook.instances[-1].outcomes == [("rec-1", False)]
    rep = go([run], slurm, pol, sd, deps)  # nothing more
    assert rep.escalated == [] and git["revert"] == [(str(tmp_path / "repo"), "main-c0ffee")]


def test_different_root_keeps_fix(sd, tmp_path, world, deps, git, monkeypatch):
    slurm, run, tid = approved(sd, tmp_path, world, deps)
    go([run], slurm, ScriptedPolicy(OBS), sd, deps)
    slurm.set("1001", "TIMEOUT")
    rep = go([run], slurm, ScriptedPolicy(OBS), sd, deps)
    t = tickets.load(sd, tid)
    assert t.status is TicketStatus.APPLIED and git["revert"] == [] and "different root" in t.notes[-1]
    assert rep.escalated == []


def test_apply_git_error_fails_ticket_and_escalates(sd, tmp_path, world, deps, git, monkeypatch):
    slurm, run, tid = approved(sd, tmp_path, world, deps)

    def boom(repo, commit):
        raise gitops.GitError("checkout is dirty")

    monkeypatch.setattr(gitops, "apply_to_main", boom)
    rep = go([run], slurm, ScriptedPolicy(OBS), sd, deps)
    t = tickets.load(sd, tid)
    assert t.status is TicketStatus.FAILED and "checkout is dirty" in t.notes[-1]
    assert rep.escalated == ["r1"] and rep.errors == [] and len(slurm.submitted) == 1
    st = load_state(sd, "r1")
    assert st.escalated and "checkout is dirty" in st.needs_attention


def test_revert_error_escalates_without_crash(sd, tmp_path, world, deps, git, monkeypatch):
    slurm, run, tid = approved(sd, tmp_path, world, deps)
    go([run], slurm, ScriptedPolicy(OBS), sd, deps)

    def boom(repo, commit):
        raise gitops.GitError("conflict")

    monkeypatch.setattr(gitops, "revert", boom)
    slurm.set("1001", "FAILED")
    rep = go([run], slurm, ScriptedPolicy(OBS), sd, deps)
    t = tickets.load(sd, tid)
    assert t.status is TicketStatus.APPLIED and any("revert of main-c0ffee failed" in n for n in t.notes)
    assert rep.escalated == ["r1"] and load_state(sd, "r1").escalated
    rep = go([run], slurm, ScriptedPolicy(OBS), sd, deps)
    assert rep.escalated == []  # reported once


# ----------------------------------------------------------------- dry run


def test_dry_run_has_no_side_effects(sd, tmp_path, world, deps, git, monkeypatch):
    slurm, run, tid = approved(sd, tmp_path, world, deps)
    before = open(tickets.ticket_path(sd, tid)).read()
    n_fix = len(fix_lines(sd))
    rep = go([run], slurm, ScriptedPolicy(OBS), sd, deps, act=False)
    assert git["apply"] == [] and len(slurm.submitted) == 1
    assert open(tickets.ticket_path(sd, tid)).read() == before and len(fix_lines(sd)) == n_fix
    assert "would apply fix ticket" in rep.runs[0].note
    assert load_state(sd, "r1").escalated


def test_dry_run_escalation_opens_no_ticket(sd, tmp_path, world, deps):
    slurm, run = FindableSlurm(), make_run(str(tmp_path / "repo"))
    rep = escalate(sd, slurm, world, deps, run, act=False)
    assert rep.fix_tickets == [] and not os.path.exists(os.path.join(sd, "fixes"))
    assert "would open a fix ticket" in rep.runs[0].note


def test_dry_run_rollback_only_reports(sd, tmp_path, world, deps, git):
    slurm, run, tid = approved(sd, tmp_path, world, deps)
    go([run], slurm, ScriptedPolicy(OBS), sd, deps)
    slurm.set("1001", "FAILED")
    rep = go([run], slurm, ScriptedPolicy(OBS), sd, deps, act=False)
    assert git["revert"] == [] and tickets.load(sd, tid).status is TicketStatus.APPLIED
    assert "would revert fix ticket" in rep.runs[0].note
