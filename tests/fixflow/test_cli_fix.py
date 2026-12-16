import json

import pytest

from mljobwatch import audit
from mljobwatch.cli import main
from mljobwatch.fixflow import recipes, tickets, worker
from mljobwatch.fixflow.model import FixTicket, TicketStatus as S
from mljobwatch.fixflow.recipes import Recipe

RUN_YAML = ("run_id: r1\nsbatch_script: s.sh\nrun_dir: .\nmetrics_path: m\nmanifest_path: c\nlog_glob: l\n"
            "fix: {repo_root: repo}\n")


@pytest.fixture
def sd(tmp_path):
    return str(tmp_path / "state")


def put(sd, run_id="r1", status=S.AWAITING_APPROVAL, created=1.0, **kw):
    t = FixTicket(ticket_id=tickets.new_ticket_id(run_id, 1), run_id=run_id, attempt=1, fingerprint_root="E",
                  created_at=created, status=status, **kw)
    tickets.save(sd, t)
    return t


def test_list_filters(sd, capsys):
    a = put(sd, created=1.0)
    b = put(sd, run_id="r2", status=S.QUEUED, created=2.0)
    assert main(["fix", "list", "--state-dir", sd]) == 0
    out = capsys.readouterr().out.splitlines()
    assert [l.split()[0] for l in out] == [a.ticket_id, b.ticket_id]
    assert "status=awaiting_approval run=r1" in out[0]
    assert main(["fix", "list", "--state-dir", sd, "--run-id", "r2"]) == 0
    assert capsys.readouterr().out.split()[0] == b.ticket_id
    assert main(["fix", "list", "--state-dir", sd, "--status", "queued"]) == 0
    assert capsys.readouterr().out.split()[0] == b.ticket_id
    assert main(["fix", "list", "--state-dir", sd + "-empty"]) == 0
    assert capsys.readouterr().out == ""


def test_show(sd, capsys):
    t = put(sd, patch_path="/p/fix.patch")
    assert main(["fix", "show", t.ticket_id, "--state-dir", sd]) == 0
    out = capsys.readouterr().out
    body, patch = out.rsplit("patch: ", 1)
    assert json.loads(body)["ticket_id"] == t.ticket_id and patch.strip() == "/p/fix.patch"
    assert main(["fix", "show", "r1-a1-ffffff", "--state-dir", sd]) == 3


def test_approve(sd, capsys):
    t = put(sd)
    assert main(["fix", "approve", t.ticket_id, "--state-dir", sd, "--by", "alice"]) == 0
    back = tickets.load(sd, t.ticket_id)
    assert back.status is S.APPROVED and back.approved_by == "alice" and back.history[-1]["by"] == "alice"
    lines = [l for l in audit.read(audit.audit_path(sd, "r1")) if l["kind"] == "fix"]
    assert lines[-1]["fix"]["to"] == "approved" and lines[-1]["fix"]["approved_by"] == "alice"
    assert main(["fix", "approve", t.ticket_id, "--state-dir", sd, "--by", "bob"]) == 3  # already approved
    assert tickets.load(sd, t.ticket_id).approved_by == "alice"


def test_approve_requires_by_and_awaiting(sd, capsys):
    q = put(sd, status=S.QUEUED)
    with pytest.raises(SystemExit):
        main(["fix", "approve", q.ticket_id, "--state-dir", sd])
    assert main(["fix", "approve", q.ticket_id, "--state-dir", sd, "--by", "a"]) == 3
    assert tickets.load(sd, q.ticket_id).status is S.QUEUED


def test_reject(sd, capsys):
    t = put(sd)
    assert main(["fix", "reject", t.ticket_id, "--state-dir", sd, "--by", "bob", "--reason", "too risky"]) == 0
    back = tickets.load(sd, t.ticket_id)
    assert back.status is S.REJECTED and back.history[-1]["note"] == "rejected: too risky"
    assert main(["fix", "reject", t.ticket_id, "--state-dir", sd, "--by", "bob"]) == 3  # terminal
    q = put(sd, status=S.QUEUED, created=5.0)
    assert main(["fix", "reject", q.ticket_id, "--state-dir", sd, "--by", "bob"]) == 0


def test_run_calls_worker(sd, tmp_path, monkeypatch, capsys):
    y = tmp_path / "run.yaml"
    y.write_text(RUN_YAML)
    t = put(sd, status=S.QUEUED)
    seen = {}

    def process_ticket(state_dir, ticket_id, run, slurm, client):
        seen.update(state_dir=state_dir, ticket_id=ticket_id, run=run, slurm=slurm, client=client)
        tt = tickets.load(state_dir, ticket_id)
        tt.status = S.ESCALATED
        return tt

    monkeypatch.setattr(worker, "process_ticket", process_ticket)
    fake_slurm = object()
    code = main(["fix", "run", t.ticket_id, "--state-dir", sd, "--run", str(y)], slurm=fake_slurm)
    assert code == 2 and seen["slurm"] is fake_slurm and seen["client"] is None
    assert seen["run"].fix.repo_root == str(tmp_path / "repo") and seen["ticket_id"] == t.ticket_id


def test_run_rejects_wrong_run_or_no_fix(sd, tmp_path, monkeypatch):
    monkeypatch.setattr(worker, "process_ticket", lambda *a, **k: pytest.fail("must not run"))
    t = put(sd, run_id="other", status=S.QUEUED)
    y = tmp_path / "run.yaml"
    y.write_text(RUN_YAML)
    assert main(["fix", "run", t.ticket_id, "--state-dir", sd, "--run", str(y)], slurm=object()) == 3
    y.write_text(RUN_YAML.replace("fix: {repo_root: repo}\n", ""))
    assert main(["fix", "run", t.ticket_id, "--state-dir", sd, "--run", str(y)], slurm=object()) == 3


class FakeBook:
    def __init__(self, directory):
        self.directory = directory
        FakeBook.last = self
        self.calls = []

    def list(self, status=None):
        self.calls.append(("list", status))
        return [Recipe("rec-1", "E", [], 1, status="approved", uses=3, successes=2)]

    def approve(self, rid, by):
        self.calls.append(("approve", rid, by))
        if rid != "rec-1":
            raise KeyError(f"no recipe {rid!r}")
        return Recipe(rid, "E", [], 1, status="approved", approved_by=by)

    def retire(self, rid):
        self.calls.append(("retire", rid))
        return Recipe(rid, "E", [], 1, status="retired")


def test_recipes(sd, monkeypatch, capsys):
    monkeypatch.setattr(recipes, "RecipeBook", FakeBook)
    assert main(["fix", "recipes", "list", "--state-dir", sd, "--status", "approved"]) == 0
    assert FakeBook.last.directory.endswith("state/recipes") and FakeBook.last.calls == [("list", "approved")]
    assert "rec-1 status=approved tier=1" in capsys.readouterr().out
    assert main(["fix", "recipes", "approve", "rec-1", "--recipes-dir", "/r", "--by", "carol"]) == 0
    assert FakeBook.last.directory == "/r" and FakeBook.last.calls == [("approve", "rec-1", "carol")]
    assert main(["fix", "recipes", "approve", "rec-1", "--recipes-dir", "/r"]) == 3  # needs --by
    assert main(["fix", "recipes", "approve", "nope", "--recipes-dir", "/r", "--by", "c"]) == 3
    assert main(["fix", "recipes", "retire", "rec-1", "--recipes-dir", "/r"]) == 0
    assert "rec-1: status=retired" in capsys.readouterr().out
