import json
import os
import re

import pytest

from mljobwatch.fixflow import tickets
from mljobwatch.fixflow.model import TERMINAL, TRANSITIONS, FileEdit, FixTicket, TicketStatus as S
from mljobwatch.state import list_states, load_state


def mk(run_id="r1", attempt=2, created=100.0, **kw):
    return FixTicket(ticket_id=tickets.new_ticket_id(run_id, attempt), run_id=run_id, attempt=attempt,
                     fingerprint_root="ValueError", created_at=created, **kw)


def test_ticket_id_format():
    tid = tickets.new_ticket_id("my-run.1", 3)
    assert re.fullmatch(r"my-run\.1-a3-[0-9a-f]{6}", tid)
    assert tid != tickets.new_ticket_id("my-run.1", 3)


def test_save_load_roundtrip(tmp_path):
    sd = str(tmp_path)
    t = mk(edits=[FileEdit("a.py", "new", old="old")], cost={"gpu_hours": 0.5})
    path = tickets.save(sd, t)
    assert path == os.path.join(sd, "fixes", f"{t.ticket_id}.json")
    assert not [n for n in os.listdir(os.path.join(sd, "fixes")) if ".tmp." in n]
    back = tickets.load(sd, t.ticket_id)
    assert back == t and back.status is S.QUEUED and back.edits[0].old == "old"
    assert json.load(open(path))["status"] == "queued"


def test_load_errors(tmp_path):
    sd = str(tmp_path)
    with pytest.raises(tickets.TicketError):
        tickets.load(sd, "nope-a1-000000")
    with pytest.raises(tickets.TicketError):
        tickets.load(sd, "../escape")
    os.makedirs(os.path.join(sd, "fixes"))
    open(os.path.join(sd, "fixes", "bad.json"), "w").write("{not json")
    with pytest.raises(tickets.TicketError):
        tickets.load(sd, "bad")


def test_transitions_follow_the_table():
    for frm in S:
        for to in S:
            t = mk(status=frm)
            if to in TRANSITIONS.get(frm, ()):
                tickets.transition(t, to, 5.0, by="me", note="n")
                assert t.status is to and t.history[-1] == {"t": 5.0, "from": frm.value, "to": to.value,
                                                            "by": "me", "note": "n"}
            else:
                with pytest.raises(tickets.TransitionError):
                    tickets.transition(t, to, 5.0)
                assert t.status is frm and t.history == []
    for term in TERMINAL:
        assert not TRANSITIONS.get(term)


def test_happy_path_sequence():
    t = mk()
    for to in (S.RUNNING, S.AWAITING_APPROVAL, S.APPROVED, S.APPLIED, S.VERIFIED):
        tickets.transition(t, to, 1.0)
    assert [h["to"] for h in t.history] == ["running", "awaiting_approval", "approved", "applied", "verified"]


def test_list_and_open_for_run(tmp_path):
    sd = str(tmp_path)
    assert tickets.list_tickets(sd) == [] and tickets.open_for_run(sd, "r1") is None
    a = mk(created=1.0, status=S.REJECTED)
    b = mk(created=2.0, status=S.AWAITING_APPROVAL)
    c = mk(run_id="r2", created=3.0)
    for t in (c, b, a):
        tickets.save(sd, t)
    assert [t.ticket_id for t in tickets.list_tickets(sd)] == [a.ticket_id, b.ticket_id, c.ticket_id]
    assert [t.ticket_id for t in tickets.list_tickets(sd, run_id="r1")] == [a.ticket_id, b.ticket_id]
    assert [t.ticket_id for t in tickets.list_tickets(sd, status=S.QUEUED)] == [c.ticket_id]
    assert tickets.open_for_run(sd, "r1").ticket_id == b.ticket_id
    assert tickets.open_for_run(sd, "r2").ticket_id == c.ticket_id
    assert tickets.open_for_run(sd, "r3") is None


def test_fixes_dir_is_not_run_state(tmp_path):
    sd = str(tmp_path)
    st = load_state(sd, "r1")
    st.save()
    tickets.save(sd, mk())
    assert [s.run_id for s in list_states(sd)] == ["r1"]
