import json
import os
from types import SimpleNamespace

import pytest

from mljobwatch.fixflow.model import FileEdit, FixTicket
from mljobwatch.fixflow.recipes import Recipe, RecipeBook, RecipeError, RecipeStoreCorrupt

ROOT = "ValueError: lr must be positive"
CFG = "configs/train.yaml"
TEXT = "model: x\nlr: -0.1\nbatch_size: 32\n"
FIX_LR = FileEdit(path=CFG, old="lr: -0.1", new="lr: 0.001", note="positive lr")


def ticket(edits=None, root=ROOT, tier=1, tid="run-1-aaa"):
    return SimpleNamespace(fingerprint_root=root, edits=[FIX_LR] if edits is None else edits,
                           tier=tier, ticket_id=tid)


@pytest.fixture
def book(tmp_path):
    return RecipeBook(str(tmp_path / "recipes"))


# ------------------------------------------------------------ Recipe JSON


def test_recipe_json_round_trip():
    r = Recipe(recipe_id="r-1", fingerprint_root=ROOT, tier=2, status="approved", source_ticket="t2",
               approved_by="ana", uses=4, successes=3, created_at=12.5, source_tickets=["t1", "t2"],
               edits=[FIX_LR, FileEdit(path="new.py", new="print(1)\n")])
    d = r.to_json()
    json.dumps(d)  # plain JSON
    assert d["edits"][1] == {"path": "new.py", "new": "print(1)\n", "old": None, "note": ""}
    back = Recipe.from_json(json.loads(json.dumps(d)))
    assert back == r
    assert isinstance(back.edits[0], FileEdit)


def test_recipe_from_json_old_shape_without_source_tickets():
    d = {"recipe_id": "r-1", "fingerprint_root": ROOT, "edits": [FIX_LR.to_json()], "tier": 1,
         "source_ticket": "t1", "extra": "ignored"}
    r = Recipe.from_json(d)
    assert r.source_tickets == ["t1"] and r.status == "candidate"


# ------------------------------------------------------------ store


def test_missing_file_is_empty(book):
    assert book.list() == []
    assert book.lookup(ROOT, {CFG: TEXT}) is None
    assert not os.path.exists(book.path)


def test_corrupt_file_raises_and_is_not_overwritten(book):
    with open(book.path, "w") as f:
        f.write("{not json")
    with pytest.raises(RecipeStoreCorrupt, match="recipes.json"):
        book.list()
    with pytest.raises(RecipeStoreCorrupt):
        book.add_from_ticket(ticket(), now=1.0)
    with open(book.path) as f:
        assert f.read() == "{not json"


def test_wrong_shape_is_corrupt(book):
    with open(book.path, "w") as f:
        json.dump([1, 2], f)
    with pytest.raises(RecipeStoreCorrupt):
        book.list()


def test_persistence_across_instances(tmp_path):
    d = str(tmp_path / "rb")
    r = RecipeBook(d).add_from_ticket(ticket(), now=5.0)
    RecipeBook(d).approve(r.recipe_id, by="ana")
    RecipeBook(d).record_outcome(r.recipe_id, ok=True)
    again = RecipeBook(d).list()
    assert len(again) == 1
    got = again[0]
    assert (got.status, got.approved_by, got.uses, got.successes, got.created_at) == ("approved", "ana", 1, 1, 5.0)
    assert got.edits == [FIX_LR]
    # atomic write leaves no temp files behind
    assert sorted(os.listdir(d)) == [".lock", "recipes.json"]


# ------------------------------------------------------------ add_from_ticket


def test_add_from_ticket_creates_candidate(book):
    r = book.add_from_ticket(ticket(), now=7.0)
    assert r.status == "candidate"
    assert (r.fingerprint_root, r.tier, r.source_ticket, r.source_tickets) == (ROOT, 1, "run-1-aaa", ["run-1-aaa"])
    assert r.created_at == 7.0 and r.uses == 0
    assert book.list() == [r]


def test_add_from_real_fix_ticket(book):
    t = FixTicket(ticket_id="run-2-bbb", run_id="run", attempt=2, fingerprint_root=ROOT, created_at=0.0,
                  tier=1, edits=[FIX_LR])
    r = book.add_from_ticket(t, now=1.0)
    assert r.source_ticket == "run-2-bbb" and r.edits == [FIX_LR]


def test_add_dedupes_identical_edits_same_root(book):
    a = book.add_from_ticket(ticket(tid="t1"), now=1.0)
    book.approve(a.recipe_id, by="ana")
    # same edits (note text differs: not part of the edit) from a later ticket
    same = FileEdit(path=CFG, old="lr: -0.1", new="lr: 0.001", note="other words")
    b = book.add_from_ticket(ticket(edits=[same], tid="t2"), now=2.0)
    assert b.recipe_id == a.recipe_id
    assert b.source_ticket == "t2" and b.source_tickets == ["t1", "t2"]
    assert b.status == "approved" and b.created_at == 1.0  # existing recipe kept as it was
    assert len(book.list()) == 1
    # adding the same ticket again does not duplicate the list
    assert book.add_from_ticket(ticket(edits=[same], tid="t2"), now=3.0).source_tickets == ["t1", "t2"]


def test_add_does_not_dedupe_different_root_or_edits(book):
    a = book.add_from_ticket(ticket(), now=1.0)
    b = book.add_from_ticket(ticket(root="OtherError"), now=2.0)
    c = book.add_from_ticket(ticket(edits=[FileEdit(path=CFG, old="lr: -0.1", new="lr: 0.01")]), now=3.0)
    assert len({a.recipe_id, b.recipe_id, c.recipe_id}) == 3
    assert len(book.list()) == 3


def test_add_dedupe_keeps_higher_tier(book):
    a = book.add_from_ticket(ticket(tier=1), now=1.0)
    assert book.add_from_ticket(ticket(tier=2), now=2.0).tier == 2
    assert book.add_from_ticket(ticket(tier=1), now=3.0).tier == 2
    assert book.get(a.recipe_id).tier == 2


def test_add_none_tier_stored_as_code(book):
    assert book.add_from_ticket(ticket(tier=None), now=1.0).tier == 2


def test_add_refuses_no_root_or_no_edits(book):
    with pytest.raises(ValueError, match="fingerprint root"):
        book.add_from_ticket(ticket(root=None), now=1.0)
    with pytest.raises(ValueError, match="no edits"):
        book.add_from_ticket(ticket(edits=[]), now=1.0)
    assert book.list() == []


# ------------------------------------------------------------ approve / retire / list


def test_approve_requires_name(book):
    r = book.add_from_ticket(ticket(), now=1.0)
    for by in ("", "   "):
        with pytest.raises(RecipeError):
            book.approve(r.recipe_id, by=by)
    assert book.get(r.recipe_id).status == "candidate"


def test_approve_unknown_recipe(book):
    with pytest.raises(RecipeError, match="no recipe"):
        book.approve("r-nope", by="ana")


def test_approve_retired_needs_force(book):
    r = book.add_from_ticket(ticket(), now=1.0)
    book.retire(r.recipe_id)
    with pytest.raises(RecipeError, match="retired"):
        book.approve(r.recipe_id, by="ana")
    assert book.get(r.recipe_id).status == "retired"
    got = book.approve(r.recipe_id, by="ana", force=True)
    assert got.status == "approved" and got.approved_by == "ana"


def test_list_by_status(book):
    a = book.add_from_ticket(ticket(tid="a"), now=1.0)
    b = book.add_from_ticket(ticket(root="R2", tid="b"), now=2.0)
    c = book.add_from_ticket(ticket(root="R3", tid="c"), now=3.0)
    book.approve(b.recipe_id, by="ana")
    book.retire(c.recipe_id)
    assert [r.recipe_id for r in book.list()] == [a.recipe_id, b.recipe_id, c.recipe_id]
    assert [r.recipe_id for r in book.list("candidate")] == [a.recipe_id]
    assert [r.recipe_id for r in book.list("approved")] == [b.recipe_id]
    assert [r.recipe_id for r in book.list("retired")] == [c.recipe_id]
    with pytest.raises(RecipeError):
        book.list("bogus")


# ------------------------------------------------------------ record_outcome


def test_record_outcome_counts(book):
    r = book.add_from_ticket(ticket(), now=1.0)
    book.record_outcome(r.recipe_id, ok=True)
    got = book.record_outcome(r.recipe_id, ok=False)
    assert (got.uses, got.successes, got.status) == (2, 1, "candidate")


def test_auto_retire_after_three_uses_below_half(book):
    r = book.add_from_ticket(ticket(), now=1.0)
    book.approve(r.recipe_id, by="ana")
    book.record_outcome(r.recipe_id, ok=False)
    assert book.record_outcome(r.recipe_id, ok=False).status == "approved"  # only 2 uses
    got = book.record_outcome(r.recipe_id, ok=True)  # 1/3 < 0.5
    assert (got.uses, got.successes, got.status) == (3, 1, "retired")
    assert book.lookup(ROOT, {CFG: TEXT}) is None


def test_no_auto_retire_at_half_or_better(book):
    r = book.add_from_ticket(ticket(), now=1.0)
    book.approve(r.recipe_id, by="ana")
    for ok in (True, False, True, False):  # 2/4 == 0.5 is not below 0.5
        got = book.record_outcome(r.recipe_id, ok=ok)
    assert (got.uses, got.successes, got.status) == (4, 2, "approved")
    assert book.record_outcome(r.recipe_id, ok=False).status == "retired"  # 2/5


# ------------------------------------------------------------ lookup


def test_lookup_only_approved(book):
    r = book.add_from_ticket(ticket(), now=1.0)
    assert book.lookup(ROOT, {CFG: TEXT}) is None  # candidate
    book.approve(r.recipe_id, by="ana")
    hit = book.lookup(ROOT, {CFG: TEXT})
    assert hit is not None and hit.recipe_id == r.recipe_id
    book.retire(r.recipe_id)
    assert book.lookup(ROOT, {CFG: TEXT}) is None


def test_lookup_matches_root_only(book):
    r = book.add_from_ticket(ticket(), now=1.0)
    book.approve(r.recipe_id, by="ana")
    assert book.lookup("SomethingElse", {CFG: TEXT}) is None
    assert book.lookup(None, {CFG: TEXT}) is None


def test_lookup_edit_no_longer_applies(book):
    r = book.add_from_ticket(ticket(), now=1.0)
    book.approve(r.recipe_id, by="ana")
    # already fixed: `old` is gone
    assert book.lookup(ROOT, {CFG: "lr: 0.001\n"}) is None
    # `old` occurs twice: ambiguous
    assert book.lookup(ROOT, {CFG: "lr: -0.1\nlr: -0.1\n"}) is None
    # file missing or None
    assert book.lookup(ROOT, {}) is None
    assert book.lookup(ROOT, {CFG: None}) is None


def test_lookup_all_edits_must_apply(book):
    edits = [FIX_LR, FileEdit(path="train.py", old="bad()", new="good()")]
    r = book.add_from_ticket(ticket(edits=edits), now=1.0)
    book.approve(r.recipe_id, by="ana")
    assert book.lookup(ROOT, {CFG: TEXT, "train.py": "x = bad()\n"}).recipe_id == r.recipe_id
    assert book.lookup(ROOT, {CFG: TEXT, "train.py": "x = good()\n"}) is None


def test_lookup_create_edit(book):
    r = book.add_from_ticket(ticket(edits=[FileEdit(path="fix.py", new="X = 1\n")]), now=1.0)
    book.approve(r.recipe_id, by="ana")
    assert book.lookup(ROOT, {}).recipe_id == r.recipe_id
    assert book.lookup(ROOT, {"fix.py": None}).recipe_id == r.recipe_id
    assert book.lookup(ROOT, {"fix.py": "already here\n"}) is None


def _approved(book, new, now, outcomes=()):
    r = book.add_from_ticket(ticket(edits=[FileEdit(path=CFG, old="lr: -0.1", new=new)], tid=new), now=now)
    book.approve(r.recipe_id, by="ana")
    for ok in outcomes:
        book.record_outcome(r.recipe_id, ok=ok)
    return r.recipe_id


def test_lookup_prefers_success_rate(book):
    _approved(book, "lr: 0.1", now=1.0, outcomes=(True, False))  # 0.5, 2 uses
    best = _approved(book, "lr: 0.01", now=2.0, outcomes=(True,))  # 1.0, 1 use
    _approved(book, "lr: 0.001", now=3.0)  # unused
    assert book.lookup(ROOT, {CFG: TEXT}).recipe_id == best


def test_lookup_tie_breaks_on_uses_then_newest(book):
    _approved(book, "lr: 0.1", now=1.0, outcomes=(True,))
    more = _approved(book, "lr: 0.01", now=2.0, outcomes=(True, True))
    assert book.lookup(ROOT, {CFG: TEXT}).recipe_id == more

    book2 = RecipeBook(os.path.join(book.root, "b2"))
    _approved(book2, "lr: 0.1", now=1.0)
    newest = _approved(book2, "lr: 0.01", now=5.0)
    _approved(book2, "lr: 0.001", now=3.0)
    assert book2.lookup(ROOT, {CFG: TEXT}).recipe_id == newest


def test_lookup_skips_best_when_it_does_not_apply(book):
    best = _approved(book, "lr: 0.01", now=1.0, outcomes=(True, True))
    r = book.add_from_ticket(ticket(edits=[FileEdit(path=CFG, old="batch_size: 32", new="batch_size: 16")]),
                             now=2.0)
    book.approve(r.recipe_id, by="ana")
    assert book.lookup(ROOT, {CFG: TEXT}).recipe_id == best
    assert book.lookup(ROOT, {CFG: "lr: 0.01\nbatch_size: 32\n"}).recipe_id == r.recipe_id
