import pytest

from mljobwatch import history
from mljobwatch.types import BudgetLimits, Fix, FixKind, Progress


def test_compare_progress(f):
    prev = f.attempt(last_step=100, last_checkpoint_step=50)
    assert history.compare_progress(prev, 120, None) == Progress.ADVANCED
    assert history.compare_progress(prev, 100, 90) == Progress.SAME  # last_step wins
    assert history.compare_progress(prev, 80, 90) == Progress.REGRESSED
    assert history.compare_progress(prev, None, 60) == Progress.ADVANCED  # checkpoint fallback
    assert history.compare_progress(prev, None, 50) == Progress.SAME
    assert history.compare_progress(prev, None, None) == Progress.UNKNOWN
    blind = f.attempt(last_step=None, last_checkpoint_step=None)
    assert history.compare_progress(blind, 10, 10) == Progress.UNKNOWN


def test_summarize_first_and_next(f):
    ev = f.evidence(attempt=1, last_step=100)
    s1 = history.summarize(ev, None)
    assert s1.progress == Progress.UNKNOWN and s1.slurm_state == "FAILED"
    assert s1.node_list == ("gpua001",) and s1.action_taken is None
    s2 = history.summarize(f.evidence(attempt=2, last_step=150), s1)
    assert s2.progress == Progress.ADVANCED and s2.attempt == 2


def test_summarize_marks_nonfinite_ending(f):
    # changed deliberately: the AttemptSummary.ended_nonfinite field replaces the old
    # "overwrite the fingerprint root with nonfinite_loss" hack; the fingerprint is untouched.
    ev = f.evidence(state="CANCELLED", root="slurm:CANCELLED", nonfinite_streak=3)
    s = history.summarize(ev, None)
    assert s.ended_nonfinite and s.fingerprint.root == "slurm:CANCELLED"
    ev = f.evidence(state="FAILED", root="ValueError: x", nonfinite_streak=3)
    s = history.summarize(ev, None)
    assert s.ended_nonfinite and s.fingerprint.root == "ValueError: x"
    assert not history.summarize(f.evidence(nonfinite_streak=2), None).ended_nonfinite
    assert history.summarize(f.evidence(nonfinite_streak=2), None, nan_steps=2).ended_nonfinite


def chain(f, n, *, root="E", entity=None, step=100, state="FAILED", varying_root=False):
    """n attempts, none advancing; returns (history, current evidence)."""
    hist, prev, ev = [], None, None
    for i in range(1, n + 1):
        ev = f.evidence(attempt=i, state=state, root=f"{root}{i}" if varying_root else root,
                        entity=entity, last_step=step)
        if i < n:
            prev = history.summarize(ev, prev)
            hist.append(prev)
    return hist, ev


def exhausted_at(f, ledger, **chain_kw):
    """First occurrence number (1-based) at which `ledger` is exhausted."""
    limits = BudgetLimits()
    for n in range(1, 12):
        hist, ev = chain(f, n, **chain_kw)
        b = history.compute_budget(hist, ev, limits)
        if ledger in b.exhausted:
            return n, b
    raise AssertionError("never exhausted")


# Boundary: limit L means "retries allowed": the count is retries already spent and the
# ledger is exhausted when count >= L, i.e. on occurrence L+1.

def test_boundary_same_root(f):
    n, b = exhausted_at(f, "same_root_no_progress")
    assert n == BudgetLimits().same_root_no_progress + 1 == 3
    assert b.same_root_no_progress == 2
    hist, ev = chain(f, 2)
    b2 = history.compute_budget(hist, ev, BudgetLimits())
    assert b2.same_root_no_progress == 1 and "same_root_no_progress" not in b2.exhausted


def test_boundary_same_root_entity(f):
    n, b = exhausted_at(f, "same_root_entity_no_progress", entity="/ck/a.pt")
    assert n == BudgetLimits().same_root_entity_no_progress + 1 == 2
    hist, ev = chain(f, 1, entity="/ck/a.pt")
    b1 = history.compute_budget(hist, ev, BudgetLimits())
    assert b1.same_root_entity_no_progress == 0
    assert "same_root_entity_no_progress" not in b1.exhausted


def test_entity_ledger_needs_entity_and_same_entity(f):
    hist, ev = chain(f, 3, entity=None)
    assert history.compute_budget(hist, ev, BudgetLimits()).same_root_entity_no_progress == 0
    hist, ev = chain(f, 3, entity="/ck/a.pt")
    hist[1] = f.attempt(2, entity="/ck/b.pt", progress=Progress.SAME)
    assert history.compute_budget(hist, ev, BudgetLimits()).same_root_entity_no_progress == 0


def test_boundary_job_any_failure(f):
    n, b = exhausted_at(f, "job_no_progress", varying_root=True)
    assert n == BudgetLimits().job_no_progress + 1 == 4
    assert b.job_no_progress == 3
    # different roots never touch the same-root ledgers
    assert b.same_root_no_progress == 0 and b.same_root_entity_no_progress == 0


def test_boundary_unknown_has_its_own_ledger(f):
    # last_step and checkpoint step unknown -> progress UNKNOWN every time
    limits = BudgetLimits()
    results = {}
    for n in range(1, 8):
        hist, prev, ev = [], None, None
        for i in range(1, n + 1):
            ev = f.evidence(attempt=i, last_step=None, last_checkpoint_step=None)
            if i < n:
                prev = history.summarize(ev, prev)
                hist.append(prev)
        results[n] = history.compute_budget(hist, ev, limits)
    first = next(n for n, b in results.items() if "unknown_progress" in b.exhausted)
    assert first == limits.unknown_progress + 1 == 4
    assert results[3].unknown_progress == 2 and not results[3].exhausted
    # UNKNOWN is never counted as no progress
    b = results[first]
    assert b.exhausted == ("unknown_progress",)
    assert b.same_root_no_progress == b.job_no_progress == 0


def test_advanced_attempt_does_not_consume_budget(f):
    hist, prev = [], None
    for i, step in enumerate([100, 100, 100, 200], start=1):
        ev = f.evidence(attempt=i, last_step=step)
        b = history.compute_budget(hist, ev, BudgetLimits())
        if i < 4:
            prev = history.summarize(ev, prev)
            hist.append(prev)
    assert b.same_root_no_progress == 0 and b.job_no_progress == 0 and not b.exhausted


def test_advance_resets_streak(f):
    steps = [100, 100, 200, 200]
    hist, prev = [], None
    for i, step in enumerate(steps, start=1):
        ev = f.evidence(attempt=i, last_step=step)
        b = history.compute_budget(hist, ev, BudgetLimits())
        if i < len(steps):
            prev = history.summarize(ev, prev)
            hist.append(prev)
    assert b.same_root_no_progress == 1  # only the last pair


@pytest.mark.parametrize("state", ["TIMEOUT", "PREEMPTED"])
def test_advanced_timeout_is_excused_and_does_not_break_streak(f, state):
    # fail, fail (no progress), TIMEOUT that advanced, fail again (no progress vs timeout)
    e1 = f.evidence(attempt=1, last_step=100)
    s1 = history.summarize(e1, None)
    e2 = f.evidence(attempt=2, last_step=100)
    s2 = history.summarize(e2, s1)
    e3 = f.evidence(attempt=3, state=state, root=f"slurm:{state}", last_step=300)
    s3 = history.summarize(e3, s2)
    assert s3.progress == Progress.ADVANCED
    # a timeout attempt on its own is never charged
    assert history.compute_budget([s1, s2], e3, BudgetLimits()).job_no_progress == 0
    e4 = f.evidence(attempt=4, last_step=300)
    b = history.compute_budget([s1, s2, s3], e4, BudgetLimits())
    # s3 is skipped: the three failures e4, s2, s1 form one streak = 2 retries spent
    assert b.same_root_no_progress == 2


def test_timeout_without_advance_is_charged(f):
    e1 = f.evidence(attempt=1, state="TIMEOUT", root="slurm:TIMEOUT", last_step=100)
    s1 = history.summarize(e1, None)
    e2 = f.evidence(attempt=2, state="TIMEOUT", root="slurm:TIMEOUT", last_step=100)
    b = history.compute_budget([s1], e2, BudgetLimits())
    assert b.same_root_no_progress == 1 and b.job_no_progress == 1


def test_limits_and_state_recorded(f):
    lim = BudgetLimits(same_root_no_progress=0)
    hist, ev = chain(f, 2)
    b = history.compute_budget(hist, ev, lim)
    assert b.limits == lim and b.exhausted == ("same_root_no_progress",)


def test_fix_bookkeeping(f):
    run = f.run(batch_size=32)
    h = [f.attempt(1, fix=Fix(FixKind.HALVE_BATCH, "16")),
         f.attempt(2, fix=Fix(FixKind.MORE_MEMORY, "64")),
         f.attempt(3, fix=Fix(FixKind.EXCLUDE_NODE, "a1, a2"))]
    assert history.current_batch_size(run, h) == 16
    assert history.current_batch_size(run, []) == 32
    assert history.current_mem_gb(h) == 64 and history.current_mem_gb([]) is None
    assert history.excluded_nodes(h) == frozenset({"a1", "a2"})
