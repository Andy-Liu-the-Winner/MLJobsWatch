import dataclasses

from mljobwatch import guard, history
from mljobwatch.types import (
    Action, Citation, Decision, Diagnosis, EvidenceStatus, FailureDomain, Fix, FixKind,
    RetryOutlook,
)

ALL = tuple(FixKind)
CKPTS = ((300, "/ck/s300.pt"), (200, "/ck/s200.pt"))


def dec(action, fix=None, *, outlook=RetryOutlook.UNKNOWN, status=EvidenceStatus.HYPOTHESIS,
        cites=(), name="llm", rule=""):
    return Decision(action, Diagnosis(FailureDomain.UNKNOWN, outlook, status, "s", tuple(cites)),
                    name, fix=fix, rule=rule)


def run_guard(d, inp, rule=None):
    return guard.apply(d, inp, rule)


# ---- pass-through

def test_valid_retry_passes_untouched(f):
    d = dec(Action.RETRY)
    v = run_guard(d, f.inp(f.evidence(checkpoints=CKPTS, last_checkpoint_step=300)))
    assert (v.action, v.fix, v.overridden, v.reasons) == (Action.RETRY, None, False, ())
    assert v.original == d


def test_valid_retry_with_change_passes(f):
    run = f.run(allowed_fixes=ALL)
    inp = f.inp(f.evidence(checkpoints=CKPTS), run=run)
    fix = Fix(FixKind.PREVIOUS_CHECKPOINT, "/ck/s200.pt")
    v = run_guard(dec(Action.RETRY_WITH_CHANGE, fix), inp)
    assert (v.action, v.fix, v.overridden) == (Action.RETRY_WITH_CHANGE, fix, False)


# ---- citations

def test_citations_outside_excerpts_are_dropped_and_recorded(f):
    ex = f.excerpt(file="a.log", start=10, lines=("a", "b", "c"))
    inp = f.inp(f.evidence(excerpts=(ex,), checkpoints=CKPTS))
    good, bad1, bad2 = Citation("a.log", 12), Citation("a.log", 13), Citation("b.log", 11)
    v = run_guard(dec(Action.RETRY, cites=(good, bad1, bad2)), inp)
    assert v.original.diagnosis.citations == (good,)
    assert not v.overridden  # action and fix unchanged
    assert any("a.log:13" in r and "b.log:11" in r for r in v.reasons)


# ---- preconditions

def test_retry_on_running_job_rejected_to_rule_decision(f):
    inp = f.inp(f.evidence(state="RUNNING", seconds_since_last_metric=5))
    rule = dec(Action.OBSERVE, name="rules", rule="running_ok")
    v = run_guard(dec(Action.RETRY), inp, rule)
    assert v.action == Action.OBSERVE and v.overridden
    assert any("terminal" in r for r in v.reasons)


def test_retry_on_pending_job_without_rule_decision_observes(f):
    v = run_guard(dec(Action.RETRY), f.inp(f.evidence(state="PENDING", reason="Priority")))
    assert v.action == Action.OBSERVE and v.overridden


def test_cancel_and_retry_allowed_while_running(f):
    inp = f.inp(f.evidence(state="RUNNING", seconds_since_last_metric=5000))
    v = run_guard(dec(Action.CANCEL_AND_RETRY), inp)
    assert v.action == Action.CANCEL_AND_RETRY and not v.overridden


def test_retry_on_completed_job_rejected(f):
    v = run_guard(dec(Action.RETRY), f.inp(f.evidence(state="COMPLETED")))
    assert v.action == Action.OBSERVE


def test_no_checkpoint_after_resuming_escalates(f):
    inp = f.inp(f.evidence(resume_step=200, last_checkpoint_step=None, checkpoints=()))
    v = run_guard(dec(Action.RETRY), inp, dec(Action.RETRY, name="rules"))
    assert v.action == Action.ESCALATE and v.overridden
    assert any("checkpoint" in r for r in v.reasons)


def test_fresh_restart_allowed_when_no_checkpoint_ever(f):
    for resume in (0, None):
        inp = f.inp(f.evidence(resume_step=resume, last_checkpoint_step=None, checkpoints=()))
        assert run_guard(dec(Action.RETRY), inp).action == Action.RETRY
    # but not if an earlier attempt had written one
    inp = f.inp(f.evidence(attempt=2, resume_step=0, checkpoints=()), hist=[f.attempt(1, last_checkpoint_step=100)])
    assert run_guard(dec(Action.RETRY), inp).action == Action.ESCALATE


# ---- fix validation / downgrade

def downgraded(f, fix, run, ev=None):
    inp = f.inp(ev or f.evidence(checkpoints=CKPTS, nodes=("gpua001",)), run=run)
    v = run_guard(dec(Action.RETRY_WITH_CHANGE, fix), inp)
    return v


def test_fix_not_allowed_downgrades(f):
    v = downgraded(f, Fix(FixKind.EXCLUDE_NODE, "gpua001"), f.run(allowed_fixes=(FixKind.HALVE_BATCH,)))
    assert (v.action, v.fix, v.overridden) == (Action.RETRY, None, True)
    assert any("allowed_fixes" in r for r in v.reasons)


def test_retry_with_change_without_fix_downgrades(f):
    v = downgraded(f, None, f.run(allowed_fixes=ALL))
    assert v.action == Action.RETRY and v.overridden


def test_invalid_values_downgrade(f):
    run = f.run(allowed_fixes=ALL, max_mem_gb=64, max_walltime_s=7200, batch_size=32)
    bad = [
        Fix(FixKind.EXCLUDE_NODE, ""),
        Fix(FixKind.EXCLUDE_NODE, "a1;rm -rf"),
        Fix(FixKind.PREVIOUS_CHECKPOINT, "/not/in/manifest.pt"),
        Fix(FixKind.MORE_MEMORY, "128"),
        Fix(FixKind.MORE_MEMORY, "lots"),
        Fix(FixKind.MORE_WALLTIME, "99999"),
        Fix(FixKind.MORE_WALLTIME, "3600"),  # not more than current 3600
        Fix(FixKind.HALVE_BATCH, "32"),
        Fix(FixKind.HALVE_BATCH, "0"),
    ]
    for fix in bad:
        v = downgraded(f, fix, run)
        assert (v.action, v.fix) == (Action.RETRY, None), fix


def test_caps_missing_downgrade(f):
    run = f.run(allowed_fixes=ALL)  # no caps, no batch size
    for fix in (Fix(FixKind.MORE_MEMORY, "8"), Fix(FixKind.MORE_WALLTIME, "7200"), Fix(FixKind.HALVE_BATCH, "4")):
        assert downgraded(f, fix, run).action == Action.RETRY


def test_valid_values_within_caps_pass(f):
    run = f.run(allowed_fixes=ALL, max_mem_gb=64, max_walltime_s=7200, batch_size=32)
    good = [
        Fix(FixKind.EXCLUDE_NODE, "gpua001,gpua002"),
        Fix(FixKind.MORE_MEMORY, "64"),
        Fix(FixKind.MORE_WALLTIME, "7200"),
        Fix(FixKind.HALVE_BATCH, "16"),
        Fix(FixKind.HALVE_BATCH, "1"),
    ]
    for fix in good:
        v = downgraded(f, fix, run)
        assert (v.action, v.fix, v.overridden) == (Action.RETRY_WITH_CHANGE, fix, False), fix


def test_fix_dropped_from_non_change_action(f):
    run = f.run(allowed_fixes=ALL)
    inp = f.inp(f.evidence(checkpoints=CKPTS), run=run)
    v = run_guard(dec(Action.RETRY, Fix(FixKind.EXCLUDE_NODE, "a")), inp)
    assert v.action == Action.RETRY and v.fix is None and v.overridden


# ---- budgets

def exhausted_inp(f, **kw):
    hist = [f.attempt(i, progress=history_progress(i)) for i in range(1, 4)]
    ev = f.evidence(attempt=4, last_step=100, checkpoints=CKPTS, **kw)
    inp = f.inp(ev, hist)
    assert inp.budget.exhausted
    return inp


def history_progress(i):
    from mljobwatch.types import Progress
    return Progress.UNKNOWN if i == 1 else Progress.SAME


def test_exhausted_ledger_forces_escalate_on_retry_types(f):
    inp = exhausted_inp(f)
    for a in (Action.RETRY, Action.RETRY_WITH_CHANGE, Action.CANCEL_AND_RETRY):
        v = run_guard(dec(a, Fix(FixKind.EXCLUDE_NODE, "x") if a == Action.RETRY_WITH_CHANGE else None), inp)
        assert v.action == Action.ESCALATE and v.fix is None and v.overridden, a
        assert any("same_root_no_progress" in r for r in v.reasons)


def test_exhausted_ledger_lets_escalate_through_without_grounding(f):
    inp = exhausted_inp(f)
    v = run_guard(dec(Action.ESCALATE), inp)
    assert v.action == Action.ESCALATE and not v.overridden


def test_exhausted_ledger_does_not_turn_observe_into_escalate(f):
    inp = f.inp(f.evidence(state="RUNNING", attempt=4, last_step=100),
                [f.attempt(i, progress=history_progress(i)) for i in range(1, 4)])
    assert inp.budget.exhausted
    assert run_guard(dec(Action.OBSERVE), inp).action == Action.OBSERVE


# ---- early escalate

def grounded(f, **kw):
    ex = f.excerpt(file="a.log", start=10, lines=("x", "y"))
    return f.inp(f.evidence(excerpts=(ex,), checkpoints=CKPTS, **kw)), Citation("a.log", 11)


def test_early_escalate_passes_when_grounded_and_cannot_recover(f):
    inp, c = grounded(f)
    for status in (EvidenceStatus.ESTABLISHED, EvidenceStatus.SUPPORTED):
        v = run_guard(dec(Action.ESCALATE, outlook=RetryOutlook.CANNOT_RECOVER, status=status, cites=(c,)), inp)
        assert v.action == Action.ESCALATE and not v.overridden


def test_early_escalate_falls_back_to_rule_decision(f):
    inp, c = grounded(f)
    rule = dec(Action.RETRY, name="rules", rule="default_retry")
    cannot = RetryOutlook.CANNOT_RECOVER
    est = EvidenceStatus.ESTABLISHED
    cases = {
        "outlook": dec(Action.ESCALATE, outlook=RetryOutlook.MAY_RECOVER, status=est, cites=(c,)),
        "unknown outlook": dec(Action.ESCALATE, status=est, cites=(c,)),
        "hypothesis": dec(Action.ESCALATE, outlook=cannot, status=EvidenceStatus.HYPOTHESIS, cites=(c,)),
        "no citation": dec(Action.ESCALATE, outlook=cannot, status=est),
        "bad citation": dec(Action.ESCALATE, outlook=cannot, status=est, cites=(Citation("zz.log", 1),)),
    }
    for name, d in cases.items():
        v = run_guard(d, inp, rule)
        assert v.action == Action.RETRY and v.overridden, name
        assert v.reasons, name


def test_early_escalate_without_rule_decision_becomes_retry(f):
    inp, _ = grounded(f)
    v = run_guard(dec(Action.ESCALATE), inp, None)
    assert v.action == Action.RETRY and v.overridden


def test_rule_escalation_is_not_blocked_by_the_gate(f):
    # the rule policy names its own escalations; falling back to it must not loop
    inp = f.inp(f.evidence(state="PENDING", reason="AssocGrpBillingMinutes"))
    rule = dec(Action.ESCALATE, name="rules", rule="pending_blocked")
    v = run_guard(rule, inp, rule)
    assert v.action == Action.ESCALATE and not v.overridden and v.reasons == ()
    llm = dec(Action.ESCALATE)
    v = run_guard(llm, inp, rule)
    assert v.action == Action.ESCALATE


# ---- observe on failed terminal

def test_observe_on_failed_job_replaced_by_rule_decision(f):
    inp = f.inp(f.evidence(state="FAILED", checkpoints=CKPTS))
    rule = dec(Action.RETRY, name="rules", rule="default_retry")
    v = run_guard(dec(Action.OBSERVE), inp, rule)
    assert v.action == Action.RETRY and v.overridden
    v = run_guard(dec(Action.OBSERVE), inp, None)
    assert v.action == Action.RETRY and v.overridden


def test_observe_on_completed_or_running_is_fine(f):
    for state in ("COMPLETED", "RUNNING", "PENDING"):
        v = run_guard(dec(Action.OBSERVE), f.inp(f.evidence(state=state)))
        assert v.action == Action.OBSERVE and not v.overridden


def test_fallback_goes_through_other_checks(f):
    # rule decision proposes a fix that is not allowed -> downgraded after fallback
    inp = f.inp(f.evidence(checkpoints=CKPTS), run=f.run(allowed_fixes=()))
    rule = dec(Action.RETRY_WITH_CHANGE, Fix(FixKind.EXCLUDE_NODE, "a"), name="rules")
    v = run_guard(dec(Action.OBSERVE), inp, rule)
    assert (v.action, v.fix) == (Action.RETRY, None)


def test_guard_never_invents_an_action(f):
    # whatever the policy says, output is one of: its action, retry, escalate, observe,
    # or the rule decision's action
    inp = f.inp(f.evidence(checkpoints=CKPTS), run=f.run(allowed_fixes=ALL, max_mem_gb=8))
    for a in Action:
        for fix in (None, Fix(FixKind.MORE_MEMORY, "99")):
            v = run_guard(dec(a, fix), inp, dec(Action.RETRY, name="rules"))
            assert v.action in {a, Action.RETRY, Action.ESCALATE, Action.OBSERVE}
            assert dataclasses.is_dataclass(v.original)


# ---- tool-read ranges and rule escalations (integration additions)

def test_tool_read_ranges_are_citable(f):
    ex = f.excerpt(file="a.log", start=10, lines=("a", "b", "c"))
    inp = f.inp(f.evidence(excerpts=(ex,), checkpoints=CKPTS))
    cites = (Citation("a.log", 12), Citation("a.log", 3), Citation("a.log", 40))
    d = dec(Action.RETRY, cites=cites)
    d = dataclasses.replace(d, meta={"tool_read_ranges": [{"file": "a.log", "start_line": 1, "end_line": 5}]})
    v = run_guard(d, inp)
    assert v.original.diagnosis.citations == cites[:2]
    assert any("a.log:40" in r for r in v.reasons)
    # a grounded-only-by-tool early escalate now passes
    esc = dec(Action.ESCALATE, outlook=RetryOutlook.CANNOT_RECOVER, status=EvidenceStatus.ESTABLISHED,
              cites=(Citation("a.log", 3),))
    esc = dataclasses.replace(esc, meta=d.meta)
    assert run_guard(esc, inp).action == Action.ESCALATE
    assert run_guard(dec(Action.ESCALATE, outlook=RetryOutlook.CANNOT_RECOVER,
                         status=EvidenceStatus.ESTABLISHED, cites=(Citation("a.log", 3),)),
                     inp).action != Action.ESCALATE
    bad = dataclasses.replace(d, meta={"tool_read_ranges": [{"file": "a.log"}, "junk"]})
    assert run_guard(bad, inp).original.diagnosis.citations == cites[:1]  # malformed ranges ignored


def test_completed_nonfinite_rule_escalation_passes_without_citations(f):
    inp = f.inp(f.evidence(state="COMPLETED", root=None, nonfinite_streak=4, checkpoints=CKPTS))
    rule = dec(Action.ESCALATE, outlook=RetryOutlook.CANNOT_RECOVER, status=EvidenceStatus.SUPPORTED,
               name="rules", rule="completed_nonfinite")
    v = run_guard(rule, inp, rule)
    assert v.action == Action.ESCALATE and not v.overridden
    # even when presented as the policy's own decision with no citations
    assert run_guard(rule, inp, None).action == Action.ESCALATE


def test_policy_cannot_wave_through_a_completed_nonfinite_job(f):
    inp = f.inp(f.evidence(state="COMPLETED", root=None, nonfinite_streak=4, checkpoints=CKPTS))
    rule = dec(Action.ESCALATE, outlook=RetryOutlook.CANNOT_RECOVER, status=EvidenceStatus.SUPPORTED,
               name="rules", rule="completed_nonfinite")
    v = run_guard(dec(Action.OBSERVE), inp, rule)
    assert v.action == Action.ESCALATE and v.overridden


# ---- fresh-fix exemption from the same-root ledgers

NODE_FIX = Fix(FixKind.EXCLUDE_NODE, "gpua001")


def same_failure_inp(f, *, prior_fix=None, **run_kw):
    """Attempt 3 of the same failure with no progress: same_root exhausted (limit 2) and,
    by default, job_no_progress (count 2, limit 3) not."""
    hist = [f.attempt(1, progress=history_progress(1)), f.attempt(2, progress=history_progress(2), fix=prior_fix)]
    run = f.run(allowed_fixes=ALL, **run_kw)
    inp = f.inp(f.evidence(attempt=3, last_step=100, checkpoints=CKPTS), hist, run)
    return inp


def test_fresh_fix_allowed_past_a_same_root_ledger(f):
    inp = same_failure_inp(f)
    assert inp.budget.exhausted == ("same_root_no_progress",)
    v = run_guard(dec(Action.RETRY_WITH_CHANGE, NODE_FIX), inp)
    assert (v.action, v.fix) == (Action.RETRY_WITH_CHANGE, NODE_FIX) and not v.overridden
    assert any("same-failure budget exhausted" in r and "exclude_node is new: allowed" in r for r in v.reasons)


def test_fresh_fix_blocked_by_a_job_level_ledger(f):
    inp = same_failure_inp(f, budgets=f.Limits(job_no_progress=2))
    assert "job_no_progress" in inp.budget.exhausted
    v = run_guard(dec(Action.RETRY_WITH_CHANGE, NODE_FIX), inp)
    assert v.action == Action.ESCALATE and v.overridden
    assert any("forced escalate" in r for r in v.reasons)


def test_repeated_fix_blocked(f):
    inp = same_failure_inp(f, prior_fix=NODE_FIX)
    v = run_guard(dec(Action.RETRY_WITH_CHANGE, NODE_FIX), inp)
    assert v.action == Action.ESCALATE and v.overridden
    # a different value of the same kind is fresh
    v = run_guard(dec(Action.RETRY_WITH_CHANGE, Fix(FixKind.EXCLUDE_NODE, "gpua002")), inp)
    assert v.action == Action.RETRY_WITH_CHANGE


def test_plain_retry_and_cancel_blocked_and_invalid_fix_not_exempt(f):
    inp = same_failure_inp(f)
    for a in (Action.RETRY, Action.CANCEL_AND_RETRY):
        assert run_guard(dec(a), inp).action == Action.ESCALATE
    bad = Fix(FixKind.PREVIOUS_CHECKPOINT, "/ck/missing.pt")
    assert run_guard(dec(Action.RETRY_WITH_CHANGE, bad), inp).action == Action.ESCALATE


def test_cancel_and_retry_keeps_a_valid_checkpoint_fix(f):
    run = f.run(allowed_fixes=ALL)
    inp = f.inp(f.evidence(state="RUNNING", checkpoints=CKPTS), run=run)
    fix = Fix(FixKind.PREVIOUS_CHECKPOINT, "/ck/s200.pt")
    v = run_guard(dec(Action.CANCEL_AND_RETRY, fix), inp)
    assert (v.action, v.fix, v.overridden) == (Action.CANCEL_AND_RETRY, fix, False)


def test_cancel_and_retry_drops_an_invalid_fix(f):
    run = f.run(allowed_fixes=ALL)
    inp = f.inp(f.evidence(state="RUNNING", checkpoints=CKPTS), run=run)
    v = run_guard(dec(Action.CANCEL_AND_RETRY, Fix(FixKind.PREVIOUS_CHECKPOINT, "/nope.pt")), inp)
    assert v.action == Action.CANCEL_AND_RETRY and v.fix is None and v.overridden
    assert any("not in the manifest" in r for r in v.reasons)
    inp = f.inp(f.evidence(state="RUNNING", checkpoints=CKPTS), run=f.run(allowed_fixes=()))
    v = run_guard(dec(Action.CANCEL_AND_RETRY, Fix(FixKind.PREVIOUS_CHECKPOINT, "/ck/s200.pt")), inp)
    assert v.action == Action.CANCEL_AND_RETRY and v.fix is None
