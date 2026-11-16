from mljobwatch import detectors
from mljobwatch.types import JobPhase, Progress


def names(fs):
    return [x.name for x in fs]


def run(f, ev, hist=(), run=None, now=None):
    return detectors.run_detectors(ev, tuple(hist), run or f.run(), now if now is not None else f.NOW)


def test_stall(f):
    ev = f.evidence(state="RUNNING", seconds_since_last_metric=901)
    assert names(run(f, ev)) == ["stall"]
    assert run(f, f.evidence(state="RUNNING", seconds_since_last_metric=900)) == ()
    assert run(f, f.evidence(state="RUNNING", seconds_since_last_metric=None)) == ()
    # not running -> no stall
    assert "stall" not in names(run(f, f.evidence(state="FAILED", seconds_since_last_metric=5000)))
    assert names(run(f, ev, run=f.run(stall_seconds=1000))) == []


def test_nonfinite_loss(f):
    assert names(run(f, f.evidence(state="RUNNING", nonfinite_streak=3))) == ["nonfinite_loss"]
    assert run(f, f.evidence(state="RUNNING", nonfinite_streak=2)) == ()
    assert run(f, f.evidence(state="RUNNING", nonfinite_streak=2), run=f.run(nan_steps=2))


def test_restart_storm(f):
    now = f.NOW
    hist = [f.attempt(i, start_time=now - 100 * i) for i in range(1, 5)]
    ev = f.evidence(attempt=5, state="RUNNING", start_time=now - 10)
    assert "restart_storm" in names(run(f, ev, hist))
    # only 4 attempts in the window
    assert "restart_storm" not in names(run(f, ev, hist[1:]))
    # five attempts but one is outside 30 minutes
    old = [f.attempt(i, start_time=now - 100 * i) for i in range(1, 5)]
    old[3] = f.attempt(4, start_time=now - 3600)
    assert "restart_storm" not in names(run(f, ev, old))


def test_stalled_progress(f):
    hist = [f.attempt(i, last_checkpoint_step=500) for i in range(1, 3)]
    ev = f.evidence(attempt=3, state="FAILED", last_checkpoint_step=500)
    assert "stalled_progress" in names(run(f, ev, hist))
    # a running attempt is not "finished"
    ev_run = f.evidence(attempt=3, state="RUNNING", last_checkpoint_step=500)
    assert "stalled_progress" not in names(run(f, ev_run, hist))
    # checkpoint advanced
    ev2 = f.evidence(attempt=3, state="FAILED", last_checkpoint_step=600)
    assert "stalled_progress" not in names(run(f, ev2, hist))
    # unknown checkpoint step is not evidence
    ev3 = f.evidence(attempt=3, state="FAILED", last_checkpoint_step=None)
    assert "stalled_progress" not in names(run(f, ev3, [f.attempt(i) for i in range(1, 3)]))


def test_pending_blocked(f):
    for reason in ["AssocGrpBillingMinutes", "QOSMaxJobsPerUserLimit", "PartitionTimeLimit",
                   "ReqNodeNotAvail, UnavailableNodes:gpua001", "JobHeldUser"]:
        ev = f.evidence(state="PENDING", reason=reason)
        assert names(run(f, ev)) == ["pending_blocked"], reason
    for reason in ["Priority", "Resources", None]:
        assert run(f, f.evidence(state="PENDING", reason=reason)) == ()
    ev = f.evidence(state="PENDING", reason="Priority")
    got = detectors.run_detectors(ev, (), f.run(), f.NOW, blocked_reasons={"Priority"})
    assert names(got) == ["pending_blocked"]
