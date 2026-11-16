import subprocess

import pytest

from mljobwatch.slurm import (FakeSlurm, RealSlurm, SlurmSubmitError, expand_nodelist,
                              parse_duration, parse_exit_code, phase_of)
from mljobwatch.types import JobPhase, SlurmJobInfo, SlurmUnavailable

# Real `sacct -X -n -P` output recorded on Delta (read-only), node name kept, user/account absent.
SACCT_DONE = "23906125|COMPLETED|0:0|gpua050|2026-11-13T15:51:55|2026-11-13T16:10:48|2026-11-13T16:10:57|00:01:00\n"
SACCT_KILLED = "100|FAILED|1:9|gpua[001-002]|2026-11-13T10:00:00|2026-11-13T10:05:00|2026-11-13T10:30:00|1-00:00:00\n"
SACCT_CANCEL = "101|CANCELLED by 123|0:15|gpua004|2026-11-13T10:00:00|Unknown|Unknown|UNLIMITED\n"
SQUEUE_RUN = "RUNNING|None|gpua050|2026-11-13T15:51:55|2026-11-13T16:10:48|1:00\n"
SQUEUE_PEND = "PENDING|Priority||2026-11-13T15:51:55|2026-11-14T01:00:00|12:00:00\n"
MAINT = "Slurm Maintenance in Progress. Commands are unavailable.\n"


def make_runner(responses):
    calls = []

    def runner(argv, timeout):
        calls.append((list(argv), timeout))
        r = responses[argv[0]]
        if isinstance(r, Exception):
            raise r
        return r

    runner.calls = calls
    return runner


def test_expand_nodelist():
    assert expand_nodelist("gpua[001-003,007]") == ("gpua001", "gpua002", "gpua003", "gpua007")
    assert expand_nodelist("gpua050") == ("gpua050",)
    assert expand_nodelist("gpua[001-002],gpub003") == ("gpua001", "gpua002", "gpub003")
    assert expand_nodelist("gpua[8-10]") == ("gpua8", "gpua9", "gpua10")
    assert expand_nodelist("None assigned") == ()
    assert expand_nodelist("") == ()


def test_parse_helpers():
    assert parse_exit_code("1:9") == (1, 9)
    assert parse_exit_code("0:0") == (0, None)
    assert parse_exit_code("junk") == (None, None)
    assert parse_duration("1-02:00:00") == 93600
    assert parse_duration("00:01:00") == 60
    assert parse_duration("12:00") == 720
    assert parse_duration("UNLIMITED") is None


def test_phase_of():
    assert phase_of("PENDING") == JobPhase.PENDING
    assert phase_of("RUNNING") == JobPhase.RUNNING
    assert phase_of("COMPLETING") == JobPhase.RUNNING
    for s in ("FAILED", "TIMEOUT", "PREEMPTED", "NODE_FAIL", "OUT_OF_MEMORY", "CANCELLED", "COMPLETED"):
        assert phase_of(s) == JobPhase.TERMINAL
    assert phase_of("WEIRD") == JobPhase.UNKNOWN


def test_query_squeue_running():
    r = make_runner({"squeue": (0, SQUEUE_RUN, "")})
    info = RealSlurm(runner=r).query("1")
    assert info.state == "RUNNING" and info.phase == JobPhase.RUNNING
    assert info.node_list == ("gpua050",) and info.reason is None
    assert info.time_limit_s == 60 and info.start_time and info.submit_time
    assert [c[0][0] for c in r.calls] == ["squeue"]
    assert r.calls[0][1] == 30.0


def test_query_squeue_pending_has_reason_no_start():
    r = make_runner({"squeue": (0, SQUEUE_PEND, "")})
    info = RealSlurm(runner=r).query("1")
    assert info.phase == JobPhase.PENDING and info.reason == "Priority"
    assert info.start_time is None and info.node_list == ()


def test_query_falls_back_to_sacct():
    r = make_runner({"squeue": (0, "", ""), "sacct": (0, SACCT_KILLED, "")})
    info = RealSlurm(runner=r).query("100")
    assert (info.state, info.exit_code, info.signal) == ("FAILED", 1, 9)
    assert info.node_list == ("gpua001", "gpua002")
    assert info.time_limit_s == 86400 and info.end_time > info.start_time


def test_query_invalid_job_id_then_sacct_real_format():
    r = make_runner({"squeue": (1, "", "slurm_load_jobs error: Invalid job id specified\n"),
                     "sacct": (0, SACCT_DONE, "")})
    info = RealSlurm(runner=r).query("23906125")
    assert info.state == "COMPLETED" and info.phase == JobPhase.TERMINAL and info.exit_code == 0


def test_cancelled_by_keeps_first_word_and_unknown_times():
    r = make_runner({"squeue": (0, "", ""), "sacct": (0, SACCT_CANCEL, "")})
    info = RealSlurm(runner=r).query("101")
    assert info.state == "CANCELLED" and info.signal == 15
    assert info.start_time is None and info.end_time is None and info.time_limit_s is None


def test_unknown_job_returns_none():
    r = make_runner({"squeue": (0, "", ""), "sacct": (0, "", "")})
    assert RealSlurm(runner=r).query("5") is None


def test_terminal_squeue_prefers_sacct():
    r = make_runner({"squeue": (0, "COMPLETED|None|gpua050|2026-11-13T15:51:55|2026-11-13T16:10:48|1:00\n", ""),
                     "sacct": (0, SACCT_DONE.replace("23906125", "7"), "")})
    info = RealSlurm(runner=r).query("7")
    assert info.exit_code == 0 and info.end_time is not None


@pytest.mark.parametrize("responses", [
    {"squeue": subprocess.TimeoutExpired("squeue", 30)},
    {"squeue": (1, "", "slurm_load_jobs error: Unable to contact slurm controller")},
    {"squeue": (0, MAINT, "")},
    {"squeue": (1, "", MAINT)},
    {"squeue": FileNotFoundError("squeue")},
    {"squeue": (0, "", ""), "sacct": subprocess.TimeoutExpired("sacct", 30)},
    {"squeue": (0, "", ""), "sacct": (1, "", "sacct: error: Problem talking to the database")},
    {"squeue": (0, "", ""), "sacct": (0, MAINT, "")},
])
def test_unavailable(responses):
    with pytest.raises(SlurmUnavailable):
        RealSlurm(runner=make_runner(responses)).query("1")


def test_submit_argv_and_parse():
    r = make_runner({"sbatch": (0, "4242;delta\n", "")})
    s = RealSlurm(runner=r, timeout_s=5)
    jid = s.submit("/x/train.sbatch", {"RESUME_FROM": "/c/ck_10.pt", "BATCH_SIZE": "16"},
                   ["--exclude=gpua001", "--time=02:00:00"])
    assert jid == "4242"
    argv, timeout = r.calls[0]
    assert argv == ["sbatch", "--parsable", "--exclude=gpua001", "--time=02:00:00",
                    "--export=ALL,RESUME_FROM=/c/ck_10.pt,BATCH_SIZE=16", "/x/train.sbatch"]
    assert timeout == 5


def test_submit_no_env_omits_export_and_rejects_commas():
    r = make_runner({"sbatch": (0, "9\n", "")})
    s = RealSlurm(runner=r)
    s.submit("s.sbatch", {}, [])
    assert r.calls[0][0] == ["sbatch", "--parsable", "s.sbatch"]
    with pytest.raises(ValueError):
        s.submit("s.sbatch", {"A": "x,y"}, [])


def test_submit_failures():
    with pytest.raises(SlurmSubmitError):
        RealSlurm(runner=make_runner({"sbatch": (1, "", "sbatch: error: Batch job submission failed")})).submit("s", {}, [])
    with pytest.raises(SlurmUnavailable):
        RealSlurm(runner=make_runner({"sbatch": (0, MAINT, "")})).submit("s", {}, [])
    with pytest.raises(SlurmUnavailable):
        RealSlurm(runner=make_runner({"sbatch": subprocess.TimeoutExpired("sbatch", 30)})).submit("s", {}, [])


def test_cancel():
    r = make_runner({"scancel": (0, "", "")})
    assert RealSlurm(runner=r).cancel("12") is True
    assert r.calls[0][0] == ["scancel", "12"]
    assert RealSlurm(runner=make_runner({"scancel": (1, "", "Invalid job id")})).cancel("12") is False


def test_fake_slurm():
    f = FakeSlurm()
    assert f.query("1") is None
    info = SlurmJobInfo(job_id="1", state="RUNNING", phase=JobPhase.RUNNING)
    f.set("1", info)
    assert f.query("1") is info
    f.next_job_ids = ["77"]
    assert f.submit("s", {"A": "1"}, ["--x"]) == "77"
    assert f.submitted == [("s", {"A": "1"}, ["--x"])]
    assert f.query("77").phase == JobPhase.PENDING
    assert f.cancel("1") and f.cancelled == ["1"]
    assert f.submit("s", {}, []) != "77"
    f.unavailable = True
    for call in (lambda: f.query("1"), lambda: f.submit("s", {}, []), lambda: f.cancel("1")):
        with pytest.raises(SlurmUnavailable):
            call()


# ---- find_by_comment

SQUEUE_COMMENTS = "700|mljw:r:1:aaa\n705|mljw:r:2:bbb\n706|mljw:r:2:bbb-extra\n"
SACCT_COMMENTS = "690|mljw:r:2:bbb\n701|mljw:r:2:bbb\n702|\n"


def test_find_by_comment_argv_and_newest_wins():
    runner = make_runner({"squeue": (0, SQUEUE_COMMENTS, ""), "sacct": (0, SACCT_COMMENTS, "")})
    s = RealSlurm(runner=runner)
    assert s.find_by_comment("mljw:r:2:bbb") == "705"  # 705 (squeue) beats 701 and 690 (sacct)
    assert runner.calls[0][0] == ["squeue", "--me", "-h", "-o", "%i|%k"]
    assert runner.calls[1][0] == ["sacct", "-X", "-n", "-P", "--starttime", "now-7days",
                                  "-o", "JobID,Comment"]


def test_find_by_comment_only_in_sacct_and_none():
    s = RealSlurm(runner=make_runner({"squeue": (0, "", ""), "sacct": (0, SACCT_COMMENTS, "")}))
    assert s.find_by_comment("mljw:r:2:bbb") == "701"
    assert s.find_by_comment("mljw:r:2:bb") is None  # exact match only
    assert s.find_by_comment("nope") is None


@pytest.mark.parametrize("responses", [
    {"squeue": (1, "", "slurm_load_jobs error"), "sacct": (0, "", "")},
    {"squeue": (0, "", ""), "sacct": (1, "", "boom")},
    {"squeue": subprocess.TimeoutExpired("squeue", 5), "sacct": (0, "", "")},
    {"squeue": (0, "", ""), "sacct": (0, MAINT, "")},
])
def test_find_by_comment_failures_are_unavailable(responses):
    with pytest.raises(SlurmUnavailable):
        RealSlurm(runner=make_runner(responses)).find_by_comment("c")


def test_fake_slurm_remembers_comments():
    f = FakeSlurm()
    a = f.submit("s.sh", {}, ["--comment=c1", "--job-name=x"])
    b = f.submit("s.sh", {}, ["--comment=c1"])
    f.submit("s.sh", {}, ["--comment=c2"])
    f.submit("s.sh", {}, [])
    assert f.find_by_comment("c1") == b and b > a
    assert f.find_by_comment("c2") is not None and f.find_by_comment("zzz") is None
    f.unavailable = True
    with pytest.raises(SlurmUnavailable):
        f.find_by_comment("c1")
