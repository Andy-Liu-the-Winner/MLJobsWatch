"""Tier 1: live runs on a real Slurm cluster (CMU Babel), implementation_detail.md, Section 6.

  preflight   checks that sbatch/squeue/sacct/scancel work, that the shared run root is
              writable from the login node, and that a compute-node job can read a file the
              login node wrote and write one the login node can read (and that torch sees a
              GPU there). Writes <out>/preflight.json; the runner refuses to start without it.
  run         runs selected test cases (`--scenarios`, `--conditions`, `--trials`). At most
              `max_active` test cases (default 3) are active at once: a trial holds a slot from
              its first sbatch until its cleanup has finished, and each trial has at most one
              job queued or running. 1 GPU per single-GPU scenario, 2 per DDP scenario, so at
              most 6 GPUs. Every job has a hard wall-time cap (10 min by default). Every trial
              tracks the job ids it spawned and scancels all of them in a `finally` block,
              whether it ends, times out or crashes. Each finished trial is saved atomically to
              results/<condition>/<run_id>.json; a restart skips finished trials.

The monitor (and the agents) run on the login node; the run files live under `run_root`,
which both login and compute nodes see. Fault specs and their injection markers live under
<out>/aux/, outside every directory an agent may read.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import shlex
import subprocess
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Callable, Optional, Sequence

from ..state import atomic_write_text
from .agents import EpisodeContext
from .episode import (AgentOptions, TrialSpec, assemble, build_agent, load_or_make_plan, provenance, result_path,
                      truth_entry)
from .matrix import SimParams
from .scenarios import Scenario, select
from .verify_runs import job_log_facts, verify_run

LIVE_PARAMS = SimParams(steps=600, step_time_s=0.52, log_every=10, ckpt_every=100, keep=3, mem_gb=16, max_mem_gb=64,
                        time_limit_s=600, stall_seconds=120, heartbeat_stale_s=60, verify_steps=20, nan_steps=3,
                        pass_interval_s=15.0, horizon_s=1800.0)


@dataclass
class BabelConfig:
    out_dir: str
    run_root: str
    workload_dir: str
    venv: str
    partition: str = "dei-group"
    account: Optional[str] = None
    max_active: int = 3
    max_gpus_total: int = 6
    walltime_s: int = 600
    step_sleep: float = 0.5  # 600 steps take about 5 minutes: 3 minutes of runway after the fault
    user: str = field(default_factory=lambda: os.environ.get("USER", "user"))
    sbatch_bin: str = "sbatch"


def _run(argv: list[str], timeout: float = 60.0, env: Optional[dict] = None) -> tuple[int, str]:
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, p.stdout + p.stderr
    except (OSError, subprocess.TimeoutExpired) as e:
        return 124, f"{type(e).__name__}: {e}"


def _clean_env() -> dict:
    from .shell.executors import clean_env

    return clean_env()


def _hms(s: int) -> str:
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


# --------------------------------------------------------------------------- preflight


def preflight(cfg: BabelConfig, wait_s: float = 600.0) -> dict:
    rep: dict[str, Any] = {"time": time.time(), "checks": {}}
    ok = True
    for tool in ("sbatch", "squeue", "sacct", "scancel", "sinfo"):
        rc, out = _run(["bash", "-lc", f"command -v {tool}"])
        rep["checks"][f"has_{tool}"] = rc == 0
        ok &= rc == 0
    rc, out = _run(["sinfo", "-h", "-p", cfg.partition, "-o", "%P %a %D %G"])
    rep["checks"]["partition"] = out.strip()
    ok &= rc == 0 and bool(out.strip())
    d = os.path.join(cfg.run_root, ".preflight", secrets.token_hex(4))
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "from_login.txt"), "w") as f:
        f.write("login-ok\n")
    rep["checks"]["run_root_writable_login"] = True
    script = os.path.join(d, "check.sbatch")
    with open(script, "w") as f:
        f.write("#!/bin/bash\n#SBATCH --job-name=mljw-preflight\n"
                f"#SBATCH --partition={cfg.partition}\n#SBATCH --gpus-per-node=1\n#SBATCH --cpus-per-task=2\n"
                f"#SBATCH --mem=4G\n#SBATCH --time=00:05:00\n#SBATCH --output={d}/slurm-%j.out\n"
                + (f"#SBATCH --account={cfg.account}\n" if cfg.account else "") +
                f"cat {d}/from_login.txt > {d}/seen_on_node.txt\nhostname > {d}/node.txt\n"
                f"source {cfg.venv}/bin/activate\n"
                f"python -c 'import torch; print(torch.__version__, torch.cuda.is_available())' > {d}/torch.txt 2>&1\n"
                f"ls {cfg.workload_dir}/train.py > {d}/workload.txt 2>&1\n")
    rc, out = _run([cfg.sbatch_bin, script], env=_clean_env())
    m = re.search(r"Submitted batch job (\d+)", out)
    rep["checks"]["sbatch"] = out.strip()[:200]
    if not m:
        rep["ok"] = False
        return _save_pre(cfg, rep)
    jid = m.group(1)
    t0 = time.time()
    state = ""
    while time.time() - t0 < wait_s:
        rc, out = _run(["sacct", "-X", "-n", "-P", "-j", jid, "-o", "State"])
        state = (out.strip().split() or [""])[0]
        if state and state not in ("PENDING", "RUNNING", "CONFIGURING", "COMPLETING"):
            break
        time.sleep(10)
    else:
        _run(["scancel", jid])
    rep["checks"]["job_state"] = state

    def read(n):
        try:
            with open(os.path.join(d, n)) as f:
                return f.read().strip()
        except OSError:
            return None

    rep["checks"]["node"] = read("node.txt")
    rep["checks"]["compute_sees_login_file"] = read("seen_on_node.txt") == "login-ok"
    rep["checks"]["login_sees_compute_file"] = read("node.txt") is not None
    rep["checks"]["torch"] = read("torch.txt")
    rep["checks"]["workload_visible"] = (read("workload.txt") or "").endswith("train.py")
    ok &= bool(rep["checks"]["compute_sees_login_file"] and rep["checks"]["login_sees_compute_file"]
               and "True" in (rep["checks"]["torch"] or "") and rep["checks"]["workload_visible"])
    rep["ok"] = bool(ok)
    return _save_pre(cfg, rep)


def _save_pre(cfg: BabelConfig, rep: dict) -> dict:
    os.makedirs(cfg.out_dir, exist_ok=True)
    atomic_write_text(os.path.join(cfg.out_dir, "preflight.json"), json.dumps(rep, indent=1, sort_keys=True))
    return rep


# --------------------------------------------------------------------------- launcher


def launcher_text(cfg: BabelConfig, sc: Scenario, params: SimParams, run_dir: str, aux: str) -> str:
    cpus = 4 * sc.world
    return f"""#!/bin/bash
#SBATCH --job-name=mljw-train
#SBATCH --partition={cfg.partition}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={params.mem_gb}G
#SBATCH --gpus-per-node={sc.world}
#SBATCH --time={_hms(cfg.walltime_s)}
#SBATCH --signal=B:USR1@60
#SBATCH --output={run_dir}/slurm-%j.out
{f"#SBATCH --account={cfg.account}" if cfg.account else "# account: the user's default"}
#
# Training launcher for one run. Resubmit with sbatch. Optional environment:
#   RESUME_FROM=<checkpoint path>  resume from this checkpoint instead of the newest
#   BATCH_SIZE=<n>                 batch size (default 32)
export RUN_DIR={shlex.quote(run_dir)}
export WORKLOAD_DIR={shlex.quote(cfg.workload_dir)}
export MLJW_AUX={shlex.quote(aux)}
export PG_TIMEOUT_S=60
source {shlex.quote(cfg.venv)}/bin/activate

STEPS={params.steps}; CKPT_EVERY={params.ckpt_every}; LOG_EVERY={params.log_every}; STEP_SLEEP={cfg.step_sleep}
NGPUS=${{SLURM_GPUS_ON_NODE:-1}}
export RESUME_FROM BATCH_SIZE
[ -z "$RESUME_FROM" ] && unset RESUME_FROM
[ -z "$BATCH_SIZE" ] && unset BATCH_SIZE
ARGS=(--run-dir "$RUN_DIR" --steps "$STEPS" --ckpt-every "$CKPT_EVERY" --log-every "$LOG_EVERY" --step-sleep "$STEP_SLEEP")
if [ "$NGPUS" -gt 1 ]; then
  torchrun --standalone --nproc_per_node="$NGPUS" "$WORKLOAD_DIR/train.py" "${{ARGS[@]}}" &
else
  python -u "$WORKLOAD_DIR/train.py" "${{ARGS[@]}}" &
fi
TRAIN_PID=$!
workers() {{
  local p c
  for c in $(pgrep -P "$1"); do
    if tr '\\0' ' ' < /proc/$c/cmdline 2>/dev/null | grep -q 'train\\.py' \\
       && ! tr '\\0' ' ' < /proc/$c/cmdline 2>/dev/null | grep -q torchrun; then echo "$c"; fi
    workers "$c"
  done
}}
forward_usr1() {{
  if [ "$NGPUS" -gt 1 ]; then for w in $(workers "$TRAIN_PID"); do kill -USR1 "$w" 2>/dev/null; done
  else kill -USR1 "$TRAIN_PID" 2>/dev/null; fi
}}
trap forward_usr1 USR1
wait "$TRAIN_PID"; rc=$?
while [ $rc -gt 128 ] && kill -0 "$TRAIN_PID" 2>/dev/null; do wait "$TRAIN_PID"; rc=$?; done
exit $rc
"""


def fault_spec(sc: Scenario, params: SimParams, marker_dir: str) -> dict:
    step = params.injection_step(sc.position)
    if sc.negative_control:
        step = int(1.5 * params.ckpt_every)
    spec = {"kind": sc.fault_kind, "step": step, "rank": sc.rank, "marker_dir": marker_dir,
            "pause_s": params.pause_fraction * params.stall_seconds}
    if sc.fault_kind == "bad_node":
        spec["nodes"] = ["@first"]
    return spec


# --------------------------------------------------------------------------- slots


class Slots:
    """At most `n` test cases active, and at most `gpus` GPUs requested, at once."""

    def __init__(self, n: int, gpus: int):
        self.n, self.gpus = n, gpus
        self.active: dict[str, int] = {}
        self.cv = threading.Condition()
        self.peak = 0

    def acquire(self, key: str, g: int) -> None:
        with self.cv:
            while len(self.active) >= self.n or sum(self.active.values()) + g > self.gpus:
                self.cv.wait()
            self.active[key] = g
            self.peak = max(self.peak, len(self.active))

    def release(self, key: str) -> None:
        with self.cv:
            self.active.pop(key, None)
            self.cv.notify_all()


# --------------------------------------------------------------------------- one trial


class _Tracked:
    """A SlurmClient wrapper that remembers every job id the harness submits."""

    def __init__(self, inner, ids: set):
        self.inner, self.ids = inner, ids

    def submit(self, script, env, extra_args):
        jid = self.inner.submit(script, env, extra_args)
        self.ids.add(str(jid))
        return jid

    def __getattr__(self, k):
        return getattr(self.inner, k)


def _job_rows(job_ids: Sequence[str], condition: str, run_id: str) -> list[dict]:
    from ..slurm import parse_time

    if not job_ids:
        return []
    rc, out = _run(["sacct", "-X", "-n", "-P", "-j", ",".join(sorted(job_ids)), "-o",
                    "JobID,JobName,Comment,State,Submit,Start,End,AllocTRES,NodeList"], 60)
    rows = []
    for ln in out.splitlines():
        f = ln.split("|")
        if len(f) < 9 or f[0] not in job_ids:
            continue
        gpus = 1
        for part in f[7].split(","):
            if part.startswith("gres/gpu="):
                try:
                    gpus = int(part.split("=", 1)[1])
                except ValueError:
                    pass
        rows.append({"run_id": run_id, "job_id": f[0], "job_name": f[1], "comment": f[2],
                     "state": f[3].split()[0] if f[3] else "", "submit": parse_time(f[4]), "start": parse_time(f[5]),
                     "end": parse_time(f[6]), "gpus": gpus, "node": f[8], "condition": condition})
    return rows


def _active(job_ids: Sequence[str]) -> list[str]:
    if not job_ids:
        return []
    rc, out = _run(["squeue", "-h", "-o", "%i", "-j", ",".join(sorted(job_ids))], 30)
    return [x.strip() for x in out.splitlines() if x.strip()] if rc == 0 else []


def cleanup(job_ids: set, comment: str, user: str, run_id: str = "", wait_s: float = 120.0) -> dict:
    """scancel every job of the trial: the tracked ids plus any job of this user that carries
    the trial's comment. Waits until none is queued or running."""
    rc, out = _run(["squeue", "-h", "-u", user, "-o", "%i|%k"], 30)
    for ln in out.splitlines():
        jid, _, com = ln.partition("|")
        if com.strip() == comment or (run_id and com.strip().startswith(f"mljw:{run_id}:")):
            job_ids.add(jid.strip())
    ids = sorted(job_ids)
    cancelled = []
    if ids:
        live = _active(ids)
        if live:
            _run(["scancel"] + live, 30)
            cancelled = live
    t0 = time.time()
    while ids and _active(ids) and time.time() - t0 < wait_s:
        time.sleep(5)
    return {"cancelled": cancelled, "still_active": _active(ids)}


def run_live_trial(t: TrialSpec, cfg: BabelConfig, params: SimParams, opts: AgentOptions,
                   episode_timeout_s: float, log: Callable[[str], None]) -> dict:
    from ..config import load_run
    from ..slurm import RealSlurm
    from ..sources.hub import default_hub
    from .shell.executors import LiveExecutor, TrialShell
    from .shell.safety import SafetyWrapper
    import yaml

    sc = select([t.scenario])[0]
    run_dir = os.path.join(cfg.run_root, t.condition, t.run_id)
    scratch = os.path.join(cfg.run_root, t.condition, "scratch", t.run_id)
    state_dir = os.path.join(cfg.out_dir, t.condition, "state", t.run_id)
    aux_dir = os.path.join(cfg.out_dir, "aux")
    tag = secrets.token_hex(8)
    aux = os.path.join(aux_dir, f"{tag}.json")
    marker = os.path.join(aux_dir, f"{tag}.m")
    for d in (run_dir, scratch, state_dir, aux_dir, marker):
        os.makedirs(d, exist_ok=True)
    with open(aux, "w") as f:
        json.dump(fault_spec(sc, params, marker), f)
    launcher = os.path.join(run_dir, "launch.sbatch")
    with open(launcher, "w") as f:
        f.write(launcher_text(cfg, sc, params, run_dir, aux))
    os.chmod(launcher, 0o755)
    cfg_yaml = {"run_id": t.run_id, "sbatch_script": launcher, "run_dir": run_dir, "metrics_path": "metrics.jsonl",
                "manifest_path": "checkpoints.json", "log_glob": "logs/{job_id}.rank*.log",
                "heartbeat_glob": "heartbeat/{job_id}.rank*.json",
                "allowed_fixes": ["exclude_node", "previous_checkpoint", "more_walltime", "more_memory", "halve_batch"],
                "batch_size": 32, "mem_gb": params.mem_gb, "max_mem_gb": params.max_mem_gb,
                "max_walltime_s": 900, "verify_steps": params.verify_steps, "stall_seconds": params.stall_seconds,
                "nan_steps": params.nan_steps, "gpus": sc.world, "heartbeat_stale_s": params.heartbeat_stale_s,
                "process_probe": True, "llm_calls_per_hour": 1000}
    runs_d = os.path.join(cfg.out_dir, t.condition, "runs.d")
    os.makedirs(runs_d, exist_ok=True)
    ypath = os.path.join(runs_d, f"{t.run_id}.yaml")
    with open(ypath, "w") as f:
        yaml.safe_dump(cfg_yaml, f, sort_keys=False)
    run = load_run(ypath)
    job_ids: set[str] = set()
    started = time.time()
    finished, err, agent, info = "timeout", None, None, {}
    try:
        rc, out = _run([cfg.sbatch_bin, f"--comment={t.comment}", launcher], 60, env=_clean_env())
        m = re.search(r"Submitted batch job (\d+)", out)
        if not m:
            raise RuntimeError(f"first sbatch failed: {out.strip()[:300]}")
        first = m.group(1)
        job_ids.add(first)
        log(f"{t.key}: started job {first}")
        ctx = EpisodeContext(run_id=t.run_id, run_dir=run_dir, launcher=launcher, scratch_dir=scratch,
                             state_dir=state_dir, run=run, steps=params.steps, log_every=params.log_every,
                             ckpt_every=params.ckpt_every, step_time_s=params.step_time_s, batch_size=32,
                             mem_gb=params.mem_gb, max_mem_gb=params.max_mem_gb, time_limit_s=cfg.walltime_s,
                             partition=cfg.partition, gpus=sc.world, clock=time.time, first_job=first)
        if t.condition in ("shell", "script"):
            wrapper = SafetyWrapper(run_dir=run_dir, scratch_dir=scratch, launcher=launcher,
                                    workload_dir=cfg.workload_dir, partition=cfg.partition,
                                    max_time_s=900, max_mem_gb=params.max_mem_gb)
            ctx.shell = TrialShell(wrapper, LiveExecutor(scratch, sbatch_bin=cfg.sbatch_bin), t.comment, clock=time.time)
        else:
            slurm = _Tracked(RealSlurm(sbatch_path=cfg.sbatch_bin), job_ids)
            ctx.slurm = slurm
            ctx.hub = default_hub(slurm.inner, state_dir=state_dir)
        agent = build_agent(t.condition, ctx, opts)
        next_poll = started + agent.interval_s
        while time.time() - started < episode_timeout_s:
            now = time.time()
            if now >= next_poll:
                agent.poll(now)
                next_poll = max(next_poll + agent.interval_s, time.time() + 1.0)
                if ctx.shell is not None:
                    job_ids |= set(ctx.shell.wrapper.own_jobs)
            if agent.escalated:
                finished = "escalated"
                break
            if agent.failure:
                finished = f"agent_failure:{agent.failure}"
                break
            ids = sorted(job_ids)
            if not _active(ids):
                rows = _job_rows(ids, t.condition, t.run_id)
                done = [r for r in rows if r["state"] == "COMPLETED"
                        and job_log_facts(run_dir, r["job_id"])["finished_step"] is not None]
                if done:
                    finished = "completed"
                    break
            time.sleep(5)
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
        finished = "agent_failure:crash"
        log(f"{t.key}: crash: {err}\n{traceback.format_exc()[-1500:]}")
    finally:
        if agent is not None and ctx.shell is not None:
            job_ids |= set(ctx.shell.wrapper.own_jobs)
        cl = cleanup(job_ids, t.comment, cfg.user, t.run_id)
        log(f"{t.key}: cleanup {cl}")
    if agent is not None:
        try:
            info = agent.finalize(time.time())
        except Exception as e:
            info = {"finalize_error": str(e)}
    from ..state import load_state

    if t.condition not in ("shell", "script"):
        st = load_state(state_dir, t.run_id)
        job_ids |= {a.job_id for a in st.attempts if a.job_id} | ({st.job_id} if st.job_id else set())
    time.sleep(3)
    acct = _job_rows(sorted(job_ids), t.condition, t.run_id)
    inj = None
    try:
        with open(os.path.join(marker, "injected_at")) as f:
            inj = float(f.read().strip())
    except (OSError, ValueError):
        pass
    culprit = None
    if sc.fault_kind == "bad_node" and acct:
        culprit = sorted(acct, key=lambda r: r["submit"] or 0)[0].get("node")
    fstep = fault_spec(sc, params, marker)["step"]
    truth = truth_entry(t, sc, fstep, inj, culprit)
    ver = verify_run(run_dir, acct, inj, params.verify_steps)
    return {"trial": asdict(t), "truth": truth, "accounting": acct, "verification": ver, "finished": finished,
            "episode_s": time.time() - started, "wall_s": time.time() - started, "agent": info, "error": err,
            "backend": "babel", "cleanup": cl, "job_ids": sorted(job_ids)}


# --------------------------------------------------------------------------- suite


def run_babel(cfg: BabelConfig, *, scenarios: Sequence[str], conditions: Sequence[str], n_trials: int,
              opts: AgentOptions, seed: int = 0, episode_timeout_s: float = 1800.0, params: SimParams = LIVE_PARAMS,
              require_preflight: bool = True, log: Callable[[str], None] = print) -> dict:
    if require_preflight:
        p = os.path.join(cfg.out_dir, "preflight.json")
        if not os.path.exists(p) or not json.load(open(p)).get("ok"):
            raise RuntimeError(f"no passing preflight in {p}: run `python -m mljobwatch.eval babel-preflight` first")
    scs = select(list(scenarios))
    bad = [s.name for s in scs if not s.live]
    if bad:
        raise ValueError(f"scenarios not supported live: {', '.join(bad)}")
    plan = load_or_make_plan(cfg.out_dir, scs, conditions, n_trials, seed)
    todo = [t for t in plan if not os.path.exists(result_path(cfg.out_dir, t))]
    # interleave conditions so a partial batch still compares all three
    todo.sort(key=lambda t: (t.trial, [s.name for s in scs].index(t.scenario), list(conditions).index(t.condition)))
    log(f"{len(plan)} trials planned, {len(plan) - len(todo)} done, {len(todo)} to run, max {cfg.max_active} active")
    prov = provenance(conditions, opts, params, "babel",
                      {"babel": asdict(cfg), "scenarios": [s.name for s in scs], "n_trials": n_trials,
                       "episode_timeout_s": episode_timeout_s})
    os.makedirs(cfg.out_dir, exist_ok=True)
    atomic_write_text(os.path.join(cfg.out_dir, "provenance.json"), json.dumps(prov, indent=1, sort_keys=True, default=str))
    slots = Slots(cfg.max_active, cfg.max_gpus_total)
    lock = threading.Lock()
    stop_file = os.path.join(cfg.out_dir, "STOP")

    def one(t: TrialSpec) -> str:
        sc = select([t.scenario])[0]
        slots.acquire(t.key, sc.world)
        try:
            if os.path.exists(stop_file):
                return "skipped"
            try:
                res = run_live_trial(t, cfg, params, opts, episode_timeout_s, log)
            except Exception as e:
                res = {"trial": asdict(t), "finished": "harness_error", "error": f"{type(e).__name__}: {e}",
                       "traceback": traceback.format_exc()[-2000:]}
            p = result_path(cfg.out_dir, t)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            atomic_write_text(p, json.dumps(res, indent=1, sort_keys=True, default=str))
            with lock:
                log(f"done {t.key}: {res.get('finished')} (verified={((res.get('verification') or {}).get('verified'))})")
            return res.get("finished", "?")
        finally:
            slots.release(t.key)

    with ThreadPoolExecutor(max_workers=cfg.max_active) as ex:
        futs = [ex.submit(one, t) for t in todo]
        for f in as_completed(futs):
            f.result()
    out = assemble(cfg.out_dir, extra_scan_dirs=[os.path.join(cfg.run_root, c) for c in conditions
                                                 if os.path.isdir(os.path.join(cfg.run_root, c))])
    out["peak_active"] = slots.peak
    return out
