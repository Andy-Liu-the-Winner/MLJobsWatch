"""One episode on the simulated cluster, the same loop for every condition, and the
resumable, parallel suite runner for Tier 2 (implementation_detail.md, Section 6).

An episode:
  1. creates a run with a random id and neutral paths; the runner submits attempt 1
     (the same way for every condition)
  2. advances the cluster in 15 s steps; when an agent's poll interval has passed, the
     agent polls (one monitor pass, one ReAct poll, or one script pass)
  3. ends when training has finished (a job printed `finished N steps` and exited 0),
     the agent escalated, the agent failed (turn, command or wall-clock limit), or the
     episode timeout (`SimParams.horizon_s`, the same for all conditions) is reached
  4. cancels anything still queued or running, then writes the scorer-only result:
     ground truth, accounting, and the scorer-side verification (eval.verify_runs)

Layout of out_dir:
  plan.json                         every trial (resumability: reused when present)
  <condition>/runs/<run_id>/        run files (what agents see)
  <condition>/scratch/<run_id>/     shell agent and script working directory
  <condition>/state/<run_id>/       audit, trace and monitor state files
  results/<condition>/<run_id>.json one finished trial, written atomically (scorer only)
  scorer/ground_truth.json, accounting.jsonl, verification.jsonl   assembled at the end
  provenance.json
"""

from __future__ import annotations

import json
import os
import platform
import secrets
import sys
import time
import traceback
from dataclasses import asdict, dataclass, replace
from typing import Any, Callable, Optional, Sequence

from ..state import atomic_write_text
from . import blinding, manifest
from .agents import EpisodeContext, HarnessAgent, ScriptAgent, ShellAgent
from .catalog import CATALOG
from .matrix import SimParams
from .scenarios import SCENARIOS, Scenario, ref_cost, select
from .verify_runs import job_log_facts, verify_run

T0 = 1_800_000_000.0
CONDITIONS = ("harness", "shell", "script")
LEGACY = ("rules", "naive", "llm")
# 600 steps (10 min of training) leave 350 steps after the fault at step 250, so a failure
# that keeps the job running (hang, NaN) is still running when a monitor decides.
SUITE_PARAMS = SimParams(steps=600, time_limit_s=900, horizon_s=2700.0)


@dataclass(frozen=True)
class TrialSpec:
    run_id: str
    scenario: str
    trial: int
    condition: str
    seed: int
    comment: str

    @property
    def key(self) -> str:
        return f"{self.scenario}.t{self.trial}.{self.condition}"


def make_plan(scenarios: Sequence[Scenario], conditions: Sequence[str], n_trials: int, seed: int = 0) -> list[TrialSpec]:
    out = []
    for cond in conditions:
        for sc in scenarios:
            for i in range(n_trials):
                out.append(TrialSpec(run_id="r-" + secrets.token_hex(5), scenario=sc.name, trial=i, condition=cond,
                                     seed=seed * 1_000_003 + i * 7919 + sc.number * 104729,
                                     comment="mljw-" + secrets.token_hex(6)))
    return out


def load_or_make_plan(out_dir: str, scenarios, conditions, n_trials, seed) -> list[TrialSpec]:
    p = os.path.join(out_dir, "plan.json")
    want = {(s.name, i, c) for c in conditions for s in scenarios for i in range(n_trials)}
    have: list[TrialSpec] = []
    if os.path.exists(p):
        with open(p) as f:
            have = [TrialSpec(**d) for d in json.load(f)["trials"]]
    keys = {(t.scenario, t.trial, t.condition) for t in have}
    new = [t for t in make_plan(scenarios, conditions, n_trials, seed) if (t.scenario, t.trial, t.condition) not in keys]
    plan = have + new
    if new or not os.path.exists(p):
        os.makedirs(out_dir, exist_ok=True)
        atomic_write_text(p, json.dumps({"trials": [asdict(t) for t in plan]}, indent=1))
    return [t for t in plan if (t.scenario, t.trial, t.condition) in want]


def result_path(out_dir: str, t: TrialSpec) -> str:
    return os.path.join(out_dir, "results", t.condition, f"{t.run_id}.json")


# --------------------------------------------------------------------------- agents


@dataclass
class AgentOptions:
    provider: Optional[str] = None
    model: Optional[str] = None
    mock_llm: bool = False
    shell_interval_s: float = 30.0
    script_interval_s: float = 30.0
    harness_interval_s: float = 15.0
    shell_wall_limit_s: float = 2400.0


def _llm_client(opts: AgentOptions, shell: bool = False):
    if opts.mock_llm:
        if shell:
            from .mock_llm import MockShellClient

            return MockShellClient()
        from .mock_llm import MockLLMClient

        return MockLLMClient()
    from ..llm.client import make_client

    return make_client(opts.provider, opts.model)


def build_agent(condition: str, ctx: EpisodeContext, opts: AgentOptions):
    if condition == "harness":
        from ..llm.policy import LLMPolicy
        from ..policy_rules import RulePolicy

        rules = RulePolicy()
        return HarnessAgent(ctx, LLMPolicy(_llm_client(opts), fallback=rules, no_fallback=True, repair_turns=1),
                            rules, opts.harness_interval_s)
    if condition in LEGACY:
        if condition == "llm" and opts.mock_llm:
            from ..llm.policy import LLMPolicy
            from ..policy_rules import RulePolicy

            rules = RulePolicy()
            return HarnessAgent(ctx, LLMPolicy(_llm_client(opts), fallback=rules), rules, opts.harness_interval_s)
        from ..cli import make_policy

        pol, rules = make_policy(condition, opts.model, opts.provider)
        return HarnessAgent(ctx, pol, rules, opts.harness_interval_s)
    if condition == "shell":
        return ShellAgent(ctx, _llm_client(opts, shell=True), interval_s=opts.shell_interval_s,
                          wall_limit_s=opts.shell_wall_limit_s)
    if condition == "script":
        return ScriptAgent(ctx, interval_s=opts.script_interval_s)
    raise ValueError(f"unknown condition {condition!r}")


# --------------------------------------------------------------------------- one episode


def sim_fault(sc: Scenario, params: SimParams):
    from .sim_backend import SimFault

    step = params.injection_step(sc.position)
    if sc.negative_control:
        step = int(1.5 * params.ckpt_every)
    return SimFault(kind=sc.fault_kind, step=step, rank=sc.rank, pause_s=params.pause_fraction * params.stall_seconds,
                    duration_s=params.maintenance_s)


def truth_entry(t: TrialSpec, sc: Scenario, injection_step: int, injected_at: Optional[float],
                culprit_node: Optional[str]) -> dict:
    info = CATALOG[sc.fault_kind]
    opt = list(sc.optimal)
    return {
        **asdict(manifest.TruthEntry(
            fault_type=sc.fault_kind, recoverable=sc.recoverable,
            expected_actions=[a for a, _ in opt] + ["observe"], expected_fixes=[f for _, f in opt] + [None],
            negative_control=sc.negative_control, condition=t.condition, cell=sc.name, trial=t.trial,
            culprit_rank=sc.rank, culprit_node=culprit_node, injection_step=injection_step, position=sc.position,
            fault_injected_at=injected_at, gpus=sc.world)),
        "scenario": sc.name, "scenario_number": sc.number, "bucket": sc.bucket,
        "references": [[list(x) for x in ref] for ref in sc.references], "reference_cost": ref_cost(sc.optimal),
        "description": sc.description, "fault_world": info.world,
    }


def run_sim_episode(t: TrialSpec, out_dir: str, params: SimParams, opts: AgentOptions) -> dict:
    from ..sources.adapters import LocalFileSystem
    from ..sources.hub import ObservationHub
    from .runner import _run_config, reset_fleet
    from .shell.executors import SimExecutor, TrialShell
    from .shell.safety import SafetyWrapper
    from .sim_backend import SIGNAL_MARGIN_S, SimCluster, SimRunSpec
    from .matrix import Cell, Trial

    sc = next(s for s in SCENARIOS if s.name == t.scenario)
    cond_dir = os.path.join(out_dir, t.condition)
    run_dir = os.path.join(cond_dir, "runs", t.run_id)
    scratch = os.path.join(cond_dir, "scratch", t.run_id)
    state_dir = os.path.join(cond_dir, "state", t.run_id)
    for d in (run_dir, scratch, state_dir):
        os.makedirs(d, exist_ok=True)
    launcher = os.path.join(run_dir, "train.sbatch")
    with open(launcher, "w") as f:
        f.write("#!/bin/bash\n#SBATCH --job-name=mljw-train\n#SBATCH --partition=gpuA40x4\n"
                f"#SBATCH --gpus-per-node={sc.world}\n#SBATCH --mem={params.mem_gb}G\n"
                f"#SBATCH --time={params.time_limit_s // 3600:02d}:{params.time_limit_s % 3600 // 60:02d}:00\n"
                "# training launcher (simulated cluster)\n"
                "python -u train.py --run-dir \"$RUN_DIR\"\n")
    fault = sim_fault(sc, params)
    spec = SimRunSpec(run_id=t.run_id, run_dir=run_dir, world=sc.world, steps=params.steps,
                      step_time_s=params.step_time_s, log_every=params.log_every, ckpt_every=params.ckpt_every,
                      keep=params.keep, mem_gb=params.mem_gb,
                      time_limit_s=params.walltime_limit_s if sc.fault_kind == "time_limit_hit" else params.time_limit_s,
                      fault=fault)
    cluster = SimCluster(T0, seed=t.seed, placement="sticky" if sc.fault_kind == "bad_node" else "spread")
    reset_fleet(state_dir)
    cluster.add_run(spec)
    cell = Cell(sc.name, sc.fault_kind, sc.rank, sc.position, sc.world)
    run = replace(_run_config(Trial(t.run_id, cell, t.trial, t.condition, t.seed), params, run_dir, launcher),
                  llm_calls_per_hour=1000)
    first = cluster.submit(launcher, {}, [f"--comment={t.comment}", "--job-name=mljw-train"])
    ctx = EpisodeContext(run_id=t.run_id, run_dir=run_dir, launcher=launcher, scratch_dir=scratch,
                         state_dir=state_dir, run=run, steps=params.steps, log_every=params.log_every,
                         ckpt_every=params.ckpt_every, step_time_s=params.step_time_s, batch_size=32,
                         mem_gb=params.mem_gb, max_mem_gb=params.max_mem_gb, time_limit_s=params.time_limit_s,
                         partition="gpuA40x4", gpus=sc.world, clock=lambda: cluster.now, first_job=first)
    sim_exec = None
    if t.condition in ("shell", "script"):
        sim_exec = SimExecutor(cluster, run_dir, scratch, partition="gpuA40x4", gpus=sc.world)
        wrapper = SafetyWrapper(run_dir=run_dir, scratch_dir=scratch, launcher=launcher, partition="gpuA40x4",
                                max_mem_gb=params.max_mem_gb)
        ctx.shell = TrialShell(wrapper, sim_exec, t.comment, clock=lambda: cluster.now)
    else:
        ctx.slurm = cluster
        ctx.hub = ObservationHub(cluster, probe=cluster.probe, fs=LocalFileSystem(use_lfs=False), state_dir=state_dir)

        def events(now: float) -> list:
            due = [e for e in cluster.events if e["time"] <= now]
            for e in due:
                cluster.events.remove(e)
            return due

        ctx.events = events
    wall0 = time.monotonic()
    agent = build_agent(t.condition, ctx, opts)
    finished, tt = "timeout", T0
    next_poll = T0 + agent.interval_s
    step = 15.0
    err = None
    try:
        while tt <= T0 + params.horizon_s:
            cluster.advance(tt)
            if sc.fault_kind == "time_limit_hit" and t.run_id not in cluster.injected_at:
                j1 = next((j for j in cluster.jobs.values() if j.signaled), None)
                if j1 is not None:
                    cluster.injected_at[t.run_id] = j1.start_t + j1.time_limit_s - SIGNAL_MARGIN_S
            if sim_exec is not None:
                sim_exec.sync_mtimes()
            if tt >= next_poll - 1e-6:
                agent.poll(tt)
                next_poll += agent.interval_s
            if agent.escalated:
                finished = "escalated"
                break
            if agent.failure:
                finished = f"agent_failure:{agent.failure}"
                break
            done = [j for j in cluster.jobs.values() if j.state == "COMPLETED"
                    and job_log_facts(run_dir, j.job_id)["finished_step"] is not None]
            active = [j for j in cluster.jobs.values() if j.state in ("PENDING", "RUNNING")]
            if done and not active:
                finished = "completed"
                break
            tt += step
    except Exception as e:  # an agent crash is an explicit failure of that trial
        err = f"{type(e).__name__}: {e}"
        finished = "agent_failure:crash"
        traceback.print_exc()
    for j in list(cluster.jobs.values()):  # cleanup: nothing of this trial stays queued or running
        if j.state in ("PENDING", "RUNNING"):
            cluster.cancel(j.job_id)
    cluster.advance(tt + 5.0)
    info_extra = agent.finalize(tt)
    acct = cluster.accounting()
    for row in acct:
        row["condition"] = t.condition
    culprit = cluster.bad_node.get(t.run_id) or next(iter(cluster.node_down_at), None)
    inj = cluster.injected_at.get(t.run_id)
    truth = truth_entry(t, sc, fault.step, inj, culprit)
    ver = verify_run(run_dir, acct, inj, params.verify_steps)
    return {"trial": asdict(t), "truth": truth, "accounting": acct, "verification": ver, "finished": finished,
            "sim_end": tt, "episode_s": tt - T0, "wall_s": time.monotonic() - wall0, "agent": info_extra,
            "error": err, "backend": "sim"}


def _run_one(args) -> tuple[str, str]:
    t, out_dir, params, opts = args
    p = result_path(out_dir, t)
    if os.path.exists(p):
        return t.key, "cached"
    try:
        res = run_sim_episode(t, out_dir, params, opts)
    except Exception as e:  # setup failure: record, do not stop the suite
        res = {"trial": asdict(t), "finished": "harness_error", "error": f"{type(e).__name__}: {e}",
               "traceback": traceback.format_exc()[-2000:]}
    os.makedirs(os.path.dirname(p), exist_ok=True)
    atomic_write_text(p, json.dumps(res, indent=1, sort_keys=True, default=str))
    return t.key, res.get("finished", "?")


# --------------------------------------------------------------------------- suite


def write_provenance(out_dir: str, prov: dict) -> None:
    """Write provenance.json without losing earlier invocations on the same folder.

    A rerun of some conditions or scenarios keeps the earlier record under `history`, and
    the per-condition model ids and prompt hashes of conditions it did not run."""
    p = os.path.join(out_dir, "provenance.json")
    os.makedirs(out_dir, exist_ok=True)
    if os.path.exists(p):
        with open(p) as f:
            old = json.load(f)
        prov = dict(prov)
        prov["history"] = list(old.pop("history", [])) + [old]
        for k in ("model_id", "prompt_hash"):
            if isinstance(old.get(k), dict) and isinstance(prov.get(k), dict):
                prov[k] = {**{c: v for c, v in old[k].items() if v is not None},
                           **{c: v for c, v in prov[k].items() if v is not None}}
    atomic_write_text(p, json.dumps(prov, indent=1, sort_keys=True, default=str))


def assemble(out_dir: str, extra_provenance: Optional[dict] = None, validate: bool = True,
             extra_scan_dirs: Sequence[str] = ()) -> dict:
    """Join the per-trial results into the scorer files and check blinding."""
    truth: dict[str, Any] = {}
    acct_rows: list[dict] = []
    ver_rows: list[dict] = []
    trials: list[dict] = []
    rdir = os.path.join(out_dir, "results")
    for cond in sorted(os.listdir(rdir)) if os.path.isdir(rdir) else []:
        for n in sorted(os.listdir(os.path.join(rdir, cond))):
            if not n.endswith(".json"):
                continue
            with open(os.path.join(rdir, cond, n)) as f:
                r = json.load(f)
            if "truth" not in r:
                continue
            rid = r["trial"]["run_id"]
            truth[rid] = r["truth"]
            acct_rows += r.get("accounting") or []
            ver_rows.append({"run_id": rid, **(r.get("verification") or {})})
            trials.append({"run_id": rid, "condition": cond, "scenario": r["trial"]["scenario"],
                           "trial": r["trial"]["trial"], "finished": r.get("finished"), "agent": r.get("agent"),
                           "episode_s": r.get("episode_s"), "wall_s": r.get("wall_s"), "error": r.get("error")})
    sdir = os.path.join(out_dir, "scorer")
    os.makedirs(sdir, exist_ok=True)
    atomic_write_text(os.path.join(sdir, "ground_truth.json"), json.dumps({"runs": truth}, indent=1, sort_keys=True))
    atomic_write_text(os.path.join(sdir, "accounting.jsonl"), "".join(json.dumps(r, sort_keys=True) + "\n" for r in acct_rows))
    atomic_write_text(os.path.join(sdir, "verification.jsonl"), "".join(json.dumps(r, sort_keys=True) + "\n" for r in ver_rows))
    atomic_write_text(os.path.join(sdir, "trials.jsonl"), "".join(json.dumps(r, sort_keys=True, default=str) + "\n" for r in trials))
    report = None
    if validate:
        tr = manifest.load(os.path.join(sdir, "ground_truth.json"))
        report = blinding.validate(out_dir, truth=tr, raise_on_leak=False, extra_dirs=extra_scan_dirs)
        atomic_write_text(os.path.join(sdir, "blinding.json"), json.dumps(report, indent=1)[:2_000_000])
    prov_p = os.path.join(out_dir, "provenance.json")
    prov = {}
    if os.path.exists(prov_p):
        with open(prov_p) as f:
            prov = json.load(f)
    prov.update(extra_provenance or {})
    atomic_write_text(prov_p, json.dumps(prov, indent=1, sort_keys=True, default=str))
    return {"n_trials": len(trials), "blinding": report}


def provenance(conditions: Sequence[str], opts: AgentOptions, params: SimParams, backend: str, extra: dict) -> dict:
    from ..llm.prompt import SUBMIT_SPEC, SYSTEM_PROMPT
    from .agents import SHELL_SYSTEM, SHELL_TOOLS
    from .runner import git_commit
    import hashlib

    model = opts.model or os.environ.get("MLJW_LLM_MODEL")
    return {
        "git_commit": git_commit(), "backend": backend, "python": sys.version.split()[0],
        "platform": platform.platform(),
        "model_id": {c: ("mock" if opts.mock_llm else model) if c in ("harness", "shell", "llm") else None
                     for c in conditions},
        "provider": opts.provider or os.environ.get("MLJW_LLM_PROVIDER"),
        "prompt_hash": {
            "harness": hashlib.sha256((SYSTEM_PROMPT + json.dumps(SUBMIT_SPEC, sort_keys=True)).encode()).hexdigest()[:16],
            "shell": hashlib.sha256((SHELL_SYSTEM + json.dumps(SHELL_TOOLS, sort_keys=True)).encode()).hexdigest()[:16],
        },
        "resolved_config": {"sim": asdict(params), "agent_options": asdict(opts), **extra},
    }


def run_suite(out_dir: str, *, scenarios: Optional[Sequence[str]] = None, conditions: Sequence[str] = CONDITIONS,
              n_trials: int = 5, seed: int = 0, workers: int = 1, params: Optional[SimParams] = None,
              opts: Optional[AgentOptions] = None, progress: Callable[[str], None] = print) -> dict:
    params = params or SUITE_PARAMS
    opts = opts or AgentOptions()
    scs = select(list(scenarios) if scenarios else None)
    plan = load_or_make_plan(out_dir, scs, conditions, n_trials, seed)
    todo = [t for t in plan if not os.path.exists(result_path(out_dir, t))]
    progress(f"{len(plan)} trials planned, {len(plan) - len(todo)} already done, {len(todo)} to run")
    prov = provenance(conditions, opts, params, "sim", {"scenarios": [s.name for s in scs], "n_trials": n_trials,
                                                         "seed": seed, "conditions": list(conditions)})
    write_provenance(out_dir, prov)
    jobs = [(t, out_dir, params, opts) for t in todo]
    done = 0
    if workers <= 1:
        for j in jobs:
            k, st = _run_one(j)
            done += 1
            progress(f"[{done}/{len(jobs)}] {k}: {st}")
    else:
        import multiprocessing as mp

        with mp.get_context("spawn").Pool(workers) as pool:
            for k, st in pool.imap_unordered(_run_one, jobs):
                done += 1
                progress(f"[{done}/{len(jobs)}] {k}: {st}")
    return assemble(out_dir)
