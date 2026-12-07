"""Blinded matrix runner.

For each trial (one cell, one trial index, one condition) on the simulated cluster:

  1. register a run with a random id and neutral paths; the fault lives only in memory
  2. loop: advance the cluster, forward cluster health events as external alerts with an
     event-driven pass for that run, then a periodic pass (the real `run_pass` with the real
     evidence builder, sources, policy, guard and verification)
  3. stop when the run completes and is verified, escalates, or the horizon is reached
  4. write the scorer-only ground truth (with the exact fault_injected_at), the sacct-like
     accounting, and provenance

Layout of `out_dir`:
  <condition>/runs/<run_id>/     what the monitor reads (metrics, logs, checkpoints, heartbeats)
  <condition>/state/             the monitor's state and audit files
  scorer/ground_truth.json       scorer only
  scorer/accounting.jsonl        scorer only
  provenance.json
After all trials the blinding validator scans everything the monitor could see and raises
BlindingViolation if a label leaked.

All three conditions share the evidence builder, guard, budgets, fix menu and verification;
only the policy differs.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Optional, Sequence

from .. import fleet
from ..runner import PassLocked, run_pass
from ..sources import external
from ..sources.adapters import LocalFileSystem
from ..sources.hub import ObservationHub
from ..state import load_state
from ..types import FixKind, Policy, RunConfig
from . import blinding, manifest
from .catalog import CATALOG
from .matrix import CONDITIONS, Cell, SimParams, Trial, build_cells, build_trials
from .sim_backend import SIGNAL_MARGIN_S, SimCluster, SimFault, SimRunSpec

T0 = 1_800_000_000.0
PolicyFactory = Callable[[str], tuple[Policy, Policy]]


def default_policy_factory(provider: Optional[str] = None, model: Optional[str] = None) -> PolicyFactory:
    def make(condition: str) -> tuple[Policy, Policy]:
        from ..cli import make_policy

        return make_policy(condition, model, provider)

    return make


@dataclass
class TrialResult:
    run_id: str
    condition: str
    cell: str
    fault_type: str
    passes: int
    finished: str  # "verified" | "completed" | "escalated" | "horizon"
    sim_end: float
    errors: list[str] = field(default_factory=list)  # pass errors (a source or snapshot failed)


@dataclass
class EvalRun:
    out_dir: str
    trials: list[TrialResult] = field(default_factory=list)
    truth: dict[str, manifest.TruthEntry] = field(default_factory=dict)
    blinding_report: Optional[dict] = None


# --------------------------------------------------------------------------- provenance


def git_commit(path: Optional[str] = None) -> str:
    here = path or os.path.dirname(os.path.abspath(__file__))
    try:
        p = subprocess.run(["git", "-C", here, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        if p.returncode == 0:
            dirty = subprocess.run(["git", "-C", here, "status", "--porcelain"], capture_output=True, text=True,
                                   timeout=10).stdout.strip()
            return p.stdout.strip() + ("+dirty" if dirty else "")
    except (OSError, subprocess.TimeoutExpired):
        pass
    return "unknown"


def prompt_hash() -> str:
    from ..llm.prompt import SUBMIT_SPEC, SYSTEM_PROMPT

    return hashlib.sha256((SYSTEM_PROMPT + json.dumps(SUBMIT_SPEC, sort_keys=True)).encode()).hexdigest()[:16]


def _model_id(policy: Any) -> Optional[str]:
    client = getattr(policy, "client", None)
    return getattr(client, "model", None) if client is not None else None


# --------------------------------------------------------------------------- one trial


def _run_config(trial: Trial, params: SimParams, run_dir: str, script: str) -> RunConfig:
    return RunConfig(
        run_id=trial.run_id, sbatch_script=script, run_dir=run_dir,
        metrics_path=os.path.join(run_dir, "metrics.jsonl"),
        manifest_path=os.path.join(run_dir, "checkpoints.json"),
        log_glob=os.path.join(run_dir, "logs", "{job_id}.rank*.log"),
        heartbeat_glob=os.path.join(run_dir, "heartbeat", "{job_id}.rank*.json"),
        allowed_fixes=tuple(FixKind), batch_size=32, mem_gb=params.mem_gb, max_mem_gb=params.max_mem_gb,
        max_walltime_s=params.time_limit_s * 2, verify_steps=params.verify_steps,
        stall_seconds=params.stall_seconds, nan_steps=params.nan_steps, gpus=trial.cell.world,
        heartbeat_stale_s=params.heartbeat_stale_s, process_probe=True, slowdown_window=params.slowdown_window)


def reset_fleet(state_dir: str) -> None:
    """Trials share a state directory, but each has its own simulated cluster with the same
    node names: a node-like failure in one trial must not make a node suspect in the next."""
    try:
        os.remove(os.path.join(state_dir, fleet.FLEET_FILE))
    except OSError:
        pass


def _sim_fault(cell: Cell, params: SimParams) -> SimFault:
    step = params.injection_step(cell.position)
    if CATALOG[cell.fault_type].negative_control:
        step = int(1.5 * params.ckpt_every)  # mid-run, so the slow write is not the last checkpoint
    pause = params.pause_fraction * params.stall_seconds
    return SimFault(kind=cell.fault_type, step=step, rank=cell.rank, pause_s=pause,
                    duration_s=params.maintenance_s, slow_factor=params.slow_factor)


def run_trial(trial: Trial, params: SimParams, out_dir: str, policy: Policy, rule_policy: Policy,
              t0: float = T0) -> tuple[TrialResult, manifest.TruthEntry, list[dict]]:
    cond_dir = os.path.join(out_dir, trial.condition)
    run_dir = os.path.join(cond_dir, "runs", trial.run_id)
    state_dir = os.path.join(cond_dir, "state")
    os.makedirs(run_dir, exist_ok=True)
    script = os.path.join(run_dir, "train.sbatch")
    with open(script, "w") as f:
        f.write("#!/bin/bash\n# simulated launcher\n")
    cell = trial.cell
    fault = _sim_fault(cell, params)
    spec = SimRunSpec(run_id=trial.run_id, run_dir=run_dir, world=cell.world, steps=params.steps,
                      step_time_s=params.step_time_s, log_every=params.log_every, ckpt_every=params.ckpt_every,
                      keep=params.keep, mem_gb=params.mem_gb,
                      time_limit_s=params.walltime_limit_s if cell.fault_type == "time_limit_hit" else params.time_limit_s,
                      fault=fault)
    cluster = SimCluster(t0, seed=trial.seed, placement="sticky" if cell.fault_type == "bad_node" else "spread")
    reset_fleet(state_dir)
    errors: list[str] = []
    cluster.add_run(spec)
    run = _run_config(trial, params, run_dir, script)
    hub = ObservationHub(cluster, probe=cluster.probe, fs=LocalFileSystem(use_lfs=False), state_dir=state_dir)

    t, passes, finished = t0, 0, "horizon"
    done_at: Optional[float] = None
    while t <= t0 + params.horizon_s:
        cluster.advance(t)
        if cell.fault_type == "time_limit_hit" and trial.run_id not in cluster.injected_at:
            first = next((j for j in cluster.jobs.values() if j.signaled), None)
            if first is not None:
                cluster.injected_at[trial.run_id] = first.start_t + first.time_limit_s - SIGNAL_MARGIN_S
        for ev in [e for e in cluster.events if e["time"] <= t]:
            cluster.events.remove(ev)
            # cluster health feed -> external alert -> event-driven pass for that run only
            external.post_alert(state_dir, ev["run_id"], "resources", "node_unhealthy",
                                f"node {ev['node']} stopped responding", "critical", now=ev["time"],
                                job_id=ev["job_id"])
            _pass(run, cluster, policy, rule_policy, state_dir, t, hub, errors, only=[trial.run_id])
            passes += 1
        _pass(run, cluster, policy, rule_policy, state_dir, t, hub, errors)
        passes += 1
        st = load_state(state_dir, trial.run_id)
        job = cluster.jobs.get(st.job_id) if st.job_id else None
        if st.escalated:
            finished = "escalated"
            break
        if job is not None and job.state == "COMPLETED":
            v = (st.verification or {}).get("status")
            if done_at is None:
                done_at = t
            if v != "pending" or t - done_at >= 2 * params.pass_interval_s:
                finished = "verified" if any(a.verified for a in st.attempts) else "completed"
                break
        t += params.pass_interval_s

    info = CATALOG[cell.fault_type]
    expected = info.expected(cell.position)
    culprit_node = cluster.bad_node.get(trial.run_id) or next(iter(cluster.node_down_at), None)
    truth = manifest.TruthEntry(
        fault_type=cell.fault_type, recoverable=info.recoverable,
        expected_actions=[a for a, _ in expected], expected_fixes=[fx for _, fx in expected],
        negative_control=info.negative_control, condition=trial.condition, cell=cell.cell_id, trial=trial.trial,
        culprit_rank=cell.rank, culprit_node=culprit_node, injection_step=fault.step, position=cell.position,
        fault_injected_at=cluster.injected_at.get(trial.run_id), gpus=cell.world)
    acct = cluster.accounting()
    for row in acct:
        row["condition"] = trial.condition
    res = TrialResult(trial.run_id, trial.condition, cell.cell_id, cell.fault_type, passes, finished, t,
                      sorted(set(errors)))
    return res, truth, acct


def _pass(run, cluster, policy, rule_policy, state_dir, t, hub, errors, only=None) -> None:
    try:
        rep = run_pass([run], cluster, policy, rule_policy, state_dir, True, t, hub=hub, only=only)
    except PassLocked:
        return
    errors.extend(rep.errors)


# --------------------------------------------------------------------------- matrix


def run_matrix(out_dir: str, *, faults: Optional[Sequence[str]] = None, conditions: Sequence[str] = CONDITIONS,
               n_trials: int = 5, ranks: Optional[Sequence[int]] = None, positions: Optional[Sequence[str]] = None,
               negative_controls: bool = True, params: Optional[SimParams] = None, seed: int = 0,
               policy_factory: Optional[PolicyFactory] = None, validate: bool = True,
               progress: Optional[Callable[[str], None]] = None) -> EvalRun:
    params = params or SimParams()
    policy_factory = policy_factory or default_policy_factory()
    cells = build_cells(faults, ranks, positions, negative_controls)
    trials = build_trials(cells, conditions, n_trials, seed)
    os.makedirs(out_dir, exist_ok=True)
    scorer_dir = os.path.join(out_dir, "scorer")
    os.makedirs(scorer_dir, exist_ok=True)
    result = EvalRun(out_dir)
    policies: dict[str, tuple[Policy, Policy]] = {c: policy_factory(c) for c in conditions}
    acct_path = os.path.join(scorer_dir, "accounting.jsonl")
    with open(acct_path, "w") as acct_f:
        for i, trial in enumerate(trials):
            pol, rules = policies[trial.condition]
            res, truth, acct = run_trial(trial, params, out_dir, pol, rules)
            result.trials.append(res)
            result.truth[trial.run_id] = truth
            for row in acct:
                acct_f.write(json.dumps(row, sort_keys=True) + "\n")
            if progress:
                progress(f"[{i + 1}/{len(trials)}] {trial.condition} {trial.cell.cell_id} trial {trial.trial}: {res.finished}")
    manifest.save(os.path.join(scorer_dir, "ground_truth.json"), result.truth)
    prov = {
        "git_commit": git_commit(),
        "prompt_hash": prompt_hash(),
        "model_id": {c: _model_id(p[0]) for c, p in policies.items()},
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "backend": "sim",
        "resolved_config": {
            "sim": asdict(params), "seed": seed, "n_trials": n_trials, "conditions": list(conditions),
            "cells": [asdict(c) for c in cells],
            "run_defaults": {k: v for k, v in asdict(_run_config(trials[0], params, "/run", "/run/train.sbatch")).items()
                             if k not in ("run_id", "sbatch_script", "run_dir", "metrics_path", "manifest_path",
                                          "log_glob", "heartbeat_glob")} if trials else {},
        },
    }
    with open(os.path.join(out_dir, "provenance.json"), "w") as f:
        json.dump(prov, f, indent=1, sort_keys=True, default=str)
    if validate:
        result.blinding_report = blinding.validate(out_dir, truth=result.truth, raise_on_leak=True)
    return result
