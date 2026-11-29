"""The same blinded matrix on a real Slurm cluster (for example Delta).

  prepare  writes, per condition, a runs.d/ of run.yaml files with random run ids, one
           launcher per run (a copy of workload/train.sbatch that also exports RUN_DIR and
           MLJW_FAULT_FILE), and one fault file per run. Launchers live in <out>/launchers/ and
           fault files in <out>/scorer/live/, all named by a hash, outside every run directory.
           The monitor sees only the launcher's path; the job (the fault injector) reads the rest. The ground truth
           goes to <out>/scorer/ground_truth.json with fault_injected_at still empty.
  (you)    run `mljobwatch loop --runs <out>/<condition>/runs.d --state-dir <out>/<condition>/state
           --policy <condition> --act` for each condition
  collect  reads each run's <marker_dir>/injected_at (written by the workload when the fault
           first fires) into the ground truth, and asks sacct for the accounting the scorer uses

Then `python -m mljobwatch.eval score --out <out>` as for the simulator.
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Optional, Sequence

import yaml

from ..slurm import Runner, parse_time, subprocess_runner
from ..state import list_states
from . import manifest
from .catalog import CATALOG
from .matrix import CONDITIONS, SimParams, build_cells, build_trials

_EXPORT_MARK = "\n# --- mljobwatch eval: per-run environment ---\n"


def _launcher(template: str, run_dir: str, fault_file: str, workload_dir: str) -> str:
    lines = template.splitlines(keepends=True)
    # keep the shebang and #SBATCH header first, then add the exports
    i = 0
    while i < len(lines) and (lines[i].startswith("#!") or lines[i].startswith("#SBATCH") or not lines[i].strip()
                              or lines[i].startswith("#")):
        i += 1
    exports = (f"{_EXPORT_MARK}export RUN_DIR={json.dumps(run_dir)}\nexport WORKLOAD_DIR={json.dumps(workload_dir)}\n"
               f"export MLJW_FAULT_FILE={json.dumps(fault_file)}\n")
    return "".join(lines[:i]) + exports + "".join(lines[i:])


def prepare(out_dir: str, run_root: str, sbatch_template: str, workload_dir: str, *,
            faults: Optional[Sequence[str]] = None, conditions: Sequence[str] = CONDITIONS, n_trials: int = 5,
            ranks: Optional[Sequence[int]] = None, positions: Optional[Sequence[str]] = None,
            negative_controls: bool = True, params: Optional[SimParams] = None, seed: int = 0,
            allowed_fixes: Sequence[str] = ("exclude_node", "previous_checkpoint", "more_walltime", "more_memory",
                                            "halve_batch")) -> dict[str, manifest.TruthEntry]:
    params = params or SimParams()
    with open(sbatch_template) as f:
        template = f.read()
    live_dir = os.path.join(out_dir, "scorer", "live")
    os.makedirs(live_dir, exist_ok=True)
    cells = [c for c in build_cells(faults, ranks, positions, negative_controls)
             if c.fault_type in _LIVE_KINDS]
    truth: dict[str, manifest.TruthEntry] = {}
    markers: dict[str, str] = {}
    for trial in build_trials(cells, conditions, n_trials, seed):
        cell, info = trial.cell, CATALOG[trial.cell.fault_type]
        tag = hashlib.sha256(f"{trial.run_id}:{seed}".encode()).hexdigest()[:16]
        run_dir = os.path.join(run_root, trial.condition, trial.run_id)
        fault_file = os.path.join(live_dir, f"{tag}.json")
        step = params.injection_step(cell.position)
        if info.negative_control:
            step = int(1.5 * params.ckpt_every)
        spec = {"kind": cell.fault_type, "step": step, "rank": cell.rank,
                "marker_dir": os.path.join(live_dir, f"{tag}.markers"),
                "pause_s": params.pause_fraction * params.stall_seconds}
        if cell.fault_type == "bad_node":
            spec["nodes"] = ["@first"]
        with open(fault_file, "w") as f:
            json.dump(spec, f)
        launch_dir = os.path.join(out_dir, "launchers")
        os.makedirs(launch_dir, exist_ok=True)
        script = os.path.join(launch_dir, f"{tag}.sbatch")
        with open(script, "w") as f:
            f.write(_launcher(template, run_dir, fault_file, workload_dir))
        os.chmod(script, 0o755)
        runs_d = os.path.join(out_dir, trial.condition, "runs.d")
        os.makedirs(runs_d, exist_ok=True)
        os.makedirs(run_dir, exist_ok=True)
        cfg = {"run_id": trial.run_id, "sbatch_script": script, "run_dir": run_dir,
               "metrics_path": "metrics.jsonl", "manifest_path": "checkpoints.json",
               "log_glob": "logs/{job_id}.rank*.log", "heartbeat_glob": "heartbeat/{job_id}.rank*.json",
               "allowed_fixes": list(allowed_fixes), "batch_size": 32, "mem_gb": params.mem_gb,
               "max_mem_gb": params.max_mem_gb, "max_walltime_s": 7200, "verify_steps": params.verify_steps,
               "stall_seconds": params.stall_seconds, "nan_steps": params.nan_steps, "gpus": cell.world,
               "heartbeat_stale_s": params.heartbeat_stale_s}
        with open(os.path.join(runs_d, f"{trial.run_id}.yaml"), "w") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
        expected = info.expected(cell.position)
        truth[trial.run_id] = manifest.TruthEntry(
            fault_type=cell.fault_type, recoverable=info.recoverable,
            expected_actions=[a for a, _ in expected], expected_fixes=[x for _, x in expected],
            negative_control=info.negative_control, condition=trial.condition, cell=cell.cell_id,
            trial=trial.trial, culprit_rank=cell.rank, injection_step=step, position=cell.position,
            gpus=cell.world)
        markers[trial.run_id] = spec["marker_dir"]
    manifest.save(os.path.join(out_dir, "scorer", "ground_truth.json"), truth)
    with open(os.path.join(live_dir, "markers.json"), "w") as f:
        json.dump(markers, f, indent=1, sort_keys=True)
    return truth


# Faults the workload can inject (the simulator-only ones need a cluster event, or a
# per-attempt time or memory limit the launcher does not set).
_LIVE_KINDS = {"crash", "exception", "corrupt_checkpoint", "transient_load_error", "hang", "nan_persistent",
               "nan_once", "ddp_worker_loss", "ddp_collective_mismatch", "bad_node", "eval_pause",
               "slow_checkpoint"}


_SACCT_FMT = "JobID,JobName,Comment,State,Submit,Start,End,AllocTRES"


def collect(out_dir: str, runner: Runner = subprocess_runner, conditions: Optional[Sequence[str]] = None) -> int:
    """Fill fault_injected_at from the marker files and write scorer/accounting.jsonl from
    sacct for every job the monitor submitted. Returns the number of jobs found."""
    scorer = os.path.join(out_dir, "scorer")
    path = os.path.join(scorer, "ground_truth.json")
    truth = manifest.load(path)
    with open(os.path.join(scorer, "live", "markers.json")) as f:
        markers = json.load(f)
    for rid, t in truth.items():
        p = os.path.join(markers.get(rid, ""), "injected_at")
        if os.path.exists(p):
            with open(p) as f:
                t.fault_injected_at = float(f.read().strip())
    manifest.save(path, truth)
    jobs: dict[str, str] = {}
    for c in conditions or sorted({t.condition for t in truth.values() if t.condition}):
        for st in list_states(os.path.join(out_dir, c, "state")):
            for a in st.attempts:
                jobs[a.job_id] = st.run_id
            if st.job_id:
                jobs[st.job_id] = st.run_id
    rows = []
    if jobs:
        rc, out, err = runner(["sacct", "-X", "-n", "-P", "-j", ",".join(sorted(jobs)), "-o", _SACCT_FMT], 60.0)
        if rc != 0:
            raise RuntimeError(f"sacct exit {rc}: {err.strip()[:200]}")
        for ln in out.splitlines():
            f = ln.split("|")
            if len(f) < 8 or f[0] not in jobs:
                continue
            gpus = 1
            for part in f[7].split(","):
                if part.startswith("gres/gpu="):
                    try:
                        gpus = int(part.split("=", 1)[1])
                    except ValueError:
                        pass
            rid = jobs[f[0]]
            rows.append({"run_id": rid, "job_id": f[0], "job_name": f[1], "comment": f[2],
                         "state": f[3].split()[0] if f[3] else "", "submit": parse_time(f[4]),
                         "start": parse_time(f[5]), "end": parse_time(f[6]), "gpus": gpus,
                         "condition": truth[rid].condition})
    with open(os.path.join(scorer, "accounting.jsonl"), "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, sort_keys=True) + "\n")
    return len(rows)
