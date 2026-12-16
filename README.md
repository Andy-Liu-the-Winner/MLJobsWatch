# MLJobsWatch

A Slurm-native monitor that watches ML training jobs from the outside, diagnoses failures, and applies a bounded fix.

Training jobs tend to fail at 3am: a crashed rank, a hung process, a NaN loss, a corrupt checkpoint, a bad node. MLJobsWatch checks each registered run on a schedule, works out what happened from Slurm state, metrics, the checkpoint manifest and logs, and then retries, retries with a fix, cancels and retries, or escalates to a human with a report. It does nothing to your jobs unless you pass `--act`.

The Python package and CLI are named `mljobwatch`.

## How it works

One invocation is one pass over every registered run. There is no long-lived agent: the LLM, if used, is called only at the policy stage.

```mermaid
flowchart LR
    S[Slurm: squeue / sacct] --> C
    F[Run files: metrics JSONL, checkpoint manifest, rank logs] --> C
    C[1 collect] --> E[2 evidence] --> D[3 detect] --> P[4 policy] --> G[5 guard] --> A[6 act] --> V[7 verify]
    A -- sbatch / scancel --> S
    V --> O1[state JSON]
    V --> O2[audit JSONL]
    G --> O3[escalation report]
```

- Runs are registered, not discovered. Each has a `run.yaml` naming its sbatch script, metrics, manifest, logs and allowed fixes.
- Stages 2 to 5 are pure functions of the evidence record and stored state, so they can be tested and replayed without a cluster.
- The policy proposes an action with a diagnosis. The guard, the same for every policy, checks preconditions, the fix menu and retry budgets, and can downgrade or reject the action.
- Fixes reach the job through environment variables (`RESUME_FROM`, `EXCLUDE_NODES`, `BATCH_SIZE`) and `sbatch` arguments (`--exclude`, `--time`, `--mem`). The monitor never edits your scripts.
- Slurm command failures mean "unknown", not "job gone". A pass that cannot see Slurm is reported as degraded.

## What it can do

Policies (`--policy`):

| Policy | Behaviour |
|---|---|
| `rules` (default) | Deterministic rules: states Slurm explains (`TIMEOUT`, `PREEMPTED`, `NODE_FAIL`, `OUT_OF_MEMORY`), known failure signatures, failures that follow a node. |
| `naive` | Baseline that always retries until the budget runs out. |
| `llm` | Anthropic API, or any OpenAI-compatible server (`--provider openai`), with read-only, bounded tools. The rules decision is always computed first and is the fallback if the model answer is missing, malformed or not grounded in real log lines. |

Actions (`types.Action`):

| Action | Meaning |
|---|---|
| `observe` | Do nothing this pass. |
| `retry` | Resubmit, resuming from the newest checkpoint. |
| `retry_with_change` | Resubmit with one fix from the menu below. |
| `cancel_and_retry` | Cancel the running job, then resubmit. Used for hangs and persistent NaN. |
| `escalate` | Stop and write a report for a human. |

Fixes (`types.FixKind`), allowed per run through `allowed_fixes`:

| Fix | Effect |
|---|---|
| `exclude_node` | Exclude suspect node(s) from this run's resubmissions. |
| `previous_checkpoint` | Resume from an older checkpoint in the manifest (applies to one submission). |
| `more_walltime` | Request more wall-time, up to `max_walltime_s`. |
| `more_memory` | Request more memory, up to `max_mem_gb`. |
| `halve_batch` | Halve the batch size (needs `batch_size` in `run.yaml`). |

Findings the detectors raise, on top of Slurm job state:

- stall: no new metric for `stall_seconds` while `RUNNING`
- non-finite loss: `nan_steps` consecutive non-finite logged steps
- restart storm: many attempts started in a short window
- stalled progress: attempts restart but the checkpoint step never advances
- pending for a reason that will not clear by waiting (for example `ReqNodeNotAvail`)
- slowdown: a running attempt's recent median step time is `slowdown_pct` percent (default 100, so 2x) above its own early median, measured over `slowdown_window` step intervals (default 20) after warm-up. The rules report it and leave the job running
- shared node failure: a node this job failed on also failed another run in the last hour (`NODE_FAIL`, or a first error that looks like hardware or communication: NCCL, CUDA, ECC/Xid, bus or I/O errors, connection resets), or a Slurm trigger reported it down, drained or failing. The rules then exclude the node on the first failure instead of the second

Failure types the rules policy and fault set cover: process crash, deterministic exception, transient or corrupt checkpoint load error, hang, one-off NaN, persistent NaN, wall-time and preemption, out of memory, and faulty node.

## Observation sources and triggers

The collect stage reads five read-only sources through one interface (`mljobwatch.sources`). The evaluation harness uses the same interface.

| Source | Reads | Alerts it can raise |
|---|---|---|
| `scheduler` | `scontrol ping`, `sinfo` partitions, one batched `squeue` + `sacct` per pass | `job_failed`, `pending_blocked`, `scheduler_unavailable` |
| `resources` | `sinfo -N` state and reason for the job's nodes only, `sacct` `MaxRSS` and `State`, GPU XID count from a node probe | `node_unhealthy`, `memory_exhausted`, `gpu_xid` |
| `training` | bounded tails of `metrics.jsonl` and rank logs (no Slurm calls) | `metrics_stalled`, `nonfinite_loss` |
| `process` | per-rank heartbeat files; when one is stale or metrics are quiet, an on-node check with `srun --jobid=<id> --overlap` (process state, CPU-time growth, optional `py-spy dump`) | `heartbeat_stale`, `process_dead`, `process_stopped`, `process_idle` |
| `storage` | checkpoint manifest, whether the newest checkpoints look loadable, free space, Lustre quota, storage errors in the logs | `checkpoint_unloadable`, `disk_low`, `quota_near`, `storage_io_error` |

Each source has `snapshot(targets, now)`, `alerts()` and `tools()`. A failed query gives status `unknown`, never `ok`. A command that prints a maintenance notice gives `unavailable`, never a job failure. Every observation carries `source`, `run_id`, `job_id` and `observation_time`. Slow reads are cached: ping 30 s, partitions and nodes 60 s, free space and quota 300 s.

New optional `run.yaml` fields: `gpus` (1), `heartbeat_glob`, `heartbeat_stale_s` (300), `process_probe` (false), `py_spy` (false), `disk_min_free_gb` (2), `debounce_s` (45), `decision_window_s` (45), `llm_calls_per_hour` (20). `workload/run.yaml.example` shows them all.

On-node checks are off unless the run sets `process_probe: true`. When on, they are capped at 2 per pass and 1 per run per 300 s. The bundled trainer writes heartbeat files to `heartbeat/<job_id>.rank<r>.json`; point `heartbeat_glob` at them.

Triggers:

- **Incidents.** Alerts for one run that arrive close together form one incident. A decision waits until the incident is `debounce_s` old (default 45 s), unless the job has already ended. So a node failure that shows up as a stale heartbeat, then stalled metrics, then `NODE_FAIL` leads to one decision. A new kind of alert after a decision triggers a new decision even if the job state did not change.
- **Rate limits.** At most one non-observe decision per run per `decision_window_s` (default 45 s), and at most `llm_calls_per_hour` LLM calls per run (default 20). Above the cap the rules decide, and the audit records the fallback as `rate_limited`.
- **Event-driven passes.** `mljobwatch alert RUN_ID --state-dir DIR --source resources --name node_unhealthy --detail "..."` queues an alert. `mljobwatch pass ... --only RUN_ID` runs a pass for that run only. Alerts are hints: the pass re-reads every source before it decides.
- **Node events from Slurm, without polling.** `mljobwatch triggers --state-dir DIR` prints the lines that register Slurm triggers (`strigger --set --node --down|--drained|--fail --flags=PERM`) calling `mljobwatch node-event --state-dir DIR --event drain --nodes c[1-3]`. Review them and run them yourself as SlurmUser or root. Each event marks the nodes suspect for an hour in `<state-dir>/fleet/record.json`, which also keeps node-like failures across runs. Every pass lists suspect nodes.
- **Controller load.** Every pass reports the Slurm commands it ran (`slurm calls: squeue=1, sacct=1, ...`), for comparing the monitor's load on `slurmctld` with other approaches.

Snapshots: every decision line in the audit log stores a snapshot of all five sources in `policy_input.snapshot`. This includes bounded copies of the run's log and metrics files, with secrets removed. The line also stores `llm_trace`: every model reply and every tool call with its exact result. The LLM's tools answer from that snapshot, both live and in replay. A line outside the stored copies returns `unavailable`.

## Safety model

- **Observe-only by default.** Without `--act`, a pass reports what it would do and changes nothing.
- **Fixed menu.** `retry_with_change` can only pick a fix listed in the run's `allowed_fixes`. Anything else is escalated with the diagnosis attached. User code and hyperparameters are never edited.
- **Retry budgets.** Defaults: same failure with no progress 2, same failure on the same entity (checkpoint, node) 1, any failures with no progress 3, unknown progress 3 (counted separately). All are overridable under `budgets:` in `run.yaml`. A policy may stop earlier but cannot exceed them; an exhausted budget forces `escalate`.
- **Intent before submit.** The replacement submission is recorded in state, with a unique `--comment`, before `sbatch` runs. After a crash or restart the monitor finds the job by that comment instead of submitting twice. If it cannot tell, it asks for `mljobwatch resolve`.
- **Escalation.** The run stops being retried and `<state-dir>/<run_id>.ESCALATED.md` is written with the diagnosis, citations, guard reasons, fixes and attempt history. In `--act` mode, escalating a job that is still running and known unhealthy (stall or non-finite loss) also cancels it. Terminal and healthy jobs are never cancelled by an escalation.
- **Audit.** Every decision appends one line to `<state-dir>/<run_id>.audit.jsonl`: evidence, the policy's choice, the guard verdict (with any override), executed action and outcome. Secret-looking values are scrubbed.
- **One pass at a time.** A lock on the state directory stops two monitors acting together.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"      # monitor, rules/naive policies, pytest
pip install -e ".[llm]"      # adds the anthropic package for --policy llm
```

Requires Python 3.11 or newer and the `sbatch`, `squeue`, `sacct` and `scancel` commands on the machine that runs the monitor (a login node is enough). Training jobs write to shared storage.

Write one `run.yaml` per run, all in one directory. Relative `sbatch_script` and `run_dir` resolve against the YAML file; relative `metrics_path`, `manifest_path` and `log_glob` resolve against `run_dir`. Unknown fields are rejected.

```yaml
run_id: my-run
sbatch_script: /path/to/train.sbatch
run_dir: /path/to/runs/my-run
metrics_path: metrics.jsonl
manifest_path: checkpoints.json
log_glob: logs/{job_id}.rank*.log
team_priority: 0              # higher is retried first
allowed_fixes: [exclude_node, previous_checkpoint, more_walltime, halve_batch]
batch_size: 32                # needed for halve_batch
max_walltime_s: 7200          # cap for more_walltime
max_mem_gb: 64                # cap for more_memory (also set mem_gb)
verify_steps: 50              # steps past the resume point before a recovery counts as verified
stall_seconds: 900
nan_steps: 3
budgets:
  same_root_no_progress: 2
  same_root_entity_no_progress: 1
  job_no_progress: 3
  unknown_progress: 3
```

`workload/run.yaml.example` is a complete example for the bundled test workload. Then:

```bash
export SBATCH_ACCOUNT=<your-allocation>   # the bundled train.sbatch does not set an account

# Optional: start tracking a job you already submitted (otherwise the monitor submits attempt 1)
mljobwatch register /path/to/runs.d/my-run.yaml --state-dir /path/to/state --job-id 123456

mljobwatch pass   --runs /path/to/runs.d --state-dir /path/to/state          # dry run: observe only
mljobwatch pass   --runs /path/to/runs.d --state-dir /path/to/state --act    # may sbatch / scancel
mljobwatch status --state-dir /path/to/state                                 # one line per run
mljobwatch loop   --runs /path/to/runs.d --state-dir /path/to/state --act \
                  --interval 120 --max-passes 100                            # repeat passes
```

Other flags: `--policy {rules,naive,llm}`, `--provider {anthropic,openai}`, `--model` (LLM model id), `--only RUN_ID` (event-driven pass for one run), `--max-submitted` (cap on concurrent monitor-submitted jobs, default 8), `loop --interval` (seconds, default 120) and `--max-passes` (default: run until interrupted). `register --runs DIR` copies the YAML into a runs directory. After a crash between intent and submit, `mljobwatch resolve RUN_ID --state-dir DIR --job-id N` adopts the job, or `--abandon` says it was never submitted.

LLM policy: install the `llm` extra and set `ANTHROPIC_API_KEY` (or `ANTHROPIC_AUTH_TOKEN`). The model is `--model`, else `MLJW_LLM_MODEL`, else the built-in default (`claude-sonnet-5-5`).

OpenAI-compatible servers (OpenAI, Fireworks, vLLM, …): `pip install -e ".[openai]"`, set `OPENAI_API_KEY` and, for a server other than OpenAI, `OPENAI_BASE_URL`, then pass `--provider openai --model <model id>`. The provider can also come from `MLJW_LLM_PROVIDER`. There is no default model for this provider. The tool loop, citation checks, timeout, fallback to the rules and token logging are the same for both providers. `replay` takes the same `--provider` flag.

Exit codes for `pass` and `loop` (the last pass, for `loop`):

| Code | Meaning |
|---|---|
| 0 | Clean. |
| 1 | Degraded (Slurm unreachable, or no heartbeat written), or another pass holds the state-dir lock. |
| 2 | A run escalated or needs a human (takes precedence over 1). |
| 3 | Bad `run.yaml`, unreadable state, or unavailable policy (for example no API key). |

## Training-job contract

The monitor needs only these files and behaviours from a training script:

- **Metrics JSONL** at `metrics_path`, appended at a fixed interval, one object per line: `step`, `loss`, `wall_time` (epoch seconds). The workload also writes `finite` (bool, with `loss: null` when the value is NaN or inf) and `gpu_util`. Log every non-finite loss, even off the normal logging interval.
- **Checkpoint manifest** at `manifest_path`: `{"checkpoints": [{"step": N, "path": "..."}, ...]}`, newest first, the last few checkpoints. Update it only after the checkpoint file is written atomically.
- **Per-rank stdout/stderr** matching `log_glob`, with `{job_id}` replaced by the Slurm job id (for example `logs/<job_id>.rank0.log`).
- **Resume from `RESUME_FROM`**: when set, load that checkpoint instead of the newest. `BATCH_SIZE` may also be set by the `halve_batch` fix. Your sbatch script must pass these through to the trainer.
- **Signals**: handle `SIGUSR1` and `SIGTERM` by finishing the step, checkpointing and exiting 0. `workload/train.sbatch` shows `--signal=B:USR1@120` and forwarding the signal to the trainer.

`workload/train.py` and `workload/train.sbatch` are a working reference.

## Evaluation harness

The harness lives in `mljobwatch.eval`. It runs the spec's fault matrix (fault type × injected rank × injection step × trials) for the three conditions `naive`, `rules` and `llm`. All three share the evidence builder, sources, guard, budgets, fix menu and verification; only the policy changes.

```bash
python -m mljobwatch.eval run      --out ev --trials 5            # add --mock-llm to run the llm condition without an API key
python -m mljobwatch.eval replay   --out ev --k 5                 # offline, K identical replays per decision
python -m mljobwatch.eval score    --out ev [--prices prices.json] # writes ev/summary.json and ev/report.md
python -m mljobwatch.eval validate --out ev                       # blinding check (exit 1 on a leak)
```

- **Simulated cluster** (`eval/sim_backend.py`). Slurm and the five sources in plain Python, with no `sbatch` and no GPU. A simulated trainer writes the real contract files, so the real evidence builder, policies, guard and verification run unchanged. It models:
  - queue wait, kept separate from run time
  - node placement and `--exclude`
  - time limits, with a checkpoint at the USR1 signal
  - checkpoint resume and real step progress
  - DDP cascades
  - the node-failure chain (dead process → stalled logs → `down*` → `NODE_FAIL`)
  - scheduler maintenance notices
- **Faults** (`eval/catalog.py`): every MVP fault in the spec, plus `time_limit_hit`, `preempt`, `node_loss` and `mem_overrun`. There are also three healthy-but-suspicious negative controls: `eval_pause`, `slow_checkpoint` and `scheduler_maintenance`. The expected actions are written by hand from the spec's table.
- **Blinding.**
  - Every trial gets a random run id. The fault lives only in memory and in the scorer-only manifest, `ev/scorer/ground_truth.json`, which also records the exact `fault_injected_at`.
  - After a run, the validator scans everything the monitor could see: paths, run files, job names, comments, alerts, snapshots and evidence records. It fails on any fault label, cell id or ground-truth field name.
- **Event-driven passes.** Cluster health events (a node going down) reach the monitor as external alerts, followed by a pass for that run only.
- **Provenance**: `ev/provenance.json` holds the git commit, resolved config, model id and prompt hash.
- **Metrics** (`eval/scorer.py`; the exact definitions are in `summary.json` and at the end of `report.md`):
  - primary: verified recovery rate, action accuracy (with the fix kind), false-escalation rate, unnecessary retries, wasted GPU-hours
  - detection: latency to the first alert and to the decision, missed faults, false alerts, alerts per incident
  - secondary: time to verified recovery (queue wait reported separately), diagnosis latency, tokens and USD per decision, fallback and timeout rates, guard override rate per policy, decision stability across K replays
- **`--mock-llm`** is a deterministic stand-in for smoke tests and CI. Its scores mean nothing.
- **`--prices`** maps a model id to `{"input_per_mtok": USD, "output_per_mtok": USD}`. Without it, cost shows as empty.

Real cluster: `python -m mljobwatch.eval live-prepare --out ev --run-root /scratch/.../runs --sbatch-template workload/train.sbatch --workload-dir /path/to/workload` writes, per condition, blinded `run.yaml` files in `ev/<condition>/runs.d/`. It also writes one launcher per run (`ev/launchers/`), which exports `RUN_DIR` and `MLJW_FAULT_FILE`, and one fault file per run (`ev/scorer/live/`). Then, for each condition, run `mljobwatch loop --runs ev/<condition>/runs.d --state-dir ev/<condition>/state --policy <condition> --act`. Afterwards, `live-collect` reads each fault's injection time (the workload writes `<marker_dir>/injected_at` when the fault first fires) and the `sacct` accounting, and `score` works as above.

The workload (`workload/`) is a small PyTorch MLP trainer with fault injection. Faults come from a JSON file named by `MLJW_FAULT_FILE`, kept outside the run directory so neither the monitor nor the logs see it, and injection never logs the fault name. Fault kinds (`workload/faults.py`): `crash`, `exception`, `corrupt_checkpoint`, `transient_load_error`, `hang`, `nan_persistent`, `nan_once`, `ddp_worker_loss`, `ddp_collective_mismatch`, `bad_node`, and the negative controls `eval_pause` and `slow_checkpoint` (with `pause_s`). See `workload/README.md` for the file format and for running on PyTorch on Delta.

Single-file replay re-runs a policy and the guard over the decisions in one audit file, with no cluster needed:

```bash
python -m mljobwatch.replay /path/to/state/my-run.audit.jsonl --policy naive --out replay.jsonl
```

Options: `--policy {rules,naive,llm,recorded}`, `--provider`, `--model`, `--repeat N`, `--out` (default stdout). Tools answer from the snapshot stored in each decision line. `--policy recorded` plays back the stored model replies, which reproduces a recorded LLM decision exactly. The older Python API `mljobwatch.evalkit.score` still works.

Tests:

```bash
.venv/bin/python -m pytest -q            # fast suite: unit tests and end-to-end tests against a local fake Slurm
.venv/bin/python -m pytest -q -m slow    # slow suite: runs the torch workload in subprocesses (minutes)
```

The slow suite and `tests/workload` need an interpreter with PyTorch (`MLJW_TORCH_PYTHON`, see `workload/README.md`) and skip otherwise.

## Benchmark: harness vs. shell-only LLM vs. rule script

`implementation_detail.md` specifies the experiment. It compares three conditions on 14 scenarios:

| Condition | What it is |
|---|---|
| `harness` | The full monitor with the LLM policy. The LLM runs with **no fallback**: a timeout, a malformed or ungrounded answer, or an API error becomes an explicit `observe` marked `llm_failure`, never the rules' answer. |
| `shell` | The same LLM as a ReAct agent on a 30 s polling loop, with only shell commands (`squeue`, `sacct`, `tail`, `srun --overlap nvidia-smi`, `sbatch`, `scancel`, ...). A cluster-safety wrapper (`eval/shell/safety.py`) checks every command first. There is also a turn limit, a command limit and a wall-clock limit. |
| `script` | A fixed rule script: Slurm state, known error signatures in the logs, a 300 s stall timeout. |

The scenarios (`eval/scenarios.py`) are: (A) process crash, OOM, preemption; (B) hang, corrupt checkpoint, transient checkpoint read error, persistent NaN, one-off NaN, DDP worker loss, DDP collective mismatch, faulty node, deterministic code bug; (C) slow checkpoint save and evaluation pause, which are healthy runs that must not be touched. Recovery is checked on the scorer side from the run's files and the `sacct` accounting, the same way for every condition (`eval/verify_runs.py`).

```bash
# Tier 2: simulated cluster, 14 scenarios x 5 trials x 3 conditions (resumable; --mock-llm for a smoke run)
python -m mljobwatch.eval suite       --out ev --trials 5 --workers 12 --provider openai --model <model>
python -m mljobwatch.eval stability   --out ev --k 5 --provider openai --model <model>   # 5x offline replay
python -m mljobwatch.eval score-suite --out ev --prices src/mljobwatch/eval/prices.json  # summary.json, report.md
python -m mljobwatch.eval visualize   --out ev    # figures/ (PNG 300 dpi, PDF, SVG) and dashboard.html

# Tier 1: live on Babel (Slurm). Preflight first; then selected test cases, at most 3 active at once
python -m mljobwatch.eval babel-preflight --out live --run-root ~/mljobswatch_runs --workload-dir ~/MLJobsWatch/workload --venv ~/mljw-venv
python -m mljobwatch.eval babel-run       --out live --run-root ~/mljobswatch_runs --workload-dir ~/MLJobsWatch/workload --venv ~/mljw-venv \
       --scenarios rank_hang,corrupt_checkpoint --trials 3 --max-active 3 --sbatch-bin ~/mljw-bin/wrap/sbatch
```

On Babel, user processes on login nodes end when the SSH session ends, and `tmux` sessions go with them. So run these commands inside a CPU-only Slurm job on the GPU partition (`dei-group` accepts CPU-only jobs). That job should unset its own `SLURM_*` variables, so that the jobs it submits do not inherit them. Each live trial requests 1 GPU (2 for DDP) and a 10-minute wall-time cap. It records every job id it spawns and cancels them all in a `finally` block. Each finished trial is saved to `results/` before the next one starts.

## Tiered fixing: from monitoring to managed repair

With a `fix:` section in `run.yaml`, a workload failure the monitor escalates opens a **fix
ticket** instead of only waiting for a person (design: `docs/fix_tiers_spec.md`).

| Tier | May change | Applied |
|---|---|---|
| 0 infra | the `allowed_fixes` menu (exclude node, checkpoint, walltime, memory, batch) | automatically, as before |
| 1 config | `fix.config_file`, frozen keys unchanged, values inside `fix.bounds` | automatically, after a canary passes |
| 2 code | other repository files (never `fix.frozen_files`) | only after `mljobwatch fix approve` |

```bash
mljobwatch fix list    --state-dir state
mljobwatch fix run     <ticket> --state-dir state --run run.yaml --llm  # recipe, else LLM repair; + canary
mljobwatch fix show    <ticket> --state-dir state                  # JSON + patch path
mljobwatch fix approve <ticket> --state-dir state --by NAME        # next pass applies and resubmits
mljobwatch fix recipes list --state-dir state
```

`fix run` works in a git worktree on the branch `mljobwatch/fix-<ticket>`: it reuses an approved
recipe for the same failure when one still applies, otherwise runs repair mode, and checks every
fix with a short canary job (`MLJOBWATCH_MAX_STEPS`, `MLJOBWATCH_RUN_DIR`, `MLJOBWATCH_WORKDIR` in
its environment). The user's checkout changes only when an approved fix is applied. If the
resubmitted job fails again with the same root, the fix is reverted and the run escalates. Each
incident has a budget (`fix.budget`: GPU-hours, LLM tokens, rounds, wall time); a breach always
escalates. Fixes that verify become recipe candidates a person can approve for reuse.

## Repair mode: code and config edits (BrokenML)

The monitor above never edits your code or config. Repair mode (`mljobwatch.repair`) adds two structured actions for setups where the fix must change the job's repository: `code_edit` (`.py`, `.sh`, `.sbatch`) and `config_edit` (`.yaml`, `.conf`, `.env`, ...). It was built to evaluate the harness on [BrokenML](https://github.com/zhebrak/brokenml), a benchmark of 46 broken distributed training jobs (PyTorch over Gloo on a two-node Slurm cluster in Docker Compose) where the agent must repair the job by editing the `/ops` repository, and a separate grader re-runs it on a fresh cluster.

The harness keeps the monitor's shape:

| Stage | What it does |
|---|---|
| collect | the five sources mapped onto the BrokenML workstation (scheduler, resources, training, process, storage) plus the repository (`/ops` file list, `CONTRACT.md`, `RUNBOOK.md`, the job's config and scripts); each becomes a numbered `evidence/<source>` section the LLM can cite |
| decide | the LLM looks at the live cluster with read-only tools (`read_file`, `grep`, `run_command` on an allow-list), experiments with `probe` in a sandbox copy of `/ops` (any command; ones that change the cluster are blocked, and changes to the real `/ops` are undone), and tests fixes with `try_fix`: each try is the original repository (or an earlier try, `build_on`) plus its own edits, guard-checked, applied and re-run, with every check returned. It ends with `edit_and_rerun` (edits, or none to keep the best try) or `escalate` |
| guard | deterministic and run before anything is written: path inside `/ops`, protected files (`RUNBOOK.md`, `CONTRACT.md`, `ANALYSIS.md`, the contract's frozen files), declared kind matches the file type, `old_text` occurs exactly once, Python parses, YAML loads, and the job's contract holds (frozen keys, bounds, batch product, allowed `slurm.conf` settings, size limit; parsed from `CONTRACT.md`). Citations must point at lines the model was shown. A rejected decision goes back to the model with the reasons |
| act | write the edits (`bash -n` on shell scripts, reverted on failure), `ocb cluster apply` if `cluster/` changed, cancel the team's old jobs, `ocb submit` |
| verify | watch the job (stack dump and cancel on a stall; stop early when a rank crashed and training stopped, or the loss is non-finite; cancel when pending for a reason that will not clear), then check what the contract states: completed 0:0, every rank trained, all steps, validation cadence, a fresh export, `ocb score` under the held-out bound, no node drained, speed. A failure becomes the evidence for the next round |

Rounds repeat until verification passes, the model escalates, or the budget (4 rounds, 1350 s, a token cap) runs out. `ANALYSIS.md` is written from the diagnosis after every applied round. Every stage is logged to `repair_audit.jsonl`.

Running it on BrokenML (a Linux or macOS host with Docker; on Apple Silicon build the images natively with `make image`, since the published ones are x86 only):

```bash
uv tool install harbor==0.23.0 --with-editable /path/to/MLJobsWatch --with openai
cd brokenml && make image
# one task, our harness (FIREWORKS_API_KEY in .env.fireworks; the fireworks_ai/ prefix selects the endpoint)
uv run bench run fireworks_ai/accounts/fireworks/models/deepseek-v4p1-flash prefetch-thread-dies \
    --agent mljobwatch.repair.harbor_agent:MLJobsWatchRepairAgent --env-file .env.fireworks --reasoning-effort default
# the experiment: harness vs Terminus 2, task by task, resumable, stops before the budget
python -m mljobwatch.eval brokenml-run --brokenml ../brokenml --tasks tasks.txt --run-tag lite1 \
    --model fireworks_ai/accounts/fireworks/models/deepseek-v4p1-flash --env-file .env.fireworks --budget-usd 20
python -m mljobwatch.eval brokenml-report --jobs ../brokenml/runs/jobs --tasks ../brokenml/tasks/test \
    --prefix harness-lite1 --prefix terminus-lite1 --out results/brokenml
```

Results: [results/brokenml/](results/brokenml).

### Tool library (adaptive tools)

The repair model can turn a check that found a cause into a reusable tool (`mljobwatch.library`). A library is a directory: `index.json` plus one bash script per tool in `tools/`.

| Step | What happens |
|---|---|
| propose | in `learn` mode the model calls `save_tool` with a script, a description, its arguments, example arguments and strings its output must contain on this incident |
| validate | the harness runs it in the sandbox with the example arguments; it is kept only if it exits 0, prints every expected string, and leaves `/ops` unchanged |
| register | read-only tools are usable at once; write tools (they print JSON edits, which go through the guard like a `try_fix`) wait for `mljobwatch tools approve NAME --library DIR` |
| use | later incidents get every active tool as a `lib_<name>` tool, run in the same sandbox as `probe` |
| promote | `mljobwatch tools promote NAME --library DIR` turns a read-only tool into a monitor detector; `mljobwatch pass --library DIR` runs active detectors for every running job with `RUN_DIR`, `METRICS_PATH`, `LOG_GLOB` and `JOB_ID` set, and the last output line must be JSON like `{"alert": true, "severity": "warning", "detail": "..."}` |
| prune | each trial records which tools it called and whether it was solved; `mljobwatch tools prune --library DIR` retires tools used in 5+ trials that were never in a solved one, or that fail on more than half their calls |

The held-out experiment (E3 in the design doc): build the library on one set of tasks, then freeze it and compare on unseen tasks.

```bash
# learn half: the harness builds the library
python -m mljobwatch.eval brokenml-run --brokenml ../brokenml --tasks learn.txt --run-tag e3-learn \
    --conditions harness --library-dir lib-e3 --library-mode learn --model ... --env-file .env.fireworks
# test half: the frozen library, an empty library and Terminus 2 on unseen tasks
python -m mljobwatch.eval brokenml-run --brokenml ../brokenml --tasks test.txt --run-tag e3-lib \
    --conditions harness,shell --library-dir lib-e3 --library-mode use --model ... --env-file .env.fireworks
python -m mljobwatch.eval brokenml-run --brokenml ../brokenml --tasks test.txt --run-tag e3-nolib \
    --conditions harness --model ... --env-file .env.fireworks
```

## Status

Early (version 0.1.0). Covered by unit tests and end-to-end tests against a local fake Slurm. Run live on an NCSA Delta GPU partition for single-GPU faults (crash, exception, transient checkpoint load error, corrupt checkpoint, one-off NaN, persistent NaN, bad node, hang) with the rules policy.

Not yet verified live: 2-GPU DDP faults, the LLM policy against a real API, and the on-node process checks (`srun --overlap`, `py-spy`, XID). The evaluation harness runs on the simulated cluster; no benchmark results from a real cluster are published yet.

Not yet:

- Schedulers other than Slurm (the Slurm calls sit behind one small interface)
- Exported metrics, alerts or a dashboard
- A human-approval gate before actions
- Multi-cluster or sharded operation

## Acknowledgement

The design draws on ideas from NVIDIA's [nvidia-resiliency-ext](https://github.com/NVIDIA/nvidia-resiliency-ext), in particular its Restart Agent and `nvrx-watch` designs. MLJobsWatch differs by letting a policy choose the action behind a shared deterministic guard and by scoring decisions on what happens next on the cluster.
