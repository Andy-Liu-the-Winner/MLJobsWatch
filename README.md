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

Failure types the rules policy and fault set cover: process crash, deterministic exception, transient or corrupt checkpoint load error, hang, one-off NaN, persistent NaN, wall-time and preemption, out of memory, and faulty node.

## Observation sources and triggers

The collect stage reads five read-only sources through one interface (`mljobwatch.sources`). The evaluation harness uses the same interface.

| Source | Reads | Alerts it can raise |
|---|---|---|
| `scheduler` | `scontrol ping`, `sinfo` partitions, one batched `squeue` + `sacct` per pass | `job_failed`, `pending_blocked`, `scheduler_unavailable` |
| `resources` | `sinfo -N` state and reason for the job's nodes only, `sacct` `MaxRSS` and `State`, GPU XID count from a node probe | `node_unhealthy`, `memory_exhausted`, `gpu_xid` |
| `training` | bounded tails of `metrics.jsonl` and rank logs (no Slurm calls) | `metrics_stalled`, `nonfinite_loss` |
| `process` | per-rank heartbeat files; when one is stale or metrics are quiet, an on-node check with `srun --jobid=<id> --overlap` (process state, CPU-time growth, optional `py-spy dump`) | `heartbeat_stale`, `process_dead`, `process_stopped`, `process_idle` |
| `storage` | checkpoint manifest, whether the newest checkpoints look loadable, free space, Lustre quota, storage errors in the logs | `checkpoint_unloadable`, `disk_low`, `quota_near`, `storage_write_error` |

Each source has `snapshot(targets, now)`, `alerts()` and `tools()`. A failed query gives status `unknown`, never `ok`. A command that prints a maintenance notice gives `unavailable`, never a job failure. Every observation carries `source`, `run_id`, `job_id` and `observation_time`. Slow reads are cached: ping 30 s, partitions and nodes 60 s, free space and quota 300 s.

New optional `run.yaml` fields: `gpus` (1), `heartbeat_glob`, `heartbeat_stale_s` (300), `process_probe` (false), `py_spy` (false), `disk_min_free_gb` (2), `debounce_s` (45), `decision_window_s` (45), `llm_calls_per_hour` (20). `workload/run.yaml.example` shows them all.

On-node checks are off unless the run sets `process_probe: true`. When on, they are capped at 2 per pass and 1 per run per 300 s. The bundled trainer writes heartbeat files to `heartbeat/<job_id>.rank<r>.json`; point `heartbeat_glob` at them.

Triggers:

- **Incidents.** Alerts for one run that arrive close together form one incident. A decision waits until the incident is `debounce_s` old (default 45 s), unless the job has already ended. So a node failure that shows up as a stale heartbeat, then stalled metrics, then `NODE_FAIL` leads to one decision. A new kind of alert after a decision triggers a new decision even if the job state did not change.
- **Rate limits.** At most one non-observe decision per run per `decision_window_s` (default 45 s), and at most `llm_calls_per_hour` LLM calls per run (default 20). Above the cap the rules decide, and the audit records the fallback as `rate_limited`.
- **Event-driven passes.** `mljobwatch alert RUN_ID --state-dir DIR --source resources --name node_unhealthy --detail "..."` queues an alert. `mljobwatch pass ... --only RUN_ID` runs a pass for that run only. Alerts are hints: the pass re-reads every source before it decides.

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

`workload/` is a small PyTorch MLP trainer with fault injection, used to test the monitor and compare policies. Faults come from a JSON file named by `MLJW_FAULT_FILE`, kept outside the run directory so neither the monitor nor the logs see it. Injection never logs the fault name. Fault kinds (`workload/faults.py`): `crash`, `exception`, `corrupt_checkpoint`, `transient_load_error`, `hang`, `nan_persistent`, `nan_once`, `ddp_worker_loss`, `ddp_collective_mismatch`, `bad_node`. See `workload/README.md` for the file format and for running on PyTorch on Delta.

Replay re-runs a policy and the guard over the decisions stored in an audit file, with no cluster needed:

```bash
python -m mljobwatch.replay /path/to/state/my-run.audit.jsonl --policy naive --out replay.jsonl
```

Options: `--policy {rules,naive,llm,recorded}`, `--model`, `--repeat N` (for stability checks), `--out` (default stdout). Replay needs no cluster and no live files: tools answer from the snapshot stored in each decision line. `--policy recorded` plays back the stored model replies, which reproduces a recorded LLM decision exactly.

Scoring is a Python API in `mljobwatch.evalkit.score` (there is no command line for it). `score(records, truth)` takes audit lines and a ground-truth file of the form `{"runs": {"<run_id>": {"recoverable": true, "expected_actions": ["retry", ...]}}}`, where `expected_actions[i]` is the expected action after attempt `i+1`. It returns action accuracy, false-escalation rate, unnecessary retries, verified recovery rate and guard override rate; `stability()` compares repeated replays.

```python
from mljobwatch.evalkit.score import load_audit, load_ground_truth, score
print(score(load_audit("/path/to/state/my-run.audit.jsonl"), load_ground_truth("/path/to/truth.json")))
```

Tests:

```bash
.venv/bin/python -m pytest -q            # fast suite: unit tests and end-to-end tests against a local fake Slurm
.venv/bin/python -m pytest -q -m slow    # slow suite: runs the torch workload in subprocesses (minutes)
```

The slow suite and `tests/workload` need an interpreter with PyTorch (`MLJW_TORCH_PYTHON`, see `workload/README.md`) and skip otherwise.

## Status

Early (version 0.1.0). Covered by unit tests and end-to-end tests against a local fake Slurm. Run live on an NCSA Delta GPU partition for single-GPU faults (crash, exception, transient checkpoint load error, corrupt checkpoint, one-off NaN, persistent NaN, bad node, hang) with the rules policy.

Not yet verified live: 2-GPU DDP faults, and the LLM policy against the real API. No benchmark results are published yet.

Not yet:

- Schedulers other than Slurm (the Slurm calls sit behind one small interface)
- Exported metrics, alerts or a dashboard
- A human-approval gate before actions
- Multi-cluster or sharded operation

## Acknowledgement

The design draws on ideas from NVIDIA's [nvidia-resiliency-ext](https://github.com/NVIDIA/nvidia-resiliency-ext), in particular its Restart Agent and `nvrx-watch` designs. MLJobsWatch differs by letting a policy choose the action behind a shared deterministic guard and by scoring decisions on what happens next on the cluster.
