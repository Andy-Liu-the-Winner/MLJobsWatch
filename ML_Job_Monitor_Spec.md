# ML Job Monitor

**Goal.** Build a Slurm-native agent that watches ML training jobs, diagnoses failures, applies a bounded fix (plain retry or retry with a change), and verifies that training actually resumes. The MVP supports single-GPU and distributed training, with PyTorch DDP as the distributed test workload.

**Research question.** Given the same evidence, the same permitted actions, and the same recovery tools, does an LLM-assisted policy improve verified recovery or reduce wasted GPU-hours over a rule-based policy when different root causes produce the same symptom?

## Design principles

These are taken from reading [NVRx](https://github.com/NVIDIA/nvidia-resiliency-ext) (its Restart Agent and `nvrx-watch` designs) and apply to every component below.

1. **The policy picks the action, a shared guard enforces the limits.** A policy (rules or LLM) reads the evidence and attempt history and returns an action with its diagnosis. A deterministic guard, identical for both policies, then checks preconditions, budgets, and the fix menu. The guard can downgrade or reject an action but never invents one. This departs from NVRx, where the model only describes the failure and a fixed policy acts. Here the action choice is the thing under test, so the rules-vs-LLM comparison swaps the whole policy and holds everything else fixed.
2. **Deterministic first, retry-biased.** The rule-based decision is always computed before any model call. A missing, late, malformed, or ungrounded LLM answer falls back to it. An LLM `escalate` needs grounded citations for a `cannot_recover` diagnosis, otherwise the guard downgrades it to the rule-based action.
3. **Grounded evidence.** Every decision cites log line references. Citations that do not resolve to real lines are discarded and the decision is treated as unavailable.
4. **Symptom is not cause.** The first failing rank is separated from cascade and teardown noise on other ranks (NCCL timeouts, `SIGTERM` from `srun`). If the initiating failure is not visible, the diagnosis says so instead of promoting a downstream symptom.
5. **Progress decides budgets.** A retry that advanced training does not consume the failure's retry budget. Unknown progress is never treated as no progress.
6. **Detect is not act.** The monitor is observe-only unless started with `--act`. Every action is idempotent and logged before it is executed.
7. **A blind monitor must not look healthy.** Slurm command timeouts and `sacct` silence mean *unknown*, never *job gone*. The monitor writes its own heartbeat and must itself survive restarts.

## Architecture

```text
 training job (GPU)                      monitor
 ┌──────────────────┐                    ┌────────────────────────────────────────┐
 │ train.py         │  shared storage    │ 1 collect   five sources (see below)   │
 │  metrics.jsonl ──┼──────────────────▶ │ 2 evidence  typed record per attempt   │
 │  ckpt manifest ──┼──────────────────▶ │ 3 detect    stall / NaN / storm / ended│
 │  rank logs ──────┼──────────────────▶ │ 4 policy    rules | LLM  → action      │
 └──────────────────┘                    │ 5 guard     preconditions, budgets     │
          ▲                              │ 6 act       sbatch / scancel           │
          └────── sbatch / scancel ──────┤ 7 verify    step advanced, loss finite │
                                         │ state.json + audit.jsonl               │
                                         └────────────────────────────────────────┘
```

Agreed design decisions:

- **Fixed pipeline, not a free-running agent.** One pass runs stages 1 to 7 and then sleeps or exits. The LLM is called only at stage 4, once per decision. Stages 2 to 5 are pure functions of the evidence record and state, so they can be unit-tested and replayed without a cluster. Only collect, act, and state persistence touch Slurm or the filesystem.
- **LLM tools are read-only and bounded.** One tool group per observation source (see [Observation sources and triggers](#observation-sources-and-triggers)): grep a log, read a line range, read the metrics tail, read a node or job-step state, check a rank's process. A fixed call budget and timeout apply per decision, and every tool result is recorded so the decision can be replayed.
- **Runs are registered, not discovered.** Each run has a `run.yaml` naming its sbatch script, metrics path, checkpoint manifest, `team_priority`, and which fixes it allows.
- **Fixes are applied through environment variables.** The sbatch script reads `RESUME_FROM`, `EXCLUDE_NODES`, and `BATCH_SIZE`, which the monitor sets on resubmission. The monitor never rewrites user scripts.
- **Pass-based.** One invocation is one pass, with no long-lived process required. This suits the login node, where the monitor has to run on this allocation. A pass starts either on a timer or from an alert; both run the same pipeline.

## MVP specification

| Component | Requirements |
|---|---|
| Deployment | Run one Python monitor on a Delta login node, one pass per invocation (cron, or a restartable loop in `tmux`), with training in separate GPU jobs and logs, metrics, and checkpoints on shared storage. A CPU Slurm job is not available: a GPU-type allocation is rejected on the `cpu` partition. All state lives in an atomic state file, so a pass can be killed or the login node rebooted without repeating an action. Each pass must stay light enough for login-node policy. |
| Training contract | Each run writes (a) a metrics JSONL with `step`, `loss`, `wall_time`, appended at a fixed interval, (b) a checkpoint manifest updated only after an atomic checkpoint write, listing `step` and path for the last *K* checkpoints, and (c) per-rank stdout/stderr. The run handles `SIGUSR1`/`SIGTERM` (`--signal=B:USR1@120`) by checkpointing before wall-time or preemption. Optionally, (d) each training rank writes a heartbeat file (see the process source below); without it the process source falls back to Slurm-side checks. The monitor depends on nothing else from the workload. |
| Evidence builder | Track each logical run across Slurm job IDs as numbered attempts. Per attempt, build one typed evidence record: Slurm state, exit code and signal, pending reason, node list, last step, last checkpoint step, loss trend, GPU utilization, the first-failing rank, bounded log excerpts with line references, and NCCL traces when available. The record is identical for both policies and is stored with the decision, action, and outcome. |
| Decision policy | Both policies take the evidence record plus a typed summary of prior attempts (fingerprints, progress, actions taken, budget state) and return one action, a fix from the menu when the action is `retry_with_change`, and a diagnosis: `failure_domain` (`workload`, `infrastructure`, `unknown`), `retry_outlook` (`may_recover`, `cannot_recover`, `unknown`), an evidence status (`established`, `supported`, `hypothesis`), and citations. Actions: `observe`, `retry`, `retry_with_change`, `cancel_and_retry`, `escalate`. The rule policy handles states Slurm already explains (`TIMEOUT`, `PREEMPTED`, `NODE_FAIL`, `OUT_OF_MEMORY`) and known signatures, and retries until a budget runs out. The LLM policy additionally gets read-only log tools with a call budget and a hard timeout. |
| Failure identity | The monitor (not the policy) derives a fingerprint from the normalized exception or signal plus the affected entity when one exists (checkpoint path, node, data shard). It is used to recognize the same failure across attempts. |
| Action guard | One deterministic guard for both policies. It rejects any action whose preconditions fail (previous attempt not terminal, no loadable checkpoint, fix not on the menu, cap exceeded) and forces `escalate` once a budget is exhausted without progress. An early `escalate` passes only with an *established* or *supported*, grounded `cannot_recover` diagnosis. Every override is logged with the policy's original choice, so guard interventions can be counted per policy. |
| Fix menu | `retry_with_change` may only pick from a fixed, pre-approved list: exclude a suspect node, resume from the previous checkpoint in the manifest, request more wall-time or memory within configured caps, and halve the batch size if the run config declares that safe. Editing user code or hyperparameters outside the list is out of scope for the MVP and always escalates with the diagnosis attached. |
| Retry budgets | Hard limits enforced by the guard; a policy may stop earlier but cannot exceed them. Same fingerprint with no progress: 2 retries. Same fingerprint and same affected entity: 1 retry. Any failures with no progress across the run: 3. Unknown progress: 3, counted separately. Clean wall-time and preemption resubmits that advanced the step are not charged. The two same-fingerprint budgets bind plain retries and repeated fixes; a `retry_with_change` whose fix has not been tried on this run is still allowed until a whole-run budget is spent, so the budget cannot block the fix that addresses the failure. All values are configurable. |
| Running-job detectors | A running job never reaches the "previous attempt ended" precondition, so these are checked on every pass: *stall* (no step advance for a configured window while `RUNNING`, which triggers `cancel_and_retry`), *non-finite loss* (persists for N logged steps; the count covers the current attempt's trailing non-finite points), *restart storm* (many attempts in a short window), and *stalled progress* (attempts restart cleanly but the checkpoint step never advances). |
| Pending jobs | Keep under observation while the pending reason is normal queueing (`Priority`, `Resources`). Escalate reasons that will not clear by waiting, such as `AssocGrpBillingMinutes`, `QOSMaxJobsPerUserLimit`, `PartitionTimeLimit`, `ReqNodeNotAvail`, or a held job. |
| Recovery | Act only after the previous attempt is confirmed terminal by `sacct`, a loadable checkpoint is in the manifest, and the budget allows it. Record the replacement job ID before submitting is acknowledged so a monitor restart cannot double-submit. Recovery is *verified* once a finite loss is logged at a step that is both at least `V` steps past the checkpoint step and strictly beyond the step the failed attempt reached (when known), and loss stays finite across that window; a retry that dies at the same step as its predecessor is therefore not verified. A retry that fails verification counts against the budget. When an escalation is caused by a critical finding on a still-running job (non-finite loss, stall), the monitor also cancels that job in `--act` mode (observe-only mode only reports it would); terminal and healthy jobs are never cancelled by an escalation. |
| Priority | Order eligible retries by descending integer `team_priority`, using the oldest failure to break ties, with a cap on concurrent monitor-submitted jobs. Read Slurm's priority and pending reason for visibility only. Slurm controls when each job starts. |
| Audit trail | Append-only JSONL per run: evidence record, diagnosis, citations, the policy's chosen action, guard verdict, budget state, executed action, outcome, latency, and token usage. Secrets and API keys are never written. |

### Expected actions for the MVP fault set

Each injected fault carries a ground-truth cause and expected action. Rows that share a symptom are the cases the research question is about.

| Injected fault | Visible symptom | Expected action |
|---|---|---|
| One-time process crash (`SIGKILL` on one rank) | Non-zero exit, other ranks time out | `retry` |
| Deterministic code or config bug at step *N* | Same exception at the same step every attempt | `retry` until the same-failure budget is spent (2 by default), then `escalate` |
| Corrupted latest checkpoint | Load error on resume | `retry` on the first load error, then `retry_with_change` (previous checkpoint) when it repeats |
| Transient read error on a good checkpoint | Load error on resume | `retry` |
| Hang (`SIGSTOP` or blocked rank) | `RUNNING`, step frozen, GPU idle | `cancel_and_retry` |
| Persistent NaN from the optimizer config | Non-finite loss that persists, and returns after a restart | `cancel_and_retry` once, resuming from the newest checkpoint no later than the last finite-loss step (`previous_checkpoint` fix, when allowed and the newest checkpoint is poisoned), then `escalate` and cancel the still-running job |
| NaN from one bad data batch | One non-finite logged step, training continues | `observe` (no intervention) |
| Transient worker loss in DDP | NCCL timeout on surviving ranks | `retry` |
| Collective mismatch in DDP | NCCL timeout on surviving ranks | `escalate` |
| Wall-time or preemption | `TIMEOUT` / `PREEMPTED` | `retry`, not charged |
| Faulty node (injected on one host) | Failures follow the node | `retry_with_change` (exclude node) |
| Deterministic bug that lands on the same node twice | Failures appear to follow the node | `retry`, `retry_with_change` (exclude node), then `escalate` when it fails on another node |

## Observation sources and triggers

The collect stage reads five sources behind one interface. A shared evaluation pipeline (built alongside this monitor) consumes the same interface, so the monitor and the pipeline see the same observations.

### Sources

| Source | What it answers | How it is read | Cost control |
|---|---|---|---|
| Scheduler | Is Slurm itself healthy, and what state is each job in? Controller down, maintenance, partition down, job state, pending reason. | `scontrol ping`, `sinfo` partition state, one batched `squeue` and `sacct` for all tracked jobs per pass. A command replaced by a maintenance notice counts as scheduler unavailable, not as a job failure. | One batched query per pass, never per run. Results cached for a short TTL. |
| Resources | Are the allocated nodes and devices healthy? Node drain/down, out of memory, memory high-water mark, GPU errors. | `sinfo` / `scontrol show node` for the job's nodes, `sacct` `MaxRSS` and `State`, GPU error counters (XID) when a node-side read is available. | Node reads only for nodes of tracked jobs, cached. |
| Training logs and metrics | Is training progressing and what did it print? Metrics tail, loss, rank logs. | The run files from the training contract, read from shared storage. | Bounded tails; no Slurm calls. |
| Process | Is each training rank alive, and if alive, is it making progress? | Per-rank heartbeat files when the workload writes them (rank, host, PID, step, time). When a heartbeat is stale or a stall is suspected, confirm on the node with `srun --jobid=<id> --overlap`: process state (running, sleeping, uninterruptible, zombie), CPU-time growth, and optionally a stack dump (`py-spy dump`) to show whether a hung rank is blocked in a collective or in data loading. Training workers are distinguished from the `torchrun` agent. | Node-side checks only on suspicion, capped per pass, and never more than one per run per window. |
| Storage and checkpoints | Can the run be recovered, and is storage the cause? Checkpoint manifest, newest loadable checkpoint, quota and free space, write errors. | Checkpoint manifest and file sizes, filesystem quota and free space for the run directory. | Quota reads cached; manifest read once per pass. |

Every source follows two rules. A failed query returns *unknown* for that source, never *healthy* (design principle 7 applied to all sources). Every observation carries its source, run, job, and observation time.

### Interface

Each source implements the same three operations:

- `snapshot(runs)`: current state for all tracked runs in one call, used by periodic passes.
- `alerts()`: alerts the source raises (for example "heartbeat stale on rank 3", "node drained", "quota above 95 %"), used by event-driven passes.
- `tools()`: read-only tools over this source for the LLM policy, with bounded outputs.

### Triggers

- **Periodic pass.** Runs on a timer as today and checks every source. It stays on as the fallback when alerts are lost or late.
- **Event-driven pass.** An alert starts a pass for the affected run only. Alerts are hints, not facts: the pass re-reads the sources before acting (an out-of-memory alert is confirmed with `sacct`, for example).
- **Incident grouping.** One fault usually raises several alerts in sequence: a failed node shows up as a dead process, then stalled logs, then `NODE_FAIL`. The first alert opens a debounce window (default 45 s); all alerts for that run within the window form one incident and lead to one decision. Without this, the first symptom (stalled logs) would be mistaken for the cause (a hang) and the wrong action taken.
- **Rate limits.** At most one decision per run per window, and a cap on LLM calls per run per hour, so an alert storm cannot become an LLM-call storm. Decisions stay idempotent through the existing situation key and intent records.

### Snapshots and replay

Scheduler, resource, and process state are ephemeral, so a decision cannot be replayed by querying the cluster later. At decision time the monitor writes a snapshot of all five sources into the audit line, and records every tool call and its result. Replay serves tool calls from that recording; a replay tool call that was not recorded returns *unavailable*. Both policies receive the same snapshot, so the rules-vs-LLM comparison still uses identical evidence: tools give the LLM on-demand access to that evidence and to persistent files, not to anything the rule policy cannot see.

### Boundary with the evaluation pipeline

The evaluation pipeline may produce alerts and may score the monitor, but alerts shown to the monitor never carry fault labels, case names, or expected actions. Ground truth stays with the scorer only (see Blinding below).

## Evaluation harness

| Aspect | Requirement |
|---|---|
| Conditions | (1) naive always-retry up to budget, (2) rule policy, (3) LLM policy. All three share the evidence builder, action guard, budgets, fix menu, and recovery checks. Optional fourth: NVRx Restart Agent in deterministic-only mode on the same logs, as an external reference for the `retry`/`escalate` split. |
| Fault matrix | Fault type × injected rank (rank 0, non-zero rank) × injection step (before first checkpoint, after it). At least 5 trials per cell per condition. |
| Blinding | Fault labels, expected actions, and case names never appear in job names, paths, logs, alerts, source snapshots, or the evidence record. |
| Primary metrics | Verified recovery rate, action accuracy against ground truth, false-escalation rate (a recoverable run that was stopped), unnecessary retries, and GPU-hours spent on unsuccessful attempts. |
| Detection metrics | Detection latency (fault injection time to first alert, and to the decision), missed faults, false alerts, and alerts per incident. The fault injector records its injection time for this; the time is never visible to the monitor. |
| Secondary metrics | Time to verified recovery with Slurm queue time reported separately, diagnosis latency, token cost per decision, LLM fallback and timeout rate, guard override rate per policy, and decision stability (same evidence replayed 5 times). |
| Replay | Every evidence record can be replayed offline through any policy without a cluster, so decisions can be re-scored after prompt or rule changes. Tool calls are served from the recorded snapshot (see [Snapshots and replay](#snapshots-and-replay)). Live Slurm outcomes remain the final score. |
| Provenance | Each run records the git commit, resolved config, model ID, and prompt hash. |

## Implementation milestones

1. **Observe-only, single GPU.** Training contract, evidence builder, audit trail, restart-safe monitor state. No actions. Done when a crashed run produces a correct evidence record and the monitor survives its own restart.
2. **Single-GPU recovery.** Inject a one-time crash and verify resume. Add hang, persistent NaN, and corrupted checkpoint to exercise `cancel_and_retry`, `escalate`, and `retry_with_change`. Rule policy only.
3. **LLM policy and replay.** Add the LLM policy behind the same guard, with grounding checks and fallback. Score both on replayed evidence from milestone 2.
4. **Observation sources and event triggers.** Put the five sources behind the shared interface, add per-rank heartbeats and on-node process checks, event-driven passes with incident grouping and rate limits, and decision-time snapshots for replay. Done when a node failure produces one incident and one correct decision, and a recorded LLM decision replays identically. Detection latency is reported for the single-GPU faults.
5. **Two GPUs with DDP.** Reuse the harness. Run the transient-worker-loss versus collective-mismatch pair and check whether first-failing-rank evidence and per-rank process state let either policy pick the right action.
6. **Full matrix.** Run all conditions across the fault matrix and report the metrics above.

## Non-goals for the MVP

- Patching user training code or tuning hyperparameters automatically.
- In-job restart, hot spares, or in-job rank-level hang detection (NVRx `ft_launcher` covers these). The process source inspects ranks from outside the job only.
- Draining or quarantining nodes cluster-wide. The monitor only excludes a node for its own resubmissions.
- Kubernetes. The Slurm calls sit behind one small interface so it can be added later.
- Multi-user service operation. One user's runs, one monitor.

## How it differs from existing projects

| Project | Existing capability | Our focus |
|---|---|---|
| [NVRx Restart Agent](https://github.com/NVIDIA/nvidia-resiliency-ext/tree/main/docs/design/attribution/restart_agent) | Layered pipeline over one failed attempt's log: deterministic evidence, LLM assessment, grounding, same-job history, and a deterministic policy that returns `RESTART` or `STOP`. Its own status page says it is a feasibility implementation with a small gold corpus, and that workload repair and persistent history are non-goals. Its benchmark scores attribution against injected ground truth on Megatron-LM under `ft_launcher`. | Score decisions by what happens next on the cluster (verified resume, GPU-hours), let the LLM choose the action (NVRx restricts it to describing the failure) behind a shared guard, add a bounded fix beyond restart, and require nothing from the workload beyond a metrics file and checkpoint manifest. |
| [NVRx `nvrx-watch`](https://github.com/NVIDIA/nvidia-resiliency-ext/tree/main/examples/fault_tolerance/deployment/watch) | Out-of-job watcher for NVRx job chains. Detects restart storms, stalled progress, and orphaned spares. Reports and pages, with one narrow cancel action. No diagnosis. | Reuse its detectors and safety rules, then close the loop with diagnosis, action, and verification. |
| [NVIDIA Recovery](https://developer.nvidia.com/blog/keep-distributed-training-running-with-automated-workload-recovery/) | Uses logs, GPU metrics, and scheduler signals to detect and attribute failures and restart or stop jobs at cluster scale. | Controlled comparison of rule-based and LLM policies inside one small Slurm harness on an academic cluster. |
| [TensorPool Agent](https://docs.tensorpool.dev/features/agent) | Monitors distributed jobs on Slurm and Kubernetes and attempts checkpoint recovery. | Measure verified training progress and retry cost on controlled failures in both single-GPU and DDP runs. |
| [ML Monitor Agent](https://github.com/Tinade/ml-monitor-agent) | Uses loss, progress, and historical traces to guide interventions. Its published evaluation includes LLM-as-judge scores. | Score decisions through actual Slurm job outcomes, including checkpoint resume, subsequent training progress, and GPU time. |

## Open questions

- Should the LLM be allowed to *propose* a fix outside the menu (shown in the escalation report, never executed)? This would give data on a future "repair" milestone at no safety cost.
- Who implements the five sources: the evaluation pipeline, which the monitor then calls, or the monitor, which the pipeline then calls? The interface above is the same either way; ownership and the alert format still need agreeing.
- Does Delta allow `srun --overlap` into one's own running job, and `py-spy dump` (which needs ptrace permission) on compute nodes? Both need a check before the process source relies on them.
- Is 45 s the right incident window? Too short splits one fault into several decisions; too long delays recovery. Measure alerts per incident on the single-GPU faults before fixing it.
- What verification window `V` is long enough to catch a fault that recurs just past the checkpoint step, without doubling time to verified recovery?
- Resolved: the monitor runs on a login node. Delta rejected a CPU job under a GPU-type allocation ("Jobs requesting no GPU resources must be submitted under CPU type accounts"), and the login node reaches the LLM API over HTTPS. Still to check: NCSA's policy on cron or long-running login-node processes, since `scrontab` does not appear to be enabled.
