# MLJobsWatch

A Slurm-native harness that watches ML training jobs, diagnoses failures from structured evidence, and fixes them within limits a person sets.

Training jobs fail at 3am: a crashed rank, a hung process, a NaN loss, a corrupt checkpoint, a bad node. MLJobsWatch checks each registered run, works out what happened from Slurm, metrics, checkpoints and logs, and then retries, retries with a fix, repairs the job's config or code, or escalates to a person with a report. It changes nothing unless you pass `--act`.

## Results

On a real Slurm cluster (Babel, 93 runs, 10 fault scenarios × 3 trials × 3 conditions), with the same LLM in both LLM conditions:

![Detection and recovery time on Babel](results/babel/figures/fig2_speed.png)

| | LLM + harness | LLM, shell only | Fixed rules |
|---|---|---|---|
| Time to first alert | **19.7 s** | 39.8 s | 65.2 s |
| Time to first action | **34.9 s** | 61.3 s | 65.2 s |
| Action sequence accuracy | **22/31** | 20/31 | 17/31 |
| Verified recovery | 14/16 | **16/16** | 13/16 |
| False escalation | **0/22** | **0/22** | 3/22 |
| LLM cost, all runs | **$0.43** | $2.06 | – |

The harness acts about twice as fast as a shell-only LLM agent at one-fifth of the LLM cost, and picks the right action more often. Healthy runs were never disrupted and no unsafe action was taken. Simulator (210 runs), BrokenML and Layer 1 results: [results/](results/README.md).

## How it works

```mermaid
flowchart LR
    S[Slurm + run files<br/>metrics, checkpoints, logs] --> C[collect<br/>5 sources] --> D[detect] --> P[policy<br/>rules or LLM] --> G[guard] --> A[act] --> V[verify]
    A -- sbatch / scancel --> S
    G -- workload failure --> T[fix ticket]
    T --> R[recipe or LLM repair<br/>on a fix branch] --> K[canary run] --> Q{tier}
    Q -- config --> AP[auto-approve]
    Q -- code --> H[person approves]
    AP --> M[apply + resubmit]
    H --> M
    M --> V
    V -- same failure again --> RB[revert + escalate]
```

- **One pass per invocation.** No long-lived agent: the LLM is called only to decide, with read-only tools over a snapshot of the evidence.
- **The guard is shared and deterministic.** Every policy's choice passes the same fix menu, retry budgets and preconditions; an exhausted budget forces an escalation.
- **Fixes are tiered.**

| Tier | May change | Applied |
|---|---|---|
| 0 infra | resubmit with one fix: exclude node, older checkpoint, more walltime, more memory, halve batch | automatically |
| 1 config | the run's config file, frozen keys unchanged, values inside bounds | automatically, after a canary passes |
| 2 code | other files in the job's repository | only after `mljobwatch fix approve` |

Every fix is one git commit on `mljobwatch/fix-<ticket>`; your checkout changes only when a fix is applied, and it is reverted if the job fails the same way again. Fixes that verify can be approved as recipes and reused without the LLM. Each incident has a budget (GPU-hours, LLM tokens, rounds, wall time).

## Quick start

```bash
pip install -e ".[dev]"        # monitor, rules policy, tests
pip install -e ".[llm]"        # Anthropic; or ".[openai]" for any OpenAI-compatible server
```

Register a run with a `run.yaml` (full example: `workload/run.yaml.example`):

```yaml
run_id: my-run
sbatch_script: /path/to/train.sbatch
run_dir: /path/to/runs/my-run
metrics_path: metrics.jsonl          # step, loss, wall_time per line
manifest_path: checkpoints.json      # newest checkpoints first
log_glob: logs/{job_id}.rank*.log
allowed_fixes: [exclude_node, previous_checkpoint, more_walltime, halve_batch]
batch_size: 32
max_walltime_s: 7200
fix:                                 # optional: tiered fixing
  repo_root: /path/to/training/repo
  config_file: configs/train.yaml
  bounds: {lr: [1.0e-6, 1.0e-2]}
```

```bash
mljobwatch pass --runs runs.d --state-dir state                 # dry run: report only
mljobwatch loop --runs runs.d --state-dir state --act --policy llm
mljobwatch status --state-dir state

mljobwatch fix list    --state-dir state                         # tickets opened by escalations
mljobwatch fix run     <ticket> --state-dir state --run run.yaml --llm
mljobwatch fix approve <ticket> --state-dir state --by NAME      # code fixes wait for this
```

Requires Python 3.11+ and the Slurm CLI (`sbatch`, `squeue`, `sacct`, `scancel`) on the machine running the monitor. Set `ANTHROPIC_API_KEY`, or `OPENAI_API_KEY` (+ `OPENAI_BASE_URL`) with `--provider openai --model <id>`, for the LLM policy.

## Documentation

| | |
|---|---|
| [docs/usage.md](docs/usage.md) | Full reference: policies, actions, detectors, sources and triggers, safety model, CLI and exit codes, training-job contract, evaluation harness, benchmark commands, tiered fixing, repair mode and the tool library |
| [docs/fix_tiers_spec.md](docs/fix_tiers_spec.md) | Design of tiered fixing |
| [ML_Job_Monitor_Spec.md](ML_Job_Monitor_Spec.md) · [implementation_detail.md](implementation_detail.md) | Monitor spec and benchmark spec |
| [results/](results/README.md) | All benchmark results, figures and dashboards |
| [workload/](workload/README.md) | The fault-injecting PyTorch test workload |
| [report/](report) · [poster/](poster) | Course report and poster |

Tests: `pytest -q` (fast, against a fake Slurm); `pytest -q -m slow` runs the torch workload.

## Status

Version 0.1.0, a research prototype. Evaluated live on Babel and NCSA Delta (Slurm) and on a simulated cluster; repair mode was evaluated on [BrokenML](https://github.com/zhebrak/brokenml). Tiered fixing is covered by tests against a fake Slurm and real git, but has not yet run on a live cluster. Slurm is the only supported scheduler.

## Acknowledgement

The design draws on NVIDIA's [nvidia-resiliency-ext](https://github.com/NVIDIA/nvidia-resiliency-ext), in particular its Restart Agent and `nvrx-watch`. MLJobsWatch differs by letting a policy choose the action behind a shared deterministic guard, and by scoring decisions on what happens next on the cluster.
