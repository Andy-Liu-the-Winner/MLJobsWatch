# BrokenML results: MLJobsWatch repair harness vs Terminus 2

Model: `accounts/fireworks/models/deepseek-v4p1-flash` for both conditions. Tasks: 17 (17 Slurm training tasks of the lite subset), live-cluster access (`standard` variant), one trial per task and condition. Grader: BrokenML's own verifier (fresh cluster, fresh data). Cost uses $0.22/$0.66 per million input/output tokens.

## Main numbers

| | LLM + Harness (MLJobsWatch repair) | LLM w/o Harness (Terminus 2) |
|---|---|---|
| Solved (95% CI) | **5/16** (31%, 14%-56%) | **15/16** (94%, 72%-99%) |
| Trials with errors (no grade) | 1 | 1 |
| LLM cost, all trials (USD) | 1.036 | 4.128 |
| LLM cost per trial (USD) | 0.0610 | 0.2430 |
| Input / output tokens (total) | 3,314,465 / 464,319 | 15,332,152 / 1,143,339 |
| Agent time per trial (s) | 216 | 768 |
| ANALYSIS.md written | 6/17 | 14/17 |

Paired over 16 tasks: both solved 5, only LLM + Harness (MLJobsWatch repair) 0, only LLM w/o Harness (Terminus 2) 10, neither 1.

## Inside the harness

- Rounds per trial (mean): 1.125; LLM calls 11.312; read-only tool calls 27.0.
- Edits applied: 6 code edits, 1 config edits; the guard sent back 28 decisions; 0 escalations.
- Stop reasons: {'model stopped calling tools': 7, 'guard rejected every decision': 5, 'verified': 4}.
- The harness's own live check vs the grader: passed and solved 4, passed but failed 0, not passed but solved 1, neither 11.

## Per task

| Task | Category | LLM + Harness | LLM w/o Harness (Terminus 2) |
|---|---|---|---|
| prefetch-thread-dies | collectives | solved | solved |
| rank0-eval-desync | collectives | solved | solved |
| wrong-nic-one-node | collectives | failed: job completed before deadline | solved |
| bad-token-ids | correctness | failed: job completed before deadline | solved |
| tokenizer-remap-shard | correctness | failed: held-out loss | failed: held-out loss |
| unshifted-labels | correctness | solved | solved |
| outlives-time-limit | liveness | failed: job completed before deadline | solved |
| consolidated-copy-oom | memory | failed: job completed before deadline | solved |
| scratch-is-tmpfs | memory | failed: job completed before deadline | solved |
| checkpoint-every-step | performance | failed: throughput vs reference | solved |
| degraded-node | performance | failed: job completed before deadline | solved |
| fsdp-spans-slow-link | performance | error (RuntimeError) | error (RuntimeError) |
| failed-dependency | scheduling | failed: job completed before deadline | solved |
| gres-from-gpu-template | scheduling | failed: job completed before deadline | solved |
| realmemory-drain | scheduling | solved | solved |
| latest-half-written | state | solved | solved |
| renamed-parameter | state | failed: checkpoints written | solved |

## First failed grader check (failed trials)

- LLM + Harness (MLJobsWatch repair): job completed before deadline 8, throughput vs reference 1, checkpoints written 1, held-out loss 1
- LLM w/o Harness (Terminus 2): held-out loss 1

## Figures

![fig1_solve_rate.png](figures/fig1_solve_rate.png)
![fig2_task_grid.png](figures/fig2_task_grid.png)
![fig3_cost_time.png](figures/fig3_cost_time.png)
![fig4_failed_checks.png](figures/fig4_failed_checks.png)
![fig5_edit_shape.png](figures/fig5_edit_shape.png)
![fig6_harness_selfcheck.png](figures/fig6_harness_selfcheck.png)

## Definitions

- Solved: BrokenML's verifier wrote reward 1: every check passed on a fresh cluster with fresh data.
- Error: Harbor recorded an exception and no reward (setup or infrastructure); not counted in the rate.
- First failed check: the first `failed` entry in the verifier's ctrf.json.
- Changed files: the /ops the grader received, compared file by file with the task's pristine /ops (ANALYSIS.md excluded); code = .py/.sh/.sbatch, config = .yaml/.conf/.env/... .
- 95% CI: Wilson interval over graded trials.
