# BrokenML results: MLJobsWatch repair harness vs Terminus 2

Model: `accounts/fireworks/models/deepseek-v4p1-flash` for both conditions. Tasks: 17 (17 Slurm training tasks of the lite subset), live-cluster access (`standard` variant), one trial per task and condition. Grader: BrokenML's own verifier (fresh cluster, fresh data). Cost uses $0.22/$0.66 per million input/output tokens.

## Main numbers

| | LLM + Harness (MLJobsWatch repair) | LLM w/o Harness (Terminus 2) |
|---|---|---|
| Solved (95% CI) | **14/16** (88%, 64%-97%) | **14/16** (88%, 64%-97%) |
| Trials with errors (no grade) | 1 | 1 |
| LLM cost, all trials (USD) | 3.032 | 3.960 |
| LLM cost per trial (USD) | 0.1780 | 0.2330 |
| Input / output tokens (total) | 9,841,830 / 1,313,375 | 14,639,190 / 1,120,824 |
| Agent time per trial (s) | 570 | 547 |
| ANALYSIS.md written | 14/17 | 15/17 |

Paired over 16 tasks: both solved 13, only LLM + Harness (MLJobsWatch repair) 1, only LLM w/o Harness (Terminus 2) 1, neither 1.

## Inside the harness

- Rounds per trial (mean): 1.125; LLM calls 21.062; read-only tool calls 49.25.
- Edits applied: 38 code edits, 8 config edits; the guard sent back 8 decisions; 0 escalations.
- Stop reasons: {'verified': 13, 'decision timeout': 2, 'time budget': 1}.
- The harness's own live check vs the grader: passed and solved 13, passed but failed 0, not passed but solved 1, neither 2.

## Per task

| Task | Category | LLM + Harness | LLM w/o Harness (Terminus 2) |
|---|---|---|---|
| prefetch-thread-dies | collectives | solved | solved |
| rank0-eval-desync | collectives | solved | solved |
| wrong-nic-one-node | collectives | solved | solved |
| bad-token-ids | correctness | solved | solved |
| tokenizer-remap-shard | correctness | failed: held-out loss | failed: held-out loss |
| unshifted-labels | correctness | solved | solved |
| outlives-time-limit | liveness | solved | failed: job completed before deadline |
| consolidated-copy-oom | memory | solved | solved |
| scratch-is-tmpfs | memory | solved | solved |
| checkpoint-every-step | performance | solved | solved |
| degraded-node | performance | failed: ranks placed as required | solved |
| fsdp-spans-slow-link | performance | error (RuntimeError) | error (RuntimeError) |
| failed-dependency | scheduling | solved | solved |
| gres-from-gpu-template | scheduling | solved | solved |
| realmemory-drain | scheduling | solved | solved |
| latest-half-written | state | solved | solved |
| renamed-parameter | state | solved | solved |

## First failed grader check (failed trials)

- LLM + Harness (MLJobsWatch repair): ranks placed as required 1, held-out loss 1
- LLM w/o Harness (Terminus 2): job completed before deadline 1, held-out loss 1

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
