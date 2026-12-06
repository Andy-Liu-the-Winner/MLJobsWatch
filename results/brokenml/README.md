# BrokenML results: MLJobsWatch repair harness vs. Terminus 2

**BrokenML** is a benchmark of broken distributed training jobs on a small Slurm cluster that runs in
Docker. An agent passes a task (reward 1) only if the job, re-run from scratch on a fresh cluster with fresh
data, finishes and trains correctly. BrokenML's own grader decides this, not us.

**Setup.** 17 Slurm tasks from BrokenML's lite subset ([tasks.txt](tasks.txt)), the `standard` variant (the
agent can use the live cluster), one trial per task and condition. Both conditions use the same model,
Fireworks `deepseek-v4p1-flash`.

- **LLM + Harness:** MLJobsWatch repair mode (`mljobwatch.repair`). It collects evidence, the LLM
  investigates with read-only tools, a deterministic guard checks every edit, the harness applies it, re-runs
  the job and checks the result. Since lite3 the LLM can do this itself with `try_fix` and see the result
  (see below).
- **LLM without harness:** Terminus 2, BrokenML's shell agent. It gives the model a shell and nothing else.

## Results

| Run | Harness solved | Terminus 2 solved | Harness cost / trial | Terminus 2 cost / trial |
|---|---|---|---|---|
| [lite1](lite1/report.md): first version | **5 / 16** | **15 / 16** | $0.061 | $0.243 |
| [lite2](lite2/report.md): tool budget and output limit raised | **2 / 16** | **15 / 16** (from lite1) | $0.126 | $0.243 |
| [lite3](lite3/report.md): `try_fix` action and a stated time limit | **14 / 16** | **14 / 16** | $0.178 | $0.233 |

`fsdp-spans-slow-link` is not counted for either condition: one of its cluster nodes fails to start on this
Mac (Apple silicon, Docker Desktop), before any agent runs.

In lite1 and lite2 the shell agent won clearly. In lite3 the two are tied: both solved 13 of the same tasks,
the harness alone solved `outlives-time-limit`, Terminus 2 alone solved `degraded-node`, and neither solved
`tokenizer-remap-shard`. The harness used 23% less LLM cost per trial.

![lite3 per task](lite3/figures/fig2_task_grid.png)

## lite3: what changed and what it did

Two changes ([loop.py](../../src/mljobwatch/repair/loop.py), [prompt.py](../../src/mljobwatch/repair/prompt.py)):

- **Time limit in the prompt.** Each round's first message says how many minutes the round has, and every
  tool result shows the time left. The fixed 8-minute limit for a decision is gone; a round may use all the
  agent's time (minus 200 s kept for the last check).
- **`try_fix` action.** The LLM sends edits and a one-line hypothesis. The guard checks the edits, the harness
  applies them, re-runs the job and returns every check (PASS or FAIL) and the logs to the LLM, in the same
  conversation. The edits stay applied. The LLM can then change or undo them and try again (at most 12
  tries). When a try passes, it submits its diagnosis with no edits.

What the audit logs show (16 graded harness trials):

| | |
|---|---|
| Trials that used `try_fix` | 14 / 16 |
| Tries in all / tries that passed every check | 27 / 14 |
| First try passed | 8 tasks |
| Needed 2 to 5 tries | 5 tasks (`failed-dependency` failed 4 times, then passed) |
| One try, failed, time ran out | 1 task (`outlives-time-limit`) |
| Median time to the first try | 283 s |
| Harness's own check agreed with the grader | 15 / 16 (`outlives-time-limit` failed locally, solved by the grader) |

**The two harness losses** (`degraded-node`, `tokenizer-remap-shard`) never called `try_fix`. In both, the
model sent three replies in a row that hit the 32,768-token output limit with no tool call: all the tokens went
to hidden reasoning, about 2.5 minutes each. Then the round had no time left for a fix. A next step: after one
cut-off reply, tell the model to send `try_fix` with its best guess.

**Re-run of 4 tasks.** In the first pass, 4 tasks (`prefetch-thread-dies`, `rank0-eval-desync`,
`realmemory-drain`, `renamed-parameter`) failed for both agents before any agent started: the cluster did not
come up (Docker on this Mac, between about 00:30 and 09:30). Those 8 trials were moved to
`brokenml/runs/jobs-archive/lite3-setup-failed/` and run again ([run-rerun.log](lite3/run-rerun.log)); all 8
then ran normally.

## Why the harness failed in lite1 and lite2

The audit logs (`agent/repair_audit.jsonl` in each trial) show that the harness almost never got to make a
change. Its diagnoses were not wrong; it never reached the step that applies them.

- **lite1:** 24 tool calls per round ran out after about 4 minutes, because the model sends 3 to 6 calls per
  turn. With only `submit_decision` left, the model either sent placeholder text (5 trials, all rejected by
  the guard) or used its whole 8,192-token output limit on hidden reasoning and was cut off (7 trials).
  12 of 16 trials changed nothing.
- **lite2:** with 60 tool calls and a 32,768-token limit, the model kept reading until the 480-second
  decision timeout (14 of 16 trials). A timeout ended the whole trial, although about 14 minutes of the
  agent's time were still left. 14 of 16 trials changed nothing.

The common problem: the harness separates "investigate" from "act" and allows one decision per round. The
model does not know when to stop investigating, and the harness does not make it decide in time. Terminus 2
can edit, run the job and look at the result in small steps, which suits these tasks better.

"Job completed before deadline" is the grader's first check: the re-run job must finish. When the harness
changed nothing, the original bug is still there, so this check fails first.

## Cost

| | USD |
|---|---|
| Smoke tests | 0.15 |
| lite1 (harness + Terminus 2) | 5.16 |
| lite2 (harness only) | 2.15 |
| **First budget (lite1, lite2)** | **7.46** of 20 |
| Smoke test of `try_fix` | 0.11 |
| lite3 (harness + Terminus 2, with the re-run) | 6.99 |
| **Second budget (lite3)** | **7.10** of 20 |

## Files

- `lite1/`, `lite2/`, `lite3/`: `report.md`, `dashboard.html`, `figures/` (PNG, PDF, SVG), `runs.json` (one row per
  trial), `summary.json`, `run.log`.
- Rebuild a report:
  `python -m mljobwatch.eval brokenml-report --jobs <brokenml>/runs/jobs --tasks <brokenml>/tasks/test --prefix harness-lite3 --prefix terminus-lite3 --out results/brokenml/lite3`
