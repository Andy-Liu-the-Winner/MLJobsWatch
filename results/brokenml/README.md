# BrokenML results: MLJobsWatch repair harness vs. Terminus 2

**BrokenML** is a benchmark of broken distributed training jobs on a small Slurm cluster that runs in
Docker. An agent passes a task (reward 1) only if the job, re-run from scratch on a fresh cluster with fresh
data, finishes and trains correctly. BrokenML's own grader decides this, not us.

**Setup.** 17 Slurm tasks from BrokenML's lite subset ([tasks.txt](tasks.txt)), the `standard` variant (the
agent can use the live cluster), one trial per task and condition. Both conditions use the same model,
Fireworks `deepseek-v4p1-flash`.

- **LLM + Harness:** MLJobsWatch repair mode (`mljobwatch.repair`). It collects evidence, the LLM
  investigates with read-only tools and submits one decision, a deterministic guard checks the edits, the
  harness applies them, re-runs the job and checks the result.
- **LLM without harness:** Terminus 2, BrokenML's shell agent. It gives the model a shell and nothing else.

## Results

| Run | Harness solved | Terminus 2 solved | Harness cost / trial | Terminus 2 cost / trial |
|---|---|---|---|---|
| [lite1](lite1/report.md): first version | **5 / 16** | **15 / 16** | $0.061 | $0.243 |
| [lite2](lite2/report.md): tool budget and output limit raised | **2 / 16** | **15 / 16** (from lite1) | $0.126 | $0.243 |

`fsdp-spans-slow-link` is not counted for either condition: one of its cluster nodes fails to start on this
Mac (Apple silicon, Docker Desktop), before any agent runs.

The shell agent wins clearly. On no task did the harness solve something that Terminus 2 missed.

## Why the harness fails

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
| **Total** | **7.46** of the 20 budget |

## Files

- `lite1/`, `lite2/`: `report.md`, `dashboard.html`, `figures/` (PNG, PDF, SVG), `runs.json` (one row per
  trial), `summary.json`, `run.log`.
- Rebuild a report:
  `python -m mljobwatch.eval brokenml-report --jobs <brokenml>/runs/jobs --tasks <brokenml>/tasks/test --prefix harness-lite2 --prefix terminus-lite1 --out results/brokenml/lite2`
