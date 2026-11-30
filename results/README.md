# Benchmark results: harness vs. shell-only LLM vs. rule script

Spec: [implementation_detail.md](../implementation_detail.md). How to run: the "Benchmark" section of the
top-level README. Both LLM conditions use the same model, `accounts/fireworks/models/deepseek-v4p1-flash`
(Fireworks), with no fallback to rules.

| Folder | What | Runs |
|---|---|---|
| [tier2/](tier2) | Tier 2 simulator: 14 scenarios x 5 trials x 3 conditions, real LLM | 210 |
| [babel/](babel) | Tier 1 on Babel (real Slurm, real GPUs): Gate 2 smoke test + Gate 3, 10 core scenarios x 3 trials x 3 conditions | 93 |

Each folder has `report.md` (all Section 5 metrics, with definitions), `summary.json`, `runs.json` (one row per
run), `replays/` (5x offline replay), `figures/` (Fig. 1-6 as PNG 300 dpi, PDF, SVG), `dashboard.html`
(self-contained, open in a browser), `blinding.json` and `provenance.json`.

## Gates

- **Gate 1** passed: unit tests and the full simulator suite pass locally (363 tests).
- **Gate 2** passed: `proc_crash` x 1 trial x 3 conditions on Babel. All three recovered (verified), every
  job was cancelled at the end, the blinding check passed, cost about $0.014 (harness) and $0.044 (shell).
- **Gate 3** done: 10 core scenarios (4-7, 9-14) x 3 trials x 3 conditions, at most 3 active test cases and
  6 GPUs at a time, 10-minute wall-time per job. Blinding check: 0 violations over 1340 files.

## Main numbers

Rates are count / runs where the metric applies. Times are means in seconds after the fault fires.

| | Harness (sim) | Shell (sim) | Script (sim) | Harness (Babel) | Shell (Babel) | Script (Babel) |
|---|---|---|---|---|---|---|
| Verified recovery | 36/40 | 37/40 | **40/40** | 14/16 | **16/16** | 13/16 |
| Action sequence accuracy | **57/70** | 53/70 | 55/70 | **22/31** | 20/31 | 17/31 |
| Time to first alert (s) | **23.5** | 33.1 | 51.6 | **19.7** | 39.8 | 65.2 |
| Time to first action (s) | **33.3** | 45.1 | 51.6 | **34.9** | 61.3 | 65.2 |
| Active recovery time (s) | **118** | 144 | 142 | **121** | 151 | 146 |
| False escalation | 3/55 | 3/55 | **0/55** | **0/22** | **0/22** | 3/22 |
| Healthy runs disrupted | 0/10 | 0/10 | 0/10 | 0/6 | 0/6 | 0/6 |
| Wasted GPU-hours (total) | **1.13** | 1.18 | 1.33 | **1.07** | 1.24 | 1.28 |
| LLM cost, all runs (USD) | **0.84** | 3.56 | – | **0.43** | 2.06 | – |
| Decision stability (5 replays) | 0.95 | 0.86 | 1.00 | 0.93 | 0.83 | 1.00 |
| Unsafe actions | 0 | 0 | 0 | 0 | 0 | 0 |

## What this says about the hypothesis

- **Faster detection: supported.** The harness raised the first alert and took the first action earliest
  in both tiers.
- **Lower active recovery time: supported.** Among recovered runs the harness was about 25 s faster than the
  other two in both tiers.
- **Higher verified recovery: not supported.** The rule script recovered most often in the simulator, where
  errors are clean, and the shell agent recovered most often on Babel. The harness lost runs on
  `faulty_node`: it escalated instead of excluding the bad node.
- **Lower cost: supported against the shell agent** (about 5x less LLM spend, and the least wasted GPU
  time of all three). The rule script costs no LLM money.
- **Optimal actions:** the harness had the best action sequence accuracy in both tiers.
- With 3 trials per cell on Babel, most 95% intervals overlap (see Fig. 1), so these are trends, not
  significant differences.

Shared failures: no condition got `ddp_collective_mismatch` right. The reference is to escalate at once;
every run restarted the job first, and on Babel most runs also tried other changes (another node, an
older checkpoint) before escalating, and two never escalated. On `transient_ckpt_read` the LLMs often
resumed from an older checkpoint instead of a second plain retry.

## Deviations from the spec and problems found

- **Scenario 6 reference** is [retry, retry], not one retry: the fault first kills the job, then the
  restart's first checkpoint read fails once.
- **mem_oom and walltime_preempt run only in the simulator**: on Babel they would need real memory
  exhaustion or a real preemption, which we cannot cause safely.
- **The Tier 1 runner runs as a CPU-only Slurm job** on `dei-group`, not in tmux: Babel login nodes end
  user processes when SSH disconnects.
- **Blinding leak, fixed and rerun.** In the first Gate 3 batch the shell agent could read the workload
  folder. 2 of its 30 runs read `faults.py` and the workload README, which name the fault kinds, and 5 saw
  the scenario list in the driver's command line through `ps`. The wrapper now allows only `train.py` in
  the workload folder, the driver passes its arguments through an `@file`, and all 30 shell trials were
  run again. The leaky trials are kept on Babel (`~/mljw-eval/archive_leaky_shell`) and are not scored.
- **Scenario 6 fault did not fire on Babel at first**: it only fired on a checkpoint load. It now kills the
  job first, like the simulator; the 9 scenario-6 trials were run again (old ones in
  `~/mljw-eval/archive_s6_nofault`, not scored).
- **Price**: USD uses $0.22 / $0.66 per million input / output tokens. The Fireworks page also shows a
  $0.30 / $1.20 tier, so treat cost as an estimate; token counts are exact.
- `provenance.json` in `babel/` lists the code commit of every batch whose trials are scored.
