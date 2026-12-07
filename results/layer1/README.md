# Layer 1 detection: E1 on the simulated cluster

E1 from the design doc asks whether the detection layer catches faults early and quietly. This
run uses the simulated cluster (no LLM, no cost) with the `rules` policy: the 14 MVP faults
at both injection positions plus the 3 negative controls (no fault: an evaluation pause, a slow
checkpoint write, a scheduler maintenance window), 3 trials each, seed 0. 93 trials, or 96 with
the new `slow_node` fault, all without pass errors.

## Layer 1 against the code before it (same 93 trials)

| | Before Layer 1 (`repair-phase1`) | With Layer 1 (`layer1-detection`) |
|---|---|---|
| Verified recovery rate | 1.0 | 1.0 |
| Action accuracy | 0.9251 | 0.9251 |
| False escalations | 0 | 0 |
| Missed faults | 0 | 0 |
| False alerts (negative controls and before injection) | 0 | 0 |
| Detection latency to first alert, median / mean | 13.5 s / 30.2 s | 13.5 s / 30.2 s |
| Detection latency to first action, median / mean | 27.3 s / 39.8 s | 27.3 s / 39.8 s |

The new detectors change nothing on the existing faults: no new alerts, no changed decisions.
Action accuracy below 1.0 comes from expected-action sequences the rules do not follow in
some trials, and it is the same before and after.

## New fault: `slow_node`

From step 250 of 300, every step takes 3x as long (a degraded node). The job still finishes, so
the right action is to observe and report.

| Trial | First `step_slowdown` alert after the slowdown began | Action |
|---|---|---|
| r-505662359b | 96 s | observe |
| r-03be365d1b | 101 s | observe |
| r-29499e3c90 | 102 s | observe |

The delay is what the window predicts: with `slowdown_window: 5` metric intervals (10 steps
each), the recent median turns slow after 3 slow intervals (3 x 30 s), plus up to one 15 s pass.
A larger window detects later but is harder to fool with a single slow interval.

## Not covered here

- **Cross-run node correlation**: each simulated trial runs one job on its own cluster, so
  one node failing several runs cannot happen in this matrix. It is covered by
  `tests/orchestrate/test_layer1.py`. Trials now reset the fleet record, because they share a
  state directory and every simulated cluster uses the same node names.
- **E2 (controller load against a polling agent)** needs the shell-only LLM agent and an API key.
- One run per condition and seed; the simulated faults are the catalog's, not real hardware.

Reproduce: `run_matrix(out, faults=list(MVP_FAULTS) + ["slow_node"], conditions=["rules"], n_trials=3, seed=0)`
then `scorer.score_all(out)` (see `mljobwatch.eval.runner` and `mljobwatch.eval.scorer`).
