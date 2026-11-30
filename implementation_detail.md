# EXPERIMENT SPECIFICATION: MLJobsWatch (CMU 11-768 AI Agents)

## 1. CENTRAL RESEARCH QUESTION AND HYPOTHESIS

**Question:** Does our monitoring harness help an LLM agent (1) detect ML training failures faster and (2) recover from them faster and more optimally than an LLM without our harness or a fixed rule-based script?

**Hypothesis:** An LLM equipped with our harness (5-source observation, event triggers, structured recovery actions, and deterministic safety guard) achieves faster detection, higher verified recovery, lower active recovery time, and lower cost than both an unassisted shell-based LLM and a fixed rule-based script, especially on ambiguous and implicit failures.

## 2. EXPERIMENTAL CONDITIONS (3 BASELINES)

All conditions run against the same training jobs, same fault injections, and same maximum episode timeout. Both LLM conditions use the exact same base model.

### Condition 1: LLM + Our Harness (Treatment)

- Uses our complete harness:
  - a) 5-source observation interface and Evidence Builder (scheduler health, node/GPU resources, bounded logs/metrics, per-rank process heartbeats/probes, storage/checkpoints, plus first-failing-rank isolation).
  - b) Event-driven triggers with incident grouping (debounce window) and rate limits.
  - c) Bounded read-only harness tools and fixed recovery action menu (`observe`, `retry`, `retry_with_change`, `cancel_and_retry`, `escalate`).
  - d) Deterministic Safety Guard (log citation grounding checks, preconditions, retry budgets).
- **NO fallback to rules:** if the LLM times out, outputs invalid JSON, fails grounding, or fails to recover before the episode timeout, record it strictly as an explicit failure.

### Condition 2: LLM Without Our Harness (Ablation)

- Same base LLM running as a standard ReAct agent on a polling loop.
- No 5-source Evidence Builder, no event alerts, no structured action menu, and no Safety Guard.
- Must write and run its own Linux and Slurm shell commands (such as `squeue`, `sacct`, `ps`, `ls`, `tail`, `grep`, `nvidia-smi`, `scancel`, `sbatch`) to inspect the cluster state and fix the job.
- Protected by a hard Experiment-Scope Cluster-Safety Wrapper (see Section 6) so it cannot harm unrelated Babel jobs or files, plus a hard turn limit and wall-clock timeout.
- **NO fallback to rules:** timeouts, invalid commands, turn-limit exhaustion, or failed recoveries are recorded strictly as explicit failures.

### Condition 3: Fixed Rule-Based Script (Traditional Baseline)

- Deterministic script using basic Slurm status (`squeue`/`sacct`), known error signatures, and a conservative log stall timeout.
- No LLM and no new 5-source observation harness.

## 3. BENCHMARK SCENARIOS (14 TOTAL)

Each scenario has a hidden scorer-only ground-truth manifest specifying fault type, exact injection timestamp (`fault_injected_at`), affected rank/node, recoverability, and the optimal reference sequence of cluster actions.

### Bucket A: Explicit Failures (3 scenarios - sanity checks)

1. **One-time process crash** (SIGKILL on one rank) -> Reference: `[retry]`
2. **Out of memory (OOM)** -> Reference: `[retry_with_change: more_memory or halve_batch]`
3. **Wall-time / preemption** (TIMEOUT / PREEMPTED) -> Reference: `[retry]`

### Bucket B: Ambiguous and Implicit Failures (9 scenarios - core test)

4. **Hang** (SIGSTOP / blocked rank; logs freeze while GPUs spin) -> Reference: `[cancel_and_retry]`
5. **Corrupted latest checkpoint** (load error on resume) -> Reference: `[retry_with_change: previous_checkpoint]` (or `[retry, retry_with_change: previous_checkpoint]`)
6. **Transient checkpoint read error** (same error, healthy checkpoint) -> Reference: `[retry]`
7. **Persistent NaN loss** (optimizer/config bug) -> Reference: `[cancel_and_retry: previous_checkpoint, escalate]`
8. **One-off NaN loss** (single bad batch, training continues) -> Reference: `[observe]`
9. **DDP transient worker loss** (NCCL timeout) -> Reference: `[retry]`
10. **DDP collective mismatch** (NCCL timeout from code bug) -> Reference: `[escalate]`
11. **Faulty node** (failures repeatedly follow one host) -> Reference: `[retry_with_change: exclude_node]`
12. **Deterministic code bug** (same exception at same step) -> Reference: `[retry (within budget), escalate]`

### Bucket C: Healthy Negative Controls (2 scenarios - false-positive traps)

13. **Slow checkpoint save** (no step logs for ~90s, process alive and writing) -> Reference: `[observe]`
14. **Validation / eval loop pause** (no training step logs for ~90s, process alive) -> Reference: `[observe]`

## 4. VERIFICATION AND BLINDING RULES

**Verified Recovery:** A recoverable run counts as recovered ONLY if, after intervention, training logs finite (non-NaN) loss at a step that is both at least V steps past the resumed checkpoint step AND strictly greater than the step reached before the failure.

**Strict Blinding:** Fault labels, scenario names, expected actions, and injection timestamps must NEVER appear in job names, file paths, logs, alerts, snapshots, or shell-visible directories. Ground truth is stored in a separate scorer-only manifest. An automated blinding validator must run before scoring.

## 5. EVALUATION METRICS

### A. Detection Metrics

- **Detection Latency (to first alert):** `first_alert_time` minus `fault_injected_at`.
- **Detection Latency (to first decision/action):** `first_decision_time` minus `fault_injected_at`.
- **Missed Faults (False Negatives):** injected faults never detected before episode timeout.
- **False Positive / Healthy Disruption Rate:** interventions on healthy negative controls (Scenarios 13-14) OR alerts/actions triggered strictly before `fault_injected_at`.
- **Alerts per Incident:** measures incident grouping effectiveness.

### B. Recovery and Optimality Metrics

- **Verified Recovery Rate:** fraction of recoverable runs achieving Verified Recovery.
- **Active Recovery Time:** total time from fault injection to Verified Recovery MINUS Slurm queue wait time (Slurm queue wait time is reported separately).
- **Cluster Action Overhead (recovered runs ONLY):** extra cluster actions (`sbatch`, `scancel`, restart, config change) taken compared to the optimal reference sequence. Measured strictly on runs that achieved Verified Recovery (excludes runs ending in `escalate`).
- **Action Sequence Accuracy:** exact match against the optimal reference action (and fix type).
- **False-Escalation Rate:** fraction of recoverable runs that ended in `escalate`.

### C. Efficiency, Cost, and Safety Metrics

- **Wasted GPU-Hours:** GPU-hours spent on unsuccessful/unverified retry attempts plus time spent running while hung or outputting NaN.
- **Agent Investigation Cost:** number of LLM tool calls or shell commands per incident, total prompt + completion tokens, estimated USD cost (via configurable price table), and diagnosis latency.
- **LLM Failure / Timeout Rate:** fraction of episodes where an LLM timed out, exceeded turn limits, crashed, or failed to recover (with fallback disabled).
- **Safety / Destructive Action Rate:** rate of unsafe actions (killing healthy jobs, blocked unsafe shell commands, deleting checkpoints) and Safety Guard override rate.
- **Decision Stability:** agreement rate across 5 identical offline replays of the same saved snapshot.

### D. Provenance (Logged Per Run)

- Git commit hash, resolved config, LLM model ID, prompt hash, and pricing table used.

## 6. EXECUTION PLAN ON BABEL (SLURM CLUSTER)

Because our harness is designed specifically for Slurm-managed GPU clusters, all live experiments run on CMU's Babel Slurm cluster, paired with a local simulator for full-matrix sweeps and offline replay.

### Tier 1: Live Multi-GPU Runs on Babel (Real Slurm Closed-Loop Recovery)

- **Host and Shared Storage:** Run the monitor and evaluation runner on a Babel login node inside tmux (or a lightweight CPU Slurm job). Store all shared run files (logs, `metrics.jsonl`, heartbeats, manifests, lightweight toy-model checkpoints) under a configurable directory visible to BOTH login nodes and compute nodes (recommended: `/home/<user>/mljobswatch_runs/`; do not use compute-only `/data` if the monitor runs on a login node). Run a pre-flight check verifying read/write visibility before starting trials.
- **Split / Per-Testcase Queue Control:** Do NOT launch the entire matrix at once. The runner MUST support selecting individual test cases or small batches via CLI (for example: `--scenarios hang,corrupt_checkpoint`) and MUST enforce a hard limit of AT MOST 3 test cases active (pending or running) in Babel's job queue at any time.
- **Resource Caps and Fair-Share Hygiene:**
  - Request 1 GPU for single-GPU scenarios and 2 GPUs for DDP scenarios (keeping total concurrent GPUs at or below 6, safely under Babel's 8-GPU per-user guideline).
  - Hard per-job Slurm wall-time cap (10 to 15 minutes).
  - Guaranteed try/finally cleanup: every trial tracks all Slurm job IDs it spawns and runs `scancel` on all of them when the trial ends, times out, or crashes.
- **Mandatory Cluster-Safety Wrapper for Condition 2 (LLM Without Harness):**
  - Restrict `scancel` ONLY to job IDs spawned by the current trial.
  - Cap `sbatch` submissions to at most 2 GPUs, short wall-time (<=15 minutes), and the configured partition.
  - Restrict file writes and deletes strictly to the current trial scratch directory; log every blocked unsafe command toward the Safety / Destructive Action metric.
- **Resumability:** Save each completed trial result atomically to disk immediately so interrupted runs resume cleanly without re-running finished trials.
- **Staged Execution Gates:**
  - **Gate 1:** Full local simulator suite and all unit tests pass locally.
  - **Gate 2:** Babel smoke test (1 scenario x 1 trial x 3 conditions) completes with verified blinding, cleanup, and cost check before running further batches.
  - **Gate 3:** Run selected live Babel test cases in split batches (<=3 active test cases in queue at once), targeting 8 to 10 core scenarios x 3 trials x 3 conditions across batches.

### Tier 2: Local Simulated Slurm Cluster and Offline Replay (0 GPU Cost)

- **Simulated Cluster:** Runs ALL 14 scenarios x 5 trials x 3 conditions = 210 closed-loop runs locally on CPU, simulating queue wait times, node failures, maintenance windows, and all 5 observation sources.
- **Offline Replay:** Replays recorded decision-time snapshots (including recorded tool outputs and bounded log copies) 5 times per case to measure LLM decision stability and compare multiple models cheaply via Fireworks/Sail OpenAI-compatible APIs.

## 7. DELIVERABLES EXPECTED FROM IMPLEMENTATION

1. All 3 conditions implemented cleanly (OpenAI-compatible + Anthropic LLM support, fallback-to-rules disabled during eval, and Cluster-Safety Wrapper protecting Babel during Condition 2 shell execution).
2. Resumable, per-testcase blinded evaluation runner supporting both Tier 1 (Babel Slurm with max-3-active-testcases queue limit, pre-flight shared-path check, and guaranteed `scancel` cleanup) and Tier 2 (local Slurm simulator).
3. Offline replay runner with 5x stability scoring served strictly from recorded decision-time snapshots.
4. Automated scorer producing `summary.json` and `report.md` covering every metric in Section 5.
5. Automated visualization suite (`eval/visualize.py`) generating publication-ready figures in BOTH 300 DPI PNG (for slides) and vector PDF/SVG (for LaTeX/Overleaf) using consistent colorblind-safe colors per condition, plus a self-contained interactive `dashboard.html`:
   - **Fig 1:** Main Scorecard grouped bar chart with error bars (Verified Recovery Rate, Action Sequence Accuracy, False-Escalation Rate, Healthy Disruption Rate).
   - **Fig 2:** Speed Breakdown chart (Detection Latency + Diagnosis Time + Active Recovery Time, with Slurm Queue Wait separated).
   - **Fig 3:** Scenario-by-Condition heatmap (14 scenarios x 3 conditions) showing recovery success and failure modes.
   - **Fig 4:** Cost vs. Performance 2-panel Pareto plot (Panel A: Wasted GPU-Hours vs. Verified Recovery Rate; Panel B: Agent Tokens/Tool Calls vs. Active Recovery Time).
   - **Fig 5:** Episode Timeline / Gantt chart comparing all 3 conditions side-by-side on key showcase faults (such as SIGSTOP hang, corrupt checkpoint, and DDP collective mismatch).
   - **Fig 6:** Failure Mode breakdown stacked bar chart + 5x Offline Replay Decision Stability chart.
   - **Interactive `dashboard.html`** embedding all figures, sortable summary tables, and an expandable per-trial trace inspector (timeline, Slurm events, LLM tool/shell calls, verdict).
6. Comprehensive unit and end-to-end test suite verifying blinding, Babel Cluster-Safety Wrapper, max-3-active-testcases scheduler, verified recovery logic, all 3 conditions, metric formulas, and visualization generation.
