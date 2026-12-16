# Tiered fixing: from monitoring to managed repair

Status: draft, 2026-12-15. Implements items 1–6 of the "fixing ML jobs" plan.

## Problem

The repo has two harnesses that do not talk to each other:

- **Monitor** (`runner.py`, `actions.py`). It is pass-based and synchronous. It fixes problems
  only by resubmitting, with at most one change from a fixed menu of five `FixKind`s. When it
  sees a code or config bug, the only thing it can do is `escalate` and wait for a person.
- **Repair mode** (`repair/`). An LLM loop that edits code and config, checks each edit with a
  deterministic guard, tries fixes and verifies them. It is tied to BrokenML: the repo path
  `/ops` is hardcoded, the contract is read from `CONTRACT.md`, and verification uses `ocb score`.

Goal: when the monitor escalates a workload failure, the harness tries to fix it. Each fix stays
inside limits a person set in advance: tiers, a short trial run before the full resubmit, git
rollback, a cost budget per incident, and reuse of fixes that already worked.

## Tiers (set per run in `run.yaml`)

| Tier | What it may change | Who applies it |
|---|---|---|
| `0` infra | The existing `FixKind` menu: exclude a node, resume from the previous checkpoint, more walltime, more memory, halve the batch size | Automatic (current behavior) |
| `1` config | Config files listed in `fix.config_file`. Keys must stay inside `fix.bounds`, and `fix.frozen_keys` must not change | Automatic, but only after the canary passes |
| `2` code | Any file in `fix.repo_root` except `fix.frozen_files` | **Never automatic.** The harness opens a branch with a patch, then waits for `mljobwatch fix approve` |

A fix's tier is the highest tier among the files it touches (`fixflow.tiers.classify`). A fix is
applied automatically only when its tier is ≤ `fix.max_auto_tier`, which defaults to 1 and may
never be more than 1. A fix whose tier is above `fix.max_tier` is dropped and the run escalates.
With no `fix:` section the behavior is exactly what it is today.

```yaml
fix:
  repo_root: /path/to/training/repo     # a git repository; fixes are commits here
  max_tier: 2                           # highest tier the harness may propose
  max_auto_tier: 1                      # highest tier applied without a person (0 or 1)
  config_file: configs/train.yaml       # tier-1 file (repo-relative)
  frozen_keys: [model.name, data.path]
  bounds: {lr: [1.0e-6, 1.0e-2], batch_size: [1, 512]}
  frozen_files: [data/, eval/]          # prefixes
  canary: {steps: 20, extra_args: ["--partition=debug"], timeout_s: 900, max_slowdown_pct: 50}
  budget: {gpu_hours: 2.0, llm_tokens: 2000000, rounds: 3, wall_s: 3600}
  recipes_dir: /path/to/state/recipes   # optional; default <state_dir>/recipes
```

## Flow

```
monitor pass ── escalate (failure_domain=workload, fix: set) ──► open FixTicket (status=queued)
                                                                      │
mljobwatch fix run (worker, async, outside the pass) ◄────────────────┘
  1 budget.start
  2 recipes.lookup(fingerprint)  ── hit ──► edits (no LLM)
                                 └─ miss ─► RepairHarness(repo_root, evidence from the ticket,
                                            contract from fix:, verifier = canary)
  3 guard (repair.guard.check_edits, contract from fix:)
  4 gitops.commit_fix on branch mljobwatch/fix-<ticket> (main checkout untouched)
  5 canary.run_canary (short job from that branch) — fail ⇒ back to the LLM while budget lasts
  6 tier = tiers.classify(files)
      tier ≤ max_auto_tier and canary ok ⇒ status=approved (approved_by="auto")
      else                               ⇒ status=awaiting_approval (patch written for review)
monitor pass: ticket approved ⇒ gitops.apply_to_main (fast-forward), clear `escalated`,
              resubmit from the latest checkpoint, status=applied
monitor pass: applied attempt verified  ⇒ status=verified, recipes.record_outcome(ok)
              applied attempt fails with the same fingerprint root ⇒ gitops.revert,
              status=rolled_back, escalate as before, recipes.record_outcome(fail)
budget exceeded at any step ⇒ status=escalated with what was tried so far
```

Ticket states: `queued → running → (awaiting_approval | approved | escalated | failed)`;
`awaiting_approval → (approved | rejected)`; `approved → applied → (verified | rolled_back)`.
Any other transition raises an error (`tickets.transition`).

## Components and owners (parallel work)

The shared types are in `src/mljobwatch/fixflow/model.py`, written first and frozen. Change
them only with a note in the PR.

| WS | Files owned | Delivers |
|---|---|---|
| A | `src/mljobwatch/repair/**`, `tests/repair/**` | Replace the hardcoded `/ops` with `RepairConfig.repo_root` (default `/ops`, so BrokenML is unchanged). `RepairHarness.run(...)` accepts `evidence=`, `contract=` and `verifier=` (an async callable `(cluster_changed: bool, budget_s: float) -> VerifyResult`). When they are given, it skips `collect_evidence`, `CONTRACT.md` and `run_and_verify`. `guard.check_edits(..., repo_root=)` |
| B | `config.py`, `types.py` (only `RunConfig.fix`), `runner.py`, `actions.py`, `cli.py`, `fixflow/tiers.py`, `fixflow/tickets.py`, `fixflow/handoff.py`, `tests/fixflow/test_tiers.py`, `test_tickets.py`, `test_handoff.py` | Parse the `fix:` section of `run.yaml`. Tier classification. The ticket store and its state machine. The runner opens tickets on workload escalations, then applies, rolls back or verifies approved tickets. The CLI: `fix list/show/approve/reject/run` (`run` calls `fixflow.worker.process_ticket`) |
| C | `fixflow/canary.py`, `fixflow/gitops.py`, `tests/fixflow/test_canary.py`, `test_gitops.py`, plus `--max-steps`-style canary support in `workload/train.py` if needed | A short trial job and its checks; git branch, commit, patch, apply and revert |
| D | `fixflow/recipes.py`, `fixflow/budget.py`, `tests/fixflow/test_recipes.py`, `test_budget.py` | A fix-recipe store keyed by fingerprint root, with approve/retire and success rates; a budget tracker per incident |
| (integration) | `fixflow/worker.py`, docs, README | Glue: the worker ties A–D together. An end-to-end test with a local git repo and `FakeSlurm` |

## Safety rules (apply everywhere)

- Never write to `repo_root`'s checked-out branch except through `gitops.apply_to_main`, after a
  ticket is approved. All trying happens on the fix branch, in a separate worktree.
- Tier-2 edits are never applied without a person's `fix approve`, whatever any recipe or
  config says.
- Every ticket transition is appended to the audit log (scrubbed with `audit.scrub`).
- A budget breach always ends in `escalated`, never in a partial apply.
- With no `fix:` section, all behavior and all existing tests are unchanged.

## Out of scope (for now)

Item 7 (measuring fixing in the evaluation), cluster-wide node actions, and running the worker
as a daemon. `fix run` is called once per ticket, from cron or by hand.
