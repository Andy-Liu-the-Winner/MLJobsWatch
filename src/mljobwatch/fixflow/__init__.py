"""Tiered fixing: the monitor hands workload failures to a repair worker (docs/fix_tiers_spec.md).

Modules: model (shared types), tiers, tickets, handoff (monitor side), canary, gitops,
recipes, budget, worker (the glue that runs one ticket)."""
