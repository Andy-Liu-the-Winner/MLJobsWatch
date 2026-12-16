"""Monitor side of tiered fixing (WS-B): called from runner.run_pass.

- maybe_open_ticket: after an ESCALATE verdict, open a ticket when tiers.eligible(...).
- on_pass: for each run with a ticket, apply an approved ticket (gitops.apply_to_main, clear the
  escalation, owe a resubmit), mark an applied ticket verified once its attempt verifies, or roll
  it back (gitops.revert) when that attempt fails with the same fingerprint root.
"""
