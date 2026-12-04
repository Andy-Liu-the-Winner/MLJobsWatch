"""Repair mode: the harness extended with code and config edits.

The monitor (mljobwatch.runner) only resubmits a job, optionally with one fix from a fixed
menu, and never edits the user's code or config. Repair mode adds two structured actions,
`code_edit` and `config_edit`, for setups where the fix must change the job's repository.
It was built to run the BrokenML benchmark (https://github.com/zhebrak/brokenml), where an
agent repairs a broken distributed training job by editing `/ops`.

The harness shape stays the same as the monitor's:

    collect (5 sources + the repo) -> decide (LLM, read-only tools) -> guard -> act -> verify

- collect: `sources.collect_evidence` reads the scheduler, resources, training, process and
  storage views, plus the repository and its contract, into one evidence bundle.
- decide: the LLM investigates with bounded read-only tools and submits one decision:
  `edit_and_rerun` (a list of code/config edits), or `escalate`.
- guard: `guard.check_edits` is deterministic. It checks paths, edit kinds, exact text
  matches, syntax, size and the job's contract (frozen keys, bounds, allowed slurm.conf
  settings, frozen files) before anything is written.
- act: write the edits, push cluster config if it changed, resubmit the job.
- verify: `verify.verify_run` re-runs the checks the contract states (job completed, all ranks
  trained, validation logged, held-out loss under its bound, no node drained). A failed
  verification goes back to the LLM as new evidence for the next round.
"""
