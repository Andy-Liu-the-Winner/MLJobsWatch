# Test workload

Tiny MLP trainer (`train.py`) that honours the monitor's training contract, plus fault
injection (`faults.py`), a launcher (`train.sbatch`), and `run.yaml.example`.

- Run dir: `metrics.jsonl`, `checkpoints.json` (newest first, last K), `ckpt/`, `logs/<job_id>.rank<r>.log`,
  `heartbeat/<job_id>.rank<r>.json` (`--heartbeat-every`, default `--log-every`; 0 = off).
- Env: `RESUME_FROM`, `BATCH_SIZE`, `SLURM_JOB_ID`, `PG_TIMEOUT_S`, `MLJW_FAULT_FILE`.
- SIGUSR1/SIGTERM: finish the step, checkpoint + manifest, one log line, exit 0.
- Non-finite loss is always logged (even off the `--log-every` grid) and the update is skipped.
- Faults: JSON file outside the run dir, `{"kind","step","rank","once","marker_dir","nodes","pause_s"}`.
  The first time a fault fires, its time goes to `<marker_dir>/injected_at` (scorer only).
  Kinds: crash, exception, corrupt_checkpoint, transient_load_error, hang, nan_persistent,
  nan_once, ddp_worker_loss, ddp_collective_mismatch, bad_node, and the negative controls
  eval_pause and slow_checkpoint (pause for `pause_s`). `step` = completed steps when
  it fires. Injection never logs its own name; the exception kind yields a shape-mismatch error.
  transient_load_error kills the process at `step`, then the first checkpoint read on restart
  fails once with an I/O error.
- PyTorch on Delta: `module load pytorch-conda/2.12`
  (`/sw/rh9.4/user/python/conda-env/pytorch-2.12.1-cu130/bin/python`, torch 2.12.1).
- Tests: `.venv/bin/python -m pytest tests/workload` (spawns train.py with the torch interpreter:
  `$MLJW_TORCH_PYTHON`, else current python, else the Delta path; skips if none has torch).
