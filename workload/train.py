#!/usr/bin/env python
"""Tiny MLP training script that honours the monitor's training contract.

Run directory layout (all under --run-dir):
  metrics.jsonl          rank 0 only, one JSON object per logged step
  checkpoints.json       manifest {"checkpoints": [{"step", "path"}, ...]} newest first, last K
  ckpt/ckpt_<step>.pt    checkpoints (temp file + fsync + os.replace)
  logs/<job_id>.rank<r>.log   per-rank log, every line timestamped
  heartbeat/<job_id>.rank<r>.json   per-rank heartbeat {"rank","host","pid","step","time"},
                         rewritten atomically every --heartbeat-every steps (0 = off)

Environment: RESUME_FROM (checkpoint path), BATCH_SIZE (override), SLURM_JOB_ID,
WORLD_SIZE/RANK/LOCAL_RANK (torchrun), PG_TIMEOUT_S (process group timeout, default 600).
Canary runs (mljobwatch.fixflow.canary) also set MLJOBWATCH_MAX_STEPS (caps --steps) and
MLJOBWATCH_RUN_DIR (replaces --run-dir); both are ignored when unset or empty.

Signals: SIGUSR1 and SIGTERM set a flag; the loop finishes the current step, writes a
checkpoint and manifest, logs one line and exits 0. (A hung process never gets there; it
is the scheduler's SIGKILL that ends it.) A requeue is the monitor's job, not this script's.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import signal
import sys
import time
import traceback

import torch
import torch.nn as nn
import torch.nn.functional as F

import faults

IN_DIM, HIDDEN = 16, 64


# --------------------------------------------------------------------------- logging


class RankLog:
    def __init__(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.f = open(path, "a", buffering=1)

    def line(self, msg: str) -> None:
        ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
        out = f"{ts} {msg}\n"
        self.f.write(out)
        sys.stdout.write(out)
        sys.stdout.flush()


class _StderrTee:
    """Send anything written to stderr (tracebacks, library warnings) through the log."""

    def __init__(self, log: RankLog):
        self.log, self.buf = log, ""

    def write(self, s: str) -> int:
        self.buf += s
        while "\n" in self.buf:
            ln, self.buf = self.buf.split("\n", 1)
            self.log.line(ln)
        return len(s)

    def flush(self) -> None:
        pass


# --------------------------------------------------------------------------- files


def _fsync_dir(d: str) -> None:
    fd = os.open(d, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write_bytes(path: str, writer) -> None:
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "wb") as f:
        writer(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    _fsync_dir(os.path.dirname(path))


def read_manifest(path: str) -> list[dict]:
    try:
        with open(path) as f:
            return list(json.load(f)["checkpoints"])
    except (OSError, ValueError, KeyError):
        return []


def save_checkpoint(run_dir: str, step: int, model, opt, keep: int) -> str:
    ckpt_dir = os.path.join(run_dir, "ckpt")
    os.makedirs(ckpt_dir, exist_ok=True)
    path = os.path.abspath(os.path.join(ckpt_dir, f"ckpt_{step:08d}.pt"))
    state = {"step": step, "model": model.state_dict(), "optimizer": opt.state_dict()}
    atomic_write_bytes(path, lambda f: torch.save(state, f))
    manifest = os.path.join(run_dir, "checkpoints.json")
    entries = [e for e in read_manifest(manifest) if e["step"] != step]
    entries = ([{"step": step, "path": path}] + entries)
    entries.sort(key=lambda e: -e["step"])
    kept, dropped = entries[:keep], entries[keep:]
    atomic_write_bytes(manifest, lambda f: f.write(json.dumps({"checkpoints": kept}).encode()))
    for e in dropped:
        try:
            os.unlink(e["path"])
        except OSError:
            pass
    return path


def read_file(path: str, hooks: faults.Hooks) -> bytes:
    import errno

    if hooks.read_error():
        raise OSError(errno.EIO, os.strerror(errno.EIO), path)
    with open(path, "rb") as f:
        return f.read()


def load_checkpoint(path: str, hooks: faults.Hooks) -> dict:
    import io

    data = read_file(path, hooks)
    return torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)


# --------------------------------------------------------------------------- model/data


def make_model() -> nn.Module:
    return nn.Sequential(nn.Linear(IN_DIM, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, 1))


def make_batch(seed: int, step: int, rank: int, batch_size: int, device):
    g = torch.Generator().manual_seed(seed + 1_000_003 * step + 7_919 * rank)
    w = torch.Generator().manual_seed(seed)
    teacher = torch.randn(IN_DIM, 1, generator=w)
    x = torch.randn(batch_size, IN_DIM, generator=g)
    y = x @ teacher + 0.01 * torch.randn(batch_size, 1, generator=g)
    return x.to(device), y.to(device)


def gpu_util():
    if not torch.cuda.is_available():
        return None
    try:
        return torch.cuda.utilization() / 100.0
    except Exception:
        return None


# --------------------------------------------------------------------------- main


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", default="run")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--ckpt-every", type=int, default=50)
    p.add_argument("--keep", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--step-sleep", type=float, default=0.0)
    p.add_argument("--heartbeat-every", type=int, default=None,
                   help="steps between heartbeat files (default: --log-every; 0 = off)")
    a = p.parse_args(argv)
    if a.heartbeat_every is None:
        a.heartbeat_every = a.log_every
    if os.environ.get("MLJOBWATCH_MAX_STEPS"):
        a.steps = min(a.steps, int(os.environ["MLJOBWATCH_MAX_STEPS"]))
    if os.environ.get("MLJOBWATCH_RUN_DIR"):
        a.run_dir = os.environ["MLJOBWATCH_RUN_DIR"]

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    job_id = os.environ.get("SLURM_JOB_ID", "local")
    run_dir = os.path.abspath(a.run_dir)
    os.makedirs(run_dir, exist_ok=True)
    log = RankLog(os.path.join(run_dir, "logs", f"{job_id}.rank{rank}.log"))
    sys.stderr = _StderrTee(log)
    batch_size = int(os.environ.get("BATCH_SIZE") or a.batch_size)

    stop = {"sig": None}

    def on_signal(signum, _frame):
        stop["sig"] = signal.Signals(signum).name

    signal.signal(signal.SIGUSR1, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    try:
        return run(a, log, run_dir, world, rank, local_rank, batch_size, stop)
    except BaseException:
        for ln in traceback.format_exc().rstrip().split("\n"):
            log.line(ln)
        return 1


def run(a, log, run_dir, world, rank, local_rank, batch_size, stop) -> int:
    from datetime import timedelta

    cuda = torch.cuda.is_available()
    device = torch.device("cuda", local_rank) if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(device)
    if world > 1:
        import torch.distributed as dist

        dist.init_process_group(
            backend="nccl" if cuda else "gloo",
            timeout=timedelta(seconds=int(os.environ.get("PG_TIMEOUT_S", "600"))),
        )
    torch.manual_seed(a.seed)
    hooks = faults.Hooks(faults.load_spec(), rank)

    net = make_model().to(device)
    opt = torch.optim.SGD(net.parameters(), lr=a.lr, momentum=0.9)
    model = net
    if world > 1:
        from torch.nn.parallel import DistributedDataParallel as DDP

        model = DDP(net, device_ids=[local_rank] if cuda else None)

    manifest_path = os.path.join(run_dir, "checkpoints.json")
    metrics_path = os.path.join(run_dir, "metrics.jsonl")

    def newest():
        e = read_manifest(manifest_path)
        return e[0]["path"] if e else None

    resume = os.environ.get("RESUME_FROM") or newest()
    start = 0
    if resume:
        log.line(f"loading checkpoint {resume}")
        ck = load_checkpoint(resume, hooks)
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        for g in opt.param_groups:
            g["lr"] = a.lr
        start = int(ck["step"])
    log.line(f"resumed_from_step={start}")

    import socket

    hb_path = os.path.join(run_dir, "heartbeat", f"{os.environ.get('SLURM_JOB_ID', 'local')}.rank{rank}.json")
    host = (os.environ.get("SLURMD_NODENAME") or socket.gethostname()).split(".")[0]

    def heartbeat(step: int) -> None:
        if not a.heartbeat_every:
            return
        rec = {"rank": rank, "host": host, "pid": os.getpid(), "step": step, "time": time.time()}
        os.makedirs(os.path.dirname(hb_path), exist_ok=True)
        tmp = f"{hb_path}.tmp"
        with open(tmp, "w") as f:
            f.write(json.dumps(rec))
        os.replace(tmp, hb_path)

    last_saved = start if resume else -1
    done = start
    heartbeat(done)
    while done < a.steps:
        hooks.step_start(done, opt, newest)
        x, y = make_batch(a.seed, done, rank, batch_size, device)
        x, y = hooks.edit_batch(done, x, y)
        opt.zero_grad(set_to_none=True)
        loss = F.mse_loss(model(x), y)
        loss.backward()
        sq = sum(float(q.grad.float().pow(2).sum()) for q in net.parameters() if q.grad is not None)
        if sq == sq and sq != float("inf"):  # skip the update when gradients are non-finite
            opt.step()
        done += 1
        if a.step_sleep:
            time.sleep(a.step_sleep)
        if a.heartbeat_every and done % a.heartbeat_every == 0:
            heartbeat(done)

        lv = float(loss.detach())
        finite = lv == lv and lv not in (float("inf"), float("-inf"))
        if rank == 0 and (done % a.log_every == 0 or not finite):
            rec = {
                "step": done,
                "loss": lv if finite else None,
                "finite": finite,
                "wall_time": time.time(),
                "gpu_util": gpu_util(),
            }
            with open(metrics_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            log.line(f"step {done} loss {lv:.6f}")

        want_stop = stop["sig"] is not None
        if world > 1 and not hooks.skip_collective(done):
            import torch.distributed as dist

            t = torch.tensor([1 if want_stop else 0], device=device)
            dist.all_reduce(t, op=dist.ReduceOp.MAX)
            want_stop = bool(t.item())

        if rank == 0 and (done % a.ckpt_every == 0 or want_stop or done == a.steps):
            if last_saved != done:
                hooks.before_checkpoint(done)
                save_checkpoint(run_dir, done, net, opt, a.keep)
                last_saved = done
        if want_stop:
            log.line(f"received {stop['sig'] or 'signal'}; checkpoint written at step {done}, exiting")
            return 0
    log.line(f"finished {done} steps")
    return 0


if __name__ == "__main__":
    sys.exit(main())
