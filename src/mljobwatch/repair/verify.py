"""Act and verify for repair mode: resubmit the job from the edited repository, watch it, and
check the result against the job's contract.

The checks follow what the contract says the grader enforces, measured on the live cluster:

  job ended       every job `submit.sh` created reached COMPLETED with exit 0:0
  all ranks       every rank logged a finite loss (world size from the contract)
  steps           the job's last logged step reached the configured `steps`
  validation      rank 0 logged val_loss at least every `eval_every` (<= 100) steps
  export + loss   `ocb score` (held-out loss, as the grader computes it) <= the contract bound
  nodes           no node is down or drained afterwards
  speed           wall time within 2x of the time the task states ("about a minute")

The watcher also stops early: a running job whose step does not move for `stall_s` gets a
stack dump (`ocb dump`) and is cancelled; a job pending for a reason that waiting will not
clear is cancelled. With `fail_fast`, it also stops a job as soon as it is clearly broken: a
rank printed a Python traceback and training has not moved for `crash_grace_s` since (other
ranks usually hang in a collective after one dies), or the loss was non-finite in at least
`nonfinite_min` records. Either way the evidence goes back to the LLM.
"""

from __future__ import annotations

import json
import re
import shlex
import time
from dataclasses import dataclass, field
from typing import Optional

from .contract import Contract
from .executor import Executor

POLL_S = 5
WAITING_REASONS = ("Priority", "Resources", "None", "BeginTime", "Dependency", "")

# Summarise per-rank metrics on the workstation: last step, finite-loss records, val records.
_METRICS_PY = r"""
import glob, json, math, os, sys
d = sys.argv[1]
out = {}
for p in sorted(glob.glob(os.path.join(d, 'rank*.jsonl'))):
    r = os.path.basename(p)[4:-6]
    last = None; finite = 0; vals = []
    for line in open(p, errors='replace'):
        try:
            x = json.loads(line)
        except Exception:
            continue
        s = x.get('step')
        if isinstance(s, (int, float)):
            last = s if last is None else max(last, s)
        l = x.get('loss')
        if isinstance(l, (int, float)) and math.isfinite(l):
            finite += 1
        if 'val_loss' in x and isinstance(s, (int, float)):
            vals.append(s)
    out[r] = {'last_step': last, 'finite': finite, 'val_steps': vals}
print(json.dumps(out))
"""


@dataclass
class Check:
    name: str
    ok: bool
    detail: str = ""


@dataclass
class VerifyResult:
    ok: bool
    checks: list[Check] = field(default_factory=list)
    job_ids: list[str] = field(default_factory=list)
    elapsed_s: Optional[float] = None
    evidence: str = ""  # outputs to show the LLM when verification fails

    def summary(self) -> str:
        return "\n".join(f"[{'PASS' if c.ok else 'FAIL'}] {c.name}: {c.detail}" for c in self.checks)


def expected_runtime_s(instruction: str) -> Optional[float]:
    m = re.search(r"finish in about (a|an|one|two|three|\d+(?:\.\d+)?)\s*(minute|minutes|seconds?)", instruction)
    if not m:
        return None
    words = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3}
    n = words.get(m.group(1), None)
    n = float(m.group(1)) if n is None else float(n)
    return n * (60 if m.group(2).startswith("minute") else 1)


def _yaml_int(text: str, key: str) -> Optional[int]:
    m = re.search(rf"^{key}:\s*(\d+)", text, re.M)
    return int(m.group(1)) if m else None


async def _job_states(ex: Executor, ids: list[str]) -> dict[str, tuple[str, str]]:
    """job id -> (state, pending reason) for jobs squeue still shows."""
    code, out = await ex.run(f"squeue -h -j {','.join(ids)} -o '%i|%T|%r' 2>/dev/null", 20)
    states: dict[str, tuple[str, str]] = {}
    for line in out.splitlines():
        parts = line.strip().split("|")
        if len(parts) == 3 and parts[0].isdigit():
            states[parts[0]] = (parts[1], parts[2])
    return states


async def job_finals(ex: Executor, ids: list[str]) -> dict[str, tuple[str, str]]:
    """job id -> (state, exit code), from `scontrol show job`, else sacct."""
    out: dict[str, tuple[str, str]] = {}
    for j in ids:
        code, text = await ex.run(f"scontrol show job -o {j} 2>/dev/null", 20)
        m, e = re.search(r"JobState=(\S+)", text), re.search(r"ExitCode=(\S+)", text)
        if m:
            out[j] = (m.group(1), e.group(1) if e else "?")
    missing = [j for j in ids if j not in out]
    if missing:
        code, text = await ex.run(f"sacct -X -n -P -j {','.join(missing)} -o JobID,State,ExitCode 2>/dev/null", 20)
        for line in text.splitlines():
            p = line.strip().split("|")
            if len(p) >= 3 and p[0] in missing:
                out[p[0]] = (p[1].split()[0], p[2])
    return out


async def _last_step(ex: Executor, jid: str) -> Optional[int]:
    code, out = await ex.run(
        f"tail -q -n 1 /shared/metrics/{jid}/rank*.jsonl 2>/dev/null | grep -o '\"step\": *[0-9]*' | "
        "grep -o '[0-9]*$' | sort -n | head -1", 15)
    out = out.strip()
    return int(out) if out.isdigit() else None


async def _broken(ex: Executor, running: list[str], nonfinite_min: int = 3) -> Optional[tuple[str, str]]:
    """("nonfinite", detail) or ("traceback", job id) for the first clearly broken running job."""
    for j in running:
        code, out = await ex.run(
            f"cat /shared/metrics/{j}/rank*.jsonl 2>/dev/null | grep -cE '\"loss\": *(NaN|-?Infinity)'", 15)
        n = out.strip()
        if n.isdigit() and int(n) >= nonfinite_min:
            return "nonfinite", f"job {j} logged a non-finite loss in {n} records"
        code, out = await ex.run(f"ocb logs {j} 2>&1 | grep -c '^Traceback'", 30)
        n = out.strip()
        if n.isdigit() and int(n) > 0:
            return "traceback", j
    return None


async def run_and_verify(
    ex: Executor,
    contract: Contract,
    job: str,
    instruction: str,
    cluster_changed: bool,
    time_budget_s: float,
    stall_s: float = 90,
    fail_fast: bool = True,
    crash_grace_s: float = 20,
    nonfinite_min: int = 3,
    repo_root: str = "/ops",
) -> VerifyResult:
    res = VerifyResult(ok=False)
    ev: list[str] = []

    async def log(title: str, cmd: str, timeout_s: int = 60, limit: int = 3500) -> tuple[int, str]:
        code, out = await ex.run(cmd, timeout_s)
        ev.append(f"$ {title}  [exit {code}]\n{out.strip()[-limit:]}")
        return code, out

    # The team's own earlier jobs (svc-train) would hold the nodes; other users' jobs stay.
    await log("cancel svc-train's jobs", "scancel -u svc-train 2>&1; sleep 3; squeue -h -u svc-train -o '%i %T'")
    if cluster_changed:
        code, out = await log("ocb cluster apply", "ocb cluster apply 2>&1", 120)
        res.checks.append(Check("cluster config applied", code == 0, out.strip()[-300:]))
        if code != 0:
            res.evidence = "\n\n".join(ev)
            return res
    code, now_s = await ex.run("date +%s", 10)
    wall_submit = int(now_s.strip()) if now_s.strip().isdigit() else None
    t_submit = time.monotonic()
    code, out = await log(f"ocb submit {job}", f"ocb submit {job} 2>&1", 60)
    ids = re.findall(r"Submitted batch job (\d+)", out)
    m = re.search(r"submitted job ids:\s*([\d ]+)", out)
    if m:
        ids = list(dict.fromkeys(ids + m.group(1).split()))
    res.job_ids = ids
    if code != 0 or not ids:
        res.checks.append(Check("job submitted", False, out.strip()[-400:]))
        res.evidence = "\n\n".join(ev)
        return res
    res.checks.append(Check("job submitted", True, ", ".join(ids)))
    main_id = ids[-1]

    # Watch until every job leaves the queue, the job stalls, or the time budget ends.
    deadline = t_submit + max(60.0, time_budget_s)
    last_step, last_move = None, time.monotonic()
    pending_since: Optional[float] = None
    crash_seen: Optional[float] = None
    stopped = ""
    while True:
        states = await _job_states(ex, ids)
        if not states:
            break
        now = time.monotonic()
        if now > deadline:
            stopped = f"still {sorted({s for s, _ in states.values()})} after {now - t_submit:.0f}s (time budget)"
            break
        running = [j for j, (s, _) in states.items() if s == "RUNNING"]
        pending = [(j, r) for j, (s, r) in states.items() if s == "PENDING"]
        if running:
            pending_since = None
            step = await _last_step(ex, running[-1])
            if step != last_step:
                last_step, last_move = step, now
            broken = await _broken(ex, running, nonfinite_min) if fail_fast else None
            if broken and broken[0] == "nonfinite":
                stopped = f"stopped early: {broken[1]}"
                break
            if broken and broken[0] == "traceback":
                crash_seen = crash_seen or now
                if now - max(crash_seen, last_move) > crash_grace_s:
                    await log(f"traceback in job {broken[1]}",
                              f"ocb logs {broken[1]} 2>&1 | grep -n -B2 -A20 '^Traceback' | head -60", 60, 4000)
                    stopped = (f"stopped early: job {broken[1]} printed a traceback and training has not moved "
                               f"for {crash_grace_s:.0f}s (last step {last_step})")
                    break
            if step == last_step and now - last_move > stall_s:
                await log(f"ocb dump {running[-1]} (no progress for {stall_s:.0f}s)", f"ocb dump {running[-1]}",
                          120, 6000)
                stopped = f"job {running[-1]} made no progress for {stall_s:.0f}s (last step {last_step})"
                break
        elif pending:
            pending_since = pending_since or now
            blocked = [(j, r) for j, r in pending if not any(r.startswith(w) for w in WAITING_REASONS if w)]
            if blocked and now - pending_since > 45:
                stopped = f"pending for a reason waiting will not clear: {blocked}"
                break
            if now - pending_since > 150:
                stopped = f"pending for {now - pending_since:.0f}s: {pending}"
                break
        await ex.run(f"sleep {POLL_S}", POLL_S + 10)
    res.elapsed_s = time.monotonic() - t_submit
    if stopped:
        await log("squeue (svc-train)", "squeue -u svc-train -o '%i %j %T %M %R'")
        await log("scancel the stopped job", "scancel -u svc-train 2>&1; true")
        res.checks.append(Check("job ended", False, stopped))

    # Final state: the controller keeps finished jobs for MinJobAge (scontrol); sacct only when a
    # database is configured (BrokenML clusters have none).
    finals = await job_finals(ex, ids)
    ev.append("$ final job states\n" + json.dumps(finals))
    if not stopped:
        bad = {j: f for j, f in finals.items() if f[0] != "COMPLETED" or f[1] != "0:0"}
        res.checks.append(Check("job ended", bool(finals) and len(finals) == len(ids) and not bad,
                                "all COMPLETED 0:0" if finals and not bad else f"{bad or finals or 'state unknown'}"))
    await log(f"ocb logs {main_id}", f"ocb logs {main_id}", 60, 5000)

    job_yaml = shlex.quote(f"{repo_root.rstrip('/')}/jobs/{job}/train.yaml")
    code, cfg = await ex.run(f"cat {job_yaml} 2>/dev/null", 15)
    steps = _yaml_int(cfg, "steps")
    eval_every = _yaml_int(cfg, "eval_every")
    code, mout = await ex.run(f"python3 -c {shlex.quote(_METRICS_PY)} /shared/metrics/{main_id}", 30)
    try:
        per_rank = json.loads(mout.strip().splitlines()[-1]) if mout.strip() else {}
    except (ValueError, IndexError):
        per_rank = {}
    ev.append(f"$ per-rank metrics summary for job {main_id}\n{json.dumps(per_rank)[:2000]}")
    world = contract.world_size or 4
    trained = [r for r, v in per_rank.items() if v.get("finite", 0) > 0]
    res.checks.append(Check("all ranks trained", len(trained) >= world,
                            f"{len(trained)}/{world} ranks logged a finite loss"))
    if steps:
        last = max((v.get("last_step") or 0 for v in per_rank.values()), default=0)
        res.checks.append(Check("all steps", last >= steps - 1, f"last logged step {last} of {steps}"))
    vals = sorted((per_rank.get("0") or {}).get("val_steps") or [])
    every = min(eval_every or 100, 100)
    gaps_ok = bool(vals) and all(b - a <= every for a, b in zip([0] + vals, vals))
    res.checks.append(Check("validation logged", gaps_ok, f"rank 0 val_loss at steps {vals[:12]}"))

    export = re.search(r"^export:\s*(\S+)", cfg, re.M)
    if export and wall_submit:
        code, mt = await ex.run(f"stat -c %Y {shlex.quote(export.group(1))} 2>/dev/null", 10)
        fresh = mt.strip().isdigit() and int(mt.strip()) >= wall_submit
        res.checks.append(Check("model exported by this run", bool(fresh),
                                export.group(1) + (" written after the resubmit" if fresh else " missing or stale")))
    code, sout = await log(f"ocb score {job}", f"ocb score {job} 2>&1", 180, 1500)
    nums = [float(x) for x in re.findall(r"(\d+\.\d+)", sout)]
    loss = nums[0] if nums and code == 0 else None
    bound = contract.heldout_loss_max
    if loss is None:
        res.checks.append(Check("held-out loss", False, f"ocb score failed: {sout.strip()[-300:]}"))
    else:
        res.checks.append(Check("held-out loss", bound is None or loss <= bound, f"{loss} (max {bound})"))

    code, nodes = await log("sinfo -N", "sinfo -h -N -o '%N %T %E'")
    sick = [ln for ln in nodes.splitlines() if re.search(r"drain|down|fail", ln, re.I)]
    res.checks.append(Check("no node drained", not sick, "; ".join(sick) or "all nodes in service"))

    expect = expected_runtime_s(instruction)
    if expect and not stopped:
        elapsed = res.elapsed_s or 0
        res.checks.append(Check("speed", elapsed <= 2 * expect + 30,
                                f"{elapsed:.0f}s from submit to end (task says about {expect:.0f}s)"))
    res.ok = all(c.ok for c in res.checks)
    res.evidence = "\n\n".join(ev)
    return res
