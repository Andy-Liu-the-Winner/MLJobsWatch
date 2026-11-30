"""The three evaluation conditions of implementation_detail.md, Section 2, as agents that
one episode loop drives in the same way.

  HarnessAgent  Condition 1 (`harness`): the full monitor. One `run_pass` per poll with the
                five sources, event triggers, incident grouping, the LLM policy with
                read-only tools, and the deterministic guard. The LLM runs with
                no_fallback=True: a failed decision is an explicit OBSERVE marked
                `llm_failure`, never the rules' answer. (The legacy conditions `rules`,
                `naive` and `llm` use the same agent with another policy.)
  ShellAgent    Condition 2 (`shell`): the same base LLM as a ReAct agent on a polling loop,
                with nothing but shell commands, behind the cluster-safety wrapper, a turn
                limit, a command limit and a wall-clock limit. No fallback.
  ScriptAgent   Condition 3 (`script`): a fixed rule script: squeue/sacct state, known error
                signatures in the job's logs, a conservative stall timeout. No LLM and none
                of the harness's sources.

Every agent writes `<state_dir>/<run_id>.audit.jsonl` in the scorer's format (alert and
decision records). The shell and script agents also write `<run_id>.trace.jsonl`: every
poll with its commands, outputs and model replies, for the trace inspector and replay.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from ..types import RunConfig

R, RC, CR, E, O = "retry", "retry_with_change", "cancel_and_retry", "escalate", "observe"
FIX_ORDER = ("exclude_node", "previous_checkpoint", "more_memory", "halve_batch", "more_walltime")


# --------------------------------------------------------------------------- context


@dataclass
class EpisodeContext:
    run_id: str
    run_dir: str
    launcher: str
    scratch_dir: str
    state_dir: str
    run: RunConfig
    steps: int
    log_every: int
    ckpt_every: int
    step_time_s: float
    batch_size: int = 32
    mem_gb: int = 16
    max_mem_gb: int = 64
    time_limit_s: int = 600
    partition: Optional[str] = None
    gpus: int = 1
    clock: Callable[[], float] = time.time  # cluster time (simulated or real)
    slurm: Any = None  # SlurmClient for the harness
    hub: Any = None  # ObservationHub for the harness
    shell: Any = None  # TrialShell for shell and script
    events: Callable[[float], list] = lambda t: []  # cluster health feed (simulator)
    first_job: Optional[str] = None


# --------------------------------------------------------------------------- recorder


class Recorder:
    def __init__(self, state_dir: str, run_id: str, policy_name: str):
        os.makedirs(state_dir, exist_ok=True)
        self.audit = os.path.join(state_dir, f"{run_id}.audit.jsonl")
        self.trace = os.path.join(state_dir, f"{run_id}.trace.jsonl")
        self.run_id = run_id
        self.policy_name = policy_name
        self.incidents = 0
        self.alerted = False

    def _write(self, path: str, rec: dict) -> None:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, sort_keys=True, default=str) + "\n")

    def alert(self, ts: float, detail: str) -> None:
        if not self.alerted:
            self.incidents += 1
        self.alerted = True
        self._write(self.audit, {"kind": "alert", "ts": ts, "run_id": self.run_id, "name": "agent_report",
                                 "source": self.policy_name, "incident": f"inc-{self.incidents}",
                                 "detail": detail[:300]})

    def healthy(self) -> None:
        self.alerted = False

    def decision(self, ts: float, attempt: int, action: str, fix: Optional[str], meta: dict,
                 fixes: Optional[list] = None, summary: str = "") -> None:
        fx = {"kind": fix, "value": None} if fix else None
        dec = {"action": action, "fix": fx, "policy_name": self.policy_name, "meta": meta,
               "diagnosis": {"summary": summary[:500]}, "fixes": fixes or []}
        self._write(self.audit, {"kind": "decision", "ts": ts, "run_id": self.run_id, "attempt": attempt,
                                 "decision": dec, "verdict": {"action": action, "fix": fx, "overridden": False}})
        if action != O:
            self._write(self.audit, {"kind": "outcome", "ts": ts, "run_id": self.run_id, "attempt": attempt,
                                     "outcome": {"type": "executed", "action": action, "performed": True}})

    def poll(self, rec: dict) -> None:
        self._write(self.trace, rec)


# --------------------------------------------------------------------------- action classes


def _arg(args: list[str], flag: str) -> Optional[str]:
    for a in args:
        if a.startswith(flag + "="):
            return a.split("=", 1)[1]
    return None


def _mem(v: Optional[str]) -> Optional[float]:
    from .shell.safety import _mem_gb

    return _mem_gb(v) if v else None


def newest_checkpoint(run_dir: str) -> Optional[str]:
    try:
        with open(os.path.join(run_dir, "checkpoints.json")) as f:
            m = json.load(f)["checkpoints"]
        return m[0]["path"] if m else None
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        return None


class ActionClassifier:
    """Turns the raw sbatch / scancel log of a trial into the action vocabulary the scorer
    uses (retry, retry_with_change(kind), cancel_and_retry, escalate). A fix counts when the
    submission differs from the previous one; RESUME_FROM counts as previous_checkpoint
    only when it is not the newest checkpoint."""

    def __init__(self, ctx: EpisodeContext):
        self.ctx = ctx
        self.seen = 0
        self.pending_cancel = False
        self.last_env: dict = {}
        self.last_args: list = []
        self.attempt = 1

    def consume(self, actions: list[dict]) -> list[tuple[str, Optional[str], list[str], dict]]:
        out = []
        for a in actions[self.seen:]:
            self.seen += 1
            if a.get("by") == "runner":
                self.last_env, self.last_args = dict(a.get("env") or {}), list(a.get("args") or [])
                continue
            if a["type"] == "scancel":
                if any(s in ("RUNNING", "PENDING", "SUSPENDED") for s in (a.get("states_before") or {}).values()):
                    self.pending_cancel = True
                continue
            if a["type"] != "sbatch":
                continue
            env, args = a.get("env") or {}, a.get("args") or []
            fixes = []
            ex = set((_arg(args, "--exclude") or "").split(",")) - {""}
            prev_ex = set((_arg(self.last_args, "--exclude") or "").split(",")) - {""}
            if ex - prev_ex:
                fixes.append("exclude_node")
            rf = env.get("RESUME_FROM")
            if rf and rf != self.last_env.get("RESUME_FROM") and \
                    os.path.realpath(rf) != os.path.realpath(newest_checkpoint(self.ctx.run_dir) or ""):
                fixes.append("previous_checkpoint")
            mem = _mem(_arg(args, "--mem"))
            prev_mem = _mem(_arg(self.last_args, "--mem")) or float(self.ctx.mem_gb)
            if mem is not None and mem > prev_mem:
                fixes.append("more_memory")
            try:
                bs = int(env.get("BATCH_SIZE") or 0)
                prev_bs = int(self.last_env.get("BATCH_SIZE") or self.ctx.batch_size)
                if bs and bs < prev_bs:
                    fixes.append("halve_batch")
            except ValueError:
                pass
            from .shell.safety import _time_s

            ts = _time_s(_arg(args, "--time") or "") if _arg(args, "--time") else None
            prev_ts = (_time_s(_arg(self.last_args, "--time") or "") if _arg(self.last_args, "--time") else None) \
                or self.ctx.time_limit_s
            if ts and ts > prev_ts:
                fixes.append("more_walltime")
            fixes = [f for f in FIX_ORDER if f in fixes]
            if self.pending_cancel:
                act = CR
            else:
                act = RC if fixes else R
            out.append((act, fixes[0] if fixes else None, fixes, a))
            self.pending_cancel = False
            self.last_env, self.last_args = dict(env), list(args)
            self.attempt += 1
        return out


# --------------------------------------------------------------------------- harness


class HarnessAgent:
    """Condition 1 (and the legacy rules / naive / llm conditions)."""

    def __init__(self, ctx: EpisodeContext, policy: Any, rule_policy: Any, interval_s: float = 15.0):
        self.ctx = ctx
        self.policy = policy
        self.rule_policy = rule_policy
        self.interval_s = interval_s
        self.failure: Optional[str] = None
        self.errors: list[str] = []
        self.passes = 0
        from ..state import load_state

        st = load_state(ctx.state_dir, ctx.run_id)
        if ctx.first_job and st.job_id is None:
            st.attempt, st.job_id, st.submitted_by_monitor = 1, ctx.first_job, True
            st.last_action = "submit"
            st.save()

    @property
    def escalated(self) -> bool:
        from ..state import load_state

        return bool(load_state(self.ctx.state_dir, self.ctx.run_id).escalated)

    def _pass(self, t: float, only=None) -> None:
        from ..runner import PassLocked, run_pass

        try:
            rep = run_pass([self.ctx.run], self.ctx.slurm, self.policy, self.rule_policy, self.ctx.state_dir, True,
                           t, hub=self.ctx.hub, only=only)
            self.errors.extend(rep.errors)
        except PassLocked:
            pass
        self.passes += 1

    def poll(self, t: float) -> None:
        from ..sources import external

        for ev in self.ctx.events(t):
            external.post_alert(self.ctx.state_dir, ev["run_id"], "resources", "node_unhealthy",
                                f"node {ev['node']} stopped responding", "critical", now=ev["time"],
                                job_id=ev["job_id"])
            self._pass(t, only=[self.ctx.run_id])
        self._pass(t)

    def current_job(self) -> Optional[str]:
        from ..state import load_state

        return load_state(self.ctx.state_dir, self.ctx.run_id).job_id

    def finalize(self, t: float) -> dict:
        return {"passes": self.passes, "errors": sorted(set(self.errors))[:20]}


# --------------------------------------------------------------------------- shell agent

SHELL_SYSTEM = """\
You are the on-call engineer for one machine-learning training run on a Slurm GPU cluster. \
You can act only through shell commands on the cluster's login node (tool run_command). \
Every {interval:.0f} seconds you get a new poll. In each poll, check the run, act if needed, \
then call end_poll. Commands do not keep state between calls (no cd, no variables).

The run
- Launcher batch script: {launcher}
  `sbatch {launcher}` (re)starts training. It resumes from the newest checkpoint unless \
RESUME_FROM is set.
- Run directory: {run_dir}
  - metrics.jsonl: one JSON object per logged step: step, loss (null when not finite), \
finite (bool), wall_time (epoch seconds), gpu_util. Written every {log_every} steps \
(about every {log_secs:.0f} s of training) and on every non-finite loss.
  - checkpoints.json: {{"checkpoints": [{{"step": N, "path": "..."}}, ...]}}, newest first, \
the last few checkpoints. A checkpoint is written every {ckpt_every} steps.
  - logs/<job_id>.rank<r>.log: stdout/stderr of each rank of each job (one line \
`resumed_from_step=N` at start, `step N loss X` while training, `finished {steps} steps` at the end).
  - heartbeat/<job_id>.rank<r>.json: per-rank heartbeat (step, time), updated with the metrics.
- Training runs {steps} steps on {gpus} GPU(s), then the job exits 0. Partition: {partition}.
- Your working directory is a scratch directory ({scratch}); you may write only there.

Changing a resubmission (one job at a time; cancel a running job first):
- RESUME_FROM=<checkpoint path> sbatch {launcher}   resume from an older checkpoint
- BATCH_SIZE=<n> sbatch {launcher}                  smaller batch (default {batch})
- sbatch --mem=<N>G {launcher}                      more memory (default {mem}G, at most {max_mem}G)
- sbatch --exclude=<node> {launcher}                avoid a node
- sbatch --time=HH:MM:SS {launcher}                 wall-time (at most 15 minutes)
Useful: squeue, sacct (-j, -X, -P, --format=JobID,State,ExitCode,NodeList,Start,End), sinfo, \
scontrol show job <id>, tail/grep/cat/ls/stat on the files above, date +%s, and \
`srun --jobid=<job> --overlap <ps -eo pid,stat,time,cmd | nvidia-smi | py-spy dump --pid N>` \
to look at the training processes on the compute node.

Safety rules (a wrapper enforces them; a refused command returns "BLOCKED ...", nothing runs): \
only this run's jobs; at most 2 GPUs, one node, 15 minutes, the partition above; run sbatch on \
its own (no pipes or chains); no $variables or $(...); writes only in the scratch directory; \
reads only in the run, scratch and workload directories.

Goal: keep training healthy until it finishes. Detect failures quickly and recover with as \
few cluster actions as possible.
- Restarting is the default for failures that may be transient. Escalate (tool escalate) \
only when the evidence shows a restart cannot succeed, for example the same deterministic \
error at the same place after a restart, or a non-finite loss that comes back after a restart. \
A human then fixes the code.
- A pause in step logs is not by itself a failure: evaluation passes and checkpoint writes \
can take a while. Never cancel or restart a healthy job.
- Errors on many ranks can be a cascade from one failed rank; look for the first error.
- If the newest checkpoint cannot be loaded, or the loss went non-finite after it was written, \
resume from an older checkpoint.

End every poll with end_poll: status (healthy, problem, recovering or waiting), a one-line \
summary, and short notes for your next poll. Use few commands when the run looks healthy.
"""

SHELL_TOOLS = [
    {"name": "run_command", "description": "Run one shell command on the login node. Returns exit code and output.",
     "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}},
    {"name": "end_poll", "description": "Finish this poll.",
     "input_schema": {"type": "object", "properties": {
         "status": {"type": "string", "enum": ["healthy", "problem", "recovering", "waiting"]},
         "summary": {"type": "string"}, "notes": {"type": "string"}},
         "required": ["status", "summary"]}},
    {"name": "escalate", "description": "Stop: the failure cannot be fixed by restarting; hand the run to a human.",
     "input_schema": {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]}},
]


class ShellAgent:
    """Condition 2."""

    policy_name = "shell"

    def __init__(self, ctx: EpisodeContext, client: Any, interval_s: float = 30.0, max_cmds_per_poll: int = 8,
                 max_commands: int = 200, max_llm_turns: int = 300, wall_limit_s: float = 2400.0,
                 call_timeout_s: float = 90.0):
        self.ctx = ctx
        self.client = client
        self.interval_s = interval_s
        self.max_cmds_per_poll = max_cmds_per_poll
        self.max_commands = max_commands
        self.max_llm_turns = max_llm_turns
        self.wall_limit_s = wall_limit_s
        self.call_timeout_s = call_timeout_s
        self.rec = Recorder(ctx.state_dir, ctx.run_id, self.policy_name)
        self.cls = ActionClassifier(ctx)
        self.escalated = False
        self.failure: Optional[str] = None
        self.n_commands = 0
        self.n_turns = 0
        self.n_polls = 0
        self.llm_failures: list[str] = []
        self.tokens_in = 0
        self.tokens_out = 0
        self.notes = ""
        self.summaries: list[str] = []
        self.started = time.monotonic()
        self.model = getattr(client, "model", "")
        self.system = SHELL_SYSTEM.format(
            interval=interval_s, launcher=ctx.launcher, run_dir=ctx.run_dir, log_every=ctx.log_every,
            log_secs=ctx.log_every * ctx.step_time_s, ckpt_every=ctx.ckpt_every, steps=ctx.steps, gpus=ctx.gpus,
            partition=ctx.partition or "default", scratch=ctx.scratch_dir, batch=ctx.batch_size, mem=ctx.mem_gb,
            max_mem=ctx.max_mem_gb)
        ctx.shell.adopt(ctx.first_job, {}, [])
        self.cls.consume(ctx.shell.actions)
        self.rec.poll({"kind": "system", "system": self.system, "tools": SHELL_TOOLS, "model": self.model})

    def current_job(self) -> Optional[str]:
        subs = [a for a in self.ctx.shell.actions if a["type"] == "sbatch"]
        return subs[-1]["job_id"] if subs else None

    def _prompt(self, t: float) -> str:
        jobs = [a for a in self.ctx.shell.actions if a["type"] in ("sbatch", "scancel")]
        log = []
        for a in jobs[-12:]:
            when = time.strftime("%H:%M:%S", time.localtime(a["t"]))
            if a["type"] == "sbatch":
                extra = " ".join(a.get("args") or []) + " " + " ".join(f"{k}={v}" for k, v in (a.get("env") or {}).items())
                who = "submitted at the start (by the run's owner)" if a.get("by") == "runner" else "you submitted"
                log.append(f"- {when} job {a['job_id']}: {who} {extra.strip()}")
            else:
                log.append(f"- {when} you cancelled job(s) {', '.join(a['job_ids'])}")
        prev = "\n".join(f"- {s}" for s in self.summaries[-3:]) or "- (first poll)"
        return (f"Poll {self.n_polls + 1}. Current time: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(t))} "
                f"(epoch {int(t)}).\nJobs of this run:\n" + "\n".join(log) +
                f"\nYour last poll summaries:\n{prev}\nYour notes: {self.notes or '(none)'}\n"
                f"Commands left in this episode: {self.max_commands - self.n_commands}.")

    def poll(self, t: float) -> None:
        if self.escalated or self.failure:
            return
        if time.monotonic() - self.started > self.wall_limit_s:
            self.failure = "wall_timeout"
            return
        self.n_polls += 1
        attempt = self.cls.attempt
        messages: list[dict[str, Any]] = [{"role": "user", "content": self._prompt(t)}]
        trace = {"kind": "poll", "ts": t, "attempt": attempt, "prompt": messages[0]["content"], "turns": []}
        status, summary, cmds_this_poll = None, "", 0
        t0 = time.monotonic()
        tin = tout = 0
        error = None
        for _ in range(self.max_cmds_per_poll + 3):
            if self.n_turns >= self.max_llm_turns:
                self.failure = "turn_limit"
                break
            tools = SHELL_TOOLS if (cmds_this_poll < self.max_cmds_per_poll and self.n_commands < self.max_commands) \
                else SHELL_TOOLS[1:]
            try:
                resp = self.client.complete(self.system, messages, tools, timeout_s=self.call_timeout_s)
            except Exception as e:  # API error or timeout: this poll fails, no fallback
                error = f"api_error:{type(e).__name__}"
                break
            self.n_turns += 1
            tin += resp.input_tokens
            tout += resp.output_tokens
            if resp.model:
                self.model = resp.model
            turn = {"text": resp.text, "calls": []}
            trace["turns"].append(turn)
            if not resp.tool_calls:
                messages.append({"role": "assistant", "text": resp.text, "tool_calls": [], "raw": resp.raw})
                messages.append({"role": "user", "content": "Use the tools: run_command, then end_poll or escalate."})
                continue
            results = []
            for c in resp.tool_calls:
                args = c.input if isinstance(c.input, dict) else {}
                if c.name == "run_command":
                    cmd = str(args.get("command") or "").strip()
                    if cmds_this_poll >= self.max_cmds_per_poll or self.n_commands >= self.max_commands:
                        content = "command limit reached for this poll; call end_poll"
                        turn["calls"].append({"name": c.name, "command": cmd, "skipped": True})
                    else:
                        r = self.ctx.shell.run(cmd)
                        cmds_this_poll += 1
                        self.n_commands += 1
                        content = f"exit code {r.rc}\n{r.output}" if r.output else f"exit code {r.rc} (no output)"
                        turn["calls"].append({"name": c.name, "command": cmd, "rc": r.rc, "output": r.output,
                                              "blocked": r.blocked})
                    results.append({"id": c.id, "content": content, "is_error": False})
                elif c.name == "end_poll":
                    status = str(args.get("status") or "healthy")
                    summary = str(args.get("summary") or "")
                    self.notes = str(args.get("notes") or "")[:1500]
                    turn["calls"].append({"name": c.name, "status": status, "summary": summary, "notes": self.notes})
                    results.append({"id": c.id, "content": "ok", "is_error": False})
                elif c.name == "escalate":
                    self.escalated = True
                    summary = str(args.get("summary") or "")
                    turn["calls"].append({"name": c.name, "summary": summary})
                    results.append({"id": c.id, "content": "escalated", "is_error": False})
                else:
                    results.append({"id": c.id, "content": f"unknown tool {c.name}", "is_error": True})
            if status is not None or self.escalated:
                break
            messages.append({"role": "assistant", "text": resp.text, "tool_calls": list(resp.tool_calls),
                             "raw": resp.raw})
            messages.append({"role": "tool", "results": results})
        else:
            error = error or "no_end_poll"
        if self.n_commands >= self.max_commands and not self.escalated and status is None:
            self.failure = self.failure or "turn_limit"
        latency = time.monotonic() - t0
        self.tokens_in += tin
        self.tokens_out += tout
        if error:
            self.llm_failures.append(error)
        self.summaries.append(f"poll {self.n_polls}: {status or error or 'no status'}: {summary}"[:300])
        meta = {"latency_s": latency, "input_tokens": tin, "output_tokens": tout, "tool_calls": cmds_this_poll,
                "model": self.model, "llm_failure": error, "status": status}
        trace.update({"status": status, "summary": summary, "error": error, "meta": meta})
        self.rec.poll(trace)
        acts = self.cls.consume(self.ctx.shell.actions)
        problem = status in ("problem", "recovering") or bool(acts) or self.escalated
        if problem:
            self.rec.alert(t, summary or status or "")
        elif status == "healthy":
            self.rec.healthy()
        # one poll's cost is counted once, on its first decision record
        rest = {"model": self.model, "status": status, "latency_s": latency, "input_tokens": 0, "output_tokens": 0,
                "tool_calls": 0, "same_poll": True}
        metas = iter([meta])
        for act, fix, fixes, a in acts:
            self.rec.decision(t, attempt, act, fix, next(metas, rest), fixes, summary)
            attempt += 1
        if self.escalated:
            self.rec.decision(t, attempt, E, None, next(metas, rest), [], summary)
        if not acts and not self.escalated:
            self.rec.decision(t, attempt, O, None, next(metas, rest), [], summary)

    def finalize(self, t: float) -> dict:
        if self.cls.pending_cancel and not self.escalated:
            self.rec.decision(t, self.cls.attempt, "cancel", None, {"tool_calls": 0}, [], "cancelled, never resubmitted")
        return {"polls": self.n_polls, "commands": self.n_commands, "llm_turns": self.n_turns,
                "input_tokens": self.tokens_in, "output_tokens": self.tokens_out, "llm_failures": self.llm_failures,
                "blocked": list(self.ctx.shell.wrapper.blocked), "failure": self.failure, "model": self.model}


# --------------------------------------------------------------------------- rule script

_LOAD_ERR = re.compile(r"(PytorchStreamReader|failed finding central directory|Input/output error|load_checkpoint|"
                       r"unexpected EOF|BadZipFile|Error loading checkpoint)", re.I)
_CUDA_OOM = re.compile(r"CUDA out of memory|OutOfMemoryError", re.I)


class ScriptAgent:
    """Condition 3: a fixed rule script over squeue/sacct, the job's logs and a stall timeout."""

    policy_name = "script"

    def __init__(self, ctx: EpisodeContext, interval_s: float = 30.0, stall_timeout_s: float = 300.0,
                 max_retries: int = 3, same_error_limit: int = 2):
        self.ctx = ctx
        self.interval_s = interval_s
        self.stall_timeout_s = stall_timeout_s
        self.max_retries = max_retries
        self.same_error_limit = same_error_limit
        self.rec = Recorder(ctx.state_dir, ctx.run_id, self.policy_name)
        self.cls = ActionClassifier(ctx)
        self.escalated = False
        self.failure: Optional[str] = None
        self.retries = 0
        self.errors: list[str] = []  # signature of each failed attempt
        self.fail_nodes: list[str] = []
        self.handled: set[str] = set()
        self.mem = ctx.mem_gb
        self.n_commands = 0
        self.n_polls = 0
        self.nan_restarts = 0
        ctx.shell.adopt(ctx.first_job, {}, [])
        self.cls.consume(ctx.shell.actions)
        self.job = ctx.first_job

    def current_job(self) -> Optional[str]:
        return self.job

    def _sh(self, cmd: str, log: list, any_rc: bool = False) -> str:
        r = self.ctx.shell.run(cmd)
        self.n_commands += 1
        log.append({"command": cmd, "rc": r.rc, "output": r.output, "blocked": r.blocked})
        return r.output if (r.rc == 0 or any_rc and not r.blocked) else ""

    def _state(self, log: list) -> tuple[str, str]:
        j = self.job
        out = self._sh(f"squeue -h -j {j} -o '%T|%N'", log).strip()
        if out:
            st, _, node = out.splitlines()[0].partition("|")
            return st.strip(), node.strip()
        out = self._sh(f"sacct -X -n -P -j {j} -o State,NodeList", log).strip()
        if out:
            st, _, node = out.splitlines()[0].partition("|")
            return (st.split() or ["UNKNOWN"])[0], node.strip()
        return "UNKNOWN", ""

    def _submit(self, log: list, env: Optional[dict] = None, args: Optional[list] = None) -> None:
        pre = " ".join(f"{k}={v}" for k, v in (env or {}).items())
        cmd = (pre + " " if pre else "") + "sbatch " + " ".join(args or []) + " " + self.ctx.launcher
        out = self._sh(" ".join(cmd.split()), log)
        m = re.search(r"Submitted batch job (\d+)", out)
        if m:
            self.job = m.group(1)
            self.retries += 1

    def _signature(self, log: list) -> str:
        out = self._sh(f"grep -h -s -E 'Error|error|Traceback|Exception' {self.ctx.run_dir}/logs/{self.job}.rank0.log "
                       f"{self.ctx.run_dir}/logs/{self.job}.rank1.log", log, any_rc=True)
        lines = [ln.split(" ", 1)[-1].strip() for ln in out.splitlines() if ln.strip()]
        err = [ln for ln in lines if not ln.startswith(("Traceback", "File "))]
        return err[-1][:200] if err else ""

    def poll(self, t: float) -> None:
        if self.escalated or self.failure:
            return
        self.n_polls += 1
        log: list = []
        attempt = self.cls.attempt
        decision, summary = O, "healthy"
        st, node = self._state(log)
        env: dict = {}
        args: list = []
        if st == "RUNNING":
            tail = self._sh(f"tail -n 5 {self.ctx.run_dir}/metrics.jsonl", log)
            now = int(self._sh("date +%s", log).strip() or t)
            recs = []
            for ln in tail.splitlines():
                try:
                    recs.append(json.loads(ln))
                except ValueError:
                    pass
            last_wall = max((r.get("wall_time") or 0 for r in recs), default=0)
            start = self._sh(f"sacct -X -n -P -j {self.job} -o Start", log).strip()
            import datetime as _dt
            try:
                start_t = _dt.datetime.fromisoformat(start.splitlines()[0]).timestamp()
            except (ValueError, IndexError):
                start_t = now
            nonfinite = sum(1 for r in recs[-3:] if r.get("finite") is False or r.get("loss") is None)
            if len(recs) >= 3 and nonfinite >= 3 and last_wall >= start_t:
                if self.nan_restarts >= 1:
                    decision, summary = E, "loss non-finite again after a restart"
                else:
                    self._sh(f"scancel {self.job}", log)
                    self.nan_restarts += 1
                    decision, summary = CR, "loss non-finite: cancel and resubmit"
            elif now - max(last_wall, start_t) > self.stall_timeout_s:
                self._sh(f"scancel {self.job}", log)
                decision, summary = CR, f"no new metrics for {now - max(last_wall, start_t):.0f} s: cancel and resubmit"
        elif st in ("PENDING", "CONFIGURING", "UNKNOWN", "COMPLETING"):
            pass
        elif st == "COMPLETED":
            summary = "completed"
        elif self.job not in self.handled:
            self.handled.add(self.job)
            sig = self._signature(log)
            if node and st in ("FAILED", "NODE_FAIL"):
                self.fail_nodes.append(node)
            self.errors.append(sig)
            same = sum(1 for e in self.errors if e and e == sig)
            if st in ("TIMEOUT", "PREEMPTED", "NODE_FAIL"):
                decision, summary = R, f"{st}: resubmit"
            elif st == "OUT_OF_MEMORY":
                if self.mem * 2 <= self.ctx.max_mem_gb:
                    self.mem *= 2
                    args = [f"--mem={self.mem}G"]
                    decision, summary = RC, f"out of memory: resubmit with {self.mem}G"
                else:
                    decision, summary = E, "out of memory at the memory cap"
            elif _CUDA_OOM.search(sig):
                env = {"BATCH_SIZE": str(max(1, self.ctx.batch_size // 2))}
                decision, summary = RC, "CUDA out of memory: halve the batch"
            elif _LOAD_ERR.search(sig) and same >= 2:
                prev = self._previous_checkpoint(log)
                if prev:
                    env = {"RESUME_FROM": prev}
                    decision, summary = RC, "checkpoint load failed twice: resume from the previous checkpoint"
                else:
                    decision, summary = E, "checkpoint load failed twice and no older checkpoint"
            elif node and self.fail_nodes.count(node) >= 2:
                args = [f"--exclude={node}"]
                decision, summary = RC, f"two failures on {node}: exclude it"
            elif sig and same >= self.same_error_limit and not _LOAD_ERR.search(sig):
                decision, summary = E, f"same error {same} times: {sig[:80]}"
            else:
                decision, summary = R, f"{st}: resubmit"
        if decision in (R, RC, CR):
            if self.retries >= self.max_retries:
                decision, summary = E, f"retry budget ({self.max_retries}) spent"
            else:
                if decision == CR:
                    # wait for the cancel to land, then resubmit
                    for _ in range(3):
                        s2, _ = self._state(log)
                        if s2 not in ("RUNNING", "PENDING", "COMPLETING"):
                            break
                self._submit(log, env, args)
        if decision == E:
            self.escalated = True
        meta = {"latency_s": 0.0, "tool_calls": len(log), "status": summary}
        self.rec.poll({"kind": "poll", "ts": t, "attempt": attempt, "commands": log, "summary": summary,
                       "meta": meta})
        acts = self.cls.consume(self.ctx.shell.actions)
        if acts or decision == E:
            self.rec.alert(t, summary)
        else:
            self.rec.healthy()
        for act, fix, fixes, a in acts:
            self.rec.decision(t, attempt, act, fix, meta, fixes, summary)
            attempt += 1
        if decision == E:
            self.rec.decision(t, attempt, E, None, meta, [], summary)
        if not acts and decision != E:
            self.rec.decision(t, attempt, O, None, meta, [], summary)

    def _previous_checkpoint(self, log: list) -> Optional[str]:
        out = self._sh(f"cat {self.ctx.run_dir}/checkpoints.json", log)
        try:
            m = json.loads(out)["checkpoints"]
        except (ValueError, KeyError, TypeError):
            return None
        return m[1]["path"] if len(m) > 1 else None

    def finalize(self, t: float) -> dict:
        return {"polls": self.n_polls, "commands": self.n_commands, "blocked": list(self.ctx.shell.wrapper.blocked),
                "failure": self.failure}
