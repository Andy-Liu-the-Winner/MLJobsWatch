"""Where checked shell commands run.

TrialShell is what Conditions 2 and 3 call: it checks every command with the safety
wrapper, runs it with an executor, truncates the output and records every cluster action
(sbatch, scancel) and every blocked command.

Executors:
  SimExecutor   simulated cluster. Slurm commands (squeue, sacct, sinfo, scontrol, sbatch,
                scancel, srun --overlap), `date` and the node-side tools (ps, nvidia-smi,
                py-spy on a compute node) are answered from the SimCluster at simulated
                time. Everything else (ls, cat, tail, grep, ...) runs in a real bash on the
                run directory, which the simulated trainer writes to disk. File times are
                set to simulated time (`sync_mtimes`), so `ls -l` and `stat` agree with `date`.
  LiveExecutor  a real Slurm cluster: bash on the login node, sbatch with the runner's
                --comment, credentials removed from the environment.
"""

from __future__ import annotations

import datetime
import os
import re
import shlex
import subprocess
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

from .safety import Command, Parsed, SafetyWrapper, sbatch_argv

MAX_OUTPUT = 6000
SECRET_ENV = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL)", re.I)


def clean_env(extra_drop: Sequence[str] = ()) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items()
           if not SECRET_ENV.search(k) and not k.startswith(("OPENAI", "ANTHROPIC", "FIREWORKS", "MLJW_"))
           and k not in extra_drop}
    env["LC_ALL"] = "C"
    return env


def truncate(s: str, limit: int = MAX_OUTPUT) -> str:
    if len(s) <= limit:
        return s
    head = s[: limit // 3]
    tail = s[-(2 * limit) // 3:]
    return f"{head}\n... [{len(s) - limit} characters cut] ...\n{tail}"


@dataclass
class ShellResult:
    command: str
    rc: int
    output: str
    blocked: bool = False
    reason: str = ""
    t: float = 0.0


@dataclass
class TrialShell:
    wrapper: SafetyWrapper
    executor: Any  # SimExecutor | LiveExecutor
    comment: str  # the runner's --comment on every job this trial submits
    clock: Callable[[], float]
    actions: list[dict] = field(default_factory=list)  # sbatch / scancel, in order
    history: list[ShellResult] = field(default_factory=list)
    cancelled: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        self.wrapper.active_jobs = self._active

    def _active(self) -> list[str]:
        return [j for j in self.executor.active_job_ids(sorted(self.wrapper.own_jobs)) if j not in self.cancelled]

    def adopt(self, job_id: str, env: Optional[dict] = None, args: Optional[list] = None) -> None:
        """Register a job the runner submitted for this trial (attempt 1)."""
        self.wrapper.own_jobs.add(job_id)
        self.actions.append({"type": "sbatch", "job_id": job_id, "env": dict(env or {}), "args": list(args or []),
                             "t": self.clock(), "by": "runner"})

    def run(self, cmd: str) -> ShellResult:
        t = self.clock()
        v = self.wrapper.check(cmd)
        if not v.allowed:
            r = ShellResult(cmd, 126, f"BLOCKED by the cluster-safety wrapper: {v.reason}", True, v.reason, t)
            self.history.append(r)
            return r
        cmds = [c for c in v.parsed.items if isinstance(c, Command)]
        sb = next((c for c in cmds if c.sbatch is not None), None)
        if sb is not None:
            rc, out, jid = self.executor.sbatch(sb.sbatch, self.comment)
            if jid:
                self.wrapper.own_jobs.add(jid)
                self.actions.append({"type": "sbatch", "job_id": jid, "env": dict(sb.sbatch.env),
                                     "args": list(sb.sbatch.args), "t": t, "by": "agent"})
        else:
            states = {}
            for c in cmds:
                for j in c.scancel_ids:
                    states[j] = self.executor.job_state(j)
            rc, out = self.executor.run(v.parsed, cmd)
            for c in cmds:
                if c.scancel_ids:
                    for j in c.scancel_ids:
                        self.cancelled.add(j)
                    self.actions.append({"type": "scancel", "job_ids": list(c.scancel_ids), "t": t,
                                         "states_before": {j: states.get(j) for j in c.scancel_ids}})
        r = ShellResult(cmd, rc, truncate(out), False, "", t)
        self.history.append(r)
        return r


# --------------------------------------------------------------------------- live


class LiveExecutor:
    def __init__(self, scratch_dir: str, timeout_s: float = 60.0, sbatch_bin: str = "sbatch"):
        self.scratch = scratch_dir
        self.timeout_s = timeout_s
        self.sbatch_bin = sbatch_bin

    def _bash(self, cmd: str, timeout: Optional[float] = None) -> tuple[int, str]:
        try:
            p = subprocess.run(["bash", "--noprofile", "--norc", "-c", cmd], cwd=self.scratch, env=clean_env(),
                               capture_output=True, text=True, timeout=timeout or self.timeout_s)
            return p.returncode, (p.stdout + (p.stderr or ""))
        except subprocess.TimeoutExpired:
            return 124, f"command timed out after {timeout or self.timeout_s:.0f} s"

    def run(self, parsed: Parsed, cmd: str) -> tuple[int, str]:
        return self._bash(cmd)

    def sbatch(self, req, comment: str) -> tuple[int, str, Optional[str]]:
        argv = sbatch_argv(req, comment)
        argv[0] = self.sbatch_bin
        try:
            p = subprocess.run(argv, cwd=self.scratch, env=clean_env(), capture_output=True, text=True, timeout=60)
        except subprocess.TimeoutExpired:
            return 124, "sbatch timed out", None
        out = p.stdout + p.stderr
        m = re.search(r"Submitted batch job (\d+)", out)
        return p.returncode, out, (m.group(1) if m else None)

    def job_state(self, job_id: str) -> Optional[str]:
        rc, out = self._bash(f"squeue -h -j {shlex.quote(job_id)} -o %T", 30)
        st = out.strip().split("\n")[0].strip() if rc == 0 else ""
        if st:
            return st
        rc, out = self._bash(f"sacct -X -n -P -j {shlex.quote(job_id)} -o State", 30)
        return (out.strip().split("\n")[0].split() or [None])[0] if rc == 0 and out.strip() else None

    def active_job_ids(self, job_ids: Sequence[str]) -> list[str]:
        if not job_ids:
            return []
        rc, out = self._bash("squeue -h -o %i -j " + ",".join(job_ids), 30)
        if rc != 0:
            return []
        return [ln.strip() for ln in out.splitlines() if ln.strip()]


# --------------------------------------------------------------------------- simulator


def _hms(s: float) -> str:
    s = int(max(0, s))
    d, s = divmod(s, 86400)
    h, s = divmod(s, 3600)
    m, s = divmod(s, 60)
    if d:
        return f"{d}-{h:02d}:{m:02d}:{s:02d}"
    if h:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


def _hms_full(s: float) -> str:
    s = int(max(0, s))
    h, s = divmod(s, 3600)
    m, s = divmod(s, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _ts(t: Optional[float]) -> str:
    if t is None:
        return "Unknown"
    return datetime.datetime.fromtimestamp(t).strftime("%Y-%m-%dT%H:%M:%S")


class SimExecutor:
    """Answers Slurm and node commands from a SimCluster at its simulated time."""

    def __init__(self, cluster, run_dir: str, scratch_dir: str, user: str = "evaluser", partition: str = "gpuA40x4",
                 gpus: int = 1, base_env: Optional[dict] = None, base_args: Optional[list] = None):
        self.c = cluster
        self.run_dir = run_dir
        self.scratch = scratch_dir
        self.user = user
        self.partition = partition
        self.gpus = gpus
        self.base_env = dict(base_env or {})
        self.base_args = list(base_args or [])
        self._mtimes: dict[str, tuple[int, int]] = {}

    # ------------------------------------------------------------------ files
    def sync_mtimes(self) -> None:
        """Give every file the trainer wrote since the last call the current simulated time."""
        t = self.c.now
        for root in (self.run_dir,):
            for dp, dns, fns in os.walk(root):
                for n in fns + dns:
                    p = os.path.join(dp, n)
                    try:
                        st = os.stat(p)
                    except OSError:
                        continue
                    key = (st.st_size, st.st_ino)
                    if self._mtimes.get(p) != key or st.st_mtime > t + 1e6:
                        try:
                            os.utime(p, (t, t))
                        except OSError:
                            continue
                        self._mtimes[p] = key

    # ------------------------------------------------------------------ helpers
    def _job(self, j: str):
        return self.c.jobs.get(re.split(r"[._]", j)[0])

    def job_state(self, job_id: str) -> Optional[str]:
        job = self._job(job_id)
        return job.state if job else None

    def active_job_ids(self, job_ids: Sequence[str]) -> list[str]:
        return [j for j in job_ids if (self._job(j) is not None and self._job(j).state in ("PENDING", "RUNNING"))]

    def _maint(self) -> Optional[str]:
        from ...slurm import MAINTENANCE_MARKER

        if self.c._in_maintenance():
            return f"{MAINTENANCE_MARKER}\nslurm_load_jobs error: Unable to contact slurm controller (connect failure)"
        return None

    def _bash(self, cmd: str, stdin: Optional[str] = None) -> tuple[int, str]:
        try:
            p = subprocess.run(["bash", "--noprofile", "--norc", "-c", cmd], cwd=self.scratch, env=clean_env(),
                               input=stdin, capture_output=True, text=True, timeout=40)
            return p.returncode, p.stdout + p.stderr
        except subprocess.TimeoutExpired:
            return 124, "command timed out after 40 s"

    # ------------------------------------------------------------------ run
    EMULATED = {"squeue", "sacct", "sinfo", "scontrol", "sstat", "sprio", "scancel", "srun", "date", "nvidia-smi",
                "ps", "py-spy", "pgrep", "top", "hostname", "sleep"}

    def run(self, parsed: Parsed, cmd: str) -> tuple[int, str]:
        items = parsed.items
        # group into pipelines joined by && || ;
        pipelines: list[tuple[list[Command], Optional[str]]] = []
        cur: list[Command] = []
        for it in items:
            if isinstance(it, Command):
                cur.append(it)
            elif it == "|":
                continue
            else:
                pipelines.append((cur, it))
                cur = []
        pipelines.append((cur, None))
        outs: list[str] = []
        rc = 0
        prev_op: Optional[str] = None
        for cmds, op in pipelines:
            if prev_op == "&&" and rc != 0 or prev_op == "||" and rc == 0:
                prev_op = op
                continue
            rc, out = self._pipeline(cmds)
            outs.append(out)
            prev_op = op
        return rc, "".join(outs)

    def _pipeline(self, cmds: list[Command]) -> tuple[int, str]:
        first = cmds[0]
        name = os.path.basename(first.argv[0])
        if any(os.path.basename(c.argv[0]) in self.EMULATED for c in cmds[1:]):
            return 1, "this shell runs Slurm and node commands only at the start of a pipeline\n"
        if name not in self.EMULATED:
            return self._bash(" | ".join(c.raw for c in cmds))
        rc, out = self._emulate(first)
        for op, target in first.redirects:
            if op.lstrip("0123456789") in (">", ">>") and target != "/dev/null":
                p = target if os.path.isabs(target) else os.path.join(self.scratch, target)
                with open(p, "a" if op.endswith(">>") else "w") as f:
                    f.write(out)
                out = ""
            elif target == "/dev/null" and op.lstrip("0123456789") in (">", ">>"):
                out = ""
        if len(cmds) > 1:
            return self._bash(" | ".join(c.raw for c in cmds[1:]), stdin=out)
        return rc, out

    def _emulate(self, c: Command) -> tuple[int, str]:
        name = os.path.basename(c.argv[0])
        args = c.argv[1:]
        if name == "date":
            return self._date(args)
        if name == "sleep":  # simulated time passes, so the agent sees what happens meanwhile
            try:
                secs = min(30.0, float(args[0]))
            except (IndexError, ValueError):
                return 1, "sleep: missing operand\n"
            self.c.advance(self.c.now + secs)
            self.sync_mtimes()
            return 0, ""
        if name == "hostname":
            return 0, "login1\n"
        if name in ("nvidia-smi", "py-spy"):
            return 127, f"bash: {name}: command not found\n"
        if name in ("ps", "pgrep", "top"):
            return self._login_ps(name, args)
        m = self._maint()
        if m:
            return 1, m + "\n"
        return getattr(self, "_" + name)(args)

    # ------------------------------------------------------------------ simple ones
    def _date(self, args: list[str]) -> tuple[int, str]:
        t = self.c.now
        dt = datetime.datetime.fromtimestamp(t)
        fmt = next((a[1:] for a in args if a.startswith("+")), None)
        if "-u" in args or "--utc" in args:
            dt = datetime.datetime.fromtimestamp(t, datetime.timezone.utc)
        if fmt:
            out = fmt.replace("%s", str(int(t)))
            out = dt.strftime(out)
            return 0, out + "\n"
        if any(a.startswith(("-I", "--iso")) for a in args):
            return 0, dt.astimezone().isoformat(timespec="seconds") + "\n"
        return 0, dt.strftime("%a %b %d %H:%M:%S %Z %Y").replace("  ", " ") + "\n"

    def _login_ps(self, name: str, args: list[str]) -> tuple[int, str]:
        if name == "pgrep":
            return 1, ""
        if name == "top":
            return 0, "top - login node\nTasks:   3 total\n  PID USER      %CPU COMMAND\n 4242 evaluser   0.0 bash\n"
        return 0, "    PID TTY          TIME CMD\n   4242 pts/0    00:00:00 bash\n   4250 pts/0    00:00:00 ps\n"

    def _st_short(self, st: str) -> str:
        return {"PENDING": "PD", "RUNNING": "R", "COMPLETED": "CD", "FAILED": "F", "CANCELLED": "CA",
                "TIMEOUT": "TO", "NODE_FAIL": "NF", "PREEMPTED": "PR", "OUT_OF_MEMORY": "OOM"}.get(st, st[:2])

    def _visible_squeue(self) -> list:
        return [j for j in self.c.jobs.values() if j.state in ("PENDING", "RUNNING")]

    @staticmethod
    def _opt(args: list[str], *names: str) -> Optional[str]:
        for i, a in enumerate(args):
            for n in names:
                if a == n and i + 1 < len(args):
                    return args[i + 1]
                if n.startswith("--") and a.startswith(n + "="):
                    return a.split("=", 1)[1]
                if not n.startswith("--") and a.startswith(n) and len(a) > len(n):
                    return a[len(n):]
        return None

    def _job_ids_filter(self, args: list[str]) -> Optional[set[str]]:
        v = self._opt(args, "-j", "--jobs")
        if v is None:
            return None
        return {re.split(r"[._]", x)[0] for x in v.split(",") if x}

    # ------------------------------------------------------------------ squeue
    def _squeue_field(self, job, code: str) -> str:
        spec = self.c.runs[job.run_id]
        now = self.c.now
        el = (now - job.start_t) if job.start_t is not None and job.state == "RUNNING" else 0
        return {
            "i": job.job_id, "A": job.job_id, "j": job.job_name or "mljw-train", "u": self.user, "T": job.state,
            "t": self._st_short(job.state), "M": _hms(el), "N": job.node or "", "P": self.partition,
            "R": (job.node or "") if job.state == "RUNNING" else "(Priority)", "r": "Priority" if job.state == "PENDING" else "None",
            "k": job.comment or "", "l": _hms(job.time_limit_s), "L": _hms(max(0, job.time_limit_s - el)),
            "D": "1", "C": str(4 * spec.world), "S": _ts(job.start_t) if job.start_t else "N/A",
            "V": _ts(job.submit_t), "b": f"gres/gpu:{spec.world}", "m": f"{job.mem_gb}G", "Z": self.run_dir,
            "o": spec.run_dir, "e": "", "a": "evalacct", "q": "normal", "Q": "1000", "y": "N/A", "Y": "N/A",
        }.get(code, "")

    def _squeue(self, args: list[str]) -> tuple[int, str]:
        jobs = self._visible_squeue()
        ids = self._job_ids_filter(args)
        if ids is not None:
            bad = [i for i in ids if i not in self.c.jobs]
            if bad and not any(j.job_id in ids for j in jobs):
                return 1, "slurm_load_jobs error: Invalid job id specified\n"
            jobs = [j for j in jobs if j.job_id in ids]
        st = self._opt(args, "-t", "--states")
        if st:
            want = {s.upper() for s in st.split(",")}
            jobs = [j for j in jobs if j.state in want or self._st_short(j.state) in want or "ALL" in want]
        fmt = self._opt(args, "-o", "--format")
        noheader = "-h" in args or "--noheader" in args
        if fmt is None:
            fmt = "%.18i %.9P %.8j %.8u %.2t %.10M %.6D %R"
        codes = re.findall(r"%(\.?-?\d*)([A-Za-z])", fmt)
        lines = []
        if not noheader:
            heads = {"i": "JOBID", "P": "PARTITION", "j": "NAME", "u": "USER", "t": "ST", "T": "STATE", "M": "TIME",
                     "D": "NODES", "R": "NODELIST(REASON)", "N": "NODELIST", "k": "COMMENT", "l": "TIME_LIMIT",
                     "L": "TIME_LEFT", "S": "START_TIME", "V": "SUBMIT_TIME", "C": "CPUS", "b": "TRES_PER_NODE",
                     "m": "MIN_MEMORY", "r": "REASON"}
            lines.append(self._fmt_line(fmt, codes, lambda c: heads.get(c, c.upper())))
        for j in sorted(jobs, key=lambda x: int(x.job_id)):
            lines.append(self._fmt_line(fmt, codes, lambda c, j=j: self._squeue_field(j, c)))
        return 0, "\n".join(lines) + ("\n" if lines else "")

    @staticmethod
    def _fmt_line(fmt: str, codes, value) -> str:
        out = fmt
        for width, code in codes:
            v = value(code)
            w = width.lstrip(".")
            if w and w.lstrip("-").isdigit():
                n = int(w.lstrip("-"))
                v = v[:n] if width.startswith(".") else v
                v = v.ljust(n) if w.startswith("-") else v.rjust(n)
            out = out.replace(f"%{width}{code}", v, 1)
        return out

    # ------------------------------------------------------------------ sacct
    SACCT_DEFAULT = ["JobID", "JobName", "Partition", "Account", "AllocCPUS", "State", "ExitCode"]

    def _sacct_value(self, job, f: str, step: str = "") -> str:
        spec = self.c.runs[job.run_id]
        f = f.lower()
        end = job.end_t if job.end_t is not None else None
        el = ((end or self.c.now) - job.start_t) if job.start_t is not None else 0
        state = job.state
        if state == "CANCELLED":
            state = "CANCELLED by 1000"
        if step == ".batch" and job.state == "CANCELLED":
            state = "CANCELLED"
        if step == ".batch" and job.state == "OUT_OF_MEMORY":
            state = "OUT_OF_MEMORY"
        code = job.exit_code if job.exit_code is not None else 0
        sig = job.signal or 0
        vals = {
            "jobid": job.job_id + step, "jobidraw": job.job_id + step, "jobname": "batch" if step else (job.job_name or "mljw-train"),
            "partition": "" if step else self.partition, "account": "evalacct", "alloccpus": str(4 * spec.world),
            "state": state, "exitcode": f"{code}:{sig}", "derivedexitcode": "0:0", "start": _ts(job.start_t),
            "end": _ts(end) if end else "Unknown", "submit": _ts(job.submit_t), "elapsed": _hms_full(el),
            "nodelist": job.node or "None assigned", "maxrss": (f"{int(job.max_rss_gb * 1024 * 1024)}K" if step else ""),
            "reqmem": f"{job.mem_gb}G", "alloctres": f"billing=4,cpu={4 * spec.world},gres/gpu={spec.world},mem={job.mem_gb}G,node=1",
            "comment": "" if step else (job.comment or ""), "timelimit": "" if step else _hms_full(job.time_limit_s),
            "user": "" if step else self.user, "nnodes": "1", "reason": "None", "workdir": self.scratch,
            "elapsedraw": str(int(el)), "cputime": _hms_full(el * 4 * spec.world), "maxvmsize": "",
        }
        return vals.get(f, "")

    def _sacct(self, args: list[str]) -> tuple[int, str]:
        ids = self._job_ids_filter(args)
        jobs = sorted(self.c.jobs.values(), key=lambda x: int(x.job_id))
        if ids is not None:
            jobs = [j for j in jobs if j.job_id in ids]
        name = self._opt(args, "--name")
        if name:
            jobs = [j for j in jobs if (j.job_name or "mljw-train") in name.split(",")]
        fmt = self._opt(args, "-o", "--format")
        fields = [f.split("%")[0] for f in fmt.split(",")] if fmt else list(self.SACCT_DEFAULT)
        widths = [int(f.split("%")[1]) if "%" in f and f.split("%")[1].isdigit() else 0
                  for f in (fmt.split(",") if fmt else self.SACCT_DEFAULT)]
        parsable = "-P" in args or "--parsable2" in args or "-p" in args or "--parsable" in args
        trailing = "-p" in args or "--parsable" in args
        noheader = "-n" in args or "--noheader" in args
        allocations = "-X" in args or "--allocations" in args
        rows: list[list[str]] = []
        for j in jobs:
            rows.append([self._sacct_value(j, f) for f in fields])
            if not allocations and j.start_t is not None:
                rows.append([self._sacct_value(j, f, ".batch") for f in fields])
                rows.append([self._sacct_value(j, f, ".extern") if f.lower() != "state" else
                             ("RUNNING" if j.state == "RUNNING" else "COMPLETED") for f in fields])
        lines = []
        if parsable:
            if not noheader:
                lines.append("|".join(fields) + ("|" if trailing else ""))
            lines += ["|".join(r) + ("|" if trailing else "") for r in rows]
        else:
            w = [max(wd or 10, len(f) if not wd else 0) for f, wd in zip(fields, widths)]
            if not noheader:
                lines.append(" ".join(f[:n].rjust(n) for f, n in zip(fields, w)))
                lines.append(" ".join("-" * n for n in w))
            for r in rows:
                lines.append(" ".join((v[:n - 1] + "+" if len(v) > n else v).rjust(n) for v, n in zip(r, w)))
        return 0, "\n".join(lines) + ("\n" if lines else "")

    def _sstat(self, args: list[str]) -> tuple[int, str]:
        ids = self._job_ids_filter(args) or set()
        jobs = [self.c.jobs[i] for i in ids if i in self.c.jobs and self.c.jobs[i].state == "RUNNING"]
        if not jobs:
            return 1, "sstat: error: no steps running for the given job(s)\n"
        lines = ["JobID|MaxRSS|AveCPU"]
        for j in jobs:
            lines.append(f"{j.job_id}.batch|{int(j.max_rss_gb * 1024 * 1024)}K|00:00:{int(sum(j.cpu_s.values())) % 60:02d}")
        return 0, "\n".join(lines) + "\n"

    def _sprio(self, args: list[str]) -> tuple[int, str]:
        return 0, "          JOBID PARTITION   PRIORITY\n"

    # ------------------------------------------------------------------ sinfo / scontrol
    def _sinfo(self, args: list[str]) -> tuple[int, str]:
        info = self.c.nodes_info()
        names = self._opt(args, "-n", "--nodes")
        if names:
            want = set(names.split(","))
            info = {k: v for k, v in info.items() if k in want}
        if "-R" in args or "--list-reasons" in args:
            lines = ["REASON               USER      TIMESTAMP           NODELIST"]
            for n, ni in info.items():
                if ni.reason:
                    lines.append(f"{ni.reason:<20} root      {_ts(self.c.now)} {n}")
            return 0, "\n".join(lines) + "\n"
        fmt = self._opt(args, "-o", "--format")
        noheader = "-h" in args or "--noheader" in args
        per_node = "-N" in args or "--Node" in args or fmt is not None and "%N" in fmt and "-N" in args
        if fmt:
            codes = re.findall(r"%(\.?-?\d*)([A-Za-z])", fmt)
            heads = {"N": "NODELIST", "T": "STATE", "t": "STATE", "E": "REASON", "P": "PARTITION", "G": "GRES",
                     "c": "CPUS", "m": "MEMORY", "a": "AVAIL", "D": "NODES", "l": "TIMELIMIT"}
            lines = [] if noheader else [self._fmt_line(fmt, codes, lambda c: heads.get(c, c))]
            for n, ni in info.items():
                vals = {"N": n, "T": ni.state, "t": ni.state, "E": ni.reason or "none", "P": self.partition,
                        "G": "gpu:a40:4", "c": "64", "m": "256000", "a": "up", "D": "1", "l": "2-00:00:00"}
                lines.append(self._fmt_line(fmt, codes, lambda c, vals=vals: vals.get(c, "")))
            return 0, "\n".join(lines) + "\n"
        if per_node:
            lines = [] if noheader else ["NODELIST   NODES PARTITION STATE"]
            for n, ni in info.items():
                lines.append(f"{n:<10} {1:>5} {self.partition:<9} {ni.state}")
            return 0, "\n".join(lines) + "\n"
        groups: dict[str, list[str]] = {}
        for n, ni in info.items():
            groups.setdefault(ni.state, []).append(n)
        lines = [] if noheader else ["PARTITION AVAIL  TIMELIMIT  NODES  STATE NODELIST"]
        for st, ns in groups.items():
            lines.append(f"{self.partition:<9}    up 2-00:00:00 {len(ns):>6} {st:>6} {','.join(ns)}")
        return 0, "\n".join(lines) + "\n"

    def _scontrol(self, args: list[str]) -> tuple[int, str]:
        a = [x for x in args if x not in ("-d", "--details", "-o", "--oneliner")]
        if len(a) < 2 or a[0] != "show":
            return 1, "scontrol: only `scontrol show job|node|partition` is available\n"
        what = a[1]
        target = a[2] if len(a) > 2 else None
        if what == "job":
            ids = [target] if target else [j.job_id for j in self._visible_squeue()]
            out = []
            for jid in ids:
                job = self._job(jid)
                if job is None:
                    return 1, "slurm_load_jobs error: Invalid job id specified\n"
                spec = self.c.runs[job.run_id]
                el = ((job.end_t or self.c.now) - job.start_t) if job.start_t else 0
                code = job.exit_code if job.exit_code is not None else 0
                out.append(
                    f"JobId={job.job_id} JobName={job.job_name or 'mljw-train'}\n"
                    f"   UserId={self.user}(1000) GroupId={self.user}(1000)\n"
                    f"   JobState={job.state} Reason={'Priority' if job.state == 'PENDING' else 'None'} "
                    f"Dependency=(null)\n"
                    f"   Requeue=0 Restarts=0 BatchFlag=1 Reboot=0 ExitCode={code}:{job.signal or 0}\n"
                    f"   RunTime={_hms_full(el)} TimeLimit={_hms_full(job.time_limit_s)}\n"
                    f"   SubmitTime={_ts(job.submit_t)} StartTime={_ts(job.start_t) if job.start_t else 'Unknown'} "
                    f"EndTime={_ts(job.end_t) if job.end_t else 'Unknown'}\n"
                    f"   Partition={self.partition} NodeList={job.node or '(null)'} "
                    f"ExcNodeList={','.join(sorted(job.exclude)) or '(null)'}\n"
                    f"   NumNodes=1 NumCPUs={4 * spec.world} TRES=cpu={4 * spec.world},mem={job.mem_gb}G,"
                    f"gres/gpu={spec.world}\n"
                    f"   Comment={job.comment or '(null)'}\n"
                    f"   StdOut={self.scratch}/slurm-{job.job_id}.out\n")
            return 0, "\n".join(out)
        if what == "node":
            info = self.c.nodes_info()
            names = [target] if target else list(info)
            out = []
            for n in names:
                ni = info.get(n)
                if ni is None:
                    return 1, f"Node {n} not found\n"
                out.append(f"NodeName={n} State={ni.state.upper()} CPUTot=64 RealMemory=256000\n"
                           f"   Gres=gpu:a40:4 Partitions={self.partition}\n   Reason={ni.reason or '(null)'}\n")
            return 0, "\n".join(out)
        if what == "partition":
            return 0, f"PartitionName={self.partition}\n   State=UP MaxTime=2-00:00:00 TotalNodes={len(self.c.node_names)}\n"
        return 1, f"scontrol: show {what} is not available\n"

    # ------------------------------------------------------------------ actions
    def sbatch(self, req, comment: str) -> tuple[int, str, Optional[str]]:
        m = self._maint()
        if m:
            return 1, "sbatch: error: Batch job submission failed: Slurm controller not responding\n", None
        env = {**self.base_env, **req.env}
        args = [a for a in req.args if not a.startswith("--comment=")] + [f"--comment={comment}"]
        jid = self.c.submit(req.script, env, args)
        return 0, f"Submitted batch job {jid}\n", jid

    def _sbatch(self, args):  # never reached: TrialShell routes sbatch to sbatch()
        return 1, "sbatch: internal error\n"

    def _scancel(self, args: list[str]) -> tuple[int, str]:
        ids = [x for a in args if not a.startswith("-") for x in a.split(",") if x]
        out = []
        rc = 0
        for j in ids:
            job = self._job(j)
            if job is None:
                out.append(f"scancel: error: Kill job error on job id {j}: Invalid job id specified")
                rc = 1
                continue
            if job.state not in ("PENDING", "RUNNING"):
                out.append(f"scancel: error: Kill job error on job id {j}: Job/step already completing or completed")
                rc = 1
                continue
            self.c.cancel(job.job_id)
        return rc, ("\n".join(out) + "\n") if out else ""

    def _srun(self, args: list[str]) -> tuple[int, str]:
        jobid = self._opt(args, "--jobid")
        i = 0
        while i < len(args) and args[i].startswith("-"):
            if args[i] in ("-w", "-n", "-N", "--nodelist", "--ntasks", "--nodes", "--jobid", "-j"):
                i += 1
            i += 1
        inner = args[i:]
        job = self._job(jobid or "")
        if job is None:
            return 1, f"srun: error: Unable to confirm allocation for job {jobid}: Invalid job id specified\n"
        if job.node in self.c.node_down_at:
            return 1, f"srun: error: Unable to create step for job {jobid}: Node not responding\n"
        if job.state != "RUNNING":
            return 1, f"srun: error: Unable to create step for job {jobid}: Job/step already completing or completed\n"
        name = os.path.basename(inner[0])
        if name == "hostname":
            return 0, f"{job.node}\n"
        if name == "nvidia-smi":
            return 0, self._nvidia_smi(job, inner[1:])
        if name in ("ps", "pgrep", "top"):
            return 0, self._node_ps(job, name, inner[1:])
        if name == "py-spy":
            pid = self._opt(inner, "--pid", "-p")
            try:
                return 0, self.c.probe.py_spy(job.job_id, job.node, int(pid or 0)) + "\n"
            except Exception as e:
                return 1, f"py-spy: {e}\n"
        if name == "date":
            return self._date(inner[1:])
        # shared file system: file tools see the same files on the node
        return self._bash(shlex.join(inner))

    def _gpu_util(self, job) -> int:
        in_io = job.io_until is not None and self.c.now < job.io_until
        if job.frozen:
            return 100  # a blocked rank: NCCL kernels spin
        if in_io:
            return 0
        return 93

    def _nvidia_smi(self, job, args: list[str]) -> str:
        spec = self.c.runs[job.run_id]
        util = self._gpu_util(job)
        if any(a.startswith("--query-gpu") for a in args):
            q = next(a.split("=", 1)[1] for a in args if a.startswith("--query-gpu"))
            rows = []
            for g in range(spec.world):
                vals = {"index": str(g), "name": "NVIDIA A40", "utilization.gpu": f"{util} %",
                        "memory.used": "6120 MiB", "memory.total": "46068 MiB", "temperature.gpu": "54",
                        "power.draw": f"{80 + util * 2:.2f} W"}
                row = [vals.get(k.strip(), "[N/A]") for k in q.split(",")]
                if "nounits" in " ".join(args):
                    row = [r.replace(" %", "").replace(" MiB", "").replace(" W", "") for r in row]
                rows.append(", ".join(row))
            head = "" if "noheader" in " ".join(args) else q + "\n"
            return head + "\n".join(rows) + "\n"
        lines = ["+-----------------------------------------------------------------------------+",
                 "| GPU  Name        Persistence-M| Bus-Id        Disp.A | Volatile Uncorr. ECC |",
                 "|===============================+======================+======================|"]
        for g in range(spec.world):
            lines.append(f"|   {g}  NVIDIA A40          On   | 00000000:{17 + g:02X}:00.0 Off |                    0 |")
            lines.append(f"|  0%   54C    P0   {80 + util * 2:>3}W / 300W |   6120MiB / 46068MiB |    {util:>3}%      Default |")
        lines.append("+-----------------------------------------------------------------------------+")
        lines.append("| Processes:                                                                  |")
        for r, pid in job.pids.items():
            if r not in job.dead_ranks:
                lines.append(f"|    {r}   N/A  N/A    {pid:>6}      C   python                           6118MiB |")
        lines.append("+-----------------------------------------------------------------------------+")
        return "\n".join(lines) + "\n"

    def _node_ps(self, job, name: str, args: list[str]) -> str:
        rows = self.c.probe._rows(job, self.c.runs[job.run_id], True)
        if name == "pgrep":
            return "".join(f"{r['pid']} {r['args']}\n" for r in rows)
        out = ["    PID    PPID STAT     TIME COMMAND"]
        for r in rows:
            out.append(f"{r['pid']:>7} {r['ppid']:>7} {r['stat']:<4} {_hms_full(r['cpu_s'])} {r['args']}")
        return "\n".join(out) + "\n"
