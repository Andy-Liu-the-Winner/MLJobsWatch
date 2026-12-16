"""Evidence collection for repair mode: the monitor's five sources, mapped onto a BrokenML
workstation, plus a sixth view of the repository the fix must change.

| Source    | Reads (all read-only)                                                         |
|-----------|-------------------------------------------------------------------------------|
| scheduler | ocb status, squeue (all users), recent sacct, reservations                    |
| resources | sinfo per node with drain reasons, ocb nodes (cgroup memory/CPU, filesystems) |
| training  | the bug report and symptom, the latest job's logs and per-rank metrics        |
| process   | bootstrap stack dumps (py-spy, Flight Recorder); a live dump if still running |
| storage   | free space of /shared and the checkpoint volume, checkpoint directories       |
| repo      | /ops (repo_root) file list, git status, CONTRACT.md, RUNBOOK.md, the job's config/scripts |

Each section becomes a numbered "evidence file" (`evidence/<source>`), so the LLM can cite
its lines, exactly like the monitor's log excerpts.
"""

from __future__ import annotations

import re
import shlex
from dataclasses import dataclass, field
from typing import Mapping, Optional

from .executor import Executor

SECTION_CHARS = 9000
OPS = "/ops"


@dataclass
class Section:
    name: str  # e.g. "scheduler"
    text: str

    @property
    def file(self) -> str:
        return f"evidence/{self.name}"

    def numbered(self) -> str:
        lines = self.text.splitlines() or [""]
        return "\n".join(f"{i:4d}| {line}" for i, line in enumerate(lines, 1))

    @property
    def n_lines(self) -> int:
        return max(1, len(self.text.splitlines()))


@dataclass
class Evidence:
    sections: list[Section] = field(default_factory=list)
    latest_job: Optional[str] = None
    job_name: str = "train"

    @classmethod
    def from_sections(cls, job_name: str, sections: Mapping[str, str],
                      latest_job: Optional[str] = None) -> "Evidence":
        """Evidence built by the caller (e.g. from a fix ticket) instead of `collect_evidence`.
        Each item becomes the section `evidence/<name>`, in the mapping's order."""
        return cls(sections=[Section(str(n), str(t)) for n, t in sections.items()],
                   latest_job=latest_job, job_name=job_name)

    def get(self, name: str) -> Optional[Section]:
        return next((s for s in self.sections if s.name == name), None)

    def render(self) -> str:
        return "\n\n".join(f"=== {s.file} ===\n{s.numbered()}" for s in self.sections)


def _clip(text: str, limit: int = SECTION_CHARS) -> str:
    if len(text) <= limit:
        return text
    head = text[: limit * 2 // 3]
    tail = text[-limit // 3:]
    return f"{head}\n[... {len(text) - limit} characters cut ...]\n{tail}"


async def _block(ex: Executor, title: str, cmd: str, timeout_s: int = 40, limit: int = 4000) -> str:
    code, out = await ex.run(cmd, timeout_s)
    note = "" if code == 0 else f"  [exit {code}]"
    return f"$ {title}{note}\n{_clip(out.rstrip(), limit)}\n"


def job_name_from_instruction(instruction: str, repo_root: str = OPS) -> str:
    m = (re.search(r"training job `([\w.-]+)`", instruction)
         or re.search(re.escape(repo_root.rstrip("/")) + r"/jobs/([\w.-]+)/", instruction))
    return m.group(1) if m else "train"


async def latest_job_id(ex: Executor, user: str = "svc-train") -> Optional[str]:
    """The newest job of the team's account. Clusters without an accounting database have no
    sacct history, so this also reads the controller's job table, the job log names in
    /shared/logs (`<name>-<id>.out`) and the per-job metrics directories."""
    ids: set[int] = set()
    code, out = await ex.run(f"squeue -h -u {user} -o %i 2>/dev/null", 20)
    ids |= {int(x) for x in re.findall(r"^(\d+)$", out, re.M)}
    code, out = await ex.run("scontrol show job -o 2>/dev/null", 20)
    for line in out.splitlines():
        m, u = re.search(r"^JobId=(\d+)", line), re.search(r"UserId=([\w-]+)", line)
        if m and (u is None or u.group(1) == user):
            ids.add(int(m.group(1)))
    code, out = await ex.run("ls /shared/logs /shared/metrics 2>/dev/null", 20)
    ids |= {int(x) for x in re.findall(r"(?:-|^)(\d+)(?:\.(?:out|err|log))?$", out, re.M)}
    code, out = await ex.run(f"sacct -a -X -n -P -u {user} -S now-6hours -o JobID 2>/dev/null", 20)
    ids |= {int(x) for x in re.findall(r"^(\d+)$", out, re.M)}
    return str(max(ids)) if ids else None


async def collect_evidence(ex: Executor, instruction: str, repo_root: str = OPS) -> Evidence:
    root = repo_root.rstrip("/") or "/"
    q = shlex.quote(root)
    job = job_name_from_instruction(instruction, root)
    ev = Evidence(job_name=job)
    jid = await latest_job_id(ex)
    ev.latest_job = jid

    sched = "".join([
        await _block(ex, "ocb status", "ocb status"),
        await _block(ex, "squeue (all users)", "squeue -a -o '%.8i %.10u %.12j %.10T %.10M %.4D %R'"),
        await _block(ex, "scontrol show job (jobs the controller still holds)", "scontrol show job", limit=4000),
        await _block(ex, "scontrol show reservation", "scontrol show reservation", limit=1500),
    ])
    ev.sections.append(Section("scheduler", _clip(sched)))

    res = "".join([
        await _block(ex, "sinfo -N (state, reason, cpus, memory)", "sinfo -N -o '%N %T %c %m %E'"),
        await _block(ex, "ocb nodes", "ocb nodes", limit=5000),
    ])
    ev.sections.append(Section("resources", _clip(res)))

    train = [
        await _block(ex, "cat /shared/evidence/report.md", "cat /shared/evidence/report.md", limit=6000),
        await _block(ex, "cat /shared/evidence/symptom.json", "cat /shared/evidence/symptom.json", limit=1500),
    ]
    if jid:
        train.append(await _block(ex, f"ocb logs {jid}", f"ocb logs {jid}", limit=5000))
        train.append(await _block(ex, f"ocb metrics {jid}", f"ocb metrics {jid}", limit=2500))
    ev.sections.append(Section("training", _clip("".join(train), 14000)))

    proc = [await _block(ex, "ls -la /shared/evidence/dumps", "ls -la /shared/evidence/dumps 2>&1 | head -40")]
    code, out = await ex.run("ls /shared/evidence/dumps 2>/dev/null | head -12", 20)
    for name in [n for n in out.split() if n][:6]:
        p = shlex.quote(f"/shared/evidence/dumps/{name}")
        proc.append(await _block(ex, f"head -60 dumps/{name}", f"test -f {p} && head -60 {p}", limit=2200))
    if jid:
        code, state = await ex.run(f"squeue -h -j {jid} -o %T 2>/dev/null", 20)
        if "RUNNING" in state:
            proc.append(await _block(ex, f"ocb dump {jid} (job still running)", f"ocb dump {jid}", 90, 5000))
    ev.sections.append(Section("process", _clip("".join(proc), 12000)))

    stor = "".join([
        await _block(ex, "df -h /shared /shared/ckpt", "df -h /shared /shared/ckpt 2>&1"),
        await _block(ex, "ls -la /shared/ckpt", "ls -la /shared/ckpt 2>&1 | head -30"),
        await _block(ex, "ls -la /shared/out", "ls -la /shared/out 2>&1 | head -10"),
    ])
    ev.sections.append(Section("storage", _clip(stor)))

    jd = f"{root}/jobs/{job}"
    repo = [
        await _block(ex, f"git -C {root} status --short", f"git -C {q} status --short 2>&1 | head -30"),
        await _block(ex, f"find {root} -type f (not .git)",
                     f"cd {q} && find . -type f -not -path './.git/*' -not -name '*.pyc' | sort | head -120"),
        await _block(ex, f"cat {jd}/CONTRACT.md", f"cat {shlex.quote(jd + '/CONTRACT.md')}", limit=6000),
        await _block(ex, f"cat {root}/RUNBOOK.md", f"cat {shlex.quote(root + '/RUNBOOK.md')}", limit=5000),
    ]
    code, out = await ex.run(f"ls {shlex.quote(jd)} 2>/dev/null", 20)
    for name in out.split():
        if name.endswith((".yaml", ".yml", ".sh", ".sbatch")):
            repo.append(await _block(ex, f"cat {jd}/{name}", f"cat {shlex.quote(f'{jd}/{name}')}", limit=3500))
    repo.append(await _block(ex, f"cat {root}/cluster/nodes/*.env", f"head -50 {q}/cluster/nodes/*.env 2>&1",
                             limit=2000))
    ev.sections.append(Section("repo", _clip("".join(repo), 22000)))
    return ev
