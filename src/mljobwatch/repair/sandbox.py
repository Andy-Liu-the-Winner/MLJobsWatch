"""The repair sandbox: a scratch copy of /ops where the model can run anything, and a check that
the real /ops did not change behind the guard's back. (/ops is BrokenML's repository; every command
here takes `repo_root` for any other repository.)

Layout on the workstation:
  /tmp/mljw-sandbox   scratch copy of /ops; `probe` commands run here (edit, run python, reproduce)
  /tmp/mljw-ops-ref   the real /ops as the harness last left it (every harness write updates it)
  /tmp/mljw-shims     put first on PATH for probes: blocks commands that change the live cluster

Containment is best effort, not a security boundary: the shims stop the obvious ways to change the
cluster (scancel, sbatch, `scontrol update`, `ocb submit`, ssh ...), and after every probe the harness
compares /ops with the reference copy and restores any file the probe changed, added or removed.
The only path from the sandbox to the real /ops stays try_fix / submit_decision, through the guard.
"""

from __future__ import annotations

import json
import shlex
from typing import Iterable

from .commands import OCB_READ

SANDBOX = "/tmp/mljw-sandbox"
REF = "/tmp/mljw-ops-ref"
SHIMS = "/tmp/mljw-shims"
OPS = "/ops"

BLOCKED = ("scancel", "sbatch", "srun", "salloc", "sacctmgr", "strigger", "sudo", "su", "ssh", "scp",
           "systemctl", "reboot", "shutdown")
# Allowed sub-commands for commands that both read and write.
PARTIAL = {"scontrol": ("show", "ping"), "ocb": tuple(sorted(OCB_READ))}

_BLOCK_SH = """#!/bin/sh
echo "probe: \\`{name}\\` is blocked in the sandbox: it would change the live cluster. Test fixes with try_fix." >&2
exit 126
"""

_PARTIAL_SH = """#!/bin/sh
case "$1" in
  {allowed}) exec {real} "$@" ;;
esac
echo "probe: \\`{name} $1\\` is blocked in the sandbox (allowed: {allowed_words}). Test fixes with try_fix." >&2
exit 126
"""

# Compare /ops with the reference copy; restore what differs. Prints a JSON list of changes.
_RESTORE_PY = r"""
import filecmp, json, os, shutil, sys
ops, ref = sys.argv[1], sys.argv[2]
SKIP = {'.git', '__pycache__'}
def files(root):
    out = set()
    for d, dirs, fs in os.walk(root):
        dirs[:] = [x for x in dirs if x not in SKIP]
        for f in fs:
            if not f.endswith('.pyc'):
                out.add(os.path.relpath(os.path.join(d, f), root))
    return out
a, b = files(ops), files(ref)
changes = []
for rel in sorted(a | b):
    po, pr = os.path.join(ops, rel), os.path.join(ref, rel)
    try:
        if rel not in b:
            os.remove(po); changes.append(['added', rel, 'removed again'])
        elif rel not in a:
            os.makedirs(os.path.dirname(po) or '.', exist_ok=True)
            shutil.copy2(pr, po); changes.append(['deleted', rel, 'restored'])
        elif not filecmp.cmp(po, pr, shallow=False):
            shutil.copy2(pr, po); changes.append(['changed', rel, 'restored'])
    except OSError as e:
        changes.append(['error', rel, str(e)[:200]])
print(json.dumps(changes))
"""


def setup_command(repo_root: str = OPS) -> str:
    """Create the sandbox, the reference copy and the shims (one shell command)."""
    ops = shlex.quote(repo_root)
    lines = [
        f"rm -rf {SANDBOX} {REF} {SHIMS}",
        f"cp -a {ops} {SANDBOX}",
        f"cp -a {ops} {REF}",
        f"mkdir -p {SHIMS}",
    ]
    for name in BLOCKED:
        lines.append(f"printf %s {shlex.quote(_BLOCK_SH.format(name=name))} > {SHIMS}/{name}")
    for name, allowed in PARTIAL.items():
        script = _PARTIAL_SH.format(name=name, allowed="|".join(allowed), allowed_words=", ".join(allowed),
                                    real=f"\"$(PATH=\"${{PATH#{SHIMS}:}}\"; command -v {name})\"")
        lines.append(f"printf %s {shlex.quote(script)} > {SHIMS}/{name}")
    lines.append(f"chmod +x {SHIMS}/*")
    lines.append("echo sandbox ready")
    return " && ".join(lines)


def reset_command(repo_root: str = OPS) -> str:
    """Refresh the sandbox from the real repository (drops the model's scratch edits)."""
    return f"rm -rf {SANDBOX} && cp -a {shlex.quote(repo_root)} {SANDBOX} && echo sandbox reset"


def probe_command(command: str, timeout_s: int) -> str:
    """Run `command` in the sandbox with the shims first on PATH and a hard timeout."""
    inner = shlex.quote(f"cd {SANDBOX} && export PATH={SHIMS}:$PATH && {command}")
    # `timeout` (coreutils) is on Linux workstations; without it the executor's own timeout still applies.
    return (f"if command -v timeout >/dev/null 2>&1; then timeout -k 5 {int(timeout_s)} bash -c {inner}; "
            f"else bash -c {inner}; fi 2>&1")


def restore_command(repo_root: str = OPS) -> str:
    return f"python3 -c {shlex.quote(_RESTORE_PY)} {shlex.quote(repo_root)} {REF}"


def sync_ref_command(rels: Iterable[str], repo_root: str = OPS) -> str:
    """After the harness writes or removes files in the repository, mirror them into the reference copy."""
    parts = []
    root = repo_root.rstrip("/")
    for rel in sorted(set(rels)):
        src, dst = shlex.quote(f"{root}/{rel}"), shlex.quote(f"{REF}/{rel}")
        parts.append(f"if [ -e {src} ]; then mkdir -p \"$(dirname {dst})\" && cp -a {src} {dst}; "
                     f"else rm -f {dst}; fi")
    return "; ".join(parts) or "true"


def parse_restore(out: str) -> list[list[str]]:
    try:
        v = json.loads(out.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return []
    return v if isinstance(v, list) else []
