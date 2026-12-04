"""Where repair-mode commands run. The harness only needs to run a shell command and write a
text file on the workstation; Harbor, a local shell and the tests each provide that."""

from __future__ import annotations

import asyncio
import base64
import shlex
import subprocess
from typing import Protocol

# Writes keep the existing file's owner and mode (open in "w" mode truncates in place); a new
# file gets root's default 0644. The text travels base64-encoded in argv, so no quoting issue.
_WRITE = (
    "import base64,os,sys;p=sys.argv[1];d=os.path.dirname(p);"
    "os.makedirs(d,exist_ok=True) if d else None;"
    "open(p,'w').write(base64.b64decode(sys.argv[2]).decode())"
)


def write_command(path: str, text: str) -> str:
    b64 = base64.b64encode(text.encode()).decode()
    return f"python3 -c {shlex.quote(_WRITE)} {shlex.quote(path)} {b64}"


class Executor(Protocol):
    async def run(self, command: str, timeout_s: int = 60) -> tuple[int, str]:
        """Run a shell command; return (exit code, stdout + stderr). Exit code 124 on timeout."""

    async def write_file(self, path: str, text: str) -> None:
        """Write a text file (raise on failure)."""


class LocalExecutor:
    """Runs commands with the local shell (for trying the harness outside Harbor)."""

    async def run(self, command: str, timeout_s: int = 60) -> tuple[int, str]:
        def _go() -> tuple[int, str]:
            try:
                p = subprocess.run(["bash", "-c", command], capture_output=True, text=True, timeout=timeout_s)
            except subprocess.TimeoutExpired as e:
                out = (e.stdout or "") if isinstance(e.stdout, str) else ""
                return 124, out + f"\n[timed out after {timeout_s}s]"
            return p.returncode, (p.stdout or "") + (p.stderr or "")

        return await asyncio.to_thread(_go)

    async def write_file(self, path: str, text: str) -> None:
        code, out = await self.run(write_command(path, text), 30)
        if code != 0:
            raise OSError(f"write {path} failed: {out[-300:]}")
