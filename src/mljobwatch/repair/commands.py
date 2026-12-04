"""Read-only command allow-list for the repair harness's `run_command` tool (pure).

The LLM investigates with read-only commands only. Every write to the system goes through
the structured actions (edits, then the harness's own resubmit), so the guard sees it.

A command is a pipeline of simple commands joined by `|`. The first must be on the
allow-list (with per-command argument rules); the rest may only filter text. No `;`, `&&`,
`||`, redirection, command substitution, background jobs or newlines.
"""

from __future__ import annotations

import re
import shlex
from typing import Optional

FILTERS = {"head", "tail", "grep", "egrep", "sort", "uniq", "wc", "cut", "tr", "column", "nl", "tac"}
PLAIN_READ = {
    "cat", "head", "tail", "ls", "grep", "egrep", "wc", "stat", "find", "df", "du", "free", "nproc", "ps",
    "ss", "findmnt", "lsof", "getent", "hostname", "uptime", "printenv", "env", "id", "date", "diff",
    "file", "readlink", "realpath", "uname", "mount", "lscpu", "pgrep", "torchfrtrace", "sinfo", "squeue",
    "sacct", "sdiag", "sprio", "sshare", "sstat", "md5sum", "sha256sum", "tree",
}
OCB_READ = {"status", "logs", "metrics", "dump", "nodes", "ckpt", "score", "gpus"}
GIT_READ = {"status", "diff", "log", "show", "ls-files"}
FIND_BLOCKED = {"-exec", "-execdir", "-delete", "-ok", "-okdir", "-fprint", "-fprintf", "-fls"}
_FORBIDDEN = re.compile(r"[;&<>`\n\r]|\$\(|\|\|")
NODE_RE = re.compile(r"^[a-z][a-z0-9-]{0,31}$")


class Refused(ValueError):
    pass


def _check_simple(argv: list[str], first: bool) -> None:
    if not argv:
        raise Refused("empty command")
    cmd = argv[0]
    if not first:
        if cmd not in FILTERS:
            raise Refused(f"`{cmd}` may not follow a pipe (only text filters: {', '.join(sorted(FILTERS))})")
        return
    if cmd == "ocb":
        if len(argv) < 2 or argv[1] not in OCB_READ:
            raise Refused(f"only read-only ocb commands: {', '.join(sorted(OCB_READ))}")
        return
    if cmd == "scontrol":
        if len(argv) < 2 or argv[1] not in ("show", "ping"):
            raise Refused("only `scontrol show ...` and `scontrol ping`")
        return
    if cmd == "git":
        sub, skip = [], False
        for a in argv[1:]:
            if skip:
                skip = False
            elif a in ("-C", "-c", "--git-dir", "--work-tree"):
                skip = True
            elif not a.startswith("-"):
                sub.append(a)
        if not sub or sub[0] not in GIT_READ:
            raise Refused(f"only read-only git commands: {', '.join(sorted(GIT_READ))}")
        return
    if cmd == "ip":
        rest = [a for a in argv[1:] if not a.startswith("-")]
        if any(w in rest for w in ("add", "del", "delete", "set", "change", "replace", "flush", "append")):
            raise Refused("only `ip ... show`-style reads")
        return
    if cmd == "tc":
        rest = [a for a in argv[1:] if not a.startswith("-")]
        if len(rest) < 2 or rest[1] not in ("show", "list", "ls"):
            raise Refused("only `tc qdisc|class|filter show`")
        return
    if cmd == "py-spy":
        if len(argv) < 2 or argv[1] != "dump":
            raise Refused("only `py-spy dump`")
        return
    if cmd == "find":
        if any(a in FIND_BLOCKED for a in argv[1:]):
            raise Refused("find may not run or delete anything")
        return
    if cmd == "env" and len(argv) > 1:
        raise Refused("`env` takes no arguments here (it would run another program)")
    if cmd in ("sed",):
        raise Refused("use the read_file tool to read line ranges")
    if cmd not in PLAIN_READ:
        raise Refused(f"`{cmd}` is not on the read-only allow-list")


def check_command(command: str, node: Optional[str] = None) -> str:
    """The shell command to run (wrapped in ssh for a node), or raise Refused."""
    if not isinstance(command, str) or not command.strip():
        raise Refused("empty command")
    if len(command) > 1000:
        raise Refused("command longer than 1000 characters")
    if _FORBIDDEN.search(command):
        raise Refused("no ;, &, &&, ||, redirection, backticks, $( ) or newlines")
    try:
        lex = shlex.shlex(command, posix=True, punctuation_chars="|")
        lex.whitespace_split = True
        tokens = list(lex)
    except ValueError as e:
        raise Refused(f"cannot parse: {e}") from None
    parts: list[list[str]] = [[]]
    for t in tokens:
        if t == "|":
            parts.append([])
        else:
            parts[-1].append(t)
    for i, argv in enumerate(parts):
        _check_simple(argv, first=(i == 0))
    if node is None or node in ("", "main", "localhost"):
        return command
    if not NODE_RE.match(node):
        raise Refused(f"bad node name {node!r}")
    return f"ssh -o BatchMode=yes -o ConnectTimeout=5 {shlex.quote(node)} {shlex.quote(command)}"
