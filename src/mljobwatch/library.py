"""Adaptive tool library: tools the repair model wrote on earlier incidents, kept for later ones.

Layout of a library directory (on the machine that runs the harness or the monitor):

  index.json          name -> entry (description, args, level, status, provenance, stats)
  tools/<name>.sh     the tool itself: a bash script; arguments are passed as $1, $2, ...
  .lock               held while the index is read-modified-written

Lifecycle (design doc, "Adaptive tool library"):
  propose   the model sends a script, a description, its arguments, example arguments and the
            strings its output must contain on the incident it came from (`save_tool`)
  validate  the harness runs it in the sandbox on that incident: exit 0, every expected string
            in the output, and the real /ops unchanged. Otherwise it is not stored
  register  read-only tools are usable at once (status "active"); write tools wait for a
            person (status "pending_approval")
  promote   a person can turn a read-only tool into a monitor detector (level "detector")
  prune     usage is counted per trial; tools that keep failing or never appear in a solved
            trial are retired

Trust levels:
  read_only  runs in the repair sandbox (cluster-changing commands blocked, /ops restored)
  detector   a read_only tool a person promoted: also run by the monitor on every pass
             (`mljobwatch pass --library DIR`), with RUN_DIR, METRICS_PATH, LOG_GLOB and JOB_ID
             in its environment; it prints one JSON line {"alert": bool, "severity", "detail"}
  write      prints JSON edits ([{"path", "old_text", "new_text", "kind"}]) that the harness
             sends through the guard like a try_fix; usable only after a person approves it

Nothing in this module runs a tool on a cluster: the repair harness runs tools through its
sandbox, and the monitor runs approved detectors itself (run_detector below).
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import subprocess
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator, Optional

NAME_RE = re.compile(r"^[a-z][a-z0-9_]{2,39}$")
ARG_RE = re.compile(r"^[a-z][a-z0-9_]{0,23}$")
LEVELS = ("read_only", "detector", "write")
STATUSES = ("active", "pending_approval", "retired")
MAX_SCRIPT_BYTES = 20_000
MAX_ARGS = 6
MODES = ("off", "use", "learn")  # off: no library; use: offer frozen tools; learn: also save new ones


@dataclass
class ToolEntry:
    name: str
    description: str
    level: str = "read_only"
    status: str = "active"
    args: list[dict[str, str]] = field(default_factory=list)  # [{"name", "description"}]
    expect: list[str] = field(default_factory=list)  # output strings checked at validation
    example_args: list[str] = field(default_factory=list)
    source_task: str = ""  # where it was learned (task or incident id)
    created_at: float = 0.0
    approved_by: str = ""  # who approved a write tool or promoted a detector
    uses: int = 0  # trials it was called in
    calls: int = 0
    failed_calls: int = 0  # non-zero exit or timeout
    solved_uses: int = 0  # trials it was called in that ended verified
    severity: str = "warning"  # detectors: severity of the alert they raise
    source: str = "training"  # detectors: which source their alert belongs to

    def to_json(self) -> dict[str, Any]:
        return dict(self.__dict__)

    @staticmethod
    def from_json(d: dict[str, Any]) -> "ToolEntry":
        known = {k: v for k, v in d.items() if k in ToolEntry.__dataclass_fields__}
        return ToolEntry(**known)

    def spec(self) -> dict[str, Any]:
        """LLM tool spec (neutral format) for this tool."""
        props = {a["name"]: {"type": "string", "description": a.get("description", "")} for a in self.args}
        what = "Library tool (prints edits that go through the guard)" if self.level == "write" else "Library tool"
        return {
            "name": f"lib_{self.name}",
            "description": f"{what}, learned on an earlier incident: {self.description}",
            "input_schema": {"type": "object", "properties": props, "required": [a["name"] for a in self.args]},
        }


class LibraryError(ValueError):
    pass


class ToolLibrary:
    def __init__(self, root: str):
        self.root = os.path.abspath(root)
        os.makedirs(os.path.join(self.root, "tools"), exist_ok=True)

    # ------------------------------------------------------------ storage

    @property
    def _index_path(self) -> str:
        return os.path.join(self.root, "index.json")

    def script_path(self, name: str) -> str:
        return os.path.join(self.root, "tools", f"{name}.sh")

    @contextmanager
    def _locked(self) -> Iterator[dict[str, ToolEntry]]:
        with open(os.path.join(self.root, ".lock"), "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            try:
                entries = self._read()
                yield entries
                tmp = self._index_path + ".tmp"
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump({n: e.to_json() for n, e in sorted(entries.items())}, f, indent=1)
                os.replace(tmp, self._index_path)
            finally:
                fcntl.flock(lk, fcntl.LOCK_UN)

    def _read(self) -> dict[str, ToolEntry]:
        try:
            with open(self._index_path, encoding="utf-8") as f:
                raw = json.load(f)
        except (OSError, ValueError):
            return {}
        return {n: ToolEntry.from_json(d) for n, d in raw.items() if isinstance(d, dict)}

    def entries(self) -> dict[str, ToolEntry]:
        return self._read()

    def script(self, name: str) -> str:
        with open(self.script_path(name), encoding="utf-8") as f:
            return f.read()

    def usable(self, levels: tuple[str, ...] = ("read_only", "detector", "write")) -> list[ToolEntry]:
        """Tools the repair model may call: active, of these levels."""
        return [e for e in self._read().values() if e.status == "active" and e.level in levels]

    # ------------------------------------------------------------ propose

    @staticmethod
    def check_proposal(args: dict[str, Any]) -> tuple[Optional[ToolEntry], str, list[str]]:
        """(entry, script, problems) from a save_tool call, before any validation run."""
        problems: list[str] = []
        name = str(args.get("name", "")).strip()
        if not NAME_RE.match(name):
            problems.append("name must be snake_case, 3-40 characters, starting with a letter")
        desc = str(args.get("description", "")).strip()
        if len(desc) < 20:
            problems.append("description must say in a sentence what the tool shows and when to use it")
        script = str(args.get("script", ""))
        if not script.strip():
            problems.append("script is empty")
        if len(script.encode()) > MAX_SCRIPT_BYTES:
            problems.append(f"script is longer than {MAX_SCRIPT_BYTES} bytes")
        level = str(args.get("level", "read_only"))
        if level not in ("read_only", "write"):
            problems.append("level must be read_only or write (detectors are promoted by a person)")
        arg_specs = args.get("args") or []
        if not isinstance(arg_specs, list) or len(arg_specs) > MAX_ARGS:
            problems.append(f"args must be a list of at most {MAX_ARGS}")
            arg_specs = []
        clean_args = []
        for a in arg_specs:
            n = str((a or {}).get("name", "")) if isinstance(a, dict) else ""
            if not ARG_RE.match(n):
                problems.append(f"argument name {n!r} must be snake_case")
                continue
            clean_args.append({"name": n, "description": str(a.get("description", ""))[:200]})
        example = [str(x) for x in (args.get("example_args") or [])]
        if len(example) != len(clean_args):
            problems.append("example_args must give one value per argument")
        expect = [str(x) for x in (args.get("expect") or []) if str(x).strip()]
        if not expect:
            problems.append("expect must list at least one string the output contains on this incident")
        if problems:
            return None, script, problems
        entry = ToolEntry(name=name, description=desc[:400], level=level,
                          status="active" if level == "read_only" else "pending_approval",
                          args=clean_args, expect=expect[:5], example_args=example,
                          source_task=str(args.get("_source_task", ""))[:120], created_at=time.time())
        return entry, script, []

    @staticmethod
    def validation_problems(entry: ToolEntry, exit_code: int, output: str, ops_changed: bool) -> list[str]:
        problems = []
        if exit_code != 0:
            problems.append(f"the tool exited with {exit_code} on this incident")
        missing = [s for s in entry.expect if s not in output]
        if missing:
            problems.append(f"its output does not contain: {missing}")
        if ops_changed:
            problems.append("it changed the real /ops (a tool must only read)")
        if entry.level == "write" and exit_code == 0 and parse_edits_output(output) is None:
            problems.append("a write tool must print a JSON list of edits as its last line")
        return problems

    def add(self, entry: ToolEntry, script: str) -> None:
        with self._locked() as entries:
            old = entries.get(entry.name)
            if old is not None and old.status != "retired":
                raise LibraryError(f"a tool named {entry.name!r} exists; choose another name")
            with open(self.script_path(entry.name), "w", encoding="utf-8") as f:
                f.write(script)
            entries[entry.name] = entry

    # ------------------------------------------------------------ people

    def set_status(self, name: str, *, status: Optional[str] = None, level: Optional[str] = None,
                   by: str = "") -> ToolEntry:
        with self._locked() as entries:
            e = entries.get(name)
            if e is None:
                raise LibraryError(f"no tool named {name!r}")
            if level is not None:
                if level not in LEVELS:
                    raise LibraryError(f"level must be one of {LEVELS}")
                if level == "detector" and e.level == "write":
                    raise LibraryError("a write tool cannot become a detector")
                e.level = level
            if status is not None:
                if status not in STATUSES:
                    raise LibraryError(f"status must be one of {STATUSES}")
                e.status = status
            if by:
                e.approved_by = by
            return e

    def approve(self, name: str, by: str) -> ToolEntry:
        return self.set_status(name, status="active", by=by)

    def promote(self, name: str, by: str, source: str = "training", severity: str = "warning") -> ToolEntry:
        with self._locked() as entries:
            e = entries.get(name)
            if e is None:
                raise LibraryError(f"no tool named {name!r}")
            if e.level == "write":
                raise LibraryError("a write tool cannot become a detector")
            e.level, e.status, e.approved_by, e.source, e.severity = "detector", "active", by, source, severity
            return e

    def retire(self, name: str) -> ToolEntry:
        return self.set_status(name, status="retired")

    # ------------------------------------------------------------ usage

    def record_trial(self, calls: dict[str, tuple[int, int]], solved: bool) -> None:
        """calls: name -> (calls, failed calls) in one trial."""
        if not calls:
            return
        with self._locked() as entries:
            for name, (n, failed) in calls.items():
                e = entries.get(name)
                if e is None:
                    continue
                e.uses += 1
                e.calls += n
                e.failed_calls += failed
                e.solved_uses += int(solved)

    def prune(self, min_uses: int = 5, max_fail_rate: float = 0.5) -> list[str]:
        """Retire tools used in at least `min_uses` trials that never appeared in a solved one,
        or whose calls fail more often than `max_fail_rate`. Detectors are left to people."""
        retired = []
        with self._locked() as entries:
            for e in entries.values():
                if e.status != "active" or e.level == "detector" or e.uses < min_uses:
                    continue
                fail_rate = e.failed_calls / e.calls if e.calls else 0.0
                if e.solved_uses == 0 or fail_rate > max_fail_rate:
                    e.status = "retired"
                    retired.append(e.name)
        return retired


def parse_edits_output(output: str) -> Optional[list[dict[str, Any]]]:
    """A write tool's edits: the last non-empty output line, a JSON list of objects."""
    lines = [ln for ln in output.strip().splitlines() if ln.strip()]
    if not lines:
        return None
    try:
        v = json.loads(lines[-1])
    except ValueError:
        return None
    if isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
        return v
    return None


# ---------------------------------------------------------------- monitor detectors


def run_detector(lib: ToolLibrary, entry: ToolEntry, env: dict[str, str], timeout_s: float = 10.0
                 ) -> tuple[Optional[dict[str, Any]], str]:
    """Run an approved detector for one run; (parsed result or None, error text)."""
    if entry.level != "detector" or entry.status != "active":
        return None, "not an active detector"
    try:
        p = subprocess.run(["bash", lib.script_path(entry.name)], capture_output=True, text=True,
                           timeout=timeout_s, env={**os.environ, **env})
    except subprocess.TimeoutExpired:
        return None, f"timed out after {timeout_s:.0f}s"
    except OSError as e:
        return None, str(e)
    if p.returncode != 0:
        return None, f"exit {p.returncode}: {(p.stderr or p.stdout).strip()[-200:]}"
    lines = [ln for ln in p.stdout.strip().splitlines() if ln.strip()]
    try:
        v = json.loads(lines[-1]) if lines else None
    except ValueError:
        v = None
    if not isinstance(v, dict) or not isinstance(v.get("alert"), bool):
        return None, 'the last output line must be JSON like {"alert": false, "detail": "..."}'
    return v, ""
