"""Edit guard (pure). Every code or config edit passes here before anything is written.

An edit is one of:
  replace: `old` must occur exactly once in the file's current text; it becomes `new`.
  create:  a new file with text `new`; the file must not exist yet.

The guard rejects the whole round (nothing is written) when any edit breaks a rule:
- the path is inside the repository, not under .git, not a protected file (the runbook, any
  CONTRACT.md, ANALYSIS.md, which the harness writes itself, and the contract's frozen files);
- the declared kind matches the file type: `code_edit` for .py/.sh/.sbatch/.bash,
  `config_edit` for .yaml/.yml/.conf/.env/.toml/.json/.cfg/.ini;
- the text is plain text (no NUL bytes) and a replace really changes something;
- Python still parses and YAML/JSON still load;
- the job config keeps the contract (frozen keys, bounds, batch product);
- slurm.conf changes only allowed settings;
- the changed files stay within the contract's size limit.

Shell syntax (`bash -n`) is checked by the harness in the container, after the guard.
"""

from __future__ import annotations

import ast
import enum
import json
import posixpath
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

import yaml

from .contract import Contract, check_slurm_conf, check_yaml


class EditKind(str, enum.Enum):
    CODE = "code_edit"
    CONFIG = "config_edit"


CODE_SUFFIXES = (".py", ".sh", ".sbatch", ".bash")
CONFIG_SUFFIXES = (".yaml", ".yml", ".conf", ".env", ".toml", ".json", ".cfg", ".ini")
SHELL_SUFFIXES = (".sh", ".sbatch", ".bash")
PROTECTED_NAMES = ("RUNBOOK.md", "CONTRACT.md", "ANALYSIS.md")
MAX_EDITS_PER_ROUND = 12
MAX_EDIT_CHARS = 60_000


@dataclass(frozen=True)
class Edit:
    path: str  # repository-relative, e.g. src/trainer/data.py
    kind: EditKind
    new: str
    old: Optional[str] = None  # None: create a new file
    note: str = ""

    @property
    def mode(self) -> str:
        return "create" if self.old is None else "replace"


@dataclass(frozen=True)
class GuardResult:
    ok: bool
    reasons: tuple[str, ...] = ()
    files: dict[str, str] = field(default_factory=dict)  # changed path -> full new text
    shell_files: tuple[str, ...] = ()  # changed files to check with `bash -n`
    cluster_changed: bool = False  # something under cluster/ changed: push it to the running cluster


def classify(path: str) -> Optional[EditKind]:
    p = path.lower()
    if p.endswith(CODE_SUFFIXES):
        return EditKind.CODE
    if p.endswith(CONFIG_SUFFIXES):
        return EditKind.CONFIG
    return None


def normalize_path(path: str, repo_root: str = "/ops") -> Optional[str]:
    """Repository-relative path, or None when it leaves the repository."""
    p = str(path).strip()
    root = repo_root.rstrip("/") + "/"
    if p.startswith(root):
        p = p[len(root):]
    if p.startswith("/") or not p:
        return None
    norm = posixpath.normpath(p)
    if norm.startswith("..") or norm == ".":
        return None
    return norm


def parse_edits(raw: Any) -> tuple[list[Edit], list[str]]:
    """Edits from the LLM's JSON payload; problems are returned, not raised."""
    if not isinstance(raw, list):
        return [], ["`edits` must be a list"]
    edits: list[Edit] = []
    problems: list[str] = []
    for i, e in enumerate(raw):
        if not isinstance(e, dict):
            problems.append(f"edit {i}: not an object")
            continue
        try:
            kind = EditKind(e.get("kind"))
        except ValueError:
            problems.append(f"edit {i}: kind must be code_edit or config_edit (got {e.get('kind')!r})")
            continue
        path, new, old = e.get("path"), e.get("new_text"), e.get("old_text")
        if not isinstance(path, str) or not isinstance(new, str):
            problems.append(f"edit {i}: path and new_text must be strings")
            continue
        if old is not None and not isinstance(old, str):
            problems.append(f"edit {i}: old_text must be a string or null")
            continue
        if old == "":
            old = None
        edits.append(Edit(path=path, kind=kind, new=new, old=old, note=str(e.get("why", ""))[:300]))
    return edits, problems


def _syntax(path: str, text: str) -> Optional[str]:
    p = path.lower()
    try:
        if p.endswith(".py"):
            ast.parse(text, filename=path)
        elif p.endswith((".yaml", ".yml")):
            yaml.safe_load(text)
        elif p.endswith(".json"):
            json.loads(text)
    except SyntaxError as e:
        return f"{path}: Python syntax error at line {e.lineno}: {e.msg}"
    except (yaml.YAMLError, ValueError) as e:
        return f"{path}: does not parse ({str(e).splitlines()[0][:120]})"
    return None


def check_edits(
    edits: list[Edit],
    current: Mapping[str, Optional[str]],
    pristine: Mapping[str, str],
    contract: Contract,
    *,
    repo_root: str = "/ops",
) -> GuardResult:
    """Validate a round of edits against the repository's current text.

    `repo_root` is the repository's absolute path; edit paths may be given under it or relative to it.

    `current` maps repo-relative path -> current text (None when the file does not exist);
    it must hold every path the edits name. `pristine` is the repository as the task gave it.
    """
    reasons: list[str] = []
    if not edits:
        return GuardResult(False, ("no edits",))
    if len(edits) > MAX_EDITS_PER_ROUND:
        return GuardResult(False, (f"at most {MAX_EDITS_PER_ROUND} edits per round (got {len(edits)})",))
    frozen = set(contract.frozen_files)
    work: dict[str, Optional[str]] = {}
    for i, e in enumerate(edits):
        rel = normalize_path(e.path, repo_root)
        tag = f"edit {i} ({e.path})"
        if rel is None:
            reasons.append(f"{tag}: path is outside {repo_root}")
            continue
        if rel.split("/")[0] == ".git" or "/.git/" in f"/{rel}/":
            reasons.append(f"{tag}: .git may not change")
            continue
        if posixpath.basename(rel) in PROTECTED_NAMES or rel in frozen:
            reasons.append(f"{tag}: {rel} is protected (runbook, contract, analysis or a frozen file)")
            continue
        kind = classify(rel)
        if kind is None:
            reasons.append(f"{tag}: not a code or config file type the harness may edit")
            continue
        if kind is not e.kind:
            reasons.append(f"{tag}: a {kind.value} file, but the edit is declared {e.kind.value}")
            continue
        if "\x00" in e.new or (e.old and "\x00" in e.old):
            reasons.append(f"{tag}: binary content")
            continue
        if len(e.new) > MAX_EDIT_CHARS or len(e.old or "") > MAX_EDIT_CHARS:
            reasons.append(f"{tag}: edit text longer than {MAX_EDIT_CHARS} characters")
            continue
        text = work[rel] if rel in work else current.get(rel)
        if e.old is None:
            if text is not None:
                reasons.append(f"{tag}: create, but the file exists (use old_text to replace part of it)")
                continue
            work[rel] = e.new
            continue
        if text is None:
            reasons.append(f"{tag}: file does not exist")
            continue
        n = text.count(e.old)
        if n != 1:
            reasons.append(f"{tag}: old_text must occur exactly once, found {n} times")
            continue
        if e.old == e.new:
            reasons.append(f"{tag}: old_text and new_text are the same")
            continue
        work[rel] = text.replace(e.old, e.new, 1)
    if reasons:
        return GuardResult(False, tuple(reasons))

    changed = {p: t for p, t in work.items() if t is not None and t != current.get(p)}
    if not changed:
        return GuardResult(False, ("the edits change nothing",))
    for p, t in changed.items():
        problem = _syntax(p, t)
        if problem:
            reasons.append(problem)
    if contract.yaml_path and contract.yaml_path in changed:
        reasons += check_yaml(contract, pristine.get(contract.yaml_path, ""), changed[contract.yaml_path])
    if contract.slurm_conf_path in changed:
        reasons += check_slurm_conf(contract, pristine.get(contract.slurm_conf_path, ""),
                                    changed[contract.slurm_conf_path])
    # Size of every file that differs from the pristine tree once these edits land.
    total = 0
    for p in set(changed) | {q for q, t in current.items() if t is not None and t != pristine.get(q)}:
        t = changed.get(p, current.get(p))
        if t is not None and t != pristine.get(p):
            total += len(t.encode())
    if total > contract.max_changed_bytes:
        reasons.append(f"changed files total {total} bytes, over the contract's {contract.max_changed_bytes}")
    if reasons:
        return GuardResult(False, tuple(reasons))
    return GuardResult(
        True,
        files=changed,
        shell_files=tuple(p for p in changed if p.lower().endswith(SHELL_SUFFIXES)),
        cluster_changed=any(p.startswith("cluster/") for p in changed),
    )
