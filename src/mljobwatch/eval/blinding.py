"""Blinding validator: fail loudly if a ground-truth label reaches anything the monitor sees.

Scanned, per condition directory: every path under runs/, runs.d/ and state/, every run file (logs,
metrics, manifest, heartbeats, launcher), state files, and every audit line (alerts with
their names and details, evidence records, source snapshots and their file copies,
incidents, LLM traces). Also the job names and --comment values that reached the scheduler.

Forbidden:
  - fault labels and their aliases (eval.catalog), and cell ids
  - ground-truth field names (fault_type, fault_injected_at, expected_action, ...)
  - the path of the scorer directory and the manifest
Matching is whole-token and case-insensitive. One-word labels that are also ordinary words
("crash", "hang", "exception", "preempt", ...) are only checked in identifiers: paths, job
names, comments, alert names and JSON keys. Multi-word labels ("corrupt_checkpoint") and
field names are checked everywhere, free text included.

Raw times are not matched: the injection time often equals the time of an observable event
(the step that logged a NaN), which is not a leak. What must not leak is the label or the
injector's record of the time, and the field names above catch that.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from .catalog import label_tokens as _catalog_labels
from .scenarios import label_tokens as _scenario_labels


def label_tokens() -> set[str]:
    return _catalog_labels() | _scenario_labels()

TRUTH_FIELDS = ("fault_type", "fault_injected_at", "injected_at", "expected_action", "expected_actions",
                "expected_fix", "expected_fixes", "culprit_rank", "culprit_node", "negative_control",
                "ground_truth", "injection_step")
MAX_FILE_BYTES = 4 * 1024 * 1024


class BlindingViolation(AssertionError):
    def __init__(self, report: dict):
        self.report = report
        v = report["violations"][:5]
        super().__init__(f"{len(report['violations'])} blinding violation(s), e.g. " +
                         "; ".join(f"{x['token']!r} in {x['where']}" for x in v))


def _rx(tokens: Iterable[str]) -> Optional[re.Pattern]:
    toks = sorted({t for t in tokens if t}, key=len, reverse=True)
    if not toks:
        return None
    return re.compile(r"(?<![A-Za-z0-9])(" + "|".join(re.escape(t) for t in toks) + r")(?![A-Za-z0-9])", re.I)


@dataclass
class _Scan:
    ident: Optional[re.Pattern]
    text: Optional[re.Pattern]
    violations: list[dict] = field(default_factory=list)
    scanned: int = 0

    def hit(self, where: str, s: str, identifier: bool) -> None:
        rx = self.ident if identifier else self.text
        if rx is None or not s:
            return
        m = rx.search(s)
        if m:
            a = max(0, m.start() - 40)
            self.violations.append({"where": where, "token": m.group(1), "context": s[a:m.end() + 40]})

    def walk(self, where: str, obj: Any) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                self.hit(f"{where}: key", str(k), True)
                if k in ("name", "job_name", "comment", "source") and isinstance(v, str) \
                        and not where.endswith(".partitions"):  # real partition names (Babel has "preempt")
                    self.hit(f"{where}.{k}", v, True)
                self.walk(f"{where}.{k}", v)
        elif isinstance(obj, (list, tuple)):
            for i, v in enumerate(obj):
                self.walk(where, v)
        elif isinstance(obj, str):
            self.hit(where, obj, False)


def validate(out_dir: str, truth: Optional[dict] = None, extra_tokens: Iterable[str] = (),
             raise_on_leak: bool = True, conditions: Optional[Iterable[str]] = None,
             extra_dirs: Iterable[str] = ()) -> dict:
    """extra_dirs: more directories the monitor or agents can see (live run roots)."""
    labels = label_tokens()
    cell_ids = {getattr(t, "cell", None) or (t.get("cell") if isinstance(t, dict) else None)
                for t in (truth or {}).values()}
    cell_ids.discard(None)
    one_word = {t for t in labels if "_" not in t}
    multi = (labels - one_word) | set(TRUTH_FIELDS) | set(extra_tokens)
    scorer_dir = os.path.abspath(os.path.join(out_dir, "scorer"))
    scan = _Scan(ident=_rx(labels | set(TRUTH_FIELDS) | set(extra_tokens) | cell_ids),
                 text=_rx(multi | cell_ids))
    literal = [scorer_dir, os.path.join(scorer_dir, "ground_truth.json")]

    if conditions is None:
        conditions = [d for d in sorted(os.listdir(out_dir))
                      if any(os.path.isdir(os.path.join(out_dir, d, x)) for x in ("state", "runs", "runs.d", "scratch"))]
    for cond in conditions:
        base = os.path.join(out_dir, cond)
        for sub in ("runs", "runs.d", "state", "scratch"):
            root = os.path.join(base, sub)
            for dirpath, dirnames, filenames in os.walk(root):
                rel_dir = os.path.relpath(dirpath, out_dir)
                for name in dirnames + filenames:
                    scan.hit(f"path {rel_dir}/{name}", name, True)
                for name in filenames:
                    _scan_file(scan, os.path.join(dirpath, name), os.path.relpath(os.path.join(dirpath, name), out_dir),
                               literal)
    for root in extra_dirs:
        for dirpath, dirnames, filenames in os.walk(root):
            for name in dirnames + filenames:
                scan.hit(f"path {dirpath}/{name}", name, True)
            for name in filenames:
                p = os.path.join(dirpath, name)
                if name.endswith((".pt", ".out")) and not name.startswith("slurm-"):
                    continue  # binary checkpoints
                _scan_file(scan, p, p, literal)
    acct = os.path.join(scorer_dir, "accounting.jsonl")
    if os.path.exists(acct):
        with open(acct) as f:
            for ln in f:
                try:
                    row = json.loads(ln)
                except ValueError:
                    continue
                for k in ("job_name", "comment"):
                    scan.hit(f"scheduler {k} of job {row.get('job_id')}", str(row.get(k) or ""), True)
    report = {"ok": not scan.violations, "scanned_files": scan.scanned, "violations": scan.violations}
    if raise_on_leak and scan.violations:
        raise BlindingViolation(report)
    return report


def _scan_file(scan: _Scan, path: str, rel: str, literal: list[str]) -> None:
    try:
        if os.path.getsize(path) > MAX_FILE_BYTES:
            scan.violations.append({"where": rel, "token": "<too large to scan>", "context": ""})
            return
        with open(path, encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError:
        return
    scan.scanned += 1
    for lit in literal:
        if lit in text:
            scan.violations.append({"where": rel, "token": lit, "context": "scorer path"})
    if path.endswith((".json", ".jsonl")):
        lines = text.splitlines() if path.endswith(".jsonl") else [text]
        for i, ln in enumerate(lines, 1):
            try:
                obj = json.loads(ln)
            except ValueError:
                scan.hit(f"{rel}:{i}", ln, False)
                continue
            scan.walk(f"{rel}:{i}", obj)
    else:
        for i, ln in enumerate(text.splitlines(), 1):
            scan.hit(f"{rel}:{i}", ln, False)
