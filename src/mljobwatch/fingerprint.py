"""Failure identity: normalized root cause plus the affected entity."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Optional, Sequence

from .types import Fingerprint, LogExcerpt, SlurmJobInfo

_TS_RE = re.compile(
    r"^(\d{4}-\d\d-\d\d[T ]\d\d:\d\d:\d\d(?:[.,]\d+)?(?:Z|[+-]\d\d:?\d\d)?) ?")


def split_timestamp(line: str) -> tuple[Optional[float], str]:
    """(epoch or None, text after the timestamp prefix)."""
    m = _TS_RE.match(line)
    if not m:
        return None, line
    try:
        ts = datetime.fromisoformat(m.group(1).replace(",", ".")).timestamp()
    except ValueError:
        return None, line[m.end():]
    return ts, line[m.end():]


# "SomeError: msg", "torch.OutOfMemoryError: msg", "KeyboardInterrupt"
EXC_RE = re.compile(r"^([A-Za-z_][\w.]*(?:Error|Exception|Interrupt|Exit))(?::\s?(.*))?$")

_PATH_RE = re.compile(r"(?:(?<=[\s'\"(=:])|^)(?:~|\.{0,2})/[^\s'\"):,;]+")
_HEX_RE = re.compile(r"\b0x[0-9a-fA-F]+\b|\b[0-9a-fA-F]{8,}\b")
_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
_CKPT_RE = re.compile(
    r"""[\w./~+@=-]*\.(?:pt|pth|ckpt|safetensors|bin|tmp)\b|[\w./~+@=-]*checkpoint[\w./+@=-]*""")
_NODE_RE = re.compile(r"\bgpu[a-z]\d{3}\b")


def normalize_message(text: str) -> str:
    """Mask paths, hex, and numbers (ranks, steps, sizes, node numbers) so the same
    failure compares equal across attempts."""
    t = _PATH_RE.sub("<path>", text)
    t = _HEX_RE.sub("<hex>", t)
    t = _NUM_RE.sub("<n>", t)
    return re.sub(r"\s+", " ", t).strip()[:200]


def find_exception(lines: Sequence[str]) -> Optional[tuple[str, str, int]]:
    """Last unindented 'XError: msg' line in the given raw log lines.
    Returns (type_without_module, message, index)."""
    found = None
    for i, raw in enumerate(lines):
        _ts, text = split_timestamp(raw)
        if text[:1].isspace():
            continue
        m = EXC_RE.match(text.rstrip())
        if m:
            found = (m.group(1).rsplit(".", 1)[-1], m.group(2) or "", i)
    return found


def _root_from_text(lines: Sequence[str]) -> Optional[str]:
    exc = find_exception(lines)
    if exc:
        etype, msg, _i = exc
        norm = normalize_message(msg)
        return f"{etype}: {norm}" if norm else etype
    joined = "\n".join(split_timestamp(x)[1] for x in lines)
    if re.search(r"CUDA out of memory", joined):
        return "OutOfMemoryError: CUDA out of memory"
    if re.search(r"[Ss]egmentation fault|segfault", joined):
        return "segfault"
    if re.search(r"\bKilled\b", joined):
        return "killed"
    return None


def _entity(lines: Sequence[str], job: SlurmJobInfo) -> Optional[str]:
    exc = find_exception(lines)
    ordered = []
    if exc:
        ordered.append(split_timestamp(lines[exc[2]])[1])  # exception message first
    ordered += [split_timestamp(x)[1] for x in lines]
    for text in ordered:
        for m in _CKPT_RE.finditer(text):
            cand = m.group(0).rstrip(".,:;")
            if "/" in cand or re.search(r"\.(pt|pth|ckpt|safetensors|bin|tmp)$", cand):
                return cand
    blob = "\n".join(ordered)
    for node in job.node_list:
        if re.search(rf"\b{re.escape(node)}\b", blob):
            return node
    m = _NODE_RE.search(blob)
    return m.group(0) if m else None


def derive(excerpts: Sequence[LogExcerpt], job: SlurmJobInfo) -> Fingerprint:
    """Root: normalized exception (from the first-failure excerpt only, never from
    cascade noise), else 'signal:<n>', else 'slurm:<STATE>' for a failed terminal job,
    else None. Entity: checkpoint path or node named in the first-failure excerpt."""
    first = next((e for e in excerpts if e.role == "first_failure"), None)
    lines = first.lines if first else ()
    root = _root_from_text(lines) if lines else None
    if root is None and job.signal:
        root = f"signal:{job.signal}"
    if root is None and job.state and job.state not in (
            "COMPLETED", "RUNNING", "PENDING", "COMPLETING", "CONFIGURING"):
        root = f"slurm:{job.state}"
    entity = _entity(lines, job) if lines else None
    return Fingerprint(root=root, entity=entity)
