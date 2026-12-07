"""Cross-run correlation: one bad node shows up as failures in several runs.

Each run is watched on its own, so a node that breaks three jobs at once would otherwise
produce three separate incidents, and each run would need two failed attempts of its own
before the rules suspect the node. The fleet record keeps, for a time window, which runs
failed on which nodes, plus node events pushed by Slurm triggers (`mljobwatch node-event`).
A node counts as suspect when failures of at least `min_runs` different runs touched it, or
when a trigger reported it down, drained or failing.

The record is one small JSON file in the state directory, written only under the pass lock
(node events go through the alert spool first, so they do not race the pass).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Iterable, Optional

from .types import Finding, Severity

FLEET_FILE = os.path.join("fleet", "record.json")
WINDOW_S = 3600.0
MIN_RUNS = 2
NODE_EVENTS = ("down", "drain", "fail")
EVENT_SPOOL = "node-events.d"


@dataclass
class Fleet:
    failures: list[dict]  # {"run_id", "nodes": [...], "time", "kind"}
    events: list[dict]  # {"node", "event", "time", "detail"}

    # ------------------------------------------------------------ record

    def record_failure(self, run_id: str, nodes: Iterable[str], kind: str, now: float) -> None:
        nodes = sorted(set(nodes))
        if not nodes:
            return
        for f in self.failures:  # one entry per run and kind; refresh its time and nodes
            if f["run_id"] == run_id and f["kind"] == kind and f["nodes"] == nodes:
                f["time"] = now
                return
        self.failures.append({"run_id": run_id, "nodes": nodes, "time": now, "kind": kind})

    def record_event(self, node: str, event: str, now: float, detail: str = "") -> None:
        self.events.append({"node": node, "event": event, "time": now, "detail": detail[:200]})

    def prune(self, now: float, window_s: float = WINDOW_S) -> None:
        self.failures = [f for f in self.failures if now - f["time"] <= window_s]
        self.events = [e for e in self.events if now - e["time"] <= window_s]

    # ------------------------------------------------------------ read

    def suspects(self, now: float, window_s: float = WINDOW_S, min_runs: int = MIN_RUNS) -> dict[str, str]:
        """node -> why it is suspect, for nodes with failures in >= min_runs runs or a node event."""
        runs: dict[str, set[str]] = {}
        for f in self.failures:
            if now - f["time"] <= window_s:
                for n in f["nodes"]:
                    runs.setdefault(n, set()).add(f["run_id"])
        out = {n: f"failures in {len(r)} runs ({', '.join(sorted(r)[:5])})"
               for n, r in runs.items() if len(r) >= min_runs}
        for e in self.events:
            if now - e["time"] <= window_s:
                why = f"Slurm reported it {e['event']}" + (f" ({e['detail']})" if e["detail"] else "")
                out[e["node"]] = f"{out[e['node']]}; {why}" if e["node"] in out else why
        return out

    def finding_for(self, nodes: Iterable[str], now: float, events_only: bool = False) -> Optional[Finding]:
        """A `shared_node_failure` finding when this job ran on a suspect node. With
        `events_only`, only nodes a Slurm trigger reported count (for a job whose own failure
        has another explanation)."""
        sus = self.suspects(now)
        if events_only:
            flagged = {e["node"] for e in self.events if now - e["time"] <= WINDOW_S}
            sus = {n: w for n, w in sus.items() if n in flagged}
        hit = sorted(n for n in set(nodes) if n in sus)
        if not hit:
            return None
        detail = "; ".join(f"{n}: {sus[n]}" for n in hit)
        return Finding("shared_node_failure", Severity.WARNING, detail, entities=tuple(hit))


# ---------------------------------------------------------------- storage


def load(state_dir: str) -> Fleet:
    try:
        with open(os.path.join(state_dir, FLEET_FILE), encoding="utf-8") as f:
            d = json.load(f)
        return Fleet(list(d.get("failures", [])), list(d.get("events", [])))
    except (OSError, ValueError, AttributeError):
        return Fleet([], [])


def save(state_dir: str, fleet: Fleet) -> None:
    path = os.path.join(state_dir, FLEET_FILE)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"failures": fleet.failures, "events": fleet.events}, f)
    os.replace(tmp, path)


def post_node_event(state_dir: str, nodes: Iterable[str], event: str, detail: str = "",
                    now: Optional[float] = None) -> str:
    """Spool a node event (called from a Slurm trigger; no pass lock needed). The next pass
    moves it into the fleet record."""
    import secrets
    import time

    if event not in NODE_EVENTS:
        raise ValueError(f"event must be one of {', '.join(NODE_EVENTS)}")
    names = sorted({n.strip() for n in nodes if n and n.strip()})
    if not names:
        raise ValueError("no node names")
    t = time.time() if now is None else float(now)
    d = os.path.join(state_dir, EVENT_SPOOL)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"{int(t * 1000)}.{secrets.token_hex(4)}.json")
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump({"nodes": names, "event": event, "detail": str(detail)[:200], "time": t}, f)
    os.replace(path + ".tmp", path)
    return path


def take_node_events(state_dir: str, fleet: Fleet) -> int:
    """Move spooled node events into the fleet record; returns how many were read."""
    d = os.path.join(state_dir, EVENT_SPOOL)
    try:
        names = sorted(n for n in os.listdir(d) if n.endswith(".json"))
    except OSError:
        return 0
    n = 0
    for name in names:
        p = os.path.join(d, name)
        try:
            with open(p, encoding="utf-8") as f:
                rec = json.load(f)
            for node in rec.get("nodes", []):
                fleet.record_event(str(node), str(rec.get("event", "fail")), float(rec["time"]),
                                   str(rec.get("detail", "")))
            n += 1
        except (OSError, ValueError, KeyError, TypeError):
            pass
        try:
            os.remove(p)
        except OSError:
            pass
    return n


def strigger_commands(mljobwatch_bin: str, state_dir: str) -> list[str]:
    """Shell lines that register Slurm triggers which push node events into the monitor.
    Run them once as SlurmUser or root (strigger --set needs that); `--flags=PERM` keeps
    each trigger after it fires. Slurm passes the node names to the program as its argument."""
    import shlex

    tdir = os.path.join(state_dir, "triggers")
    out = [f"mkdir -p {shlex.quote(tdir)}"]
    for ev, flag in (("down", "--down"), ("drain", "--drained"), ("fail", "--fail")):
        prog = shlex.quote(os.path.join(tdir, f"node-{ev}.sh"))
        out.append(f"cat > {prog} <<'EOF'\n#!/bin/sh\nexec {shlex.quote(mljobwatch_bin)} node-event "
                   f"--state-dir {shlex.quote(state_dir)} --event {ev} --nodes \"$*\"\nEOF\n"
                   f"chmod +x {prog}\n"
                   f"strigger --set --node {flag} --flags=PERM --program={prog}")
    return out
