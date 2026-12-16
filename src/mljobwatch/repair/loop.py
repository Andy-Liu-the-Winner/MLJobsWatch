"""The repair harness: collect -> decide -> guard -> act -> verify, in rounds.

One round:
1. decide: a fresh LLM conversation gets the evidence bundle (first, so the prompt prefix stays
   cacheable), the task, earlier rounds, the current `git diff` of /ops and its time limit. It
   looks at the live cluster with read-only tools (read_file, grep, run_command), experiments
   freely with `probe` in a sandbox copy of /ops (sandbox.py: cluster-changing commands blocked,
   changes to the real /ops undone), and may call try_fix any number of times: the harness
   guard-checks the edits, puts /ops into "base + these edits" (the base is the original
   repository or an earlier try, so tries never pile up), re-runs the job (stopping early on a
   crash or a non-finite loss) and returns the checks and logs to the model in the same
   conversation. It ends the round with submit_decision (its diagnosis; with no edits after a
   try_fix, the best try stays in /ops). Citations are not required once a try has passed.
2. guard: the edits are checked inside the same conversation; a rejected decision goes back
   to the model with the reasons (at most `guard_repairs` times). Citations must be grounded
   in something the model was shown.
3. act: the edits are written, shell scripts must pass `bash -n` (else they are reverted).
4. verify: the job is resubmitted from /ops and checked (verify.run_and_verify). A failed
   verification becomes a new evidence section for the next round.

The repository is `RepairConfig.repo_root` (BrokenML's /ops by default). A caller outside BrokenML
(the fix worker) can pass its own evidence, contract and verifier to `RepairHarness.run`; then the
harness skips collect_evidence, CONTRACT.md and verify.run_and_verify.

The loop stops when verification passes, the model escalates, the rounds or the time budget
run out, or the token cap is reached. Unless the final state of /ops was verified, the best try
is put back at the end. ANALYSIS.md is written after every applied round, so it exists even if
the agent is stopped from outside.
"""

from __future__ import annotations

import asyncio
import json
import re
import shlex
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

from .commands import NODE_RE, Refused, check_command
from .contract import Contract, parse_contract
from .executor import Executor
from .guard import Edit, GuardResult, check_edits, normalize_path, parse_edits
from . import sandbox
from ..library import LibraryError, ToolEntry, ToolLibrary, parse_edits_output
from .prompt import PROBE_SPEC, SAVE_TOOL_SPEC, SUBMIT_SPEC, SYSTEM_PROMPT, TOOLS, TRY_SPEC, for_root
from .sources import Evidence, Section, collect_evidence
from .verify import VerifyResult, run_and_verify

_SNAPSHOT_PY = r"""
import json, os, sys
top = sys.argv[1]
out = {}
for root, dirs, files in os.walk(top):
    dirs[:] = [d for d in dirs if d not in ('.git', '__pycache__')]
    for f in files:
        p = os.path.join(root, f)
        if f.endswith('.pyc') or os.path.islink(p) or os.path.getsize(p) > 400000:
            continue
        try:
            out[os.path.relpath(p, top)] = open(p, encoding='utf-8').read()
        except (UnicodeDecodeError, OSError):
            pass
print(json.dumps(out))
"""


CUT_OFF = "replies cut off at the output limit"
RETRYABLE = ("model stopped calling tools", "guard rejected every decision", CUT_OFF)

# A caller's verifier: (cluster config changed, time budget in seconds) -> VerifyResult.
Verifier = Callable[[bool, float], Awaitable[VerifyResult]]


@dataclass
class RepairConfig:
    budget_s: float = 1350.0  # Harbor gives the agent 1500 s; keep a margin
    max_rounds: int = 4
    max_tool_calls: int = 60  # read-only calls per round; the model often sends several per turn
    decide_timeout_s: float = 1e9  # per round; the default lets one round use all the time left
    max_tries: int = 12  # try_fix calls per trial
    try_output_chars: int = 9000
    carry_reasoning_chars: int = 6000  # tail of a cut-off reply's reasoning sent back to the model
    guard_repairs: int = 3
    tool_output_chars: int = 7000
    max_input_tokens: int = 3_000_000  # per trial; at $0.22/M that is $0.66 at most
    verify_reserve_s: float = 200.0
    verify_cap_s: float = 420.0
    probe_timeout_s: int = 120
    probe_output_chars: int = 7000
    fail_fast: bool = True  # stop a re-run early on a crash or a non-finite loss (verify.run_and_verify)
    price_in_per_mtok: float = 0.22
    price_out_per_mtok: float = 0.66
    price_cached_in_per_mtok: Optional[float] = None  # None: cached input costs the same as uncached
    repo_root: str = "/ops"  # the repository the fix edits (absolute path on the executor's machine)
    analysis_file: Optional[str] = "ANALYSIS.md"  # repo-relative; None: do not write the analysis file
    system_prompt: Optional[str] = None  # None: BrokenML's prompt (paths adjusted to repo_root)


@dataclass
class Decision:
    action: str
    payload: dict[str, Any]
    edits: list[Edit] = field(default_factory=list)
    guard: Optional[GuardResult] = None
    citations: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class Outcome:
    verified: bool = False
    escalated: bool = False
    rounds: int = 0
    stop_reason: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    llm_calls: int = 0
    tool_calls: int = 0
    guard_rejections: int = 0
    tries: int = 0  # try_fix runs (edits applied and the job re-run, result shown to the model)
    tries_passed: int = 0
    dead_rounds: int = 0  # rounds that ended with no usable decision
    cut_offs: int = 0  # replies that hit the output limit before any tool call
    probes: int = 0  # probe commands run in the sandbox
    probe_restores: int = 0  # probes that changed the real /ops (undone by the harness)
    cached_input_tokens: int = 0
    lib_calls: int = 0  # library tool calls
    tools_saved: list[str] = field(default_factory=list)  # tools this trial added to the library
    edits_applied: int = 0
    code_edits: int = 0
    config_edits: int = 0
    files_changed: list[str] = field(default_factory=list)
    final_checks: list[dict[str, Any]] = field(default_factory=list)
    # The net change against the pristine repository when the run ended, one entry per changed file:
    # {"path": repo-relative, "old": original text or None for a created file, "new": text now}.
    final_edits: list[dict[str, Any]] = field(default_factory=list)
    seconds: float = 0.0
    cost_usd: float = 0.0

    def to_json(self) -> dict[str, Any]:
        return dict(self.__dict__)


def _key(path: str, repo_root: str = "/ops") -> str:
    p = str(path).strip()
    root = repo_root.rstrip("/") + "/"
    return p[len(root):] if p.startswith(root) else p


class RepairHarness:
    def __init__(
        self,
        ex: Executor,
        client: Any,
        config: Optional[RepairConfig] = None,
        audit_path: Optional[Path] = None,
        clock: Callable[[], float] = time.monotonic,
        library: Optional[ToolLibrary] = None,
        library_mode: str = "off",
        task_id: str = "",
    ):
        self.ex = ex
        self.client = client
        self.cfg = config or RepairConfig()
        self.root = self.cfg.repo_root.rstrip("/") or "/"
        self.system_prompt = self.cfg.system_prompt or for_root(SYSTEM_PROMPT, self.root)
        self.verifier: Optional[Verifier] = None
        self.originals: dict[str, Optional[str]] = {}  # text before the harness's first write, outside the snapshot
        self.audit_path = audit_path
        self.clock = clock
        self.out = Outcome()
        self.read_ranges: list[tuple[str, int, int]] = []
        self._cmd_n = 0
        self.last_verify: Optional[VerifyResult] = None
        self.carried_reasoning = ""  # tail of the last cut-off reply's reasoning
        self.pristine: dict[str, str] = {}
        self.applied: dict[str, str] = {}  # repo files the harness changed: path -> text now in /ops
        self.tries_log: list[dict[str, Any]] = []  # one entry per try_fix run
        self.sandbox_ready = False
        self._probe_n = 0
        self.library = library if library_mode != "off" else None
        self.library_mode = library_mode if library is not None else "off"
        self.task_id = task_id
        self.lib_tools: dict[str, ToolEntry] = {}  # offered this trial, by spec name (lib_<name>)
        self.lib_usage: dict[str, list[int]] = {}  # tool name -> [calls, failed calls]
        self._lib_uploaded: set[str] = set()
        self.applied_notes: list[str] = []
        self.job = "train"
        self.instruction = ""

    # ------------------------------------------------------------------ audit

    def audit(self, kind: str, **data: Any) -> None:
        if self.audit_path is None:
            return
        rec = {"t": round(self.clock() - self.t0, 2), "type": kind, **data}
        with open(self.audit_path, "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")

    # ------------------------------------------------------------------ main

    async def run(
        self,
        instruction: str,
        *,
        evidence: Optional[Evidence] = None,
        contract: Optional[Contract] = None,
        verifier: Optional[Verifier] = None,
    ) -> Outcome:
        """Run the repair loop. `evidence` replaces collect_evidence, `contract` replaces the job's
        CONTRACT.md, and `verifier` replaces verify.run_and_verify (every re-run, try_fix included;
        the harness then pushes no cluster config itself)."""
        self.t0 = self.clock()
        end = self.t0 + self.cfg.budget_s
        self.verifier = verifier
        if evidence is not None:
            ev = evidence
        else:
            ev = await collect_evidence(self.ex, instruction, self.root)
        self.audit("collect", latest_job=ev.latest_job, job=ev.job_name, given=evidence is not None,
                   sections={s.name: len(s.text) for s in ev.sections})
        pristine = await self._snapshot()
        self.pristine = pristine
        if contract is None:
            path = shlex.quote(self._abs(f"jobs/{ev.job_name}/CONTRACT.md"))
            code, ctext = await self.ex.run(f"cat {path}", 20)
            contract = parse_contract(ctext if code == 0 else "")
        self.audit("contract", contract=contract.__dict__)
        self.job, self.instruction = ev.job_name, instruction
        history: list[str] = []
        last_diag: Optional[dict[str, Any]] = None
        applied_diag: Optional[dict[str, Any]] = None
        applied_notes = self.applied_notes
        for rnd in range(1, self.cfg.max_rounds + 1):
            if end - self.clock() < self.cfg.verify_reserve_s + 60:
                self.out.stop_reason = "time budget"
                break
            if self.out.input_tokens >= self.cfg.max_input_tokens:
                self.out.stop_reason = "token cap"
                break
            self.out.rounds = rnd
            decide_end = min(self.clock() + self.cfg.decide_timeout_s, end - self.cfg.verify_reserve_s)
            self.out.stop_reason = ""
            tries_before = self.out.tries
            dec = await self._decide(instruction, ev, history, contract, pristine, decide_end, rnd)
            if dec is None:
                self.out.stop_reason = self.out.stop_reason or "no decision"
                if self.out.tries > tries_before:
                    history.append(f"Round {rnd} ended ({self.out.stop_reason}) after {self.out.tries - tries_before} "
                                   "try_fix runs; the last try's edits are applied now (see the git diff).")
                if self.out.stop_reason in RETRYABLE:
                    self.out.dead_rounds += 1
                    note = (f"Round {rnd} ended without a usable decision ({self.out.stop_reason}); nothing "
                            "was changed. Investigate with fewer, targeted reads, then submit real edits.")
                    if self.out.stop_reason == CUT_OFF and self.carried_reasoning:
                        note = (f"Round {rnd} ended because your replies hit the output limit before any tool "
                                "call. Do not reason from scratch again: your reasoning ended like this:\n"
                                f"{self.carried_reasoning}\nStart this round with try_fix on your best hypothesis.")
                    history.append(note)
                    continue
                break
            last_diag = dec.payload
            self.audit("decision", round=rnd, action=dec.action, payload=dec.payload)
            if dec.action == "escalate":
                self.out.escalated = True
                self.out.stop_reason = "escalated"
                break
            if not dec.edits:  # the fix was made with try_fix; keep the best try in /ops
                await self._keep_best_try()
                applied_diag = dec.payload
                await self._write_analysis(dec.payload, applied_notes, self.last_verify, ev.job_name)
                self.out.stop_reason = "submitted after try_fix"
                if self.last_verify is not None and self.last_verify.ok:
                    self.out.stop_reason = "verified"
                break
            assert dec.guard is not None
            ok, note = await self._apply(dec)
            applied_notes += [f"{e.path}: {e.note}" for e in dec.edits if e.note]
            if not ok:
                history.append(f"Round {rnd}: your edits were written but failed the shell syntax check and were "
                               f"reverted:\n{note}")
                continue
            applied_diag = dec.payload
            await self._write_analysis(dec.payload, applied_notes, None, ev.job_name)
            vbudget = min(self.cfg.verify_cap_s, end - self.clock() - 30)
            vr = await self._verify(contract, dec.guard.cluster_changed, vbudget)
            self.last_verify = vr
            self.audit("verify", round=rnd, ok=vr.ok, checks=[c.__dict__ for c in vr.checks],
                       job_ids=vr.job_ids, elapsed_s=vr.elapsed_s)
            await self._write_analysis(dec.payload, applied_notes, vr, ev.job_name)
            if vr.ok:
                self.out.verified = True
                self.out.stop_reason = "verified"
                break
            sec = Section(f"round{rnd}", f"Verification after round {rnd}:\n{vr.summary()}\n\n{vr.evidence}")
            sec.text = sec.text[-12000:]
            ev.sections.append(sec)
            history.append(
                f"Round {rnd}: you diagnosed: {str(dec.payload.get('mechanism', ''))[:600]}\n"
                f"Edits applied: {', '.join(dec.guard.files)}. The job was re-run; verification FAILED:\n"
                f"{vr.summary()}\nThe full output is in evidence/round{rnd} (cite it by line).")
        else:
            self.out.stop_reason = self.out.stop_reason or "round limit"
        if self.tries_log and not (self.last_verify is not None and self.last_verify.ok):
            await self._keep_best_try()  # e.g. time ran out after a worse try than an earlier one
        last_verify = self.last_verify
        self.out.verified = bool(last_verify is not None and last_verify.ok)
        if last_diag is not None and (self.out.escalated or last_verify is None):
            # An escalation after an applied round keeps that round's analysis and adds the outcome.
            base = applied_diag if (self.out.escalated and applied_diag is not None) else last_diag
            note = dict(base)
            if self.out.escalated:
                note["action"] = "escalate"
                note["escalation"] = str(last_diag.get("mechanism", ""))
            await self._write_analysis(note, applied_notes, last_verify, ev.job_name)
        if last_verify is not None:
            self.out.final_checks = [c.__dict__ for c in last_verify.checks]
        q = shlex.quote(self.root)
        code, diff = await self.ex.run(f"git -C {q} diff --stat 2>&1; git -C {q} status --short 2>&1", 20)
        self.out.final_edits = self.final_edits()
        self.out.seconds = round(self.clock() - self.t0, 1)
        self.out.cost_usd = self.cost_usd()
        if self.library is not None and self.lib_usage:
            try:
                self.library.record_trial({n: (c[0], c[1]) for n, c in self.lib_usage.items()}, self.out.verified)
            except OSError as e:
                self.audit("library_error", error=str(e))
        self.audit("final", outcome=self.out.to_json(), diff=diff[-3000:])
        return self.out

    def final_edits(self) -> list[dict[str, Any]]:
        """The net change against the pristine repository: [{"path", "old", "new"}], whole files."""
        out = []
        for rel in sorted(self.applied):
            new = self.applied[rel]
            old = self.pristine.get(rel, self.originals.get(rel))
            if new != old:
                out.append({"path": rel, "old": old, "new": new})
        return out

    def cost_usd(self) -> float:
        o, c = self.out, self.cfg
        cached_price = c.price_in_per_mtok if c.price_cached_in_per_mtok is None else c.price_cached_in_per_mtok
        cached = min(o.cached_input_tokens, o.input_tokens)
        return round(((o.input_tokens - cached) * c.price_in_per_mtok + cached * cached_price
                      + o.output_tokens * c.price_out_per_mtok) / 1e6, 4)

    # ------------------------------------------------------------------ repo

    def _abs(self, rel: str) -> str:
        return f"{self.root.rstrip('/')}/{rel}"

    async def _verify(self, contract: Contract, cluster_changed: bool, budget_s: float) -> VerifyResult:
        """Re-run the job and check it: the caller's verifier if one was given, else BrokenML's."""
        if self.verifier is not None:
            return await self.verifier(cluster_changed, budget_s)
        return await run_and_verify(self.ex, contract, self.job, self.instruction, cluster_changed, budget_s,
                                    fail_fast=self.cfg.fail_fast, repo_root=self.root)

    async def _write_ops(self, files: dict[str, Optional[str]]) -> None:
        """Write (text) or remove (None) repo files, and mirror them into the sandbox's reference
        copy, so a later probe check does not mistake the harness's own writes for a probe's."""
        for rel, text in files.items():
            if text is None:
                await self.ex.run(f"rm -f {shlex.quote(self._abs(rel))}", 10)
            else:
                await self.ex.write_file(self._abs(rel), text)
        if self.sandbox_ready and files:
            await self.ex.run(sandbox.sync_ref_command(files, self.root), 30)

    def _track(self, files: dict[str, Optional[str]]) -> None:
        for rel, text in files.items():
            if text is None or text == self.pristine.get(rel):
                self.applied.pop(rel, None)
            else:
                self.applied[rel] = text

    async def _snapshot(self) -> dict[str, str]:
        code, out = await self.ex.run(f"python3 -c {shlex.quote(_SNAPSHOT_PY)} {shlex.quote(self.root)}", 60)
        try:
            return json.loads(out.strip().splitlines()[-1])
        except (ValueError, IndexError):
            return {}

    async def _read_current(self, paths: list[str]) -> dict[str, Optional[str]]:
        cur: dict[str, Optional[str]] = {}
        for rel in paths:
            q = shlex.quote(self._abs(rel))
            code, out = await self.ex.run(
                f"test -f {q} && python3 -c 'import sys;sys.stdout.write(open(sys.argv[1]).read())' {q}", 20)
            cur[rel] = out if code == 0 else None
        return cur

    async def _apply(self, dec: Decision) -> tuple[bool, str]:
        assert dec.guard is not None
        before = await self._read_current(list(dec.guard.files))
        for rel, text in before.items():  # files the snapshot skipped (large or not UTF-8)
            if rel not in self.pristine and rel not in self.applied and rel not in self.originals:
                self.originals[rel] = text
        await self._write_ops(dict(dec.guard.files))
        problems = []
        for rel in dec.guard.shell_files:
            code, out = await self.ex.run(f"bash -n {shlex.quote(self._abs(rel))} 2>&1", 20)
            if code != 0:
                problems.append(f"{rel}: {out.strip()[-400:]}")
        if problems:
            await self._write_ops(dict(before))
            self.audit("apply", ok=False, problems=problems)
            return False, "\n".join(problems)
        self._track(dict(dec.guard.files))
        self.out.edits_applied += len(dec.edits)
        self.out.code_edits += sum(e.kind.value == "code_edit" for e in dec.edits)
        self.out.config_edits += sum(e.kind.value == "config_edit" for e in dec.edits)
        self.out.files_changed = sorted(set(self.out.files_changed) | set(dec.guard.files))
        self.audit("apply", ok=True, files=list(dec.guard.files), cluster_changed=dec.guard.cluster_changed)
        return True, ""

    async def _write_analysis(self, d: dict[str, Any], notes: list[str], vr: Optional[VerifyResult],
                              job: str) -> None:
        cites = ", ".join(f"{c.get('file')}:{c.get('line')}" for c in d.get("citations") or [] if isinstance(c, dict))
        parts = [
            "# Analysis", "",
            "## Mechanism", str(d.get("mechanism", "")).strip(), "",
            "## Evidence", str(d.get("evidence", "")).strip(), "", f"Cited: {cites}" if cites else "", "",
            "## Principle violated", str(d.get("principle", "")).strip(), "",
        ]
        if notes:
            parts += ["## Changes", *[f"- {n}" for n in notes], ""]
        if vr is not None:
            parts += [f"## Check on the live cluster (job `{job}` re-run from {self.root})", "```", vr.summary(),
                      "```", ""]
        if d.get("action") == "escalate":
            parts += ["## Outcome", f"Escalated: the harness found no further fix inside {self.root} and the contract.",
                      str(d.get("escalation", "")).strip(), ""]
        if not self.cfg.analysis_file:
            return
        try:
            await self._write_ops({self.cfg.analysis_file: "\n".join(parts)})
        except OSError as e:
            self.audit("analysis_write_failed", error=str(e))

    # ------------------------------------------------------------------ decide

    def _user_message(self, instruction: str, ev: Evidence, history: list[str], diff: str, rnd: int,
                      deadline: Optional[float] = None) -> str:
        # Evidence first: it is the same in every round (new sections are appended at its end), so the
        # conversation starts with a stable prefix that the provider's prompt cache can reuse.
        parts = ["# Evidence collected by the harness (cite as evidence/<source>:<line>)", ev.render(), "",
                 f"# Task (round {rnd} of at most {self.cfg.max_rounds})", instruction.strip(), ""]
        if deadline is not None:
            mins = max(0.0, (deadline - self.clock()) / 60)
            parts += ["# Time limit",
                      f"You have {mins:.0f} minutes for this round. Then the harness stops you, and {self.root} "
                      "is graded "
                      "as it is at that moment (the harness then keeps your best try). A try_fix re-runs the job and "
                      "usually takes 1 to 3 minutes. Every tool result shows the time left.", ""]
        if self.library is not None:
            names = ", ".join(sorted(self.lib_tools)) or "none yet"
            parts += ["# Tool library",
                      f"Tools learned on earlier incidents are offered as lib_* tools ({names}). They run in the "
                      "sandbox; use them when their description fits."]
            if self.library_mode == "learn":
                parts += ["When a try_fix has passed, save one or two tools (save_tool) that would have found "
                          "this cause faster: a general check of the kind of problem, not of this task's names."]
            parts += [""]
        if history:
            parts += ["# Earlier rounds", *history, ""]
        parts += [f"# Current `git diff` of {self.root} (the edits applied now)",
                  diff.strip() or "(no changes yet)", "",
                  "Investigate as needed, test fixes with try_fix, then call submit_decision."]
        return "\n".join(parts)

    def _grounded(self, cites: Any, ev: Evidence) -> list[dict[str, Any]]:
        good = []
        if not isinstance(cites, list):
            return good
        for c in cites:
            try:
                f, line = _key(str(c["file"]), self.root), int(c["line"])
            except (KeyError, TypeError, ValueError):
                continue
            sec = next((s for s in ev.sections if s.file == f), None)
            if sec is not None and 1 <= line <= sec.n_lines:
                good.append(c)
            elif any(_key(rf, self.root) == f and lo <= line <= hi for rf, lo, hi in self.read_ranges):
                good.append(c)
        return good

    async def _complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], deadline: float) -> Any:
        last: Optional[Exception] = None
        for attempt in range(2):
            remaining = deadline - self.clock()
            if remaining <= 5:
                raise TimeoutError("decision time budget")
            try:
                resp = await asyncio.wait_for(
                    asyncio.to_thread(self.client.complete, self.system_prompt, messages, tools, remaining),
                    timeout=remaining + 5)
            except Exception as e:  # API error or timeout: one retry
                last = e
                self.audit("llm_error", error=f"{type(e).__name__}: {str(e)[:300]}")
                await asyncio.sleep(3)
                continue
            self.out.llm_calls += 1
            self.out.input_tokens += resp.input_tokens
            self.out.output_tokens += resp.output_tokens
            self.out.cached_input_tokens += getattr(resp, "cached_input_tokens", 0) or 0
            return resp
        raise RuntimeError(f"LLM failed twice: {type(last).__name__}")

    async def _decide(self, instruction: str, ev: Evidence, history: list[str], contract: Contract,
                      pristine: dict[str, str], deadline: float, rnd: int) -> Optional[Decision]:
        code, diff = await self.ex.run(f"git -C {shlex.quote(self.root)} diff 2>&1 | head -300", 20)
        act_specs = for_root([TRY_SPEC, SUBMIT_SPEC], self.root)
        specs = for_root(TOOLS + [PROBE_SPEC], self.root) + self._library_specs() + act_specs
        messages: list[dict[str, Any]] = [
            {"role": "user", "content": self._user_message(instruction, ev, history, diff, rnd, deadline)}]
        n_tools = 0
        repairs = 0
        nudges = 0  # replies in a row with no tool call
        force_action = False  # after a cut-off reply, offer only try_fix and submit_decision
        while True:
            if self.out.input_tokens >= self.cfg.max_input_tokens:
                self.out.stop_reason = "token cap"
                return None
            try:
                act_only = force_action or n_tools >= self.cfg.max_tool_calls
                offered = act_specs if act_only else specs
                resp = await self._complete(messages, offered, deadline)
            except TimeoutError:
                self.out.stop_reason = "decision timeout"
                return None
            except RuntimeError as e:
                self.out.stop_reason = str(e)
                return None
            self.audit("llm", round=rnd, text=(resp.text or "")[:1500],
                       calls=[{"name": c.name, "input": c.input} for c in resp.tool_calls],
                       in_tok=resp.input_tokens, out_tok=resp.output_tokens,
                       stop=getattr(resp, "stop_reason", ""), reasoning_chars=len(getattr(resp, "reasoning", "") or ""))
            if not resp.tool_calls:
                nudges += 1
                cut = getattr(resp, "stop_reason", "") == "length"
                text = resp.text or ""
                if cut:
                    # The provider drops hidden reasoning from the next request, so a cut-off reply would
                    # otherwise leave the model nothing to continue from: it starts over and is cut off again.
                    self.out.cut_offs += 1
                    thought = (getattr(resp, "reasoning", "") or "") + ("\n" + text if text else "")
                    n = self.cfg.carry_reasoning_chars
                    self.carried_reasoning = ("[...] " + thought[-n:]) if len(thought) > n else thought
                    if self.carried_reasoning.strip():
                        text = ("[My reasoning so far; the reply was cut off at the output limit]\n"
                                + self.carried_reasoning)
                if nudges > 2:
                    self.out.stop_reason = CUT_OFF if cut else "model stopped calling tools"
                    return None
                messages.append({"role": "assistant", "text": text, "tool_calls": [], "raw": resp.raw})
                if cut:
                    force_action = True
                    note = ("Your reply hit the output limit before any tool call. Your reasoning so far is above; "
                            "do not start over. Reason in a few sentences at most, then call try_fix with your best "
                            "hypothesis now (or submit_decision). Only these two tools are offered for this turn.")
                else:
                    note = "Call a tool, or call submit_decision with your decision."
                messages.append({"role": "user", "content": note})
                continue
            nudges = 0
            force_action = False
            messages.append({"role": "assistant", "text": resp.text, "tool_calls": list(resp.tool_calls),
                             "raw": resp.raw})
            results = []
            decided: Optional[Decision] = None
            for c in resp.tool_calls:
                args = c.input if isinstance(c.input, dict) else {}
                if c.name == SUBMIT_SPEC["name"]:
                    if decided is not None:
                        results.append({"id": c.id, "content": "ignored: one decision per turn", "is_error": True})
                        continue
                    dec, problem = await self._check_submit(args, ev, contract, pristine)
                    if problem is None:
                        decided = dec
                        results.append({"id": c.id, "content": "accepted", "is_error": False})
                    else:
                        self.out.guard_rejections += 1
                        self.audit("guard_reject", round=rnd, reasons=problem)
                        results.append({"id": c.id, "is_error": True,
                                        "content": f"decision rejected by the guard:\n{problem}\n"
                                                   "Fix it and call submit_decision again."})
                        repairs += 1
                    continue
                if c.name in self.lib_tools or c.name == SAVE_TOOL_SPEC["name"]:
                    if c.name == SAVE_TOOL_SPEC["name"]:
                        text, is_err = await self._save_tool(args)
                    else:
                        text, is_err = await self._lib_call(c.name, args, contract, pristine, deadline, rnd)
                    results.append({"id": c.id, "content": text, "is_error": is_err})
                    self.audit("library", round=rnd, name=c.name, input=args, is_error=is_err, output=text[:1500])
                    continue
                if c.name == PROBE_SPEC["name"]:
                    if n_tools >= self.cfg.max_tool_calls:
                        results.append({"id": c.id, "content": "tool budget for this round is used up; call "
                                                               "try_fix or submit_decision now", "is_error": True})
                        continue
                    n_tools += 1
                    self.out.tool_calls += 1
                    text, is_err = await self._probe(args)
                    results.append({"id": c.id, "content": text, "is_error": is_err})
                    self.audit("probe", round=rnd, input=args, output=text[:1500])
                    continue
                if c.name == TRY_SPEC["name"]:
                    text, is_err = await self._try_fix(args, contract, pristine, deadline, rnd)
                    results.append({"id": c.id, "content": text, "is_error": is_err})
                    continue
                if n_tools >= self.cfg.max_tool_calls:
                    results.append({"id": c.id, "content": "tool budget for this round is used up; call "
                                                           "submit_decision now", "is_error": True})
                    continue
                n_tools += 1
                self.out.tool_calls += 1
                text, is_err = await self._tool(c.name, args)
                results.append({"id": c.id, "content": text, "is_error": is_err})
                self.audit("tool", round=rnd, name=c.name, input=args, is_error=is_err, output=text[:1500])
            left = self.cfg.max_tool_calls - n_tools
            if results:
                note = f"[time left this round: {max(0.0, (deadline - self.clock()) / 60):.1f} minutes"
                if 0 < left <= 10:
                    note += f"; {left} read-only tool calls left, then only try_fix and submit_decision"
                results[-1] = dict(results[-1], content=f"{results[-1]['content']}\n{note}]")
            messages.append({"role": "tool", "results": results})
            if decided is not None:
                return decided
            if repairs > self.cfg.guard_repairs:
                self.out.stop_reason = "guard rejected every decision"
                return None

    async def _check_submit(self, args: dict[str, Any], ev: Evidence, contract: Contract,
                            pristine: dict[str, str]) -> tuple[Optional[Decision], Optional[str]]:
        action = args.get("action")
        if action not in ("edit_and_rerun", "escalate"):
            return None, "action must be edit_and_rerun or escalate"
        for k, n in (("mechanism", 60), ("principle", 25)):
            v = args.get(k)
            if not isinstance(v, str) or len(v.strip()) < n or "placeholder" in v.lower():
                return None, (f"`{k}` must explain the case in full sentences (at least {n} characters, "
                              "no placeholders)")
        cites = self._grounded(args.get("citations"), ev)
        passed = any(t["ok"] for t in self.tries_log)
        if not cites and passed:
            self.audit("ungrounded_citations_accepted", reason="a try_fix passed every check")
        elif not cites:
            return None, ("none of the citations points at a line you were shown (cite evidence/<source>:<line>, "
                          "or a file and line you read with read_file or grep)")
        if action == "escalate":
            return Decision("escalate", args, citations=cites), None
        if not args.get("edits") and self.out.tries > 0:  # keep the edits made with try_fix
            return Decision("edit_and_rerun", args, citations=cites), None
        edits, problems = parse_edits(args.get("edits"))
        if problems:
            return None, "\n".join(problems)
        rels = []
        for e in edits:
            r = normalize_path(e.path, self.root)
            if r is not None:
                rels.append(r)
        current = await self._read_current(sorted(set(rels)))
        verdict = check_edits(edits, current, pristine, contract, repo_root=self.root)
        if not verdict.ok:
            return None, "\n".join(verdict.reasons)
        return Decision("edit_and_rerun", args, edits=edits, guard=verdict, citations=cites), None

    # ------------------------------------------------------------------ try_fix

    async def _try_fix(self, args: dict[str, Any], contract: Contract, pristine: dict[str, str],
                       deadline: float, rnd: int) -> tuple[str, bool]:
        """Guard-check the edits against the try's base (the original repository, or an earlier
        try's result with `build_on`), put /ops into that state, re-run the job, and return the
        result to the model. Tries never pile up: each one is the base plus its own edits."""
        if self.out.tries >= self.cfg.max_tries:
            return f"try_fix limit reached ({self.cfg.max_tries} per task); call submit_decision", True
        base_n = args.get("build_on")
        base: dict[str, str] = {}
        if base_n not in (None, 0, ""):
            try:
                base_n = int(base_n)
                base = dict(self.tries_log[base_n - 1]["state"])
            except (TypeError, ValueError, IndexError):
                done = len(self.tries_log)
                return (f"build_on must name an earlier try (1..{done})" if done else
                        "there is no earlier try to build on; leave build_on out"), True
        else:
            base_n = 0
        edits, problems = parse_edits(args.get("edits"))
        if not problems and not edits:
            problems = ["give at least one edit"]
        verdict: Optional[GuardResult] = None
        if not problems:
            rels = sorted({r for r in (normalize_path(e.path, self.root) for e in edits) if r is not None})
            await self._fill_pristine(rels)
            current = {r: base.get(r, pristine.get(r)) for r in rels}
            verdict = check_edits(edits, current, pristine, contract, repo_root=self.root)
            problems = [] if verdict.ok else list(verdict.reasons)
        if problems or verdict is None:
            self.out.guard_rejections += 1
            self.audit("guard_reject", round=rnd, source="try_fix", reasons="\n".join(problems))
            return "try_fix rejected by the guard; nothing was changed:\n" + "\n".join(problems), True

        state = dict(base)
        state.update(verdict.files)
        state = {r: t for r, t in state.items() if t != pristine.get(r)}
        ok, note, cluster_changed = await self._set_state(state)
        if not ok:
            return f"your edits failed the shell syntax check; {self.root} was put back as it was:\n{note}", True
        self.out.edits_applied += len(edits)
        self.out.code_edits += sum(e.kind.value == "code_edit" for e in edits)
        self.out.config_edits += sum(e.kind.value == "config_edit" for e in edits)
        self.applied_notes += [f"{e.path}: {e.note}" for e in edits if e.note]
        diag = str(args.get("hypothesis", "")).strip()
        await self._write_analysis({"mechanism": diag, "principle": "", "evidence": "", "citations": []},
                                   self.applied_notes, None, self.job)
        vbudget = min(self.cfg.verify_cap_s, deadline - self.clock() - 20)
        if vbudget < 60:
            return "edits applied, but too little time is left to re-run the job; call submit_decision", False
        vr = await self._verify(contract, cluster_changed, vbudget)
        self.last_verify = vr
        self.out.tries += 1
        self.out.tries_passed += int(vr.ok)
        n = self.out.tries
        self.tries_log.append({"n": n, "base": base_n, "state": state, "ok": vr.ok, "verify": vr,
                               "passed": sum(c.ok for c in vr.checks), "total": len(vr.checks)})
        self.audit("try", round=rnd, n=n, base=base_n, ok=vr.ok, files=sorted(state),
                   checks=[c.__dict__ for c in vr.checks], job_ids=vr.job_ids, elapsed_s=vr.elapsed_s)
        vfile = f"try/{n}"
        lines = f"{vr.summary()}\n\n{vr.evidence}".splitlines()
        self.read_ranges.append((vfile, 1, len(lines)))
        body = "\n".join(f"{i:4d}| {line}" for i, line in enumerate(lines, 1))
        head = ("ALL CHECKS PASSED. Call submit_decision with your diagnosis (edits can be empty) to finish; "
                f"the harness keeps this try in {self.root}." if vr.ok else
                "Some checks FAILED. Try again: from the original repository, or build_on an earlier try.")
        made = "the original repository" if not base_n else f"try {base_n}"
        board = "; ".join(f"try {t['n']}: {t['passed']}/{t['total']}{' PASS' if t['ok'] else ''}"
                          for t in self.tries_log)
        cap = self.cfg.try_output_chars
        if len(body) > cap:
            body = body[: cap // 2] + f"\n[... {len(body) - cap} characters cut ...]\n" + body[-cap // 2:]
        return (f"{head}\nThis was try {n}, built on {made}. Checks passed so far: {board}.\n"
                f"Job re-run in {vr.elapsed_s:.0f} s. Result (cite as {vfile}:<line>):\n{body}"), False

    async def _fill_pristine(self, rels: list[str]) -> None:
        """The snapshot skips large or non-UTF-8 files. A file the harness never changed still holds its
        original text in /ops, so read it from there; a missing file stays absent (a new file)."""
        missing = [r for r in rels if r not in self.pristine and r not in self.applied]
        if missing:
            for rel, text in (await self._read_current(missing)).items():
                if text is not None:
                    self.pristine[rel] = text

    async def _set_state(self, state: dict[str, str]) -> tuple[bool, str, bool]:
        """Make /ops hold `state` (changed files over the original repository). Shell scripts must
        pass `bash -n`, else /ops goes back to how it was. Returns (ok, problems, cluster changed)."""
        old = dict(self.applied)
        writes: dict[str, Optional[str]] = {}
        for rel in sorted(set(old) | set(state)):
            want = state.get(rel, self.pristine.get(rel))
            if want != old.get(rel, self.pristine.get(rel)):
                writes[rel] = want
        if not writes:
            return True, "", False
        await self._write_ops(writes)
        problems = []
        for rel, text in writes.items():
            if text is not None and rel.endswith((".sh", ".sbatch", ".bash")):
                code, out = await self.ex.run(f"bash -n {shlex.quote(self._abs(rel))} 2>&1", 20)
                if code != 0:
                    problems.append(f"{rel}: {out.strip()[-400:]}")
        if problems:
            await self._write_ops({rel: old.get(rel, self.pristine.get(rel)) for rel in writes})
            self.audit("apply", ok=False, problems=problems)
            return False, "\n".join(problems), False
        self.applied = dict(state)
        self.out.files_changed = sorted(set(self.out.files_changed) | set(writes))
        self.audit("apply", ok=True, files=sorted(writes))
        return True, "", any(r.startswith("cluster/") for r in writes)

    async def _keep_best_try(self) -> None:
        """At the final decision, leave the best try in /ops: the last one that passed every check,
        else the one that passed the most checks (the later one on a tie)."""
        if not self.tries_log:
            return
        best = max(self.tries_log, key=lambda t: (t["ok"], t["passed"], t["n"]))
        if best["state"] != self.applied:
            ok, note, _ = await self._set_state(best["state"])
            self.audit("keep_best_try", n=best["n"], ok=ok, problems=note)
            if not ok:
                return
        self.last_verify = best["verify"]

    async def _ensure_sandbox(self, reset: bool = False) -> str:
        """Create the sandbox on first use (or refresh it); an error message, or ""."""
        if not self.sandbox_ready:
            code, out = await self.ex.run(sandbox.setup_command(self.root), 180)
            if code != 0:
                return f"could not create the sandbox: {out.strip()[-400:]}"
            self.sandbox_ready = True
        elif reset:
            await self.ex.run(sandbox.reset_command(self.root), 180)
        return ""

    async def _sandbox_exec(self, command: str, timeout_s: int) -> tuple[int, str, list[list[str]]]:
        """Run a command in the sandbox, then restore anything it changed in the real /ops."""
        code, out = await self.ex.run(sandbox.probe_command(command, timeout_s), timeout_s + 15)
        rc, rout = await self.ex.run(sandbox.restore_command(self.root), 60)
        changes = sandbox.parse_restore(rout)
        if changes:
            self.out.probe_restores += 1
            self.audit("probe_restore", changes=changes)
        return code, out, changes

    # ------------------------------------------------------------------ tool library

    def _library_specs(self) -> list[dict[str, Any]]:
        if self.library is None:
            return []
        if not self.lib_tools:
            for e in self.library.usable():
                self.lib_tools[f"lib_{e.name}"] = e
        specs = [e.spec() for e in self.lib_tools.values()]
        return specs + ([for_root(SAVE_TOOL_SPEC, self.root)] if self.library_mode == "learn" else [])

    async def _upload_tool(self, name: str, script: str) -> str:
        path = f"/tmp/mljw-lib/{name}.sh"
        if name not in self._lib_uploaded:
            await self.ex.run("mkdir -p /tmp/mljw-lib", 10)
            await self.ex.write_file(path, script)
            self._lib_uploaded.add(name)
        return path

    async def _lib_call(self, spec_name: str, args: dict[str, Any], contract: Contract, pristine: dict[str, str],
                        deadline: float, rnd: int) -> tuple[str, bool]:
        e = self.lib_tools[spec_name]
        assert self.library is not None
        problem = await self._ensure_sandbox()
        if problem:
            return problem, True
        try:
            path = await self._upload_tool(e.name, self.library.script(e.name))
        except OSError as err:
            return f"could not load the tool: {err}", True
        argv = " ".join(shlex.quote(str(args.get(a["name"], ""))) for a in e.args)
        code, out, changes = await self._sandbox_exec(f"bash {path} {argv}", self.cfg.probe_timeout_s)
        use = self.lib_usage.setdefault(e.name, [0, 0])
        use[0] += 1
        use[1] += int(code != 0)
        self.out.lib_calls += 1
        if e.level == "write":
            edits = parse_edits_output(out) if code == 0 else None
            if edits is None:
                return f"[exit {code}] the write tool printed no edits:\n{self._clip(out)}", True
            text, is_err = await self._try_fix({"hypothesis": f"edits from library tool {e.name}", "edits": edits},
                                               contract, pristine, deadline, rnd)
            return f"Library tool {e.name} proposed {len(edits)} edit(s); they were sent through try_fix:\n{text}", is_err
        self._probe_n += 1
        vfile = f"probe/{self._probe_n}"
        lines = (out.rstrip() or "(no output)").splitlines()
        self.read_ranges.append((vfile, 1, len(lines)))
        body = "\n".join(f"{i:4d}| {line}" for i, line in enumerate(lines, 1))
        note = f" [it changed the real {self.root}; the harness undid it]" if changes else ""
        return self._clip(f"[exit {code}] {e.name} output (cite as {vfile}:<line>){note}:\n{body}"), False

    async def _save_tool(self, args: dict[str, Any]) -> tuple[str, bool]:
        if self.library is None or self.library_mode != "learn":
            return "the library is not accepting new tools in this run", True
        entry, script, problems = ToolLibrary.check_proposal({**args, "_source_task": self.task_id})
        if entry is None:
            return "save_tool rejected; nothing was saved:\n" + "\n".join(problems), True
        if entry.name in self.library.entries() and self.library.entries()[entry.name].status != "retired":
            return f"a tool named {entry.name!r} exists; choose another name", True
        problem = await self._ensure_sandbox()
        if problem:
            return problem, True
        path = f"/tmp/mljw-lib/candidate-{entry.name}.sh"
        await self.ex.run("mkdir -p /tmp/mljw-lib", 10)
        await self.ex.write_file(path, script)
        argv = " ".join(shlex.quote(a) for a in entry.example_args)
        code, out, changes = await self._sandbox_exec(f"bash {path} {argv}", min(60, self.cfg.probe_timeout_s))
        problems = ToolLibrary.validation_problems(entry, code, out, bool(changes))
        self.audit("save_tool", name=entry.name, level=entry.level, ok=not problems, problems=problems,
                   output=out[-1500:])
        if problems:
            return ("save_tool rejected after a validation run; nothing was saved:\n" + "\n".join(problems)
                    + f"\nOutput:\n{self._clip(out)}"), True
        try:
            self.library.add(entry, script)
        except (LibraryError, OSError) as err:
            return f"save_tool failed: {err}", True
        self.out.tools_saved.append(entry.name)
        state = ("it is available on later incidents" if entry.status == "active" else
                 "it waits for a person to approve it before it can be used")
        return f"Saved {entry.name} ({entry.level}); {state}.", False

    async def _probe(self, args: dict[str, Any]) -> tuple[str, bool]:
        """Run a command in the sandbox copy of /ops, then undo anything it changed in the real /ops."""
        command = str(args.get("command", "")).strip()
        if not command:
            return "command is required", True
        try:
            timeout_s = max(5, min(300, int(args.get("timeout_s") or self.cfg.probe_timeout_s)))
        except (TypeError, ValueError):
            timeout_s = self.cfg.probe_timeout_s
        problem = await self._ensure_sandbox(reset=bool(args.get("reset")))
        if problem:
            return problem, True
        code, out, changes = await self._sandbox_exec(command, timeout_s)
        self.out.probes += 1
        note = ""
        if changes:
            listed = ", ".join(f"{c[1]} ({c[0]}, {c[2]})" for c in changes[:12] if len(c) >= 3)
            note = (f"\n[NOTE: the probe changed the real {self.root}; the harness undid it: {listed}. Work in the "
                    f"sandbox (your working directory) and change {self.root} only with try_fix.]")
        self._probe_n += 1
        vfile = f"probe/{self._probe_n}"
        lines = (out.rstrip() or "(no output)").splitlines()
        self.read_ranges.append((vfile, 1, len(lines)))
        body = "\n".join(f"{i:4d}| {line}" for i, line in enumerate(lines, 1))
        cap = self.cfg.probe_output_chars
        if len(body) > cap:
            body = body[: cap * 2 // 3] + f"\n[... {len(body) - cap} characters cut ...]\n" + body[-cap // 3:]
        status = "timed out" if code == 124 else f"exit {code}"
        return f"[{status}] output (cite as {vfile}:<line>):\n{body}{note}", False

    # ------------------------------------------------------------------ tools

    def _clip(self, text: str) -> str:
        n = self.cfg.tool_output_chars
        if len(text) <= n:
            return text
        return text[: n * 2 // 3] + f"\n[... {len(text) - n} characters cut ...]\n" + text[-n // 3:]

    async def _tool(self, name: str, args: dict[str, Any]) -> tuple[str, bool]:
        node = args.get("node") or None
        if node is not None and (not isinstance(node, str) or not NODE_RE.match(node)):
            return f"bad node name {node!r}", True

        def on(cmd: str) -> str:
            if node in (None, "main", "localhost"):
                return cmd
            return f"ssh -o BatchMode=yes -o ConnectTimeout=5 {shlex.quote(node)} {shlex.quote(cmd)}"

        if name == "read_file":
            path = str(args.get("path", ""))
            try:
                start = max(1, int(args.get("start_line") or 1))
                end = int(args.get("end_line") or start + 199)
            except (TypeError, ValueError):
                return "start_line and end_line must be integers", True
            end = max(start, min(end, start + 399))
            q = shlex.quote(path)
            code, out = await self.ex.run(on(f"sed -n '{start},{end}p' {q} | nl -ba -v {start} -w5 -s'| '"), 30)
            if code != 0 or not out.strip():
                code2, err = await self.ex.run(on(f"test -e {q} && wc -l {q} || echo 'no such file'"), 15)
                return f"nothing read from {path} lines {start}-{end}: {err.strip()}", True
            n_read = len(out.rstrip("\n").splitlines())
            self.read_ranges.append((path, start, start + n_read - 1))
            return self._clip(f"{path} lines {start}-{start + n_read - 1}:\n{out}"), False
        if name == "grep":
            pattern, path = str(args.get("pattern", "")), str(args.get("path", ""))
            if not pattern or not path:
                return "pattern and path are required", True
            code, out = await self.ex.run(
                on(f"grep -rnE --binary-files=without-match -- {shlex.quote(pattern)} {shlex.quote(path)} "
                   f"| head -120"), 30)
            for line in out.splitlines():
                m = re.match(r"^([^:]+):(\d+):", line)
                if m:
                    self.read_ranges.append((m.group(1), int(m.group(2)), int(m.group(2))))
            return self._clip(out or "(no matches)"), False
        if name == "run_command":
            try:
                cmd = check_command(str(args.get("command", "")), node)
            except Refused as e:
                return f"refused: {e}", True
            code, out = await self.ex.run(cmd, 120)
            self._cmd_n += 1
            vfile = f"cmd/{self._cmd_n}"
            lines = (out.rstrip() or "(no output)").splitlines()
            self.read_ranges.append((vfile, 1, len(lines)))
            body = "\n".join(f"{i:4d}| {line}" for i, line in enumerate(lines, 1))
            return self._clip(f"[exit {code}] output (cite as {vfile}:<line>):\n{body}"), code != 0
        return f"unknown tool {name}", True
