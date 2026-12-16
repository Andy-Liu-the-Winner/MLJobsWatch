"""Process one ticket end to end (integration). See docs/fix_tiers_spec.md, "Flow".

    queued -> running -> awaiting_approval | approved | escalated | failed

1. Check the budget and the repository (a clean git checkout), then open a worktree on the fix
   branch `<branch_prefix><ticket_id>` at the current HEAD. The user's checkout is never written.
2. An approved recipe for the ticket's fingerprint root whose edits still apply is tried first:
   limits check, apply, canary. No LLM call. If it fails, the worktree is reset and the LLM runs.
3. Otherwise (and when an LLM client is given) repair.RepairHarness runs on the worktree with the
   ticket's evidence, a contract built from the run's fix policy, the canary as its verifier, and
   limits taken from what is left of the incident budget.
4. A fix that passed the canary is checked against the tier limits, committed on the fix branch,
   written out as a patch, and either approved automatically (tier <= max_auto_tier) or left for
   a person (`mljobwatch fix approve`). The monitor applies approved tickets on its next pass.

A budget breach, a harness that gives up, or a fix outside the limits ends in `escalated`; an
internal error (git, bad repo) ends in `failed`. The ticket is saved after every transition.
"""

from __future__ import annotations

import asyncio
import os
import time
from typing import Any, Callable, Optional

from .. import audit
from ..evidence import step_times
from ..readers import read_metrics
from ..slurm import SlurmClient
from ..types import RunConfig
from . import budget as budget_mod
from . import canary as canary_mod
from . import gitops, recipes, tickets, tiers
from .model import CanaryResult, FileEdit, FixPolicy, FixTicket, TicketStatus

MAX_SNAPSHOT_BYTES = 400_000
EVIDENCE_CHARS = 30_000


def _fixes_dir(state_dir: str) -> str:
    return tickets.tickets_dir(state_dir)


def _recipes_dir(state_dir: str, pol: FixPolicy) -> str:
    return pol.recipes_dir or os.path.join(state_dir, "recipes")


def _move(state_dir: str, t: FixTicket, to: TicketStatus, now: float, note: str = "", by: str = "harness") -> FixTicket:
    t = tickets.transition(t, to, now, by=by, note=note)
    tickets.save(state_dir, t)
    audit.append(state_dir, audit.scrub({"ts": now, "run_id": t.run_id, "attempt": t.attempt, "kind": "fix",
                                         "fix": {"ticket": t.ticket_id, "to": to.value, "by": by, "note": note}}))
    return t


def _snapshot(root: str) -> dict[str, Optional[str]]:
    out: dict[str, Optional[str]] = {}
    for d, dirs, files in os.walk(root):
        dirs[:] = [x for x in dirs if x not in (".git", "__pycache__", ".mljobwatch-canary")]
        for f in files:
            p = os.path.join(d, f)
            if os.path.islink(p) or f.endswith(".pyc") or os.path.getsize(p) > MAX_SNAPSHOT_BYTES:
                continue
            try:
                with open(p, encoding="utf-8") as fh:
                    out[os.path.relpath(p, root)] = fh.read()
            except (UnicodeDecodeError, OSError):
                pass
    return out


def _baseline_step_s(run: RunConfig) -> Optional[float]:
    try:
        base, _recent = step_times(read_metrics(run.metrics_path, tail=10_000), run.slowdown_window)
    except OSError:
        return None
    return base


def _contract(pol: FixPolicy, files: dict[str, Optional[str]]):
    """The repair guard's contract from the fix policy. Dotted keys and file prefixes the repair
    contract cannot express are checked afterwards by tiers.check_limits."""
    from ..repair.contract import Contract

    frozen = tuple(sorted(p for p in files if any(p == f or p.startswith(f.rstrip("/") + "/") or
                                                  (f.endswith("/") and p.startswith(f)) for f in pol.frozen_files)))
    return Contract(
        yaml_path=pol.config_file,
        frozen_keys=tuple(k for k in pol.frozen_keys if "." not in k),
        bounds={k: v for k, v in pol.bounds.items() if "." not in k},
        frozen_files=frozen,
        max_changed_bytes=pol.max_changed_bytes,
    )


def _evidence_sections(t: FixTicket) -> dict[str, str]:
    secs: dict[str, str] = {}
    if t.escalation_path and os.path.exists(t.escalation_path):
        with open(t.escalation_path, errors="replace") as fh:
            secs["escalation"] = fh.read()[:EVIDENCE_CHARS]
    if t.evidence_text:
        secs["monitor"] = t.evidence_text[:EVIDENCE_CHARS]
    if not secs:
        secs["monitor"] = f"Run {t.run_id} attempt {t.attempt} escalated; fingerprint root: {t.fingerprint_root}"
    return secs


def _instruction(run: RunConfig, t: FixTicket, wt: str) -> str:
    return (f"The training job `{run.run_id}` (attempt {t.attempt}) failed and the monitor escalated it. "
            f"Fingerprint root: {t.fingerprint_root or 'unknown'}. The job is launched with "
            f"{os.path.relpath(canary_mod.canary_script(run, wt), wt) if run.sbatch_script else 'its sbatch script'}. "
            "Find the cause in the repository and fix it; every try is checked with a short canary run.")


def _run_canary(run: RunConfig, slurm: SlurmClient, wt: str, pol: FixPolicy, baseline: Optional[float],
                clock: Callable[[], float], sleep: Callable[[float], None]) -> CanaryResult:
    return canary_mod.run_canary(run, slurm, wt, pol.canary, baseline_step_s=baseline, clock=clock, sleep=sleep)


def _limit_reasons(edits: list[FileEdit], pol: FixPolicy) -> list[str]:
    return tiers.check_limits(edits, pol)


def process_ticket(
    state_dir: str,
    ticket_id: str,
    run: RunConfig,
    slurm: SlurmClient,
    client: Any,  # LLM client for repair.RepairHarness; None = recipes only (no LLM)
    *,
    clock: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
    executor: Any = None,  # repair Executor; default LocalExecutor
) -> FixTicket:
    """queued -> running -> awaiting_approval | approved | escalated | failed. Saves the ticket."""
    t = tickets.load(state_dir, ticket_id)
    pol = run.fix
    if pol is None:
        raise ValueError(f"run {run.run_id} has no fix: section")
    if t.run_id != run.run_id:
        raise ValueError(f"ticket {ticket_id} belongs to run {t.run_id}, not {run.run_id}")
    if t.status is not TicketStatus.QUEUED:
        raise ValueError(f"ticket {ticket_id} is {t.status.value}, not queued")
    t = _move(state_dir, t, TicketStatus.RUNNING, clock())
    bud = budget_mod.BudgetTracker(pol.budget, started_at=clock(), spent=t.cost or None)
    repo = pol.repo_root
    wt = os.path.join(_fixes_dir(state_dir), "worktrees", t.ticket_id)
    try:
        return _process(state_dir, t, run, pol, slurm, client, bud, repo, wt, clock, sleep, executor)
    except gitops.GitError as e:
        t.cost = bud.to_cost(clock())
        return _move(state_dir, t, TicketStatus.FAILED, clock(), note=f"git: {str(e)[:500]}")
    finally:
        try:
            if os.path.exists(wt):
                gitops.remove_worktree(repo, wt)
        except gitops.GitError:
            pass


def _process(state_dir: str, t: FixTicket, run: RunConfig, pol: FixPolicy, slurm: SlurmClient, client: Any,
             bud: budget_mod.BudgetTracker, repo: str, wt: str, clock: Callable[[], float],
             sleep: Callable[[float], None], executor: Any) -> FixTicket:
    def escalate(note: str) -> FixTicket:
        t.cost = bud.to_cost(clock())
        return _move(state_dir, t, TicketStatus.ESCALATED, clock(), note=note)

    over = bud.exceeded(clock())
    if over:
        return escalate(f"budget: {over}")
    if not gitops.is_clean(repo):
        t.cost = bud.to_cost(clock())
        return _move(state_dir, t, TicketStatus.FAILED, clock(), note=f"{repo} has uncommitted changes")
    base = gitops.head(repo)
    branch = f"{pol.branch_prefix}{t.ticket_id}"
    gitops.prepare_worktree(repo, branch, base, wt)
    t.branch, t.base_commit = branch, base
    baseline = _baseline_step_s(run)

    edits: Optional[list[FileEdit]] = None
    result: Optional[CanaryResult] = None
    diagnosis = ""

    # 2. a recipe that worked before
    book = recipes.RecipeBook(_recipes_dir(state_dir, pol))
    recipe = book.lookup(t.fingerprint_root, _snapshot(wt)) if t.fingerprint_root else None
    if recipe is not None:
        reasons = _limit_reasons(recipe.edits, pol)
        if reasons:
            t.notes.append(f"recipe {recipe.recipe_id} skipped: {'; '.join(reasons)}")
        else:
            gitops.apply_edits(wt, recipe.edits)
            result = _run_canary(run, slurm, wt, pol, baseline, clock, sleep)
            bud.charge(gpu_hours=result.gpu_hours)
            if result.ok:
                edits, t.recipe_id = list(recipe.edits), recipe.recipe_id
                diagnosis = f"Applied recipe {recipe.recipe_id} (learned from {recipe.source_ticket})."
            else:
                book.record_outcome(recipe.recipe_id, False)
                t.notes.append(f"recipe {recipe.recipe_id} failed its canary: {'; '.join(result.reasons)}")
                gitops.prepare_worktree(repo, branch, base, wt)  # back to the base for the LLM
                result = None

    # 3. the repair harness
    if edits is None:
        if client is None:
            return escalate("no recipe applies and no LLM client was given")
        over = bud.exceeded(clock())
        if over:
            return escalate(f"budget: {over}")
        edits, result, diagnosis, stop = _run_harness(state_dir, t, run, pol, slurm, client, bud, wt, baseline,
                                                      clock, sleep, executor)
        if edits is None:
            return escalate(f"repair harness: {stop}")

    # 4. limits, commit, tier
    reasons = _limit_reasons(edits, pol)
    if reasons:
        return escalate("fix outside the limits: " + "; ".join(reasons))
    over = bud.exceeded(clock())
    if over:  # the fix passed its canary but cost more than allowed (spec: never apply past budget)
        return escalate(f"budget: {over}")
    tier = tiers.classify_edits(edits, pol)
    t.edits, t.tier, t.diagnosis = edits, int(tier), diagnosis
    t.files_changed = sorted({e.path for e in edits})
    t.canary = result.to_json() if result else None
    msg = (f"mljobwatch fix {t.ticket_id}: {run.run_id} attempt {t.attempt}\n\n"
           f"{(diagnosis or '').strip()[:2000]}\n\nFingerprint root: {t.fingerprint_root}\nTier: {int(tier)}")
    t.commit = gitops.commit_fix(wt, msg)
    t.patch_path = gitops.write_patch(repo, base, t.commit, os.path.join(_fixes_dir(state_dir), f"{t.ticket_id}.patch"))
    t.cost = bud.to_cost(clock())
    if tiers.auto_applicable(tier, pol) and result is not None and result.ok:
        t.approved_by = "auto"
        return _move(state_dir, t, TicketStatus.APPROVED, clock(), note=f"tier {int(tier)} fix passed its canary")
    return _move(state_dir, t, TicketStatus.AWAITING_APPROVAL, clock(),
                 note=f"tier {int(tier)} fix needs a person: mljobwatch fix approve {t.ticket_id} --by NAME")


def _run_harness(state_dir: str, t: FixTicket, run: RunConfig, pol: FixPolicy, slurm: SlurmClient, client: Any,
                 bud: budget_mod.BudgetTracker, wt: str, baseline: Optional[float], clock: Callable[[], float],
                 sleep: Callable[[float], None], executor: Any
                 ) -> tuple[Optional[list[FileEdit]], Optional[CanaryResult], str, str]:
    from ..repair.executor import LocalExecutor
    from ..repair.loop import RepairConfig, RepairHarness
    from ..repair.prompt import GENERIC_SYSTEM_PROMPT
    from ..repair.sources import Evidence

    lim = bud.repair_limits(clock())
    cfg = RepairConfig(repo_root=wt, analysis_file=None, system_prompt=GENERIC_SYSTEM_PROMPT.format(root=wt),
                       max_rounds=max(1, int(lim["max_rounds"])), max_input_tokens=int(lim["max_input_tokens"]),
                       budget_s=float(lim["budget_s"]),
                       verify_cap_s=float(pol.canary.timeout_s), verify_reserve_s=min(float(pol.canary.timeout_s), 200.0))
    results: list[CanaryResult] = []
    verifier = canary_mod.as_verifier(run, slurm, wt, pol.canary, baseline_step_s=baseline, clock=clock,
                                      sleep=sleep, on_result=results.append)
    harness = RepairHarness(executor or LocalExecutor(), client, cfg,
                            audit_path=_audit_path(state_dir, t), task_id=t.ticket_id)
    ev = Evidence.from_sections(run.run_id, _evidence_sections(t))
    out = asyncio.run(harness.run(_instruction(run, t, wt), evidence=ev, contract=_contract(pol, _snapshot(wt)),
                                  verifier=verifier))
    bud.charge(gpu_hours=sum(r.gpu_hours for r in results), llm_tokens=out.input_tokens + out.output_tokens,
               rounds=out.rounds, usd=out.cost_usd)
    t.notes.append(f"repair: {out.stop_reason}; rounds {out.rounds}, tries {out.tries}, canaries {len(results)}, "
                   f"${out.cost_usd:.3f}")
    if out.escalated or not out.verified or not out.final_edits:
        return None, (results[-1] if results else None), "", out.stop_reason or "not verified"
    edits = [FileEdit(path=e["path"], new=e["new"], old=e.get("old")) for e in out.final_edits]
    passing = [r for r in results if r.ok]
    return edits, (passing[-1] if passing else results[-1] if results else None), _diagnosis(harness), out.stop_reason


def _audit_path(state_dir: str, t: FixTicket):
    from pathlib import Path

    return Path(_fixes_dir(state_dir)) / f"{t.ticket_id}.repair.jsonl"


def _diagnosis(harness: Any) -> str:
    """The model's last diagnosis, from the harness's audit trail when it kept one."""
    path = getattr(harness, "audit_path", None)
    if not path or not os.path.exists(path):
        return ""
    import json

    diag = ""
    with open(path) as fh:
        for line in fh:
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if rec.get("type") == "decision":
                p = rec.get("payload") or {}
                diag = str(p.get("mechanism") or p.get("diagnosis") or p.get("summary") or diag)
    return diag[:4000]
