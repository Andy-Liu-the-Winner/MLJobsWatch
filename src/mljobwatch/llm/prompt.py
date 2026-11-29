"""System prompt, evidence rendering, and the submit_decision tool schema."""

from __future__ import annotations

from typing import Any

from mljobwatch.types import Action, EvidenceStatus, FailureDomain, FixKind, PolicyInput, RetryOutlook

SUBMIT_SPEC: dict[str, Any] = {
    "name": "submit_decision",
    "description": "Submit your final decision. Call exactly once, as your last step.",
    "input_schema": {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": [a.value for a in Action]},
            "fix": {
                "type": ["object", "null"],
                "description": "With retry_with_change (required) or cancel_and_retry (optional: previous_checkpoint only); otherwise null.",
                "properties": {
                    "kind": {"type": "string", "enum": [k.value for k in FixKind]},
                    "value": {"type": "string"},
                },
                "required": ["kind", "value"],
            },
            "failure_domain": {"type": "string", "enum": [d.value for d in FailureDomain]},
            "retry_outlook": {"type": "string", "enum": [o.value for o in RetryOutlook]},
            "evidence_status": {"type": "string", "enum": [s.value for s in EvidenceStatus]},
            "summary": {"type": "string"},
            "citations": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"file": {"type": "string"}, "line": {"type": "integer"}},
                    "required": ["file", "line"],
                },
            },
        },
        "required": [
            "action", "fix", "failure_domain", "retry_outlook",
            "evidence_status", "summary", "citations",
        ],
    },
}

SYSTEM_PROMPT = """\
You are the decision component of a monitor for machine-learning training jobs on a Slurm \
cluster. For one attempt of one run you receive an evidence record, summaries of earlier \
attempts, budget state, detector findings, and the fixes this run permits. You choose what \
the monitor does next.

Actions:
- observe: do nothing now (job is pending, or running and healthy).
- retry: resubmit the job unchanged (it resumes from its newest checkpoint if one exists).
- retry_with_change: resubmit with exactly one fix from the permitted fix menu below.
- cancel_and_retry: the job is still running but is stuck or unhealthy; cancel it and resubmit. If the loss went non-finite and a newer checkpoint postdates the last \
finite loss, you may attach a previous_checkpoint fix (the newest checkpoint at or before that step).
- escalate: stop and hand the run to a human.

Guidance:
- Retrying is the default for failures that may be transient. Escalate early only when the \
evidence shows a retry cannot succeed (for example the same deterministic error recurring at \
the same place after a retry), and say so with retry_outlook=cannot_recover.
- Retry budgets are enforced elsewhere; you do not need to count attempts to protect them. \
Never choose a fix that is not in the permitted menu, and keep values within the stated limits.
- Separate symptom from cause: errors on many ranks can be a cascade from one root failure. \
Look for the earliest failing rank and the first error.
- evidence_status: established = the logs directly show the cause; supported = strong \
indirect evidence; hypothesis = a guess.
- Every decision must cite log lines as {file, line} that you have seen, either in the \
excerpts below or through the tools. Lines in the excerpts are shown as 'file:line| text'. \
Citations you did not see are discarded and your answer is then ignored.

Tools: grep_log, read_lines and metrics_tail read this run's own files only and are limited \
in number. Use them only if the excerpts are not enough. When a "Source status" section is \
present, scheduler_status, node_status, training_status, process_status and storage_status \
return the full observation of that source. A source with status unknown or unavailable \
could not be read: treat it as missing information, never as healthy.

You must finish by calling submit_decision exactly once with: action, fix (object with kind \
and value, or null), failure_domain, retry_outlook, evidence_status, summary (one or two \
sentences), citations. Do not answer in plain text.
"""


def _fix_menu(inp: PolicyInput) -> str:
    run = inp.run
    if not run.allowed_fixes:
        return "none (retry_with_change is not available)"
    lines = []
    for k in run.allowed_fixes:
        if k is FixKind.EXCLUDE_NODE:
            lines.append("- exclude_node: value = comma-separated node names to exclude")
        elif k is FixKind.PREVIOUS_CHECKPOINT:
            lines.append("- previous_checkpoint: value = path of an older checkpoint to resume from")
        elif k is FixKind.MORE_WALLTIME:
            cap = f" (max {run.max_walltime_s} s)" if run.max_walltime_s else ""
            lines.append(f"- more_walltime: value = seconds as a string{cap}")
        elif k is FixKind.MORE_MEMORY:
            cap = f" (max {run.max_mem_gb} GB)" if run.max_mem_gb else ""
            lines.append(f"- more_memory: value = GB as a string{cap}")
        elif k is FixKind.HALVE_BATCH:
            cur = f"current batch size {run.batch_size}, " if run.batch_size else ""
            lines.append(f"- halve_batch: value = new batch size as a string ({cur}use half)")
    return "\n".join(lines)


def render_input(inp: PolicyInput) -> str:
    ev, job = inp.evidence, inp.evidence.job
    o: list[str] = []
    o.append(f"## Attempt {ev.attempt}")
    o.append(
        f"job {job.job_id} state={job.state} phase={job.phase.value} exit_code={job.exit_code} "
        f"signal={job.signal} pending_reason={job.reason} nodes={','.join(job.node_list) or '-'} "
        f"time_limit_s={job.time_limit_s}"
    )
    o.append(
        f"resume_step={ev.resume_step} last_step={ev.last_step} "
        f"last_checkpoint_step={ev.last_checkpoint_step} "
        f"seconds_since_last_metric={ev.seconds_since_last_metric} gpu_util={ev.gpu_util} "
        f"nonfinite_streak={ev.nonfinite_streak} last_finite_step={ev.last_finite_step} first_failing_rank={ev.first_failing_rank}"
    )
    o.append(f"fingerprint root={ev.fingerprint.root!r} entity={ev.fingerprint.entity!r}")
    o.append("checkpoints (newest first): " + (
        ", ".join(f"step {c.step} {c.path}" for c in ev.checkpoints) or "none"))
    if ev.loss_tail:
        tail = ev.loss_tail[-10:]
        o.append("loss tail: " + ", ".join(
            f"{p.step}:{'nan' if not p.finite or p.loss is None else format(p.loss, '.4g')}" for p in tail))
    o.append("\n## Earlier attempts (oldest first)")
    if not inp.history:
        o.append("none")
    for h in inp.history:
        o.append(
            f"- attempt {h.attempt} job {h.job_id} state={h.slurm_state} root={h.fingerprint.root!r} "
            f"entity={h.fingerprint.entity!r} resume_step={h.resume_step} last_step={h.last_step} "
            f"last_ckpt={h.last_checkpoint_step} progress={h.progress.value} nodes={','.join(h.node_list) or '-'} "
            f"action_taken={h.action_taken.value if h.action_taken else None} "
            f"fix={(h.fix.kind.value + '=' + str(h.fix.value)) if h.fix else None} verified={h.verified}"
        )
    b = inp.budget
    o.append("\n## Budget state (enforced elsewhere)")
    o.append(
        f"same_root_no_progress={b.same_root_no_progress}/{b.limits.same_root_no_progress} "
        f"same_root_entity_no_progress={b.same_root_entity_no_progress}/{b.limits.same_root_entity_no_progress} "
        f"job_no_progress={b.job_no_progress}/{b.limits.job_no_progress} "
        f"unknown_progress={b.unknown_progress}/{b.limits.unknown_progress} "
        f"exhausted={list(b.exhausted) or 'none'}"
    )
    o.append("\n## Detector findings")
    o.append("\n".join(f"- {f.name} [{f.severity.value}]: {f.detail}" for f in inp.findings) or "none")
    o.append("\n## Permitted fixes for this run")
    o.append(_fix_menu(inp))
    snap = inp.snapshot or {}
    if snap.get("sources"):
        o.append("\n## Source status (decision-time snapshot)")
        for name in ("scheduler", "resources", "training", "process", "storage"):
            obs = snap["sources"].get(name)
            if obs is None:
                continue
            err = f" error={obs.get('error')!r}" if obs.get("error") else ""
            o.append(f"- {name}: {obs.get('status')}{err}")
        alerts = snap.get("alerts") or []
        o.append("alerts: " + ("; ".join(f"{a['source']}/{a['name']} [{a['severity']}]: {a['detail']}"
                                         for a in alerts[:20]) or "none"))
    o.append("\n## Log excerpts")
    if not ev.excerpts:
        o.append("none")
    for ex in ev.excerpts:
        o.append(f"### {ex.file} lines {ex.start_line}-{ex.end_line} rank={ex.rank} role={ex.role}")
        for i, line in enumerate(ex.lines, ex.start_line):
            o.append(f"{ex.file}:{i}| {line}")
    return "\n".join(o)
