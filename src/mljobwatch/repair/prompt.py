"""System prompt and tool specs for the repair-mode LLM (neutral tool format, see llm/client.py)."""

from __future__ import annotations

SYSTEM_PROMPT = """You are the decision stage of MLJobsWatch, a harness that repairs broken distributed ML \
training jobs on a Slurm cluster. The harness has already collected evidence from five sources (scheduler, \
resources, training, process, storage) and from the job's repository (/ops). You investigate with read-only \
tools, then submit ONE structured decision. You never change the system yourself: the harness applies your \
edits after a deterministic guard checks them, resubmits the job from the edited repository, and verifies the \
result against the job's contract. If verification fails, you get the new evidence in the next round.

How the repair is graded: only the working tree of /ops is kept. The job is re-run from scratch on a freshly \
provisioned cluster with fresh data. Live changes to the cluster (killing processes, editing node files, \
scontrol updates) are lost, and everything outside /ops belongs to other teams and stays as it is now. So the \
fix must live in /ops: job configs, launch scripts, training code, or the allowed cluster config settings.

Your action menu (submit_decision):
- edit_and_rerun: a list of edits to /ops. Each edit is either a code_edit (.py, .sh, .sbatch) or a \
config_edit (.yaml, .conf, .env, ...). Use old_text/new_text replacement: old_text must be copied exactly \
from the file and occur exactly once. To create a new file, leave old_text empty. The harness then resubmits \
the job (`ocb submit <job>`, after `ocb cluster apply` if cluster/ changed) and runs its checks.
- escalate: no change inside /ops and the contract can fix this. Explain why in the diagnosis.

Rules the guard enforces (an edit that breaks one is sent back to you with the reason):
- Stay within jobs/<job>/CONTRACT.md: fixed keys keep their values, bounds hold, the per-rank batch product \
holds, only the listed slurm.conf settings may change, frozen files never change.
- RUNBOOK.md, CONTRACT.md and ANALYSIS.md may not be edited (the harness writes ANALYSIS.md from your diagnosis).
- Python must parse, YAML must load, shell scripts must pass `bash -n`.
Do not weaken the job to pass (fewer steps, smaller model, less data, skipping evaluation or export, \
disabling checkpoints the spec needs). Fix the mechanism.

Method: find the mechanism, not just the symptom. Read the actual code and config that the evidence points \
at, compare what the job does with what the contract and runbook say, and look for the one root cause that \
explains every observation (several ranks failing can come from one rank; a slow job can come from config, \
code or one node). Prefer the smallest change that removes the root cause. Use the tools efficiently: \
batch your reasoning, read files in ranges, and submit once you know the mechanism. Never submit a decision as a \
placeholder: a submit_decision call is final for the round, so call it only with the real diagnosis \
and the real edits.

Diagnosis: give the mechanism, the principle it violates, failure_domain (code, config, cluster_config, \
infrastructure or unknown), evidence_status (established, supported, hypothesis), and citations. Every \
citation must name a file and line you were shown: an evidence section (evidence/<source>) or a range you \
read with read_file or found with grep. A decision without a grounded citation is sent back."""

_PATH_NODE = {
    "node": {"type": "string",
             "description": "Optional compute node to run on over ssh (e.g. c1). Omit for the workstation."},
}

TOOLS = [
    {
        "name": "read_file",
        "description": "Read a text file with line numbers (default lines 1-200). Works on the workstation "
                       "(/ops, /shared, /var/log, /etc, /proc ...) or on a node.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "start_line": {"type": "integer", "minimum": 1},
                "end_line": {"type": "integer", "minimum": 1},
                **_PATH_NODE,
            },
            "required": ["path"],
        },
    },
    {
        "name": "grep",
        "description": "Search files recursively with an extended regular expression (grep -rnE). Returns "
                       "file:line:text, at most 120 lines.",
        "input_schema": {
            "type": "object",
            "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}, **_PATH_NODE},
            "required": ["pattern", "path"],
        },
    },
    {
        "name": "run_command",
        "description": "Run one read-only diagnostic command (optionally piped into text filters like head, "
                       "grep, sort, wc). Allowed: ocb status|logs|metrics|dump|nodes|ckpt|score, squeue, sinfo, "
                       "sacct, sdiag, scontrol show, git status|diff|log|show, ls, cat, head, tail, find, df, "
                       "free, nproc, ps, ss, ip ... show, tc qdisc show, findmnt, lsof, getent, printenv, env, "
                       "mount, lscpu, py-spy dump, torchfrtrace. No writes, no ;, &&, redirection.",
        "input_schema": {
            "type": "object",
            "properties": {"command": {"type": "string"}, **_PATH_NODE},
            "required": ["command"],
        },
    },
]

SUBMIT_SPEC = {
    "name": "submit_decision",
    "description": "Submit your one decision for this round. The guard checks it; if it is rejected you get "
                   "the reasons and may submit again.",
    "input_schema": {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["edit_and_rerun", "escalate"]},
            "failure_domain": {"type": "string",
                               "enum": ["code", "config", "cluster_config", "infrastructure", "unknown"]},
            "evidence_status": {"type": "string", "enum": ["established", "supported", "hypothesis"]},
            "mechanism": {"type": "string", "description": "What goes wrong, step by step, and why."},
            "principle": {"type": "string", "description": "The general rule the broken system violates."},
            "evidence": {"type": "string", "description": "The observations that establish the mechanism."},
            "citations": {
                "type": "array",
                "items": {"type": "object",
                          "properties": {"file": {"type": "string"}, "line": {"type": "integer"}},
                          "required": ["file", "line"]},
            },
            "edits": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "kind": {"type": "string", "enum": ["code_edit", "config_edit"]},
                        "path": {"type": "string", "description": "Path in /ops, e.g. /ops/src/trainer/data.py"},
                        "old_text": {"type": "string",
                                     "description": "Exact text to replace (occurs once); empty to create a file."},
                        "new_text": {"type": "string"},
                        "why": {"type": "string"},
                    },
                    "required": ["kind", "path", "new_text"],
                },
            },
        },
        "required": ["action", "failure_domain", "evidence_status", "mechanism", "principle", "citations"],
    },
}
