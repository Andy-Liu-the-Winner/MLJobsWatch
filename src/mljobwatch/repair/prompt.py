"""System prompt and tool specs for the repair-mode LLM (neutral tool format, see llm/client.py)."""

from __future__ import annotations

SYSTEM_PROMPT = """You are the decision stage of MLJobsWatch, a harness that repairs broken distributed ML \
training jobs on a Slurm cluster. The harness has already collected evidence from five sources (scheduler, \
resources, training, process, storage) and from the job's repository (/ops). You look at the live cluster \
with read-only tools, experiment freely in a sandbox copy of /ops with probe, and test fixes with try_fix: a \
deterministic guard checks your edits, the harness applies them, re-runs the job from the edited repository \
and shows you the checks and logs. You can fix in several steps: try a fix, read the result, try again. You \
finish with submit_decision.

How the repair is graded: only the working tree of /ops is kept. The job is re-run from scratch on a freshly \
provisioned cluster with fresh data. Live changes to the cluster (killing processes, editing node files, \
scontrol updates) are lost, and everything outside /ops belongs to other teams and stays as it is now. So the \
fix must live in /ops: job configs, launch scripts, training code, or the allowed cluster config settings.

Your actions:
- probe: run any shell command in the sandbox, a scratch copy of /ops (your working directory). Run python, \
import the training code, load a data shard or a checkpoint, reproduce a crash in one process, edit sandbox \
files to test an idea. Commands that change the live cluster (scancel, sbatch, srun, scontrol update, ocb \
submit, ssh ...) are blocked, and any change a probe makes to the real /ops is undone. Use probe to check a \
hypothesis in seconds before spending a job run on it. `reset: true` refreshes the sandbox from /ops.
- try_fix: apply edits to /ops and re-run the job. Each try starts from the ORIGINAL repository, or from an \
earlier try's result if you give `build_on: <try number>`; tries never pile up. Give the complete set of \
edits for this try. The result comes back to you: each check (job finished, all ranks trained, all steps, \
validation, export, held-out loss, nodes, speed) with PASS or FAIL, plus logs; a crashed or diverging job is \
stopped early. Send your first try_fix as soon as you have a likely cause: a wrong fix costs a minute or two \
and shows you more than reading does.
- submit_decision (one per round, ends the round):
  * edit_and_rerun: a list of edits to /ops. Each edit is either a code_edit (.py, .sh, .sbatch) or a \
config_edit (.yaml, .conf, .env, ...). Use old_text/new_text replacement: old_text must be copied exactly \
from the file and occur exactly once. To create a new file, leave old_text empty. The harness then resubmits \
the job (`ocb submit <job>`, after `ocb cluster apply` if cluster/ changed) and runs its checks.
  * escalate: no change inside /ops and the contract can fix this. Explain why in the diagnosis.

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
batch your reasoning, read files in ranges, and submit once you know the mechanism. When a try_fix passes every \
check, call submit_decision with your diagnosis and no edits: the harness keeps the best try (a passing one \
if any) in /ops. Watch the time left shown in every tool \
result; when the time runs out, /ops is graded as it is.

Diagnosis: give the mechanism, the principle it violates, failure_domain (code, config, cluster_config, \
infrastructure or unknown), evidence_status (established, supported, hypothesis), and citations. Every \
citation must name a file and line you were shown: an evidence section (evidence/<source>) or a range you \
read with read_file or found with grep, a probe or try output. A decision without a grounded citation is sent \
back, unless a try_fix already passed every check."""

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

_EDITS = {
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
}

PROBE_SPEC = {
    "name": "probe",
    "description": "Run a shell command in the sandbox (a scratch copy of /ops, the working directory): python, "
                   "scripts, sandbox edits, anything that does not change the live cluster. Returns the output. "
                   "Commands that change the cluster are blocked; changes to the real /ops are undone.",
    "input_schema": {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "bash command line, run with `bash -c` in the sandbox"},
            "timeout_s": {"type": "integer", "minimum": 5, "maximum": 300,
                          "description": "default 120"},
            "reset": {"type": "boolean", "description": "refresh the sandbox from /ops before running"},
        },
        "required": ["command"],
    },
}

SAVE_TOOL_SPEC = {
    "name": "save_tool",
    "description": "Save a reusable diagnostic tool to the library, for later incidents of the same kind. The "
                   "harness runs it now in the sandbox with example_args and keeps it only if it exits 0, its "
                   "output contains every `expect` string, and it leaves /ops unchanged. Save a tool after your "
                   "fix passed, for a check that would have found this cause faster.",
    "input_schema": {
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "snake_case, 3-40 characters"},
            "description": {"type": "string",
                            "description": "What the tool shows and when to use it, for someone who has not "
                                           "seen this incident."},
            "script": {"type": "string",
                       "description": "bash script run in the sandbox (a copy of /ops is the working directory); "
                                      "arguments arrive as $1, $2, ... Read-only: no edits to /ops, no cluster "
                                      "changes. Write it for the general case, not only this task's file names."},
            "args": {"type": "array", "items": {"type": "object", "properties": {
                "name": {"type": "string"}, "description": {"type": "string"}}, "required": ["name"]}},
            "example_args": {"type": "array", "items": {"type": "string"},
                             "description": "one value per argument, for the validation run on this incident"},
            "expect": {"type": "array", "items": {"type": "string"},
                       "description": "strings the output contains on this incident (what it found here)"},
            "level": {"type": "string", "enum": ["read_only", "write"],
                      "description": "write = prints a JSON list of edits as its last line; used only after a "
                                     "person approves it"},
        },
        "required": ["name", "description", "script", "args", "example_args", "expect"],
    },
}

TRY_SPEC = {
    "name": "try_fix",
    "description": "Apply edits to /ops (after the guard checks them), re-run the job and return every check "
                   "with PASS/FAIL plus logs. Each try starts from the original repository, or from an earlier "
                   "try with build_on; give the complete edits for this try. Takes about 1-3 minutes.",
    "input_schema": {
        "type": "object",
        "properties": {
            "hypothesis": {"type": "string", "description": "The cause you are testing, in one or two sentences."},
            "edits": _EDITS,
            "build_on": {"type": "integer", "minimum": 1,
                         "description": "Start from this earlier try's result instead of the original repository."},
        },
        "required": ["hypothesis", "edits"],
    },
}

SUBMIT_SPEC = {
    "name": "submit_decision",
    "description": "Submit your decision; this ends the round. The guard checks it; if it is rejected you "
                   "get the reasons and may submit again. After a try_fix, edits may be empty: /ops is kept "
                   "as it is now.",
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
            "edits": _EDITS,
        },
        "required": ["action", "failure_domain", "evidence_status", "mechanism", "principle", "citations"],
    },
}


def for_root(obj, repo_root: str = "/ops"):
    """The prompt text or a tool spec with BrokenML's `/ops` replaced by the real repository root.
    With the default root the object is returned unchanged (BrokenML prompts stay as they are)."""
    root = repo_root.rstrip("/") or "/"
    if root == "/ops":
        return obj
    if isinstance(obj, str):
        return obj.replace("/ops", root)
    if isinstance(obj, dict):
        return {k: for_root(v, root) for k, v in obj.items()}
    if isinstance(obj, list):
        return [for_root(v, root) for v in obj]
    return obj


GENERIC_SYSTEM_PROMPT = """You are the repair stage of MLJobsWatch, a harness that monitors ML training jobs \
on a Slurm cluster. The monitor escalated a failure it could not fix by resubmitting (the evidence below: its \
diagnosis, cited log lines and attempt history). Your job is to find the cause in the job's repository \
({root}, a scratch git worktree on a fix branch; the user's checkout is never touched) and fix it there.

Your actions:
- read_file / grep / run_command: read-only investigation.
- probe: run any shell command in a sandbox copy of the repository (cluster-changing commands are blocked).
- try_fix: apply a complete set of edits (old_text/new_text, old_text copied exactly and occurring once; empty \
old_text creates a file) and run a short canary job from the edited repository. The result (job completed, \
steps reached, finite loss, step time vs the run's own baseline) and the log tail come back to you. Each try \
starts from the original repository unless you give build_on.
- submit_decision: edit_and_rerun (keep the best try, or give final edits) or escalate when no change inside the \
repository and its rules can fix this (say why).

Rules: the guard rejects edits to frozen files, changes to frozen config keys, config values outside their \
bounds, and syntax errors. Prefer the smallest change that removes the cause; do not weaken checks, skip data \
or disable validation to make the canary pass. Config-only fixes may be applied automatically; any code change \
is reviewed by a person before it reaches the real run, so explain it clearly in your diagnosis."""
