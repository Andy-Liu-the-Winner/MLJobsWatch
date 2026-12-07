"""Results for the BrokenML runs: collect Harbor trials, summarise, draw figures, write a report.

    python -m mljobwatch.eval brokenml-report --jobs <brokenml>/runs/jobs --tasks <brokenml>/tasks/test \
        --prefix harness- --prefix terminus- --out results/brokenml

Reads every trial under the Harbor job directories whose name starts with a prefix:
  result.json            agent, task, reward, tokens, cost, timing, exception
  verifier/ctrf.json     the grader's checks (the first failed check says why a trial scored 0)
  agent/repair_outcome.json   the harness's own record (rounds, edits, local verification)
  artifacts/ops          the /ops tree the grader received, compared with the task's pristine /ops
                         to count changed code and config files

Writes runs.json (one row per trial), summary.json, report.md, figures/ (PNG 300 dpi, PDF,
SVG) and dashboard.html. Rates carry 95% Wilson intervals. Cost is computed from tokens at
the given prices for both conditions, so the two are comparable.
"""

from __future__ import annotations

import base64
import html
import json
import os
import tomllib
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from .visualize import _plt, _save, wilson

CONDITIONS = {"mljobwatch-repair": "harness", "terminus-2": "shell", "oracle": "oracle", "nop": "nop"}
LABELS = {"harness": "LLM + Harness (MLJobsWatch repair)", "shell": "LLM w/o Harness (Terminus 2)",
          "oracle": "Reference fix", "nop": "No change"}
SHORT = {"harness": "LLM +\nHarness", "shell": "LLM w/o\nHarness\n(Terminus 2)", "oracle": "Reference", "nop": "No-op"}
COLORS = {"harness": "#0072B2", "shell": "#E69F00", "oracle": "#009E73", "nop": "#999999"}
ORDER = ["harness", "shell", "oracle", "nop"]
CODE_SUFFIXES = (".py", ".sh", ".sbatch", ".bash")
CONFIG_SUFFIXES = (".yaml", ".yml", ".conf", ".env", ".toml", ".json", ".cfg", ".ini")


def _ts(s: Optional[str]) -> Optional[float]:
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _span(d: Optional[dict]) -> Optional[float]:
    if not d:
        return None
    a, b = _ts(d.get("started_at")), _ts(d.get("finished_at"))
    return None if a is None or b is None else round(b - a, 1)


def _tree(root: Path) -> dict[str, bytes]:
    out = {}
    if not root.is_dir():
        return out
    for p in root.rglob("*"):
        if p.is_file() and ".git" not in p.parts and "__pycache__" not in p.parts and p.suffix != ".pyc":
            out[str(p.relative_to(root))] = p.read_bytes()
    return out


def changed_files(ops: Path, pristine: Path) -> Optional[list[str]]:
    if not ops.is_dir() or not pristine.is_dir():
        return None
    a, b = _tree(pristine), _tree(ops)
    return sorted(p for p in set(a) | set(b) if a.get(p) != b.get(p) and p != "ANALYSIS.md")


def _kind(path: str) -> str:
    p = path.lower()
    if p.endswith(CODE_SUFFIXES):
        return "code"
    if p.endswith(CONFIG_SUFFIXES):
        return "config"
    return "other"


def _find_ops(trial: Path) -> Optional[Path]:
    for cand in (trial / "artifacts" / "ops", trial / "artifacts"):
        if (cand / "jobs").is_dir():
            return cand
    for p in trial.rglob("jobs"):
        if p.is_dir() and (p.parent / "RUNBOOK.md").exists():
            return p.parent
    return None


def collect(jobs_dir: str, prefixes: list[str], tasks_dir: str, price_in: float, price_out: float) -> list[dict]:
    rows = []
    for job in sorted(Path(jobs_dir).iterdir()):
        if not job.is_dir() or not any(job.name.startswith(p) for p in prefixes):
            continue
        for trial in sorted(job.iterdir()):
            rj = trial / "result.json"
            if not trial.is_dir() or not rj.exists():
                continue
            r = json.loads(rj.read_text())
            agent = (r.get("agent_info") or {}).get("name") or ""
            cond = CONDITIONS.get(agent, agent)
            task = (r.get("task_name") or "").split("/")[-1]
            ar = r.get("agent_result") or {}
            vr = r.get("verifier_result") or {}
            reward = (vr.get("rewards") or {}).get("reward")
            exc = r.get("exception_info") or None
            checks = []
            ctrf = trial / "verifier" / "ctrf.json"
            if ctrf.exists():
                try:
                    for t in json.loads(ctrf.read_text())["results"]["tests"]:
                        checks.append({"name": t.get("name"), "status": t.get("status"),
                                       "message": (t.get("message") or "")[:300]})
                except (ValueError, KeyError):
                    pass
            first_fail = next((c["name"] for c in checks if c["status"] == "failed"), None)
            tin, tout = ar.get("n_input_tokens") or 0, ar.get("n_output_tokens") or 0
            meta = {}
            tt = Path(tasks_dir) / task / "task.toml"
            if tt.exists():
                meta = tomllib.loads(tt.read_text()).get("metadata", {})
            ops = _find_ops(trial)
            changed = changed_files(ops, Path(tasks_dir) / task / "tests" / "pristine") if ops else None
            repair = None
            ro = trial / "agent" / "repair_outcome.json"
            if ro.exists():
                repair = json.loads(ro.read_text())
            analysis = bool(ops and (ops / "ANALYSIS.md").exists())
            rows.append({
                "job": job.name, "trial": trial.name, "task": task, "condition": cond, "agent": agent,
                "model": ((r.get("agent_info") or {}).get("model_info") or {}).get("name")
                or (r.get("config", {}).get("agent", {}) or {}).get("model_name"),
                "reward": reward, "solved": reward == 1.0,
                "status": "solved" if reward == 1.0 else ("failed" if reward is not None else "error"),
                "exception": (exc or {}).get("exception_type") if isinstance(exc, dict) else None,
                "first_failed_check": first_fail, "checks": checks,
                "input_tokens": tin, "output_tokens": tout,
                "cost_usd": round(tin / 1e6 * price_in + tout / 1e6 * price_out, 5),
                "agent_s": _span(r.get("agent_execution")), "trial_s": _span(r),
                "category": meta.get("category"), "subcategory": meta.get("subcategory"),
                "channel": meta.get("channel"), "difficulty": meta.get("difficulty"), "family": meta.get("family"),
                "changed_files": changed, "analysis_written": analysis,
                "changed_code": sum(_kind(p) == "code" for p in changed or []),
                "changed_config": sum(_kind(p) == "config" for p in changed or []),
                "repair": repair,
            })
    return rows


def _mean(xs: list[float]) -> Optional[float]:
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 3) if xs else None


def summarize(rows: list[dict]) -> dict[str, Any]:
    conds = sorted({r["condition"] for r in rows}, key=lambda c: ORDER.index(c) if c in ORDER else 99)
    out: dict[str, Any] = {"conditions": {}, "tasks": sorted({r["task"] for r in rows})}
    for c in conds:
        rs = [r for r in rows if r["condition"] == c]
        graded = [r for r in rs if r["reward"] is not None]
        n_ok = sum(r["solved"] for r in graded)
        p, lo, hi = wilson(n_ok, len(graded))
        by_cat: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for r in graded:
            by_cat[r["category"] or "?"][0] += r["solved"]
            by_cat[r["category"] or "?"][1] += 1
        edit_shape = Counter()
        for r in graded:
            cc, cf = r["changed_code"], r["changed_config"]
            shape = ("code+config" if cc and cf else "code only" if cc else "config only" if cf
                     else "no change" if r["changed_files"] is not None else "unknown")
            edit_shape[(shape, "solved" if r["solved"] else "failed")] += 1
        s: dict[str, Any] = {
            "trials": len(rs), "graded": len(graded), "errors": len(rs) - len(graded),
            "solved": n_ok, "solve_rate": p, "ci95": [lo, hi],
            "cost_usd_total": round(sum(r["cost_usd"] for r in rs), 4),
            "cost_usd_mean": _mean([r["cost_usd"] for r in rs]),
            "input_tokens_total": sum(r["input_tokens"] for r in rs),
            "output_tokens_total": sum(r["output_tokens"] for r in rs),
            "agent_s_mean": _mean([r["agent_s"] for r in rs]),
            "agent_s_mean_solved": _mean([r["agent_s"] for r in graded if r["solved"]]),
            "analysis_written": sum(r["analysis_written"] for r in rs),
            "first_failed_check": dict(Counter(r["first_failed_check"] or "(none)" for r in graded
                                               if not r["solved"])),
            "by_category": {k: {"solved": v[0], "graded": v[1]} for k, v in sorted(by_cat.items())},
            "edit_shape": {f"{a}|{b}": n for (a, b), n in sorted(edit_shape.items())},
        }
        reps = [r["repair"] for r in rs if r.get("repair")]
        if reps:
            local = [(bool(x.get("verified")), r["solved"]) for r, x in ((r, r["repair"]) for r in graded
                                                                       if r.get("repair"))]
            s["harness"] = {
                "rounds_mean": _mean([x.get("rounds") for x in reps]),
                "llm_calls_mean": _mean([x.get("llm_calls") for x in reps]),
                "tool_calls_mean": _mean([x.get("tool_calls") for x in reps]),
                "guard_rejections_total": sum(x.get("guard_rejections") or 0 for x in reps),
                "code_edits_total": sum(x.get("code_edits") or 0 for x in reps),
                "config_edits_total": sum(x.get("config_edits") or 0 for x in reps),
                "escalated": sum(bool(x.get("escalated")) for x in reps),
                "stop_reasons": dict(Counter(x.get("stop_reason") or "?" for x in reps)),
                "local_verify_vs_grader": {
                    "verified_and_solved": sum(a and b for a, b in local),
                    "verified_not_solved": sum(a and not b for a, b in local),
                    "not_verified_solved": sum(not a and b for a, b in local),
                    "not_verified_not_solved": sum(not a and not b for a, b in local),
                },
            }
        out["conditions"][c] = s
    # Paired view: tasks every condition graded.
    if len(conds) >= 2:
        a, b = conds[0], conds[1]
        res = {}
        for t in out["tasks"]:
            ra = [r for r in rows if r["task"] == t and r["condition"] == a and r["reward"] is not None]
            rb = [r for r in rows if r["task"] == t and r["condition"] == b and r["reward"] is not None]
            if ra and rb:
                res[t] = (ra[0]["solved"], rb[0]["solved"])
        out["paired"] = {
            "conditions": [a, b], "tasks": len(res),
            "both": sum(x and y for x, y in res.values()), "only_" + a: sum(x and not y for x, y in res.values()),
            "only_" + b: sum(y and not x for x, y in res.values()), "neither": sum(not x and not y for x, y in res.values()),
        }
    return out


# --------------------------------------------------------------------------- figures


def _conds(summary: dict) -> list[str]:
    return [c for c in ORDER if c in summary["conditions"]] + [c for c in summary["conditions"] if c not in ORDER]


def fig1_solve_rate(summary, plt, d):
    conds = _conds(summary)
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    for i, c in enumerate(conds):
        s = summary["conditions"][c]
        p, (lo, hi) = s["solve_rate"], s["ci95"]
        ax.barh(i, p, color=COLORS.get(c, "#666"), height=0.6)
        ax.errorbar(p, i, xerr=[[p - lo], [hi - p]], fmt="none", ecolor="black", capsize=3, lw=1)
        ax.text(hi + 0.02, i, f"{s['solved']}/{s['graded']}  ({p:.0%})", va="center", fontsize=8)
    ax.set_yticks(range(len(conds)), [SHORT.get(c, c) for c in conds])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.15)
    ax.set_xlabel("Tasks solved (grader reward = 1), 95% Wilson CI")
    ax.set_title("BrokenML: tasks solved", loc="left", fontsize=10)
    return _save(fig, d, "fig1_solve_rate")


def fig2_task_grid(rows, summary, plt, d):
    conds = _conds(summary)
    cat = {r["task"]: r["category"] or "" for r in rows}
    tasks = sorted(summary["tasks"], key=lambda t: (cat.get(t, ""), t))
    fig, ax = plt.subplots(figsize=(1.6 + 1.3 * len(conds), 0.28 * len(tasks) + 1.0))
    colors = {"solved": "#009E73", "failed": "#D55E00", "error": "#BBBBBB", None: "white"}
    for j, c in enumerate(conds):
        for i, t in enumerate(tasks):
            r = next((x for x in rows if x["task"] == t and x["condition"] == c), None)
            st = r["status"] if r else None
            ax.add_patch(plt.Rectangle((j, i), 0.92, 0.85, color=colors[st]))
            if r and st == "failed" and r["first_failed_check"]:
                ax.text(j + 0.46, i + 0.45, r["first_failed_check"][:34], ha="center", va="center", fontsize=5,
                        color="white")
    ax.set_xlim(0, len(conds))
    ax.set_ylim(len(tasks), 0)
    ax.set_xticks([j + 0.46 for j in range(len(conds))], [SHORT.get(c, c) for c in conds], fontsize=7)
    ax.set_yticks([i + 0.42 for i in range(len(tasks))], [f"{t}  [{cat.get(t, '')}]" for t in tasks], fontsize=6.5)
    ax.tick_params(length=0)
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.set_title("Per task: green solved, red failed (first failed check), grey error", loc="left", fontsize=8)
    return _save(fig, d, "fig2_task_grid")


def fig3_cost_time(rows, summary, plt, d):
    conds = _conds(summary)
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.6))
    for ax, key, label in ((axs[0], "cost_usd", "LLM cost per trial (USD)"),
                           (axs[1], "agent_s", "Agent time per trial (min)")):
        for i, c in enumerate(conds):
            vals = [r[key] for r in rows if r["condition"] == c and r[key] is not None]
            if key == "agent_s":
                vals = [v / 60 for v in vals]
            solved = [r["solved"] for r in rows if r["condition"] == c and r[key] is not None]
            for k, (v, ok) in enumerate(zip(vals, solved)):
                jitter = ((k * 37) % 11 - 5) / 40
                ax.scatter(i + jitter, v, s=14, color=COLORS.get(c, "#666"), alpha=0.9 if ok else 0.35,
                           edgecolors="black" if ok else "none", linewidths=0.4)
            if vals:
                m = sum(vals) / len(vals)
                ax.hlines(m, i - 0.3, i + 0.3, color="black", lw=1.2)
                ax.text(i + 0.33, m, f"{m:.3f}" if key == "cost_usd" else f"{m:.1f}", va="center", fontsize=7)
        ax.set_xticks(range(len(conds)), [SHORT.get(c, c) for c in conds], fontsize=7)
        ax.set_title(label, loc="left", fontsize=9)
        ax.set_xlim(-0.6, len(conds) - 0.2)
    axs[1].text(1.0, -0.32, "filled, outlined dots: solved; faint: not solved; bar: mean", transform=axs[1].transAxes,
                ha="right", fontsize=6.5)
    fig.tight_layout()
    return _save(fig, d, "fig3_cost_time")


def fig4_failed_checks(summary, plt, d):
    conds = _conds(summary)
    names = sorted({k for c in conds for k in summary["conditions"][c]["first_failed_check"]})
    if not names:
        return []
    fig, ax = plt.subplots(figsize=(6.0, 0.32 * len(names) + 1.2))
    h = 0.8 / max(1, len(conds))
    for j, c in enumerate(conds):
        ff = summary["conditions"][c]["first_failed_check"]
        ys = [i + j * h for i in range(len(names))]
        ax.barh(ys, [ff.get(n, 0) for n in names], height=h, color=COLORS.get(c, "#666"), label=LABELS.get(c, c))
    ax.set_yticks([i + 0.4 - h / 2 for i in range(len(names))], names, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("Failed trials whose first failed grader check is this one")
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    ax.set_title("Why trials failed", loc="left", fontsize=10)
    return _save(fig, d, "fig4_failed_checks")


def fig5_edit_shape(summary, plt, d):
    conds = _conds(summary)
    shapes = ["code only", "config only", "code+config", "no change"]
    fig, axs = plt.subplots(1, len(conds), figsize=(3.0 * len(conds), 2.4), sharey=True, squeeze=False)
    for ax, c in zip(axs[0], conds):
        es = summary["conditions"][c]["edit_shape"]
        ok = [es.get(f"{s}|solved", 0) for s in shapes]
        bad = [es.get(f"{s}|failed", 0) for s in shapes]
        ax.bar(range(len(shapes)), ok, color="#009E73", label="solved")
        ax.bar(range(len(shapes)), bad, bottom=ok, color="#D55E00", label="failed")
        ax.set_xticks(range(len(shapes)), shapes, fontsize=7, rotation=20)
        ax.set_title(SHORT.get(c, c).replace("\n", " "), fontsize=8, loc="left")
    axs[0][0].set_ylabel("Trials")
    axs[0][-1].legend(fontsize=7, frameon=False)
    fig.suptitle("What the final /ops changed (vs the task's pristine /ops)", x=0.01, ha="left", fontsize=9)
    fig.tight_layout()
    return _save(fig, d, "fig5_edit_shape")


def fig6_harness_selfcheck(summary, plt, d):
    h = (summary["conditions"].get("harness") or {}).get("harness")
    if not h:
        return []
    m = h["local_verify_vs_grader"]
    grid = [[m["verified_and_solved"], m["verified_not_solved"]],
            [m["not_verified_solved"], m["not_verified_not_solved"]]]
    fig, ax = plt.subplots(figsize=(3.2, 2.6))
    ax.imshow(grid, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(grid[i][j]), ha="center", va="center", fontsize=12)
    ax.set_xticks([0, 1], ["grader: solved", "grader: failed"], fontsize=7)
    ax.set_yticks([0, 1], ["harness check:\npassed", "harness check:\nnot passed"], fontsize=7)
    ax.set_title("Harness's own check vs the grader", loc="left", fontsize=9)
    for s in ax.spines.values():
        s.set_visible(False)
    return _save(fig, d, "fig6_harness_selfcheck")


# --------------------------------------------------------------------------- report


def report_md(rows: list[dict], summary: dict, meta: dict) -> str:
    conds = _conds(summary)
    L = ["# BrokenML results: MLJobsWatch repair harness vs Terminus 2", ""]
    L += [f"Model: `{meta.get('model')}` for both conditions. Tasks: {len(summary['tasks'])} "
          f"({meta.get('task_set', '')}), live-cluster access (`standard` variant), one trial per task "
          "and condition. Grader: BrokenML's own verifier (fresh cluster, fresh data). Cost uses "
          f"${meta.get('price_in')}/${meta.get('price_out')} per million input/output tokens.", ""]
    L += ["## Main numbers", "", "| | " + " | ".join(LABELS.get(c, c) for c in conds) + " |",
          "|---|" + "---|" * len(conds)]

    def row(name, f):
        L.append(f"| {name} | " + " | ".join(f(summary["conditions"][c]) for c in conds) + " |")

    row("Solved (95% CI)", lambda s: f"**{s['solved']}/{s['graded']}** ({s['solve_rate']:.0%}, "
                                     f"{s['ci95'][0]:.0%}-{s['ci95'][1]:.0%})")
    row("Trials with errors (no grade)", lambda s: str(s["errors"]))
    row("LLM cost, all trials (USD)", lambda s: f"{s['cost_usd_total']:.3f}")
    row("LLM cost per trial (USD)", lambda s: f"{s['cost_usd_mean'] or 0:.4f}")
    row("Input / output tokens (total)", lambda s: f"{s['input_tokens_total']:,} / {s['output_tokens_total']:,}")
    row("Agent time per trial (s)", lambda s: f"{s['agent_s_mean'] or 0:.0f}")
    row("ANALYSIS.md written", lambda s: f"{s['analysis_written']}/{s['trials']}")
    L.append("")
    if "paired" in summary:
        p = summary["paired"]
        a, b = p["conditions"]
        L += [f"Paired over {p['tasks']} tasks: both solved {p['both']}, only {LABELS.get(a, a)} "
              f"{p['only_' + a]}, only {LABELS.get(b, b)} {p['only_' + b]}, neither {p['neither']}.", ""]
    h = (summary["conditions"].get("harness") or {}).get("harness")
    if h:
        m = h["local_verify_vs_grader"]
        L += ["## Inside the harness", "",
              f"- Rounds per trial (mean): {h['rounds_mean']}; LLM calls {h['llm_calls_mean']}; "
              f"read-only tool calls {h['tool_calls_mean']}.",
              f"- Edits applied: {h['code_edits_total']} code edits, {h['config_edits_total']} config edits; "
              f"the guard sent back {h['guard_rejections_total']} decisions; {h['escalated']} escalations.",
              f"- Stop reasons: {h['stop_reasons']}.",
              f"- The harness's own live check vs the grader: passed and solved {m['verified_and_solved']}, "
              f"passed but failed {m['verified_not_solved']}, not passed but solved {m['not_verified_solved']}, "
              f"neither {m['not_verified_not_solved']}.", ""]
    L += ["## Per task", "", "| Task | Category | " + " | ".join(SHORT.get(c, c).replace("\n", " ") for c in conds)
          + " |", "|---|---|" + "---|" * len(conds)]
    cat = {r["task"]: r["category"] or "" for r in rows}
    for t in sorted(summary["tasks"], key=lambda t: (cat.get(t, ""), t)):
        cells = []
        for c in conds:
            r = next((x for x in rows if x["task"] == t and x["condition"] == c), None)
            if r is None:
                cells.append("–")
            elif r["status"] == "solved":
                cells.append("solved")
            elif r["status"] == "error":
                cells.append(f"error ({r['exception'] or '?'})")
            else:
                cells.append(f"failed: {r['first_failed_check'] or '?'}")
        L.append(f"| {t} | {cat.get(t, '')} | " + " | ".join(cells) + " |")
    L += ["", "## First failed grader check (failed trials)", ""]
    for c in conds:
        ff = summary["conditions"][c]["first_failed_check"]
        L.append(f"- {LABELS.get(c, c)}: " + (", ".join(f"{k} {v}" for k, v in sorted(ff.items(), key=lambda x: -x[1]))
                                              or "none"))
    L += ["", "## Figures", ""]
    for f in sorted(os.listdir(meta["fig_dir"])) if os.path.isdir(meta["fig_dir"]) else []:
        if f.endswith(".png"):
            L.append(f"![{f}](figures/{f})")
    L += ["", "## Definitions", "",
          "- Solved: BrokenML's verifier wrote reward 1: every check passed on a fresh cluster with fresh data.",
          "- Error: Harbor recorded an exception and no reward (setup or infrastructure); not counted in the rate.",
          "- First failed check: the first `failed` entry in the verifier's ctrf.json.",
          "- Changed files: the /ops the grader received, compared file by file with the task's pristine /ops "
          "(ANALYSIS.md excluded); code = .py/.sh/.sbatch, config = .yaml/.conf/.env/... .",
          "- 95% CI: Wilson interval over graded trials."]
    return "\n".join(L) + "\n"


def dashboard(summary: dict, report: str, fig_dir: str, path: str) -> None:
    imgs = []
    for f in sorted(os.listdir(fig_dir)):
        if f.endswith(".png"):
            b64 = base64.b64encode(open(os.path.join(fig_dir, f), "rb").read()).decode()
            imgs.append(f"<figure><img src='data:image/png;base64,{b64}' style='max-width:100%'>"
                        f"<figcaption>{html.escape(f)}</figcaption></figure>")
    page = ("<!DOCTYPE html><html><head><meta charset='utf-8'><title>BrokenML results</title><style>"
            "body{font-family:system-ui,sans-serif;max-width:1100px;margin:2em auto;padding:0 1em}"
            "pre{white-space:pre-wrap;background:#f6f6f6;padding:1em}figure{margin:2em 0}</style></head><body>"
            f"<h1>BrokenML results</h1>{''.join(imgs)}<h2>Report</h2><pre>{html.escape(report)}</pre>"
            f"<h2>summary.json</h2><pre>{html.escape(json.dumps(summary, indent=1))}</pre></body></html>")
    Path(path).write_text(page)


def build(jobs_dir: str, prefixes: list[str], tasks_dir: str, out: str, price_in: float = 0.22,
          price_out: float = 0.66, task_set: str = "") -> dict:
    rows = collect(jobs_dir, prefixes, tasks_dir, price_in, price_out)
    os.makedirs(out, exist_ok=True)
    fig_dir = os.path.join(out, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    summary = summarize(rows)
    model = sorted({r["model"] for r in rows if r.get("model")})
    meta = {"model": ", ".join(model), "price_in": price_in, "price_out": price_out, "fig_dir": fig_dir,
            "task_set": task_set, "jobs": sorted({r["job"] for r in rows})}
    summary["meta"] = {k: v for k, v in meta.items() if k != "fig_dir"}
    plt = _plt()
    figs = []
    figs += fig1_solve_rate(summary, plt, fig_dir)
    figs += fig2_task_grid(rows, summary, plt, fig_dir)
    figs += fig3_cost_time(rows, summary, plt, fig_dir)
    figs += fig4_failed_checks(summary, plt, fig_dir)
    figs += fig5_edit_shape(summary, plt, fig_dir)
    figs += fig6_harness_selfcheck(summary, plt, fig_dir)
    plt.close("all")
    Path(out, "runs.json").write_text(json.dumps(rows, indent=1, default=str) + "\n")
    Path(out, "summary.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    rep = report_md(rows, summary, meta)
    Path(out, "report.md").write_text(rep)
    dashboard(summary, rep, fig_dir, os.path.join(out, "dashboard.html"))
    return summary


# --------------------------------------------------------------------------- driver

HARNESS_AGENT = "mljobwatch.repair.harbor_agent:MLJobsWatchRepairAgent"
AGENTS = {"harness": HARNESS_AGENT, "shell": "terminus-2"}
PREFIX = {"harness": "harness", "shell": "terminus"}


def spent_usd(jobs_dir: str, prefixes: list[str], price_in: float, price_out: float) -> float:
    total = 0.0
    for job in Path(jobs_dir).iterdir() if Path(jobs_dir).is_dir() else []:
        if not any(job.name.startswith(p) for p in prefixes):
            continue
        for rj in job.glob("*/result.json"):
            try:
                ar = json.loads(rj.read_text()).get("agent_result") or {}
            except ValueError:
                continue
            total += (ar.get("n_input_tokens") or 0) / 1e6 * price_in + (ar.get("n_output_tokens") or 0) / 1e6 * price_out
    return total


def done_trials(jobs_dir: str, run_tag: str) -> set[tuple[str, str]]:
    """(condition, task) pairs that already have a graded or errored trial in this run."""
    out = set()
    for cond, pre in PREFIX.items():
        for job in Path(jobs_dir).glob(f"{pre}-{run_tag}-*"):
            for rj in job.glob("*/result.json"):
                try:
                    r = json.loads(rj.read_text())
                except ValueError:
                    continue
                if r.get("verifier_result") or r.get("exception_info"):
                    out.add((cond, (r.get("task_name") or "").split("/")[-1]))
    return out


def run_matrix(brokenml: str, tasks: list[str], model: str, run_tag: str, budget_usd: float, env_file: str,
               conditions: list[str], price_in: float, price_out: float, log=print,
               library_dir: Optional[str] = None, library_mode: str = "off") -> None:
    """One `bench run` per (task, condition), conditions alternating in order task by task.
    Resumable: pairs with a finished trial are skipped. Stops before the budget is exceeded,
    keeping a margin of one expensive trial. With a library, the harness condition gets
    MLJW_LIBRARY_DIR / MLJW_LIBRARY_MODE (learn: build it on these tasks; use: frozen)."""
    import subprocess

    jobs = os.path.join(brokenml, "runs", "jobs")
    prefixes = [f"{PREFIX[c]}-{run_tag}" for c in conditions]
    env = {k: v for k, v in os.environ.items() if not k.endswith("_BASE_URL")}  # bench run refuses base-URL routes
    for i, task in enumerate(tasks):
        order = conditions if i % 2 == 0 else list(reversed(conditions))
        for cond in order:
            if (cond, task) in done_trials(jobs, run_tag):
                log(f"skip {cond} {task}: already done")
                continue
            spent = spent_usd(jobs, prefixes, price_in, price_out)
            if spent > budget_usd - 1.0:
                log(f"stop: ${spent:.2f} spent of the ${budget_usd:.2f} budget")
                return
            log(f"run {cond} {task} (spent so far ${spent:.3f})")
            cmd = ["uv", "run", "bench", "run", model, task, "--agent", AGENTS[cond], "--env-file", env_file,
                   "--reasoning-effort", "default", "--name", f"{PREFIX[cond]}-{run_tag}"]
            run_env = dict(env)
            if cond == "harness" and library_dir and library_mode != "off":
                run_env["MLJW_LIBRARY_DIR"] = os.path.abspath(library_dir)
                run_env["MLJW_LIBRARY_MODE"] = library_mode
            subprocess.run(cmd, cwd=brokenml, env=run_env, check=False)
    log(f"done: ${spent_usd(jobs, prefixes, price_in, price_out):.3f} spent")
