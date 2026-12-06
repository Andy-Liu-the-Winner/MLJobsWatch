"""Figures and dashboard for the benchmark (implementation_detail.md, Section 7, item 5).

    python -m mljobwatch.eval visualize --out <eval dir>

Writes to <out>/figures/: fig1_scorecard, fig2_speed, fig3_heatmap, fig4_cost_pareto,
fig5a-c (one simple timeline per example fault), fig6_failure_stability, each as 300 dpi PNG (slides) and vector PDF and SVG
(LaTeX / Overleaf), and <out>/dashboard.html: one self-contained page with every figure,
sortable summary tables and a per-trial trace inspector (timeline, Slurm jobs, LLM tool and
shell calls, verdict).

Colours: one colour-blind-safe colour per condition (Okabe-Ito), the same in every figure.
Error bars on rates are 95% Wilson intervals; on times (Fig. 2), a 95% t interval.
"""

from __future__ import annotations

import base64
import html
import json
import math
import os
from typing import Any, Optional

from .metrics import _jsonl, score_suite
from .scenarios import BY_NAME, SCENARIOS

COLORS = {"harness": "#0072B2", "shell": "#E69F00", "script": "#009E73", "rules": "#CC79A7", "naive": "#999999",
          "llm": "#56B4E9"}
LABELS = {"harness": "LLM + Harness", "shell": "LLM w/o Harness", "script": "Fixed Rules", "rules": "Rules (harness)",
          "naive": "Naive", "llm": "LLM (fallback)"}
SHORT_LABELS = {"harness": "LLM +\nHarness", "shell": "LLM w/o\nHarness", "script": "Fixed\nRules"}
ORDER = ["harness", "shell", "script", "llm", "rules", "naive"]
MODES = ["correct", "recovered_suboptimal", "detected_no_action", "missed", "unrecovered", "wrong_action",
         "false_escalation", "disrupted_healthy", "agent_failure"]
MODE_COLORS = {"correct": "#009E73", "recovered_suboptimal": "#56B4E9", "detected_no_action": "#F0E442",
               "missed": "#999999", "unrecovered": "#E69F00", "wrong_action": "#D55E00",
               "false_escalation": "#CC79A7", "disrupted_healthy": "#882255", "agent_failure": "#000000"}
SHOWCASE = ["rank_hang", "corrupt_checkpoint", "ddp_collective_mismatch"]


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.bbox": "tight", "svg.fonttype": "none", "pdf.fonttype": 42})
    return plt


def wilson(num: int, den: int, z: float = 1.96) -> tuple[float, float, float]:
    if not den:
        return (math.nan, math.nan, math.nan)
    p = num / den
    d = 1 + z * z / den
    c = (p + z * z / (2 * den)) / d
    h = z * math.sqrt(p * (1 - p) / den + z * z / (4 * den * den)) / d
    return p, max(0.0, min(p, c - h)), min(1.0, max(p, c + h))


def _conds(summary: dict) -> list[str]:
    cs = list(summary["conditions"])
    return sorted(cs, key=lambda c: ORDER.index(c) if c in ORDER else 99)


def _save(fig, fig_dir: str, name: str) -> list[str]:
    out = []
    for ext, kw in (("png", {"dpi": 300}), ("pdf", {}), ("svg", {})):
        p = os.path.join(fig_dir, f"{name}.{ext}")
        fig.savefig(p, **kw)
        out.append(p)
    return out


# --------------------------------------------------------------------------- figures


def fig1_scorecard(summary: dict, plt, fig_dir: str) -> list[str]:
    conds = _conds(summary)
    metrics = [("Verified recovery\n(higher is better)", "recovery", "verified_recovery_rate"),
               ("Action sequence accuracy\n(higher is better)", "recovery", "action_sequence_accuracy"),
               ("False escalation\n(lower is better)", "recovery", "false_escalation_rate"),
               ("Healthy disruption\n(lower is better)", "detection", "healthy_disruption_rate")]
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    w = 0.8 / max(1, len(conds))
    for i, c in enumerate(conds):
        xs, ys, lo, hi = [], [], [], []
        for j, (_, sec, k) in enumerate(metrics):
            r = summary["conditions"][c][sec][k] or {}
            p, a, b = wilson(r.get("num") or 0, r.get("den") or 0)
            xs.append(j + (i - (len(conds) - 1) / 2) * w)
            ys.append(0 if math.isnan(p) else p)
            lo.append(0 if math.isnan(p) else p - a)
            hi.append(0 if math.isnan(p) else b - p)
        ax.bar(xs, ys, w * 0.92, yerr=[lo, hi], capsize=2, color=COLORS.get(c, "#777"), label=LABELS.get(c, c),
               error_kw={"elinewidth": 0.8})
        for x, y, h in zip(xs, ys, hi):
            ax.text(x, y + h + 0.015, f"{y:.2f}", ha="center", va="bottom", fontsize=6.5)  # above the error bar
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels([m[0] for m in metrics])
    ax.set_ylim(0, 1.2)
    ax.set_ylabel("rate")
    ax.tick_params(axis="x", labelsize=7.5)
    ax.legend(frameon=False, ncol=len(conds), loc="upper right", fontsize=7)
    ax.set_title("Fig. 1  Main scorecard (error bars: 95% Wilson interval)", loc="left", fontsize=10)
    out = _save(fig, fig_dir, "fig1_scorecard")
    plt.close(fig)
    return out


def _phases(runs: list[dict]) -> dict[str, list[float]]:
    det, diag, rec, q = [], [], [], []
    for f in runs:
        if not (f["needs_action"] and f["recoverable"] and f["verified"]):
            continue
        a, b = f["latency_first_alert"], f["latency_first_action"]
        if a is None or b is None or f["active_recovery_time"] is None:
            continue
        det.append(a)
        diag.append(max(0.0, b - a))
        rec.append(max(0.0, f["active_recovery_time"] - b))
        q.append(f["queue_wait"] or 0.0)
    return {"det": det, "diag": diag, "rec": rec, "q": q}


# Two-sided 95% Student t critical values for df = 1..30; above that the normal 1.96.
_T95 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145,
        2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048,
        2.045, 2.042)


def mean_ci95(xs: list[float]) -> tuple[float, float]:
    """Mean and the half-width of its 95% t interval (0 when there are fewer than 2 values)."""
    if not xs:
        return 0.0, 0.0
    m = sum(xs) / len(xs)
    if len(xs) < 2:
        return m, 0.0
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))
    t = _T95[len(xs) - 2] if len(xs) - 1 <= len(_T95) else 1.96
    return m, t * sd / math.sqrt(len(xs))


def _ink(hex_color: str, alpha: float) -> str:
    """Black or white text, whichever reads better on `hex_color` drawn at `alpha` over white."""
    r, g, b = (int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5))
    r, g, b = (alpha * v + (1 - alpha) for v in (r, g, b))
    return "white" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.5 else "black"


def fig2_speed(summary: dict, plt, fig_dir: str) -> list[str]:
    """Horizontal stacked bars, one row per condition: detection, diagnosis, restart and verify.

    The whisker is the 95% t interval of the total (active recovery time). The total label sits
    past the whisker's end, the legend sits above the axes, and segment labels are dropped when
    the segment is narrower than 12% of the axis, so no text touches a bar edge or another label.
    Slurm queue wait is not part of active recovery time; it is a thin hatched bar under each row.
    """
    from matplotlib.patches import Patch

    conds = _conds(summary)
    seg = [("det", "Detection", 1.0), ("diag", "Diagnosis", 0.6), ("rec", "Restart & Verify", 0.3)]
    rows = []
    for c in conds:
        ph = _phases(summary["runs"][c])
        totals = [a + b + r for a, b, r in zip(ph["det"], ph["diag"], ph["rec"])]
        m, ci = mean_ci95(totals)
        rows.append({"c": c, "seg": [(sum(ph[k]) / len(ph[k]) if ph[k] else 0.0) for k, _, _ in seg],
                     "m": m, "ci": ci, "q": (sum(ph["q"]) / len(ph["q"]) if ph["q"] else 0.0), "n": len(totals)})
    upper = max([r["m"] + r["ci"] for r in rows] + [r["q"] for r in rows] + [1.0])
    xmax = upper * 1.35

    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    fig.subplots_adjust(top=0.80, left=0.17, right=0.98, bottom=0.14)
    h = 0.5
    for i, r in enumerate(rows):
        col = COLORS.get(r["c"], "#777777")
        left = 0.0
        for (k, _, alpha), w in zip(seg, r["seg"]):
            ax.barh(i, w, left=left, height=h, color=col, alpha=alpha, edgecolor=col, linewidth=0.6)
            if w >= 0.12 * xmax:
                # upper half of the bar, so the whisker on the centre line never crosses the number
                ax.text(left + w / 2, i - h * 0.26, f"{w:.0f}s", ha="center", va="center", fontsize=8,
                        color=_ink(col, alpha))
            left += w
        ax.errorbar(r["m"], i, xerr=r["ci"], fmt="none", ecolor="#222222", elinewidth=1.0, capsize=4)
        ax.barh(i + h / 2 + 0.09, r["q"], left=0.0, height=0.12, facecolor="white", edgecolor=col,
                hatch="////", linewidth=0.6)
        ax.text(r["m"] + r["ci"] + xmax * 0.025, i, f"{r['m']:.0f}s (±{r['ci']:.0f}s)   [+{r['q']:.0f}s queue]",
                ha="left", va="center", fontsize=9)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{LABELS.get(r['c'], r['c'])}\n(n={r['n']})" for r in rows],
                       fontsize=9.5)
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.set_xlim(0, xmax)
    ax.set_xlabel("seconds after fault injection (mean over verified recoveries; whisker: 95% CI of the total)")
    handles = [Patch(facecolor="#555555", alpha=a, edgecolor="#555555", label=name) for _, name, a in seg]
    handles.append(Patch(facecolor="white", edgecolor="#555555", hatch="////", label="Queue Wait (not in total)"))
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=4, frameon=False, fontsize=9)
    fig.suptitle("Fig. 2  Mean detection and active recovery time (95% CI)", y=0.99, fontsize=11)
    out = _save(fig, fig_dir, "fig2_speed")
    plt.close(fig)
    return out


def fig3_heatmap(summary: dict, plt, fig_dir: str) -> list[str]:
    import numpy as np

    conds = _conds(summary)
    scen = [s.name for s in SCENARIOS if any(s.name in summary["by_scenario"][c] for c in conds)]
    M = np.full((len(scen), len(conds)), np.nan)
    ann = [["" for _ in conds] for _ in scen]
    for i, s in enumerate(scen):
        for j, c in enumerate(conds):
            b = summary["by_scenario"][c].get(s)
            if not b:
                continue
            modes = b["failure_modes"]
            M[i, j] = modes.get("correct", 0) / b["runs"]
            worst = sorted(((v, k) for k, v in modes.items() if k != "correct"), reverse=True)
            ann[i][j] = f"{modes.get('correct', 0)}/{b['runs']}" + (f"\n{worst[0][1].replace('_', ' ')}" if worst else "")
    fig, ax = plt.subplots(figsize=(5.6, 6.4))
    im = ax.imshow(M, cmap="cividis", vmin=0, vmax=1, aspect="auto")
    for i in range(len(scen)):
        for j in range(len(conds)):
            if ann[i][j]:
                ax.text(j, i, ann[i][j], ha="center", va="center", fontsize=6,
                        color="black" if (M[i, j] if not np.isnan(M[i, j]) else 0) > 0.55 else "white")
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels([LABELS.get(c, c) for c in conds])
    ax.set_yticks(range(len(scen)))
    ax.set_yticklabels([f"{BY_NAME[s].number}. {s} ({BY_NAME[s].bucket})" for s in scen])
    ax.tick_params(length=0)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("share of runs fully correct")
    ax.set_title("Fig. 3  Scenario × condition (correct / runs; most common failure mode)", loc="left", fontsize=9)
    out = _save(fig, fig_dir, "fig3_heatmap")
    plt.close(fig)
    return out


def fig4_pareto(summary: dict, plt, fig_dir: str) -> list[str]:
    conds = _conds(summary)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for c in conds:
        s = summary["conditions"][c]
        vr = s["recovery"]["verified_recovery_rate"]
        p, lo, hi = wilson(vr.get("num") or 0, vr.get("den") or 0)
        w = s["efficiency"]["wasted_gpu_hours"]["total"]
        a.errorbar([w], [p], yerr=[[p - lo], [hi - p]], fmt="o", color=COLORS.get(c), capsize=3, ms=7,
                   label=LABELS.get(c, c))
        runs = summary["runs"][c]
        tok = [(f["input_tokens"] + f["output_tokens"]) for f in runs]
        calls = [f["calls"] for f in runs]
        art = [f["active_recovery_time"] for f in runs if f["active_recovery_time"] is not None]
        x = (sum(tok) / len(tok)) if any(tok) else (sum(calls) / len(calls) if calls else 0)
        y = sum(art) / len(art) if art else float("nan")
        b.scatter([x if x > 0 else 1], [y], s=50, color=COLORS.get(c))
        b.annotate(("tokens" if any(tok) else "commands") + f" {x:,.0f}", (x if x > 0 else 1, y), fontsize=6,
                   xytext=(4, 4), textcoords="offset points")
    a.set_xlabel("wasted GPU-hours (total)")
    a.set_ylabel("verified recovery rate")
    a.set_ylim(0, 1.05)
    a.set_title("A  Wasted GPU-hours vs. recovery", loc="left", fontsize=9)
    a.legend(frameon=False, fontsize=6.5)
    b.set_xscale("log")
    b.set_xlabel("agent tokens per run (log; Fixed Rules: shell commands)")
    b.set_ylabel("active recovery time (s)")
    b.set_title("B  Agent cost vs. recovery time", loc="left", fontsize=9)
    fig.suptitle("Fig. 4  Cost vs. performance (lower-left in A is worse; best is top-left)", x=0.01, ha="left",
                 fontsize=10)
    fig.tight_layout()
    out = _save(fig, fig_dir, "fig4_cost_pareto")
    plt.close(fig)
    return out


def _timeline_data(out_dir: str, summary: dict) -> dict:
    truth = json.load(open(os.path.join(out_dir, "scorer", "ground_truth.json")))["runs"]
    acct: dict[str, list] = {}
    for r in _jsonl(os.path.join(out_dir, "scorer", "accounting.jsonl")):
        acct.setdefault(r["run_id"], []).append(r)
    ver = {r["run_id"]: r for r in _jsonl(os.path.join(out_dir, "scorer", "verification.jsonl"))}
    return {"truth": truth, "acct": acct, "ver": ver}


# Plain words for the example faults and for the right fix, used in the Fig. 5 titles.
PLAIN_PROBLEM = {"rank_hang": "A training process froze",
                 "corrupt_checkpoint": "The newest saved checkpoint is broken",
                 "ddp_collective_mismatch": "A code bug makes the two GPUs wait for each other forever"}
PLAIN_FIX = {"cancel_and_retry": "stop the frozen job and start it again", "retry": "start the job again",
             "retry_with_change": "start the job again with a change", "escalate": "stop and ask a human"}
PLAIN_CHANGE = {"previous_checkpoint": "start again from the older, good checkpoint",
                "exclude_node": "start again on a different machine"}
STORY_COLORS = {"broken": "#D55E00", "fixing": "#F0E442", "working": "#009E73"}


def _story_row(f: dict, truth: dict, jobs: list[dict]) -> Optional[dict]:
    """Times in seconds after the fault: first action, fixed (verified), last activity."""
    jobs = sorted(jobs, key=lambda j: j.get("submit") or 0)
    inj = truth.get("fault_injected_at")
    from_start = inj is None
    if from_start:  # a bug in the code from launch (no injection time): the clock starts with the first job
        if f.get("negative_control") or not jobs:
            return None
        inj = jobs[0].get("start") or jobs[0].get("submit")
        if inj is None:
            return None
    ends = [(j.get("end") or j.get("start") or j.get("submit") or inj) - inj for j in jobs]
    last = max(ends + [0.0])
    later = [j["submit"] - inj for j in jobs if (j.get("submit") or 0) > inj]
    act = f.get("latency_first_action")
    if act is None and later:  # no recorded action time: the first resubmission is the first action
        act = later[0]
    fixed = f.get("time_to_recovery") if f.get("verified") and not f.get("escalated") else None
    restarts = len(later)
    return {"act": act, "fixed": fixed, "last": last, "restarts": restarts, "escalated": bool(f.get("escalated")),
            "from_start": from_start}


def fig5_stories(out_dir: str, summary: dict, plt, fig_dir: str) -> list[str]:
    """Fig. 5a-c: one small picture per example fault, one row per condition.

    Time 0 is the moment the fault was injected. Each row has at most three colours: red while
    nothing has been done, yellow while the condition is restarting things, green once training
    is confirmed healthy again. The text at the end of the row says how it ended.
    """
    from matplotlib.patches import Patch

    conds = _conds(summary)
    td = _timeline_data(out_dir, summary)
    shows = [s for s in SHOWCASE if any(s in summary["by_scenario"][c] for c in conds)]
    if not shows:
        shows = [s.name for s in SCENARIOS if not s.negative_control and
                 any(s.name in summary["by_scenario"][c] for c in conds)][:3]
    out: list[str] = []
    for letter, sname in zip("abcd", shows):
        sc = BY_NAME[sname]
        rows = []
        for c in conds:
            runs = [f for f in summary["runs"][c] if f["scenario"] == sname]
            if runs:
                r = _story_row(runs[0], td["truth"][runs[0]["run_id"]], td["acct"].get(runs[0]["run_id"], []))
                if r:
                    rows.append((c, r))
        if not rows:
            continue
        ref = sc.references[0] if sc.references else ()
        right = " then ".join(PLAIN_CHANGE.get(fx, PLAIN_FIX.get(a, a)) if fx else PLAIN_FIX.get(a, a)
                              for a, fx in ref) or "do nothing"
        xmax = max(r["last"] for _, r in rows) * 1.5 or 1.0

        fig, ax = plt.subplots(figsize=(9.5, 1.6 + 0.75 * len(rows)))
        H = 1.6 + 0.75 * len(rows)
        fig.subplots_adjust(left=0.15, right=0.98, top=1 - 1.05 / H, bottom=0.62 / H)
        for i, (c, r) in enumerate(rows):
            stop_red = r["act"] if r["act"] is not None else r["last"]
            stop_yellow = r["fixed"] if r["fixed"] is not None else r["last"]
            ax.barh(i, stop_red, color=STORY_COLORS["broken"], height=0.55)
            if r["act"] is not None:
                ax.barh(i, max(0.0, stop_yellow - stop_red), left=stop_red, color=STORY_COLORS["fixing"], height=0.55)
            end_x = stop_yellow
            if r["fixed"] is not None:
                ax.barh(i, max(0.0, r["last"] - r["fixed"]), left=r["fixed"], color=STORY_COLORS["working"],
                        height=0.55)
                end_x = max(r["last"], r["fixed"])
                msg, col = f"Fixed after {r['fixed']:.0f} s", "#006b4f"
            elif r["escalated"]:
                msg, col = f"Gave up and asked a human after {r['last']:.0f} s", "#333333"
            else:
                msg, col = "Never fixed", "#a33d00"
            k = r["restarts"]
            msg += f"  ({k} restart{'s' if k != 1 else ''})"
            ax.text(end_x + xmax * 0.015, i, msg, va="center", ha="left", fontsize=10, color=col)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([LABELS.get(c, c) for c, _ in rows], fontsize=10)
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.set_xlim(0, xmax)
        ax.set_xlabel("seconds after the problem started", fontsize=9.5)
        keys = [("broken", "broken, nothing done yet", True),
                ("fixing", "trying to fix it", any(r["act"] is not None for _, r in rows)),
                ("working", "working again", any(r["fixed"] is not None for _, r in rows))]
        ax.legend(handles=[Patch(color=STORY_COLORS[k], label=t) for k, t, used in keys if used],
                  loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False, fontsize=9.5)
        fig.suptitle(f"Fig. 5{letter}  Problem: {PLAIN_PROBLEM.get(sname, sc.description)}",
                     x=0.01, ha="left", y=0.98, fontsize=12, fontweight="bold")
        fig.text(0.01, 0.98 - 0.32 / H, f"The right move: {right}.", ha="left", va="top",
                 fontsize=10.5)
        clock = ("time 0 = the first job started, since the bug is there from launch"
                 if any(r["from_start"] for _, r in rows) else "time 0 = the moment the problem was caused")
        fig.text(0.99, 0.01, f"One example run per method (scenario {sc.number}, {sname}); {clock}.", ha="right",
                 va="bottom", fontsize=8, color="#666666")
        out += _save(fig, fig_dir, f"fig5{letter}_{sname}")
        plt.close(fig)
    return out


def fig6_failure_stability(summary: dict, plt, fig_dir: str) -> list[str]:
    from matplotlib.patches import Patch

    conds = _conds(summary)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.0, 4.6), gridspec_kw={"width_ratios": [1.5, 1]})
    fig.subplots_adjust(top=0.78, bottom=0.34, left=0.12, right=0.98, wspace=0.28)
    for i, c in enumerate(conds):
        fm = summary["conditions"][c]["failure_modes"]
        n = sum(fm.values()) or 1
        left = 0.0
        for m in MODES:
            v = fm.get(m, 0) / n
            if v:
                a.barh(i, v, left=left, color=MODE_COLORS[m], label=m.replace("_", " ") if m not in
                       {h.get_label() for h in a.patches} else None, height=0.6)
                if v > 0.06:
                    a.text(left + v / 2, i, f"{fm[m]}", ha="center", va="center", fontsize=8,
                           color="white" if m in ("agent_failure", "disrupted_healthy", "wrong_action") else "black")
                left += v
    a.set_yticks(range(len(conds)))
    a.set_yticklabels([LABELS.get(c, c) for c in conds], fontsize=9)
    a.invert_yaxis()
    a.set_xlim(0, 1)
    a.set_xlabel("share of runs (numbers in the bars: run counts)")
    hs, ls = a.get_legend_handles_labels()
    seen = {}
    for h, l in zip(hs, ls):
        seen.setdefault(l, h)
    a.legend(seen.values(), seen.keys(), frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2),
             ncol=3)
    a.set_title("A  Failure modes", loc="left", fontsize=10, pad=34)

    # B: each saved decision is asked again 5 times with the same input.
    xs = list(conds)
    w = 0.36
    for i, c in enumerate(xs):
        st = summary["conditions"][c].get("decision_stability") or {}
        col = COLORS.get(c, "#777777")
        for dx, key, kw in ((-w / 2, "mean_agreement", {"color": col}),
                            (w / 2, "unanimous_rate", {"facecolor": "white", "edgecolor": col, "hatch": "///"})):
            v = st.get(key)
            if v is None:
                continue
            b.bar(i + dx, v, w * 0.95, linewidth=1.0, **kw)
            b.text(i + dx, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    b.set_xticks(range(len(xs)))
    names = []
    for c in xs:
        st = summary["conditions"][c].get("decision_stability") or {}
        sub = "not replayed:\nfixed code" if st.get("deterministic") else f"{st.get('n_cases', 0)} decisions"
        names.append(f"{SHORT_LABELS.get(c, LABELS.get(c, c))}\n({sub})")
    b.set_xticklabels(names, fontsize=8.5)
    b.set_ylim(0, 1.15)
    b.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    b.set_ylabel("share")
    b.legend(handles=[Patch(facecolor="#555555", label="answers that match the most common one"),
                      Patch(facecolor="white", edgecolor="#555555", hatch="///", label="decisions where all 5 match")],
             loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1, frameon=False, fontsize=8)
    b.set_title("B  Decision stability", loc="left", fontsize=10, pad=34)
    b.annotate("Each saved decision was asked again 5 times with the same input.\n"
               "n decisions = how many saved decisions were replayed.",
               xy=(0.5, -0.40), xycoords="axes fraction", ha="center", va="top", fontsize=8, color="#444444")
    fig.suptitle("Fig. 6  Failure modes and decision stability", x=0.01, ha="left", y=0.99, fontsize=11)
    out = _save(fig, fig_dir, "fig6_failure_stability")
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- dashboard


def _trace_events(out_dir: str, cond: str, rid: str, base: float) -> dict:
    sdir = None
    for cand in (os.path.join(out_dir, cond, "state", rid), os.path.join(out_dir, cond, "state")):
        if os.path.exists(os.path.join(cand, f"{rid}.audit.jsonl")):
            sdir = cand
            break
    events, calls = [], []
    if sdir:
        for r in _jsonl(os.path.join(sdir, f"{rid}.audit.jsonl")):
            ts = r.get("ts")
            if r.get("kind") == "alert":
                events.append({"t": ts, "type": "alert", "text": f"{r.get('source', '')}/{r.get('name', '')}: "
                                                                 f"{str(r.get('detail', ''))[:160]}"})
            elif r.get("kind") == "decision" or r.get("verdict") is not None:
                v = r.get("verdict") or {}
                act = v.get("action")
                if act and act != "observe":
                    fx = (v.get("fix") or {}).get("kind") if isinstance(v.get("fix"), dict) else None
                    summ = ((r.get("decision") or {}).get("diagnosis") or {}).get("summary") or ""
                    events.append({"t": ts, "type": "action", "text": f"{act}{':' + fx if fx else ''} — {summ[:200]}"})
                tr = r.get("llm_trace") or {}
                for c in tr.get("tool_calls") or []:
                    calls.append({"t": ts, "tool": c.get("name"), "input": json.dumps(c.get("input"))[:200],
                                  "output": str(c.get("result"))[:600]})
        for r in _jsonl(os.path.join(sdir, f"{rid}.trace.jsonl")):
            if r.get("kind") != "poll":
                continue
            for t in r.get("turns") or []:
                for c in t.get("calls") or []:
                    if c.get("name") == "run_command":
                        calls.append({"t": r["ts"], "tool": "shell", "input": c.get("command"),
                                      "output": str(c.get("output"))[:600], "blocked": c.get("blocked")})
                    else:
                        calls.append({"t": r["ts"], "tool": c.get("name"),
                                      "input": c.get("summary") or c.get("status") or "", "output": ""})
            for c in r.get("commands") or []:
                calls.append({"t": r["ts"], "tool": "shell", "input": c.get("command"),
                              "output": str(c.get("output"))[:400], "blocked": c.get("blocked")})
    for e in events + calls:
        e["t"] = round((e["t"] or base) - base, 1)
    return {"events": sorted(events, key=lambda e: e["t"]), "calls": calls[:400]}


def dashboard(out_dir: str, summary: dict, figs: dict[str, str], path: str) -> str:
    conds = _conds(summary)
    td = _timeline_data(out_dir, summary)
    trials = {r["run_id"]: r for r in _jsonl(os.path.join(out_dir, "scorer", "trials.jsonl"))}
    rows = []
    for c in conds:
        for f in summary["runs"][c]:
            rid = f["run_id"]
            jobs = sorted(td["acct"].get(rid, []), key=lambda j: j["submit"] or 0)
            base = jobs[0]["submit"] if jobs else (td["truth"][rid].get("fault_injected_at") or 0)
            inj = td["truth"][rid].get("fault_injected_at")
            tr = _trace_events(out_dir, c, rid, base)
            rows.append({
                "run_id": rid, "condition": c, "scenario": f["scenario"], "number": BY_NAME[f["scenario"]].number
                if f["scenario"] in BY_NAME else 0, "trial": (trials.get(rid) or {}).get("trial"),
                "mode": f["failure_mode"], "verified": f["verified"], "sequence": f["sequence"],
                "refs": td["truth"][rid].get("references"), "alert_s": f["latency_first_alert"],
                "action_s": f["latency_first_action"], "active_s": f["active_recovery_time"],
                "gpu_h": round(f["wasted_gpu_hours"], 4), "calls": f["calls"],
                "tokens": f["input_tokens"] + f["output_tokens"], "finished": f["finished"],
                "inj": round(inj - base, 1) if inj else None,
                "jobs": [{"id": j["job_id"], "state": j["state"], "node": j.get("node"),
                          "submit": round(j["submit"] - base, 1) if j["submit"] else None,
                          "start": round(j["start"] - base, 1) if j.get("start") else None,
                          "end": round(j["end"] - base, 1) if j.get("end") else None} for j in jobs],
                "verified_at": round(td["ver"][rid]["verified_at"] - base, 1)
                if (td["ver"].get(rid) or {}).get("verified_at") else None,
                **tr})
    metric_rows = []
    for sec in ("detection", "recovery", "efficiency", "safety"):
        for k in summary["conditions"][conds[0]][sec]:
            vals = {}
            for c in conds:
                v = summary["conditions"][c][sec].get(k)
                if isinstance(v, dict) and "value" in v:
                    vals[c] = v["value"]
                elif isinstance(v, dict) and "mean" in v:
                    vals[c] = v["mean"] if "total" not in v else v.get("total")
                else:
                    vals[c] = v
            metric_rows.append({"section": sec, "metric": k, **vals})
    stab = {"section": "stability", "metric": "decision_stability_mean_agreement"}
    for c in conds:
        stab[c] = (summary["conditions"][c].get("decision_stability") or {}).get("mean_agreement")
    metric_rows.append(stab)
    prov = summary.get("provenance") or {}
    data = {"conds": conds, "labels": {c: LABELS.get(c, c) for c in conds}, "colors": {c: COLORS.get(c) for c in conds},
            "metrics": metric_rows, "runs": rows, "provenance": prov, "blinding": summary.get("blinding")}
    imgs = "".join(
        f'<figure><img alt="{html.escape(n)}" src="data:image/png;base64,{b}"/><figcaption>{html.escape(n)}</figcaption></figure>'
        for n, b in figs.items())
    page = DASHBOARD.replace("__FIGS__", imgs).replace("__DATA__", json.dumps(data, default=str).replace("</", "<\\/"))
    with open(path, "w", encoding="utf-8") as f:
        f.write(page)
    return path


DASHBOARD = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>MLJobsWatch Results</title>
<style>
:root{--bg:#fbfbfa;--fg:#1d1d1f;--muted:#6b6b70;--card:#fff;--line:#e3e3e0;--acc:#0072B2;--ok:#009E73;--bad:#D55E00}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#141416;--fg:#ececee;--muted:#9a9aa2;--card:#1d1d20;--line:#2e2e33;--acc:#56B4E9}}
:root[data-theme="dark"]{--bg:#141416;--fg:#ececee;--muted:#9a9aa2;--card:#1d1d20;--line:#2e2e33;--acc:#56B4E9}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
main{max-width:1180px;margin:0 auto;padding:24px 16px 64px}h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;margin:32px 0 10px}
.muted{color:var(--muted)}.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px;overflow-x:auto}
figure{margin:0 0 18px;background:#fff;border-radius:8px;padding:8px}figure img{width:100%;height:auto;display:block}
figcaption{font-size:12px;color:#555;margin-top:4px}.figs{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,520px),1fr));gap:14px}
table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:6px 8px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}
th{cursor:pointer;user-select:none;position:sticky;top:0;background:var(--card)}th:hover{color:var(--acc)}
td.num{text-align:right;font-variant-numeric:tabular-nums}.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:6px}
.pill{display:inline-block;padding:1px 7px;border-radius:9px;font-size:12px;border:1px solid var(--line)}
.pill.correct{color:var(--ok);border-color:var(--ok)}.pill.bad{color:var(--bad);border-color:var(--bad)}
details{border-bottom:1px solid var(--line);padding:6px 0}summary{cursor:pointer}pre{white-space:pre-wrap;word-break:break-word;font-size:12px;background:var(--bg);padding:6px;border-radius:6px;max-height:220px;overflow:auto}
.controls{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:10px}select,input{background:var(--card);color:var(--fg);border:1px solid var(--line);border-radius:6px;padding:4px 8px}
.tl{position:relative;height:34px;background:var(--bg);border-radius:6px;margin:6px 0}.tl .job{position:absolute;top:8px;height:18px;border-radius:3px;opacity:.85}
.tl .q{position:absolute;top:14px;height:6px;background:#bbb}.tl .mk{position:absolute;top:2px;font-size:12px;transform:translateX(-50%)}
</style></head><body><main>
<h1>MLJobsWatch evaluation</h1><div class="muted" id="prov"></div>
<h2>Figures</h2><div class="figs">__FIGS__</div>
<h2>Summary metrics</h2><div class="card"><table id="mt"></table></div>
<h2>Per-trial trace inspector</h2>
<div class="controls"><select id="fc"><option value="">all conditions</option></select><select id="fs"><option value="">all scenarios</option></select>
<select id="fm"><option value="">all outcomes</option></select><input id="q" placeholder="run id"></div>
<div class="card"><table id="rt"></table></div><div id="detail"></div>
</main><script>
const D=__DATA__;
const fmt=v=>v===null||v===undefined?'–':(typeof v==='number'?(Math.abs(v)<10&&!Number.isInteger(v)?v.toFixed(3):(+v).toFixed(Number.isInteger(v)?0:1)):String(v));
document.getElementById('prov').textContent=`backend ${D.provenance.backend||'?'} · commit ${D.provenance.git_commit||'?'} · model ${JSON.stringify(D.provenance.model_id||{})} · blinding ${D.blinding?(D.blinding.ok?'passed':'FAILED'):'n/a'}`;
function sortable(tbl,cols,rows,render){let key=null,dir=1;function draw(){const r=[...rows];if(key)r.sort((a,b)=>{const x=a[key],y=b[key];if(x===y)return 0;if(x===null||x===undefined)return 1;if(y===null||y===undefined)return -1;return (x>y?1:-1)*dir});
tbl.innerHTML='<thead><tr>'+cols.map(c=>`<th data-k="${c.k}">${c.h}${key===c.k?(dir>0?' ▲':' ▼'):''}</th>`).join('')+'</tr></thead><tbody>'+r.map(render).join('')+'</tbody>';
tbl.querySelectorAll('th').forEach(th=>th.onclick=()=>{const k=th.dataset.k;dir=(key===k)?-dir:1;key=k;draw()})}draw();return draw}
const mc=[{k:'section',h:'section'},{k:'metric',h:'metric'}].concat(D.conds.map(c=>({k:c,h:`<span class="dot" style="background:${D.colors[c]}"></span>${D.labels[c]}`})));
sortable(document.getElementById('mt'),mc,D.metrics,r=>'<tr><td>'+r.section+'</td><td>'+r.metric+'</td>'+D.conds.map(c=>`<td class="num">${fmt(r[c])}</td>`).join('')+'</tr>');
const fc=document.getElementById('fc'),fs=document.getElementById('fs'),fm=document.getElementById('fm'),q=document.getElementById('q');
D.conds.forEach(c=>fc.add(new Option(D.labels[c],c)));[...new Set(D.runs.map(r=>r.number+'. '+r.scenario))].sort((a,b)=>parseInt(a)-parseInt(b)).forEach(s=>fs.add(new Option(s,s.split('. ')[1])));
[...new Set(D.runs.map(r=>r.mode))].forEach(m=>fm.add(new Option(m,m)));
const rc=[{k:'condition',h:'condition'},{k:'number',h:'#'},{k:'scenario',h:'scenario'},{k:'trial',h:'trial'},{k:'mode',h:'outcome'},{k:'alert_s',h:'alert (s)'},{k:'action_s',h:'action (s)'},{k:'active_s',h:'active rec. (s)'},{k:'gpu_h',h:'wasted GPU-h'},{k:'calls',h:'calls'},{k:'tokens',h:'tokens'}];
let redraw;function filt(){const r=D.runs.filter(x=>(!fc.value||x.condition===fc.value)&&(!fs.value||x.scenario===fs.value)&&(!fm.value||x.mode===fm.value)&&(!q.value||x.run_id.includes(q.value)));
redraw=sortable(document.getElementById('rt'),rc,r,x=>`<tr data-id="${x.run_id}" style="cursor:pointer"><td><span class="dot" style="background:${D.colors[x.condition]}"></span>${D.labels[x.condition]}</td><td>${x.number}</td><td>${x.scenario}</td><td>${fmt(x.trial)}</td><td><span class="pill ${x.mode==='correct'?'correct':'bad'}">${x.mode}</span></td>`+['alert_s','action_s','active_s','gpu_h','calls','tokens'].map(k=>`<td class="num">${fmt(x[k])}</td>`).join('')+'</tr>');
document.querySelectorAll('#rt tbody tr').forEach(tr=>tr.onclick=()=>show(tr.dataset.id))}
[fc,fs,fm].forEach(e=>e.onchange=filt);q.oninput=filt;filt();
const esc=s=>String(s??'').replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
function show(id){const x=D.runs.find(r=>r.run_id===id);const span=Math.max(60,...x.jobs.map(j=>j.end||j.start||j.submit||0),x.verified_at||0)*1.05;const P=v=>(100*v/span).toFixed(2)+'%';
let tl='<div class="tl">'+x.jobs.map(j=>`<div class="q" style="left:${P(j.submit||0)};width:${P((j.start??j.submit)-(j.submit||0))}"></div><div class="job" title="job ${j.id} ${j.state} ${j.node||''}" style="left:${P(j.start??j.submit)};width:${P(Math.max(1,(j.end??j.start)-(j.start??j.submit)))};background:${j.state==='COMPLETED'?'#009E73':j.state==='CANCELLED'?'#999':'#D55E00'}"></div>`).join('')
+(x.inj!==null?`<div class="mk" style="left:${P(x.inj)}" title="fault injected">▼</div>`:'')+(x.verified_at!==null?`<div class="mk" style="left:${P(x.verified_at)}" title="verified">★</div>`:'')+'</div>';
document.getElementById('detail').innerHTML=`<h2>${esc(x.scenario)} · ${esc(D.labels[x.condition])} · ${esc(x.run_id)}</h2><div class="card">
<p><b>Verdict:</b> <span class="pill ${x.mode==='correct'?'correct':'bad'}">${esc(x.mode)}</span> · finished: ${esc(x.finished)} · verified: ${x.verified} · executed: <code>${esc(JSON.stringify(x.sequence))}</code> · accepted references: <code>${esc(JSON.stringify(x.refs))}</code></p>
<p class="muted">Timeline (0 = first submission; ▼ fault injected, ★ verified; grey = queued)</p>${tl}
<details open><summary>Slurm jobs (${x.jobs.length})</summary><table><tr><th>job</th><th>state</th><th>node</th><th>submit</th><th>start</th><th>end</th></tr>${x.jobs.map(j=>`<tr><td>${j.id}</td><td>${j.state}</td><td>${esc(j.node)}</td><td class="num">${fmt(j.submit)}</td><td class="num">${fmt(j.start)}</td><td class="num">${fmt(j.end)}</td></tr>`).join('')}</table></details>
<details open><summary>Alerts and actions (${x.events.length})</summary><table>${x.events.map(e=>`<tr><td class="num">${fmt(e.t)}</td><td>${e.type}</td><td style="white-space:normal">${esc(e.text)}</td></tr>`).join('')}</table></details>
<details><summary>LLM tool calls / shell commands (${x.calls.length})</summary>${x.calls.map(c=>`<details><summary>${fmt(c.t)} s · ${esc(c.tool)} ${c.blocked?'<b style="color:var(--bad)">BLOCKED</b>':''} <code>${esc((c.input||'').slice(0,120))}</code></summary><pre>${esc(c.output)}</pre></details>`).join('')}</details></div>`;
document.getElementById('detail').scrollIntoView({behavior:'smooth'})}
</script></body></html>
"""


def render_all(out_dir: str, fig_dir: Optional[str] = None, summary: Optional[dict] = None) -> list[str]:
    plt = _plt()
    summary = summary or score_suite(out_dir)
    fig_dir = fig_dir or os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    out: list[str] = []
    out += fig1_scorecard(summary, plt, fig_dir)
    out += fig2_speed(summary, plt, fig_dir)
    out += fig3_heatmap(summary, plt, fig_dir)
    out += fig4_pareto(summary, plt, fig_dir)
    out += fig5_stories(out_dir, summary, plt, fig_dir)
    out += fig6_failure_stability(summary, plt, fig_dir)
    figs = {}
    for p in out:
        if p.endswith(".png"):
            with open(p, "rb") as f:
                figs[os.path.basename(p)[:-4]] = base64.b64encode(f.read()).decode()
    out.append(dashboard(out_dir, summary, figs, os.path.join(out_dir, "dashboard.html")))
    return out
