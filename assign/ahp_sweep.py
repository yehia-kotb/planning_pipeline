"""Sensitivity of the assignment to the AHP weights (no training, a few minutes on CPU).

    python -m assign.ahp_sweep --config configs/assign.yaml [--step 0.1]

Evaluates every weight vector beta = (cost, duration, risk) on a grid over the
simplex (step 0.1 -> 66 combinations) with the Hungarian assignment on Phi's
predictions, on the Jira test windows and the unseen projects. For each beta:
  - predicted hours, cost and defects per task of the assignment
  - rank of the real assignee under the scores (hit@1, MRR): outcome-free
The default weights from configs/assign.yaml (equal weights) are evaluated too and marked.
Outputs: <out_dir>/ahp_sweep.csv and paper/figures/ahp_sensitivity.pdf|png
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

from .ahp import ahp_from_config
from .jira_eval import build_window, evaluate_assignment, ranking_metrics
from .solvers import hungarian


def grid(step):
    n = int(round(1 / step))
    return [(i / n, j / n, (n - i - j) / n) for i in range(n + 1) for j in range(n + 1 - i)]


def evaluate(by_win, cfg, beta, crit=None):
    jc = cfg["jira"]
    acc = {sp: defaultdict(float) for sp in ("test", "test_project")}
    ranks = {sp: [] for sp in acc}
    for (sp, _), rows in by_win.items():
        if sp not in acc:
            continue
        W = build_window(rows, cfg, cfg["rates"], np.asarray(beta, float), crit)
        if len(W["emps"]) < 2:
            continue
        slots = jc["hungarian_slots"] or int(W["cap"][0]) if jc["capacity_mode"] == "tasks" else jc["hungarian_slots"] or 3
        a = hungarian(W["S"]["phi"], slots)
        for k, v in evaluate_assignment(W, a).items():
            acc[sp][k] += v
        acc[sp]["windows"] += 1
        ranks[sp].extend(ranking_metrics(W, "phi")[0])
    out = {}
    for sp, t in acc.items():
        if not t["windows"]:
            continue
        nt = t["n_tasks"] or 1
        r = np.array([x[0] for x in ranks[sp]]) if ranks[sp] else np.array([np.nan])
        out[sp] = {"hours": t["pred_hours"] / nt, "cost": t["pred_cost"] / nt, "defects": t["pred_defects"] / nt,
                   "violations": t["capacity_violations"] / t["windows"],
                   "hit1": float(np.mean(r == 1)), "mrr": float(np.mean(1 / r))}
    return out


def plot(rows, expert, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print("no plot:", e)
        return
    t = [r for r in rows if r["split"] == "test"]
    x = np.array([r["b_cost"] + 0.5 * r["b_duration"] for r in t])      # barycentric -> 2-D
    y = np.array([r["b_duration"] * np.sqrt(3) / 2 for r in t])
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.5))
    for ax, key, title, cmap in [(axes[0], "hours", "Predicted hours/task", "viridis_r"),
                                 (axes[1], "cost", "Predicted cost/task", "viridis_r"),
                                 (axes[2], "mrr", "MRR of real assignee", "viridis")]:
        sc = ax.scatter(x, y, c=[r[key] for r in t], cmap=cmap, s=38, marker="h", linewidths=0)
        ax.plot([0, 1, 0.5, 0], [0, 0, np.sqrt(3) / 2, 0], color="0.6", lw=0.8)
        ax.text(-0.04, -0.07, "risk", ha="center", fontsize=7)
        ax.text(1.04, -0.07, "cost", ha="center", fontsize=7)
        ax.text(0.5, np.sqrt(3) / 2 + 0.04, "duration", ha="center", fontsize=7)
        if expert is not None:
            ex, ey = expert[0] + 0.5 * expert[1], expert[1] * np.sqrt(3) / 2
            ax.scatter([ex], [ey], s=60, facecolors="none", edgecolors="black", linewidths=1.2)
        ax.set_title(title, fontsize=8)
        ax.set_xlim(-0.14, 1.14)
        ax.set_ylim(-0.12, 0.98)
        ax.set_aspect("equal")
        ax.axis("off")
        cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.02)
        cb.ax.tick_params(labelsize=6)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{path}.pdf")
    fig.savefig(f"{path}.png", dpi=300)
    print("wrote", f"{path}.pdf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/assign.yaml")
    ap.add_argument("--step", type=float, default=0.1)
    ap.add_argument("--fig", default="paper/figures/ahp_sensitivity")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    jc = cfg["jira"]
    crit = json.load(open(jc["criticality_file"])) if jc.get("criticality_file") else None
    by_win = defaultdict(list)
    for line in open(jc["candidates_file"]):
        r = json.loads(line)
        by_win[(r["split"], r["window"])].append(r)
    expert = None
    try:
        expert = tuple(float(x) for x in ahp_from_config(cfg["ahp"])["weights"])
    except Exception as e:
        print("[ahp] default weights not available:", e)
    betas = grid(a.step) + ([expert] if expert else [])
    rows = []
    for k, b in enumerate(betas):
        res = evaluate(by_win, cfg, b, crit)
        for sp, m in res.items():
            rows.append({"b_cost": round(b[0], 3), "b_duration": round(b[1], 3), "b_risk": round(b[2], 3),
                         "expert": int(expert is not None and k == len(betas) - 1), "split": sp, **m})
        if (k + 1) % 10 == 0 or k == len(betas) - 1:
            print(f"  {k + 1}/{len(betas)} weight vectors", flush=True)
    out = Path(cfg["out_dir"]) / "ahp_sweep.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("wrote", out)

    for sp in ("test", "test_project"):
        t = [r for r in rows if r["split"] == sp and not r["expert"]]
        if not t:
            continue
        print(f"\n== {sp}: {len(t)} weight vectors ==")
        for key, best in [("hours", min), ("cost", min), ("defects", min), ("mrr", max)]:
            r = best(t, key=lambda x: x[key])
            print(f"  best {key:8s} {r[key]:9.3f} at (cost, duration, risk) = ({r['b_cost']}, {r['b_duration']}, {r['b_risk']})")
        for key in ("hours", "cost", "mrr"):
            v = [x[key] for x in t]
            print(f"  range {key:7s} {min(v):9.3f} .. {max(v):9.3f}")
        corners = {(1.0, 0.0, 0.0): "cost only", (0.0, 1.0, 0.0): "duration only", (0.0, 0.0, 1.0): "risk only",
                   (round(1/3, 3), round(1/3, 3), round(1/3, 3)): "equal"}
        for r in t:
            key = (r["b_cost"], r["b_duration"], r["b_risk"])
            if key in corners:
                print(f"  {corners[key]:13s} hours {r['hours']:8.1f}  cost {r['cost']:9.1f}  defects {r['defects']:.4f}  MRR {r['mrr']:.3f}")
        e = [r for r in rows if r["split"] == sp and r["expert"]]
        if e:
            r = e[0]
            print(f"  {'DEFAULT':13s} hours {r['hours']:8.1f}  cost {r['cost']:9.1f}  defects {r['defects']:.4f}  MRR {r['mrr']:.3f}"
                  f"   beta=({r['b_cost']}, {r['b_duration']}, {r['b_risk']})")
    plot(rows, expert, a.fig)


if __name__ == "__main__":
    main()
