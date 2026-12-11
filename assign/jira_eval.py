"""Evaluate assignment methods on the Jira test period (paper RQ4, metrics i-iv).

    python -m perf.score_all  --config configs/perf.yaml --out data/assign/candidates.jsonl
    python -m assign.jira_eval --config configs/assign.yaml

Per 30-day window of one project: the new tasks are assigned to the employees
active in that window.

Scores (lower = better), per window, with AHP weights beta:
    score_ij = b1 * mm(cost_ij) + b2 * mm(hours_ij) + b3 * mm(risk_ij)
    hours = expm1(predicted log-duration), cost = hours * rate(experience),
    risk  = predicted defects, mm = min-max over all pairs of the window
  "phi"   : predictions from Φ (learned employee-task performance)
  "fixed" : the employee's historical averages (same for every task;
            the paper's "fixed-skill" input)

Methods: historical (what really happened), random, recommend_only (Φ),
greedy (paper: Φ + AHP, criticality order), hungarian (Φ), milp (Φ, with
balance), fixed_hungarian (fixed-skill optimisation).

Metrics:
  (i)   hit rates: is the real assignee ranked 1st / in top 3 by the scores (MRR)?
        and how often does each method pick the real assignee?
  (ii)  predicted total hours, cost and defects of the assignment, ALWAYS
        evaluated with Φ's predictions (counterfactual: see README)
  (iii) workload balance: coefficient of variation and max/mean of tasks per employee
  (iv)  constraint violations: capacity overloads, unassigned tasks
  rank-outcome check: Spearman between the real assignee's rank (by the
        scores) and how much worse than predicted the task really went.
        Positive = when the model ranked the real assignee low, the task
        indeed went worse than average. Uses only observed outcomes.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import spearmanr

from .ahp import ahp_from_config
from .solvers import capacity_from_tasks, greedy, hungarian, milp_assign, random_assign, recommend_only


def mm(X):
    lo, hi = np.nanmin(X), np.nanmax(X)
    return (X - lo) / (hi - lo) if hi > lo else np.zeros_like(X)


def build_window(rows, cfg, rates, beta, crit):
    jc = cfg["jira"]
    tasks = sorted({r["task"] for r in rows})
    emps = sorted({r["employee"] for r in rows})
    ti, ei = {t: k for k, t in enumerate(tasks)}, {e: k for k, e in enumerate(emps)}
    n, m = len(tasks), len(emps)
    H = {k: np.full((n, m), np.nan) for k in ("phi", "fixed")}
    R = {k: np.full((n, m), np.nan) for k in ("phi", "fixed")}
    rate = np.zeros(m)
    hist_n = np.zeros(m)
    actual, act_ld = -np.ones(n, dtype=int), np.full(n, np.nan)
    meta = {}
    for r in rows:
        j, i = ti[r["task"]], ei[r["employee"]]
        H["phi"][j, i] = np.expm1(r["pred_log_duration"])
        R["phi"][j, i] = r["pred_defects"]
        H["fixed"][j, i] = np.expm1(r["hist_log_duration"])
        R["fixed"][j, i] = r["hist_defects"]
        rate[i] = rates[r["experience"]]
        hist_n[i] = 0 if r["cold"] else max(hist_n[i], 1 + r["n_resolved"])
        if r["is_assignee"]:
            actual[j], act_ld[j] = i, r["actual_log_duration"]
        meta[r["task"]] = r
    eligible = hist_n >= jc["eligible_min_history"]
    S = {}
    for k in ("phi", "fixed"):
        cost = H[k] * rate[None, :]
        S[k] = beta[0] * mm(cost) + beta[1] * mm(H[k]) + beta[2] * mm(R[k])
        S[k][:, ~eligible] = np.inf
    if jc["capacity_mode"] == "tasks":
        load = np.ones((n, m))
        cap = np.full(m, capacity_from_tasks(n, m, jc["capacity_factor"]))
    else:
        load = np.nan_to_num(H["phi"], nan=0.0)
        cap = np.full(m, float(jc["capacity_hours"]))
    prio = {p: k for k, p in enumerate(jc["priority_order"])}

    def crit_key(t):
        if crit is not None and t in crit:
            return -crit[t]
        r = meta[t]
        return (prio.get(r["priority"], len(prio)), -(r["story_points"] or 0))
    order = sorted(range(n), key=lambda j: crit_key(tasks[j]))
    return {"tasks": tasks, "emps": emps, "S": S, "H": H["phi"], "R": R["phi"], "rate": rate, "load": load,
            "cap": cap, "order": order, "actual": actual, "act_ld": act_ld,
            "pred_ld_mean": np.nanmean(np.log1p(H["phi"]), axis=1)}


def evaluate_assignment(W, a):
    n, m = len(W["tasks"]), len(W["emps"])
    ok = a >= 0
    j = np.where(ok)[0]
    i = a[ok]
    hours = W["H"][j, i]
    counts = np.bincount(i, minlength=m)
    used = np.bincount(i, weights=W["load"][j, i], minlength=m)
    return {
        "n_tasks": n, "unassigned": int((~ok).sum()),
        "pred_hours": float(np.nansum(hours)), "pred_cost": float(np.nansum(hours * W["rate"][i])),
        "pred_defects": float(np.nansum(W["R"][j, i])),
        "matches_real_assignee": int(((a == W["actual"]) & ok).sum()),
        "capacity_violations": int((used > W["cap"] + 1e-9).sum()),
        "load_cv": float(counts.std() / counts.mean()) if counts.mean() > 0 else 0.0,
        "load_max_over_mean": float(counts.max() / counts.mean()) if counts.mean() > 0 else 0.0,
        "employees_used": int((counts > 0).sum()), "n_employees": m,
    }


def ranking_metrics(W, key):
    S = W["S"][key]
    ranks, resid = [], []
    for j, i in enumerate(W["actual"]):
        if i < 0 or not np.isfinite(S[j, i]):
            continue
        row = S[j][np.isfinite(S[j])]
        r = 1 + int((row < S[j, i]).sum())
        ranks.append((r, len(row)))
        resid.append(W["act_ld"][j] - W["pred_ld_mean"][j])
    return ranks, resid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/assign.yaml")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    jc = cfg["jira"]
    ahp = ahp_from_config(cfg["ahp"])
    beta = ahp["weights"]
    print(f"[ahp] weights {dict(zip(ahp['criteria'], np.round(beta, 3)))} CR={ahp['CR']:.3f}")
    crit = json.load(open(jc["criticality_file"])) if jc.get("criticality_file") else None
    by_win = defaultdict(list)
    for line in open(jc["candidates_file"]):
        r = json.loads(line)
        by_win[(r["split"], r["window"])].append(r)

    rng = np.random.default_rng(cfg["seed"])
    methods = ["historical", "random", "recommend_only", "greedy", "hungarian", "milp", "fixed_hungarian"]
    agg = {sp: {m: defaultdict(float) for m in methods} for sp in ("test", "test_project")}
    rank_data = {sp: {"phi": ([], []), "fixed": ([], [])} for sp in agg}
    n_win = defaultdict(int)
    for (sp, _), rows in sorted(by_win.items()):
        W = build_window(rows, cfg, cfg["rates"], beta, crit)
        if len(W["emps"]) < 2:
            continue
        n_win[sp] += 1
        slots = jc["hungarian_slots"] or int(W["cap"][0]) if jc["capacity_mode"] == "tasks" else jc["hungarian_slots"] or 3
        out = {
            "historical": W["actual"],
            "recommend_only": recommend_only(W["S"]["phi"], W["load"], W["cap"]),
            "greedy": greedy(W["S"]["phi"], W["load"], W["cap"], W["order"]),
            "hungarian": hungarian(W["S"]["phi"], slots),
            "milp": milp_assign(W["S"]["phi"], W["load"], W["cap"], jc["milp_mu"])[0],
            "fixed_hungarian": hungarian(W["S"]["fixed"], slots),
        }
        for m, asg in out.items():
            for k, v in evaluate_assignment(W, asg).items():
                agg[sp][m][k] += v
        for _ in range(jc["random_repeats"]):
            for k, v in evaluate_assignment(W, random_assign(W["S"]["phi"], W["load"], W["cap"], rng)).items():
                agg[sp]["random"][k] += v / jc["random_repeats"]
        for key in ("phi", "fixed"):
            rk, rs = ranking_metrics(W, key)
            rank_data[sp][key][0].extend(rk)
            rank_data[sp][key][1].extend(rs)

    report = {"ahp": ahp, "windows": dict(n_win), "methods": {}, "ranking": {}}
    for sp in agg:
        if not n_win[sp]:
            continue
        report["methods"][sp] = {}
        for m in methods:
            t = agg[sp][m]
            nt = t["n_tasks"] or 1
            report["methods"][sp][m] = {
                "pred_hours_per_task": t["pred_hours"] / nt, "pred_cost_per_task": t["pred_cost"] / nt,
                "pred_defects_per_task": t["pred_defects"] / nt,
                "agreement_with_real_assignee": t["matches_real_assignee"] / nt,
                "unassigned_rate": t["unassigned"] / nt,
                "capacity_violations_per_window": t["capacity_violations"] / n_win[sp],
                "load_cv": t["load_cv"] / n_win[sp], "load_max_over_mean": t["load_max_over_mean"] / n_win[sp],
            }
        report["ranking"][sp] = {}
        for key, (rk, rs) in rank_data[sp].items():
            if not rk:
                continue
            r = np.array([x[0] for x in rk])
            pct = np.array([(x[0] - 1) / max(1, x[1] - 1) for x in rk])
            report["ranking"][sp][key] = {
                "hit@1": float((r == 1).mean()), "hit@3": float((r <= 3).mean()), "MRR": float((1 / r).mean()),
                "mean_candidates": float(np.mean([x[1] for x in rk])),
                "rank_outcome_spearman": float(spearmanr(pct, rs).statistic) if np.std(pct) > 0 else float("nan"),
            }
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    json.dump(report, open(out_dir / "jira_assignment.json", "w"), indent=2)
    for sp, ms in report["methods"].items():
        print(f"\n== {sp} ({n_win[sp]} windows)")
        print(f"{'method':16s} {'hours/task':>10s} {'cost/task':>10s} {'defects':>8s} {'=real':>6s} {'unassg':>6s} {'viol/w':>6s} {'loadCV':>6s}")
        for m, v in ms.items():
            print(f"{m:16s} {v['pred_hours_per_task']:10.1f} {v['pred_cost_per_task']:10.1f} {v['pred_defects_per_task']:8.3f} "
                  f"{v['agreement_with_real_assignee']:6.3f} {v['unassigned_rate']:6.3f} "
                  f"{v['capacity_violations_per_window']:6.2f} {v['load_cv']:6.2f}")
        for key, v in report["ranking"][sp].items():
            print(f"ranking[{key}]: " + ", ".join(f"{k} {x:.3f}" for k, x in v.items()))


if __name__ == "__main__":
    main()
