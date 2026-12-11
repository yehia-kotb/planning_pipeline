"""Metrics for ℵ (paper Section VII-D: MAE, R^2, Spearman) plus:
* mean per-project Spearman: ℵ's output is used to ORDER tasks inside one
  project (assignment order in M), so within-project ranking is what matters
* critical-activity detection: average precision, and precision@k per project
  with k = number of truly critical activities
"""
from __future__ import annotations


import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, mean_absolute_error, r2_score


def per_project(df_rows):
    by = {}
    for r in df_rows:
        by.setdefault(r["project"], []).append(r)
    return by


def project_scores(rows):
    """Per-project MAE and Spearman (projects with non-constant y and pred)."""
    out = {}
    for p, rs in per_project(rows).items():
        y = np.array([r["y"] for r in rs])
        s = np.array([r["pred"] for r in rs])
        rho = spearmanr(y, s).statistic if len(rs) >= 3 and y.std() > 0 and s.std() > 0 else np.nan
        k = int(sum(r["critical"] for r in rs))
        prec_k = np.nan
        if 0 < k < len(rs):
            top = np.argsort(-s)[:k]
            prec_k = float(np.mean([rs[i]["critical"] for i in top]))
        out[p] = {"MAE": float(np.abs(y - s).mean()), "spearman": float(rho), "precision_at_k": prec_k}
    return out


def _nanmean(v):
    v = [x for x in v if not np.isnan(x)]
    return float(np.mean(v)) if v else float("nan")


def all_metrics(rows) -> dict:
    y = np.array([r["y"] for r in rows])
    s = np.array([r["pred"] for r in rows])
    c = np.array([r["critical"] for r in rows], dtype=bool)
    ps = project_scores(rows)
    res = {
        "MAE": float(mean_absolute_error(y, s)),
        "R2": float(r2_score(y, s)),
        "spearman_pooled": float(spearmanr(y, s).statistic) if s.std() > 0 and y.std() > 0 else float("nan"),
        "spearman_per_project": _nanmean([v["spearman"] for v in ps.values()]),
        "precision_at_k": _nanmean([v["precision_at_k"] for v in ps.values()]),
        "critical_rate": float(c.mean()),
        "n_nodes": len(rows), "n_projects": len(ps),
    }
    if c.any() and (~c).any():
        res["critical_AP"] = float(average_precision_score(c, s))
    return res


def bootstrap_projects(rows, key="spearman_per_project", n=1000, seed=0):
    rng = np.random.default_rng(seed)
    by = per_project(rows)
    names = list(by)
    vals = []
    for _ in range(n):
        pick = rng.integers(0, len(names), len(names))
        vals.append(all_metrics([r for i in pick for r in by[names[i]]])[key])
    vals = [v for v in vals if not np.isnan(v)]
    if not vals:
        return [float("nan"), float("nan")]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]
