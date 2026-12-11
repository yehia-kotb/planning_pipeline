"""Metrics for performance estimation, per target on the ORIGINAL scale
(paper Section VII-D: MAE and R^2), plus Spearman, and the same metrics
split into warm employees (with history) and cold-start employees."""
from __future__ import annotations

import json
import warnings

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, r2_score


def target_metrics(y, p, name):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _target_metrics(y, p, name)


def _target_metrics(y, p, name):
    m = {"MAE": float(mean_absolute_error(y, p)), "R2": float(r2_score(y, p)),
         "spearman": float(spearmanr(y, p).statistic) if np.std(p) > 0 and np.std(y) > 0 else float("nan")}
    if name == "log_duration_hours":
        hy, hp = np.expm1(y), np.expm1(p)
        m["MdAE_hours"] = float(np.median(np.abs(hy - hp)))
        m["MAE_log"] = m.pop("MAE")
    return m


def all_metrics(rows, names) -> dict:
    out = {}
    cold = np.array([r["cold"] for r in rows])
    for k, n in enumerate(names):
        y = np.array([r["y"][k] for r in rows])
        p = np.array([r["pred"][k] for r in rows])
        out[n] = target_metrics(y, p, n)
        for tag, mask in (("warm", ~cold), ("cold", cold)):
            if mask.sum() >= 5:
                out[n][tag] = target_metrics(y[mask], p[mask], n)
    out["n"] = len(rows)
    out["frac_cold"] = float(cold.mean()) if len(rows) else float("nan")
    return out


def headline(m, names):
    first = "MAE_log" if names[0] == "log_duration_hours" else "MAE"
    return {f"{names[0]}_{first}": m[names[0]][first], f"{names[0]}_R2": m[names[0]]["R2"],
            **{f"{n}_MAE": m[n]["MAE"] for n in names[1:]}, **{f"{n}_R2": m[n]["R2"] for n in names[1:]}}


def write_predictions(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
