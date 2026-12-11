"""Paired comparison of two performance-prediction files on the same test tasks.

    python -m perf.compare runs/perf/seed1/pred_test.jsonl runs/perf_baselines/full_gbm/pred_test.jsonl

Per target: Wilcoxon signed-rank test on per-task absolute errors, and
Vargha-Delaney A12 (A12 > 0.5 means method A has SMALLER errors).
Apply Holm correction across all reported comparisons (common.stats.holm).
"""
from __future__ import annotations

import json

import numpy as np
from common.runtime import compare_cli
from common.stats import a12, wilcoxon_p


def compare(pa, pb, names=("log_duration_hours", "defects")):
    A = {r["key"]: r for r in map(json.loads, open(pa))}
    B = {r["key"]: r for r in map(json.loads, open(pb))}
    keys = [k for k in A if k in B]
    res = {"n": len(keys)}
    for t, n in enumerate(names):
        ea = np.array([abs(A[k]["pred"][t] - A[k]["y"][t]) for k in keys])
        eb = np.array([abs(B[k]["pred"][t] - B[k]["y"][t]) for k in keys])
        p = wilcoxon_p(ea, eb)
        res[n] = {"MAE_A": float(ea.mean()), "MAE_B": float(eb.mean()), "wilcoxon_p": p, "A12_A_better": a12(-ea, -eb)}
    return res


if __name__ == "__main__":
    compare_cli(compare)
