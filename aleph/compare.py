"""Paired comparison of two ℵ prediction files, PER PROJECT.

    python -m aleph.compare runs/aleph/seed1/pred.jsonl runs/aleph_baselines/cpm_plan/pred.jsonl

Projects are the independent units (nodes inside a project are not), so the
Wilcoxon signed-rank test and Vargha-Delaney A12 are computed over
per-project Spearman and per-project MAE. Apply Holm correction across all
comparisons you report (common.stats.holm).
"""
from __future__ import annotations

import json

import numpy as np
from common.runtime import compare_cli
from common.stats import a12, wilcoxon_p
from .metrics import project_scores


def compare(pa, pb):
    A = project_scores([json.loads(l) for l in open(pa)])
    B = project_scores([json.loads(l) for l in open(pb)])
    res = {}
    for key, higher_better in (("spearman", True), ("MAE", False)):
        ps = [p for p in A if p in B and not np.isnan(A[p][key]) and not np.isnan(B[p][key])]
        a = np.array([A[p][key] for p in ps])
        b = np.array([B[p][key] for p in ps])
        pval = wilcoxon_p(a, b)
        res[key] = {"n_projects": len(ps), "mean_A": float(a.mean()), "mean_B": float(b.mean()),
                    "wilcoxon_p": pval, "A12_A_better": a12(a, b) if higher_better else a12(-a, -b)}
    return res


if __name__ == "__main__":
    compare_cli(compare)
