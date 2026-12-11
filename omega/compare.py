"""Paired comparison of two methods on the same test items (paper Section VII-F).

    python -m omega.compare runs/omega/seed1/pred_test.jsonl runs/baselines/tfidf_lr/pred_test.jsonl

Reports, on per-requirement F1 and Jaccard:
  * Wilcoxon signed-rank test (two-sided)
  * Vargha-Delaney A12 effect size (A > 0.5 means method A is better)
  * mean difference with a paired-bootstrap 95% CI
Apply Holm correction across all comparisons you report.
"""
from __future__ import annotations

import numpy as np

from common.runtime import compare_cli
from common.stats import a12, wilcoxon_p

from .metrics import per_item_f1, per_item_jaccard, read_predictions


def compare(path_a, path_b, n_boot=2000, seed=0):
    ida, Ya, Pa = read_predictions(path_a)
    idb, Yb, Pb = read_predictions(path_b)
    pos = {r: i for i, r in enumerate(idb)}
    common = [r for r in ida if r in pos]
    pos_a = {r: i for i, r in enumerate(ida)}
    ia = [pos_a[r] for r in common]
    ib = [pos[r] for r in common]
    Y, Pa, Pb = Ya[ia].astype(bool), Pa[ia].astype(bool), Pb[ib].astype(bool)
    rng = np.random.default_rng(seed)
    res = {"n_items": len(common)}
    for name, fn in [("F1", per_item_f1), ("jaccard", per_item_jaccard)]:
        a, b = fn(Y, Pa), fn(Y, Pb)
        d = a - b
        boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
        p = wilcoxon_p(a, b)
        res[name] = {"mean_A": float(a.mean()), "mean_B": float(b.mean()), "mean_diff": float(d.mean()),
                     "diff_ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                     "wilcoxon_p": p, "A12": a12(a, b)}
    return res


if __name__ == "__main__":
    compare_cli(compare)
