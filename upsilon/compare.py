"""Paired comparison of two Υ prediction files on the same test pairs.

    python -m upsilon.compare runs/upsilon/seed1/pred_test.jsonl runs/upsilon_baselines/gboost/pred_test.jsonl

* McNemar exact test on per-pair correctness (counted per UNORDERED pair:
  a pair is correct when both orders are correct), the standard paired test
  for two classifiers on the same items
* difference in macro-F1 with a paired bootstrap 95% CI (resampling
  unordered pairs)
Apply Holm correction across all comparisons you report (common.stats.holm).
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import f1_score

from common.runtime import compare_cli

from .metrics import read_predictions


def compare(pa, pb, n_boot=2000, seed=0):
    A = {r["pair_id"]: r for r in read_predictions(pa)}
    B = {r["pair_id"]: r for r in read_predictions(pb)}
    ids = [k for k in A if k in B]
    y = np.array([A[k]["y"] for k in ids])
    a = np.array([A[k]["pred"] for k in ids])
    b = np.array([B[k]["pred"] for k in ids])
    C = int(max(y.max(), a.max(), b.max())) + 1

    by_u = defaultdict(list)
    for n, k in enumerate(ids):
        by_u[A[k]["unordered_id"]].append(n)
    units = list(by_u.values())
    ca = np.array([all(a[i] == y[i] for i in u) for u in units])
    cb = np.array([all(b[i] == y[i] for i in u) for u in units])
    n01, n10 = int((ca & ~cb).sum()), int((~ca & cb).sum())
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0

    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([units[g] for g in rng.integers(0, len(units), len(units))])
        diffs.append(f1_score(y[idx], a[idx], labels=range(C), average="macro", zero_division=0) -
                     f1_score(y[idx], b[idx], labels=range(C), average="macro", zero_division=0))
    fa = f1_score(y, a, labels=range(C), average="macro", zero_division=0)
    fb = f1_score(y, b, labels=range(C), average="macro", zero_division=0)
    return {"n_unordered_pairs": len(units), "macro_F1_A": float(fa), "macro_F1_B": float(fb),
            "diff": float(fa - fb), "diff_ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
            "mcnemar": {"A_right_B_wrong": n01, "A_wrong_B_right": n10, "p": float(p)}}


if __name__ == "__main__":
    compare_cli(compare)
