"""Metrics for Υ (paper Section VII-D: macro-F1, per-class F1, confusion matrix)
plus diagnostics that matter for this task:

* dependency detection (any relation vs none): P / R / F1 and average precision
* direction accuracy on pairs that are truly linked AND predicted as linked
* mirror consistency: does (j, i) get the mirrored label of (i, j)?
* the same metrics on the subset of test pairs whose title pair was never
  seen in training (how much is memorisation?)
"""
from __future__ import annotations

import json

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_recall_fscore_support


def mirror_map(n_rel: int) -> np.ndarray:
    """Class index of the mirrored label: none->none, T:i->j <-> T:j->i."""
    m = np.arange(1 + 2 * n_rel)
    m[1:1 + n_rel] = np.arange(1 + n_rel, 1 + 2 * n_rel)
    m[1 + n_rel:] = np.arange(1, 1 + n_rel)
    return m


def symmetrize(rows, prob, n_rel):
    """Average p(i,j) with the mirrored p(j,i). Requires both orders present."""
    idx = {r["pair_id"]: k for k, r in enumerate(rows)}
    mm = mirror_map(n_rel)
    out = prob.copy()
    for k, r in enumerate(rows):
        m = idx.get(f"{r['j']}|{r['i']}")
        if m is not None:
            out[k] = 0.5 * (prob[k] + prob[m][mm])
    return out


def mirror_consistency(rows, pred, n_rel):
    idx = {r["pair_id"]: k for k, r in enumerate(rows)}
    mm = mirror_map(n_rel)
    ok = [pred[idx[f"{r['j']}|{r['i']}"]] == mm[pred[k]] for k, r in enumerate(rows) if f"{r['j']}|{r['i']}" in idx]
    return float(np.mean(ok)) if ok else float("nan")


def all_metrics(y, pred, prob, classes, rows=None, n_rel=1) -> dict:
    y, pred = np.asarray(y), np.asarray(pred)
    C = len(classes)
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=range(C), zero_division=0)
    yb, pb = y != 0, pred != 0
    bp, br, bf, _ = precision_recall_fscore_support(yb, pb, average="binary", zero_division=0)
    both = yb & pb
    out = {
        "macro_F1": float(f1_score(y, pred, labels=range(C), average="macro", zero_division=0)),
        "macro_F1_dependency_classes": float(np.mean(f[1:])) if C > 1 else float("nan"),
        "accuracy": float((y == pred).mean()),
        "per_class": {c: {"P": float(p[k]), "R": float(r[k]), "F1": float(f[k]), "support": int(s[k])}
                      for k, c in enumerate(classes)},
        "confusion": confusion_matrix(y, pred, labels=range(C)).tolist(),
        "dependency_P": float(bp), "dependency_R": float(br), "dependency_F1": float(bf),
        "direction_acc_on_detected": float((y[both] == pred[both]).mean()) if both.any() else float("nan"),
    }
    if prob is not None and yb.any() and (~yb).any():
        out["dependency_AP"] = float(average_precision_score(yb, 1 - prob[:, 0]))
    if rows is not None:
        out["mirror_consistency"] = mirror_consistency(rows, pred, n_rel)
        unseen = np.array([not r["title_pair_seen_in_train"] for r in rows])
        out["frac_unseen_title_pairs"] = float(unseen.mean())
        if unseen.any():
            out["unseen_macro_F1"] = float(f1_score(y[unseen], pred[unseen], labels=range(C), average="macro", zero_division=0))
            out["unseen_dependency_F1"] = float(f1_score(yb[unseen], pb[unseen], zero_division=0))
    return out


def bootstrap_macro_f1(y, pred, C, n=1000, seed=0, groups=None):
    """95% CI. If `groups` is given (e.g. unordered pair id), resample groups,
    so both orders of a pair stay together."""
    rng = np.random.default_rng(seed)
    y, pred = np.asarray(y), np.asarray(pred)
    if groups is None:
        groups = np.arange(len(y))
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.where(inv == g)[0] for g in range(len(uniq))]
    vals = []
    for _ in range(n):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([members[g] for g in pick])
        vals.append(f1_score(y[idx], pred[idx], labels=range(C), average="macro", zero_division=0))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def write_predictions(path, rows, y, pred, prob=None):
    with open(path, "w") as f:
        for k, r in enumerate(rows):
            f.write(json.dumps({"pair_id": r["pair_id"], "unordered_id": r["unordered_id"], "y": int(y[k]),
                                "pred": int(pred[k]),
                                "prob": None if prob is None else np.round(prob[k], 5).tolist()}) + "\n")


def read_predictions(path):
    rows = [json.loads(l) for l in open(path)]
    return rows
