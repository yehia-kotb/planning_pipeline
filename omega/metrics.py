"""Metrics for Ω (paper Section VII-D) shared by the model and every baseline.

Every method writes a predictions file with one JSON object per requirement:
    {"req_id", "y_true": [..K..], "y_prob": [..K..] or null, "y_pred": [..K..]}
so that all methods are scored by the same code and can be compared pairwise.
"""
from __future__ import annotations

import json

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score


def per_item_jaccard(Y, P):
    inter = (Y & P).sum(1)
    union = (Y | P).sum(1)
    return np.where(union == 0, 1.0, inter / np.maximum(union, 1))


def per_item_f1(Y, P):
    tp = (Y & P).sum(1)
    denom = Y.sum(1) + P.sum(1)
    return np.where(denom == 0, 1.0, 2 * tp / np.maximum(denom, 1))


def presence_metrics(Y, P) -> dict:
    Y, P = np.asarray(Y).astype(bool), np.asarray(P).astype(bool)
    kw = {"zero_division": 0}
    return {
        "micro_P": precision_score(Y, P, average="micro", **kw),
        "micro_R": recall_score(Y, P, average="micro", **kw),
        "micro_F1": f1_score(Y, P, average="micro", **kw),
        "macro_P": precision_score(Y, P, average="macro", **kw),
        "macro_R": recall_score(Y, P, average="macro", **kw),
        "macro_F1": f1_score(Y, P, average="macro", **kw),
        "exact_match": float((Y == P).all(1).mean()),
        "jaccard": float(per_item_jaccard(Y, P).mean()),
        "mean_pred_size": float(P.sum(1).mean()),
        "mean_true_size": float(Y.sum(1).mean()),
    }


def per_type_f1(Y, P, names) -> dict:
    f = f1_score(np.asarray(Y).astype(bool), np.asarray(P).astype(bool), average=None, zero_division=0)
    return {n: float(v) for n, v in zip(names, f)}


def bootstrap_ci(Y, P, n=1000, seed=0, keys=("micro_F1", "macro_F1", "jaccard")) -> dict:
    """95% percentile CIs by resampling requirements (paper Section VII-F)."""
    rng = np.random.default_rng(seed)
    Y, P = np.asarray(Y), np.asarray(P)
    vals = {k: [] for k in keys}
    for _ in range(n):
        idx = rng.integers(0, len(Y), len(Y))
        m = presence_metrics(Y[idx], P[idx])
        for k in keys:
            vals[k].append(m[k])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in vals.items()}


def tune_threshold(Y, prob, grid=np.linspace(0.05, 0.95, 19)) -> float:
    """Global decision threshold tau chosen on the VALIDATION set only."""
    best, best_t = -1, 0.5
    for t in grid:
        f = f1_score(Y.astype(bool), prob >= t, average="micro", zero_division=0)
        if f > best:
            best, best_t = f, float(t)
    return best_t


def rouge_l(preds: list[str], refs: list[str]) -> float:
    if not refs:
        return float("nan")
    from rouge_score import rouge_scorer
    sc = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    return float(np.mean([sc.score(r, p)["rougeL"].fmeasure for p, r in zip(preds, refs)]))


def write_predictions(path, req_ids, Y, P, prob=None):
    with open(path, "w") as f:
        for i, rid in enumerate(req_ids):
            f.write(json.dumps({"req_id": rid, "y_true": np.asarray(Y[i]).astype(int).tolist(),
                                "y_prob": None if prob is None else np.round(prob[i], 5).tolist(),
                                "y_pred": np.asarray(P[i]).astype(int).tolist()}) + "\n")


def read_predictions(path):
    rows = [json.loads(l) for l in open(path)]
    return ([r["req_id"] for r in rows], np.array([r["y_true"] for r in rows]),
            np.array([r["y_pred"] for r in rows]))
