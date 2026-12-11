"""Baselines for Ω (paper Table: baselines, row Ω).

    python -m omega.baselines --config configs/omega.yaml

  * trivial_topn   : predict the n most frequent task types (n tuned on val)
  * trivial_none   : predict no task at all (shows why accuracy is not used)
  * tfidf_lr       : TF-IDF + one logistic regression per task type;
                     C and the threshold tau are tuned on val

All write predictions in the same format as Ω into runs/baselines/<name>/.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

from .dataset import load_split
from .metrics import bootstrap_ci, per_type_f1, presence_metrics, tune_threshold, write_predictions


def topn(Ytr, Yva):
    order = np.argsort(-Ytr.mean(0))
    best_n, best_f = 1, -1
    for n in range(1, Ytr.shape[1] + 1):
        P = np.zeros_like(Yva)
        P[:, order[:n]] = 1
        f = presence_metrics(Yva, P)["micro_F1"]
        if f > best_f:
            best_n, best_f = n, f

    def predict(m):
        P = np.zeros((m, Ytr.shape[1]), dtype=int)
        P[:, order[:best_n]] = 1
        return P, None
    return predict, {"n": int(best_n)}


def tfidf_lr(Xtr_text, Ytr, Xva_text, Yva, seed):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True, stop_words="english")
    Xtr, Xva = vec.fit_transform(Xtr_text), vec.transform(Xva_text)
    keep = Ytr.sum(0) > 0  # a type never seen in training cannot be learned
    best = (-1, None, None)
    for C in [0.1, 0.3, 1, 3, 10]:
        clf = OneVsRestClassifier(LogisticRegression(C=C, max_iter=2000, class_weight="balanced", random_state=seed))
        clf.fit(Xtr, Ytr[:, keep])
        prob = np.zeros(Yva.shape)
        prob[:, keep] = clf.predict_proba(Xva)
        tau = tune_threshold(Yva, prob)
        f = presence_metrics(Yva, prob >= tau)["micro_F1"]
        if f > best[0]:
            best = (f, (clf, tau), {"C": C, "tau": tau})
    clf, tau = best[1]

    def predict(texts):
        prob = np.zeros((len(texts), Ytr.shape[1]))
        prob[:, keep] = clf.predict_proba(vec.transform(texts))
        return (prob >= tau).astype(int), prob
    return predict, best[2]


def evaluate(name, predict_fn, splits, names, out_root, n_boot, is_text):
    out = Path(out_root) / name
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    for sp in ["test", "test_project"]:
        rows = splits.get(sp) or []
        if not rows:
            continue
        Y = np.array([r["y"] for r in rows])
        P, prob = predict_fn([r["text"] for r in rows] if is_text else len(rows))
        write_predictions(out / f"pred_{sp}.jsonl", [r["req_id"] for r in rows], Y, P, prob)
        res[sp] = {**presence_metrics(Y, P), "ci95": bootstrap_ci(Y, P, n_boot), "per_type_F1": per_type_f1(Y, P, names)}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/omega.yaml")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    pdir = cfg["data"]["processed_dir"]
    out_root = args.out or str(Path(cfg["train"]["out_dir"]).parent / "baselines")
    names = json.load(open(f"{pdir}/inventory.json"))["names"]
    splits = {sp: load_split(pdir, sp) for sp in ["train", "val", "test", "test_project"]}
    Ytr = np.array([r["y"] for r in splits["train"]])
    Yva = np.array([r["y"] for r in splits["val"]])
    nb = cfg["eval"]["bootstrap"]

    results = {}
    fn, hp = topn(Ytr, Yva)
    results["trivial_topn"] = {"hparams": hp, **evaluate("trivial_topn", fn, splits, names, out_root, nb, False)}

    none = lambda m: (np.zeros((m, Ytr.shape[1]), dtype=int), None)
    results["trivial_none"] = {"hparams": {}, **evaluate("trivial_none", none, splits, names, out_root, nb, False)}
    # Accuracy of "predict nothing" over all K slots: why plain accuracy is not reported.
    Yte = np.array([r["y"] for r in splits["test"]]) if splits["test"] else Yva
    results["trivial_none"]["slot_accuracy_test"] = float(1 - Yte.mean())

    fn, hp = tfidf_lr([r["text"] for r in splits["train"]], Ytr, [r["text"] for r in splits["val"]], Yva, cfg["seed"])
    results["tfidf_lr"] = {"hparams": hp, **evaluate("tfidf_lr", fn, splits, names, out_root, nb, True)}

    json.dump(results, open(Path(out_root) / "baseline_metrics.json", "w"), indent=2)
    for n, r in results.items():
        line = {sp: {k: round(r[sp][k], 4) for k in ("micro_F1", "macro_F1", "jaccard")} for sp in ("test", "test_project") if sp in r}
        print(f"{n:14s} {r['hparams']} {line}")


if __name__ == "__main__":
    main()
