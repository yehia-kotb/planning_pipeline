"""Baselines for Υ (paper Table: baselines, row Υ).

    python -m upsilon.baselines --config configs/upsilon.yaml

  majority          : always the most frequent training class
  title_pair_lookup : majority training label of the exact (normalised) title
                      pair, else "none"; measures how much is memorisation
  logreg            : multinomial logistic regression on the same pair features
  gboost            : histogram gradient boosting on the same pair features

Hyper-parameters are tuned on val; symmetrisation is applied as for Υ.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from common.schema import normalise_for_dedup, read_jsonl
from .metrics import all_metrics, bootstrap_macro_f1, symmetrize, write_predictions
from .train import load


def full_proba(clf, X, C):
    """predict_proba with columns for every class, even unseen ones."""
    p = np.zeros((len(X), C))
    p[:, clf.classes_] = clf.predict_proba(X)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/upsilon.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    meta, rows, X, y = load(cfg)
    classes, n_rel = meta["classes"], len(meta["relation_types"])
    C = len(classes)
    sym = cfg["train"]["symmetrize"]
    out_root = Path(cfg["train"]["out_dir"]).parent / "upsilon_baselines"
    out_root.mkdir(parents=True, exist_ok=True)
    texts = {t["key"]: normalise_for_dedup(t["text"]) for t in read_jsonl(Path(cfg["data"]["processed_dir"]) / "tasks.jsonl")}

    def macro(sp, p):
        return f1_score(y[sp], p.argmax(1), labels=range(C), average="macro", zero_division=0)

    def post(sp, p):
        return symmetrize(rows[sp], p, n_rel) if sym and p is not None else p

    methods = {}

    # majority
    maj = Counter(y["train"]).most_common(1)[0][0]
    def f_major(sp):
        p = np.zeros((len(y[sp]), C))
        p[:, maj] = 1
        return p
    methods["majority"] = (f_major, {"class": classes[maj]})

    # title-pair lookup
    table = defaultdict(Counter)
    for r, lab in zip(rows["train"], y["train"]):
        table[(texts[r["i"]], texts[r["j"]])][lab] += 1
    def f_lookup(sp):
        p = np.zeros((len(y[sp]), C))
        for k, r in enumerate(rows[sp]):
            c = table.get((texts[r["i"]], texts[r["j"]]))
            p[k, c.most_common(1)[0][0] if c else 0] = 1
        return p
    methods["title_pair_lookup"] = (f_lookup, {})

    # logistic regression
    best = (-1, None, None)
    for Cc in [0.01, 0.1, 1, 10]:
        clf = LogisticRegression(C=Cc, max_iter=3000, class_weight="balanced").fit(X["train"], y["train"])
        f = macro("val", post("val", full_proba(clf, X["val"], C)))
        if f > best[0]:
            best = (f, clf, {"C": Cc})
    lr_clf = best[1]
    methods["logreg"] = (lambda sp: full_proba(lr_clf, X[sp], C), best[2])

    # gradient boosting
    best = (-1, None, None)
    for lr in [0.05, 0.1]:
        for depth in [None, 6]:
            clf = HistGradientBoostingClassifier(learning_rate=lr, max_depth=depth, max_iter=300,
                                                 class_weight="balanced", early_stopping=True,
                                                 random_state=cfg["seed"]).fit(X["train"], y["train"])
            f = macro("val", post("val", full_proba(clf, X["val"], C)))
            if f > best[0]:
                best = (f, clf, {"learning_rate": lr, "max_depth": depth})
    gb_clf = best[1]
    methods["gboost"] = (lambda sp: full_proba(gb_clf, X[sp], C), best[2])

    results = {}
    for name, (fn, hp) in methods.items():
        (out_root / name).mkdir(exist_ok=True)
        res = {"hparams": hp}
        for sp in ["test", "test_project"]:
            if not rows[sp]:
                continue
            p = post(sp, fn(sp))
            pred = p.argmax(1)
            write_predictions(out_root / name / f"pred_{sp}.jsonl", rows[sp], y[sp], pred, p)
            res[sp] = {**all_metrics(y[sp], pred, p, classes, rows[sp], n_rel),
                       "macro_F1_ci95": bootstrap_macro_f1(y[sp], pred, C, cfg["eval"]["bootstrap"], 0,
                                                           [r["unordered_id"] for r in rows[sp]])}
        results[name] = res
        line = {sp: {k: round(res[sp][k], 4) for k in ("macro_F1", "dependency_F1")} for sp in ("test", "test_project") if sp in res}
        print(f"{name:18s} {hp} {line}")
    json.dump(results, open(out_root / "baseline_metrics.json", "w"), indent=2)


if __name__ == "__main__":
    main()
