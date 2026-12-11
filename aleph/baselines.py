"""Baselines for ℵ on the SAME project folds (paper Table: baselines, row ℵ).

    python -m aleph.baselines --config configs/aleph.yaml

  mean          : mean training criticality
  linreg        : linear regression on the same node features as the GAT
  rforest       : random forest on the same node features
  longest_path  : the paper's formula l_i / max l_j computed exactly (no learning)
  cpm_plan      : 1 - TF/T from CPM on PLANNED durations (no learning) -- the
                  natural bar for target actual_float: does learning beat the plan?
  rforest_residual : random forest on the correction y - cpm_plan (the
                  non-neural counterpart of `aleph.train --residual`)
  cpm_learned   : learn each activity's overrun log(actual/planned) from its
                  features (random forest), then run exact CPM on the predicted
                  durations. Learning where it helps (durations), exact
                  algorithm where it is exact (paths). Only for actual_float.

Graph ablation (same GAT without message passing):
    python -m aleph.train --config configs/aleph.yaml --arch mlp
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

from .dataset import fold_features, load_graphs, make_folds
from .features import plan_criticality
from .graph import cpm, longest_path_edges
from .metrics import all_metrics, bootstrap_projects


def heuristic(g, name):
    ids = [n["id"] for n in g["nodes"]]
    if name == "longest_path":
        h = longest_path_edges(ids, g["edges"])
        m = max(h.values()) or 1
        return [h[i] / m for i in ids]
    d = {n["id"]: n.get("planned_duration") for n in g["nodes"]}
    known = [v for v in d.values() if v is not None]
    if not known:
        return None
    med = sorted(known)[len(known) // 2]
    r = cpm(ids, g["edges"], {k: (v if v is not None else med) for k, v in d.items()})
    T = r["T"] or 1.0
    return [1 - min(1.0, r["TF"][i] / T) for i in ids]


def cpm_with_predicted_durations(g, model, Xg):
    ratio = np.exp(model.predict(Xg))
    ids = [n["id"] for n in g["nodes"]]
    plan = [n.get("planned_duration") for n in g["nodes"]]
    known = [p for p in plan if p is not None] or [1.0]
    med = sorted(known)[len(known) // 2]
    dur = {i: ((p if p is not None else med) + 0.5) * r - 0.5 for i, p, r in zip(ids, plan, ratio)}
    r = cpm(ids, g["edges"], {k: max(0.0, v) for k, v in dur.items()})
    T = r["T"] or 1.0
    return [1 - min(1.0, r["TF"][i] / T) for i in ids]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/aleph.yaml")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    graphs = load_graphs(cfg)
    folds = make_folds(graphs, cfg)
    out = Path(cfg["train"]["out_dir"]).parent / f"{Path(cfg['train']['out_dir']).name}_baselines"
    out.mkdir(parents=True, exist_ok=True)

    preds = {m: [] for m in ["mean", "linreg", "rforest", "rforest_residual", "longest_path", "cpm_plan", "cpm_learned"]}
    use_learned = cfg["targets"]["target"] == "actual_float"
    prior = {i: plan_criticality(g) for i, g in enumerate(graphs)}
    for k, fold in enumerate(folds):
        X = fold_features(graphs, fold, cfg)
        Xtr = np.vstack([X[i] for i in fold["train"] + fold["val"]])
        ytr = np.concatenate([graphs[i]["y"] for i in fold["train"] + fold["val"]])
        lin = Ridge(alpha=1.0).fit(Xtr, ytr)
        rf = RandomForestRegressor(300, min_samples_leaf=3, n_jobs=-1, random_state=cfg["seed"]).fit(Xtr, ytr)
        mu = float(ytr.mean())
        ptr = np.concatenate([prior[i] for i in fold["train"] + fold["val"]])
        rf_res = RandomForestRegressor(300, min_samples_leaf=3, n_jobs=-1, random_state=cfg["seed"]).fit(Xtr, ytr - ptr)
        dur_model = None
        if use_learned:
            Xd, yd = [], []
            for i in fold["train"] + fold["val"]:
                for k_, n in enumerate(graphs[i]["nodes"]):
                    if n.get("planned_duration") and n.get("actual_duration") is not None:
                        Xd.append(X[i][k_])
                        yd.append(np.log((n["actual_duration"] + 0.5) / (n["planned_duration"] + 0.5)))
            if Xd:
                dur_model = RandomForestRegressor(300, min_samples_leaf=3, n_jobs=-1,
                                                  random_state=cfg["seed"]).fit(np.array(Xd), np.array(yd))
        for i in fold["test"]:
            g = graphs[i]
            cand = {"mean": [mu] * len(g["nodes"]),
                    "linreg": np.clip(lin.predict(X[i]), 0, 1), "rforest": rf.predict(X[i]),
                    "rforest_residual": np.clip(prior[i] + rf_res.predict(X[i]), 0, 1),
                    "longest_path": heuristic(g, "longest_path"), "cpm_plan": heuristic(g, "cpm_plan"),
                    "cpm_learned": cpm_with_predicted_durations(g, dur_model, X[i]) if dur_model else None}
            for m, p in cand.items():
                if p is None:
                    continue
                for n, yy, cc, pp in zip(g["nodes"], g["y"], g["critical"], p):
                    preds[m].append({"project": g["project"], "node": n["id"], "y": float(yy),
                                     "critical": bool(cc), "pred": float(pp), "fold": k})
    results = {}
    for m, rows in preds.items():
        if not rows:
            continue
        (out / m).mkdir(exist_ok=True)
        with open(out / m / "pred.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        results[m] = {**all_metrics(rows), "spearman_per_project_ci95": bootstrap_projects(rows, n=cfg["eval"]["bootstrap"])}
        r = results[m]
        print(f"{m:16s} MAE {r['MAE']:.4f} R2 {r['R2']:.3f} Spearman/project {r['spearman_per_project']:.3f} "
              f"AP {r.get('critical_AP', float('nan')):.3f} P@k {r['precision_at_k']:.3f}")
    json.dump(results, open(out / "baseline_metrics.json", "w"), indent=2)


if __name__ == "__main__":
    main()
