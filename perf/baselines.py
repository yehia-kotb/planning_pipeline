"""Baselines for performance estimation (paper Table: baselines, rows Θ, Φ).

    python -m perf.baselines --config configs/perf.yaml

  global_mean    : mean of the training targets
  employee_mean  : the employee's own historical mean (duration) / mean known
                   defects; global mean for cold-start employees
  employee_type_mean : the employee's mean on past tasks of the same issue type
  task_only_gbm  : gradient boosting on TASK features only -> how much does
                   knowing WHO does the task add at all?
  full_gbm       : gradient boosting on the same employee + task + pair
                   features that the GAT receives
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from sklearn.ensemble import HistGradientBoostingRegressor

from .metrics import all_metrics, headline, write_predictions
from .train import load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/perf.yaml")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    fb, built = load(cfg)
    names = fb.names
    out = Path(cfg["train"]["out_dir"] + "_baselines")
    out.mkdir(parents=True, exist_ok=True)
    de, dt = fb.d_emp, fb.d_task

    def stack(sp):
        if not built[sp]:
            return None, None, [], []
        F = np.vstack([b[1] for b in built[sp]])
        Y = fb.unscale(np.vstack([b[0].y.numpy() for b in built[sp]]))
        keys = [k for b in built[sp] for k in b[2]]
        cold = [c for b in built[sp] for c in b[3]]
        return F, Y, keys, cold

    Ftr, Ytr, _, _ = stack("train")
    Fva, Yva, _, _ = stack("val")
    Ffit, Yfit = np.vstack([Ftr, Fva]), np.vstack([Ytr, Yva])
    gm = Ytr.mean(0)

    def gbm(cols):
        models = []
        for k in range(len(names)):
            best = (np.inf, None)
            for lr in (0.05, 0.1):
                m = HistGradientBoostingRegressor(learning_rate=lr, max_iter=400, early_stopping=True,
                                                  random_state=cfg["seed"]).fit(Ftr[:, cols], Ytr[:, k])
                e = np.abs(m.predict(Fva[:, cols]) - Yva[:, k]).mean()
                if e < best[0]:
                    best = (e, lr)
            models.append(HistGradientBoostingRegressor(learning_rate=best[1], max_iter=400, early_stopping=True,
                                                        random_state=cfg["seed"]).fit(Ffit[:, cols], Yfit[:, k]))
        return lambda F: np.column_stack([m.predict(F[:, cols]) for m in models])

    pair0 = de + dt                                         # start of pair-feature block
    task_cols = list(range(de, de + dt))
    all_cols = list(range(Ftr.shape[1]))
    methods = {
        "global_mean": lambda F: np.tile(gm, (len(F), 1)),
        # pair block: [0] employee mean log-duration, [1] mean defects, [3] same-type mean log-duration
        "employee_mean": lambda F: np.column_stack([F[:, pair0 + 0], F[:, pair0 + 1]] +
                                                   [np.full(len(F), gm[k]) for k in range(2, len(names))]),
        "employee_type_mean": lambda F: np.column_stack([F[:, pair0 + 3], F[:, pair0 + 1]] +
                                                        [np.full(len(F), gm[k]) for k in range(2, len(names))]),
        "task_only_gbm": gbm(task_cols),
        "full_gbm": gbm(all_cols),
    }
    results = {}
    for name, fn in methods.items():
        (out / name).mkdir(exist_ok=True)
        res = {}
        for sp in ("test", "test_project"):
            F, Y, keys, cold = stack(sp)
            if F is None:
                continue
            P = fn(F)
            rows = [{"key": k, "split": sp, "cold": bool(c), "y": y.tolist(), "pred": p.tolist()}
                    for k, c, y, p in zip(keys, cold, Y, P)]
            write_predictions(out / name / f"pred_{sp}.jsonl", rows)
            res[sp] = all_metrics(rows, names)
        results[name] = res
        print(f"{name:19s} " + "; ".join(f"{sp}: " + ", ".join(f"{k} {v:.3f}" for k, v in headline(res[sp], names).items())
                                         for sp in res))
    json.dump(results, open(out / "baseline_metrics.json", "w"), indent=2)


if __name__ == "__main__":
    main()
