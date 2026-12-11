"""Train and evaluate ℵ with project-level k-fold cross-validation and seeds.

    python -m aleph.data.ghent --dir data/ghent --out data/aleph/graphs.jsonl
    python -m aleph.train --config configs/aleph.yaml

Every project is tested exactly once per seed (in the fold that holds it
out). Outputs: <out_dir>/seed<k>/pred.jsonl and metrics.json, and
<out_dir>/summary.json (mean +- std over seeds).
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from common.runtime import set_seed
from common.schema import write_json
from torch_geometric.loader import DataLoader

from .dataset import fold_features, load_graphs, make_folds, to_pyg
from .metrics import all_metrics, bootstrap_projects, project_scores
from .model import AlephGAT, aleph_loss


@torch.no_grad()
def predict(model, data_list, dev):
    model.eval()
    return [torch.sigmoid(model(d.x.to(dev), d.edge_index.to(dev), d.edge_attr.to(dev), d.prior.to(dev))).cpu().numpy()
            for d in data_list]


def val_score(model, data_list, dev, metric="mae"):
    """Lower is better. mae: node MAE; spearman: minus mean per-project Spearman."""
    preds = predict(model, data_list, dev)
    if metric == "spearman":
        rows = [{"project": k, "y": float(yy), "pred": float(pp), "critical": False}
                for k, (p, d) in enumerate(zip(preds, data_list)) for yy, pp in zip(d.y.numpy(), p)]
        v = [x["spearman"] for x in project_scores(rows).values() if not np.isnan(x["spearman"])]
        return -float(np.mean(v)) if v else 0.0
    return float(np.mean(np.concatenate([np.abs(p - d.y.numpy()) for p, d in zip(preds, data_list)])))


def run_fold(cfg, graphs, fold, dev):
    X = fold_features(graphs, fold, cfg)
    data = {i: to_pyg(graphs[i], X[i]) for i in range(len(graphs))}
    tr = [data[i] for i in fold["train"]]
    va = [data[i] for i in fold["val"]]
    model = AlephGAT(tr[0].x.shape[1], cfg["model"]).to(dev)
    tc = cfg["train"]
    opt = torch.optim.Adam(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    loader = DataLoader(tr, batch_size=tc["batch_graphs"], shuffle=True)
    vm = tc.get("val_metric", "mae")
    # score the untrained model too: for the residual model that is exactly CPM-on-plan,
    # so training is only kept if it beats the plan on the validation projects
    best, best_state, bad, ep = val_score(model, va, dev, vm), copy.deepcopy(model.state_dict()), 0, 0
    # a trained state must beat the untrained one by min_gain (guards against noise on few val projects)
    best -= tc.get("min_gain", 0.0)
    kept_untrained = True
    for ep in range(tc["epochs"]):
        model.train()
        for b in loader:
            b = b.to(dev)
            loss = aleph_loss(model(b.x, b.edge_index, b.edge_attr, b.prior), b.y, tc["loss"],
                              batch=b.batch, rank_weight=tc.get("rank_weight", 0.1))
            opt.zero_grad()
            loss.backward()
            opt.step()
        m = val_score(model, va, dev, vm)
        if m < best - 1e-5:
            best, best_state, bad, kept_untrained = m, copy.deepcopy(model.state_dict()), 0, False
        else:
            bad += 1
            if bad >= tc["patience"]:
                break
    model.load_state_dict(best_state)
    preds = predict(model, [data[i] for i in fold["test"]], dev)
    rows = []
    for i, p in zip(fold["test"], preds):
        g = graphs[i]
        for n, yy, cc, pp in zip(g["nodes"], g["y"], g["critical"], p):
            rows.append({"project": g["project"], "node": n["id"], "y": float(yy), "critical": bool(cc), "pred": float(pp)})
    return rows, {"val_" + vm: best, "epochs": ep + 1, "kept_untrained": kept_untrained}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/aleph.yaml")
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--arch", choices=["gat", "mlp"], help="override model.arch (graph ablation)")
    ap.add_argument("--target", choices=["longest_path", "planned_float", "actual_float"], help="override target")
    ap.add_argument("--residual", action="store_true",
                    help="start from CPM on the planned schedule and learn the correction (runs/<out>_residual)")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    if a.arch:
        cfg["model"]["arch"] = a.arch
    if a.target:
        cfg["targets"]["target"] = a.target
    if a.arch or a.target:
        cfg["train"]["out_dir"] += f"_{cfg['model']['arch']}_{cfg['targets']['target']}"
    if a.residual:
        cfg["model"]["residual"] = True
        cfg["train"].update(cfg.get("residual", {}))       # loss / lr / val_metric for the residual variant
        cfg["train"]["out_dir"] += "_residual"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    graphs = load_graphs(cfg)
    folds = make_folds(graphs, cfg)
    out = Path(cfg["train"]["out_dir"])
    all_res = []
    for seed in (a.seeds or cfg["train"]["seeds"]):
        done = out / f"seed{seed}" / "metrics.json"
        if done.exists():                                   # finished in an earlier session
            print(f"seed {seed}: already finished, skipping")
            all_res.append(json.load(open(done)))
            continue
        set_seed(seed)
        rows, info = [], []
        for k, fold in enumerate(folds):
            r, inf = run_fold(cfg, graphs, fold, dev)
            for x in r:
                x["fold"] = k
            rows += r
            info.append(inf)
        sd = out / f"seed{seed}"
        sd.mkdir(parents=True, exist_ok=True)
        with open(sd / "pred.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        m = {**all_metrics(rows), "spearman_per_project_ci95": bootstrap_projects(rows, n=cfg["eval"]["bootstrap"], seed=seed),
             "folds": info}
        write_json(m, sd / "metrics.json")
        print(f"  seed {seed}: MAE {m['MAE']:.4f} R2 {m['R2']:.3f} Spearman/project {m['spearman_per_project']:.3f} "
              f"AP {m.get('critical_AP', float('nan')):.3f}")
        all_res.append(m)
    keys = ["MAE", "R2", "spearman_pooled", "spearman_per_project", "precision_at_k", "critical_AP"]
    summary = {k: {"mean": float(np.nanmean([r.get(k, np.nan) for r in all_res])),
                   "std": float(np.nanstd([r.get(k, np.nan) for r in all_res]))} for k in keys}
    summary.update(target=cfg["targets"]["target"], features=cfg["features"]["groups"], arch=cfg["model"]["arch"],
                   residual=bool(cfg["model"].get("residual", False)))
    json.dump(summary, open(out / "summary.json", "w"), indent=2)
    print(json.dumps({k: (round(v["mean"], 4) if isinstance(v, dict) else v) for k, v in summary.items()}))


if __name__ == "__main__":
    main()
