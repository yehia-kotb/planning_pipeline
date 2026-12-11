"""Train and evaluate Θ + Φ.

    python -m perf.data.build --config configs/perf.yaml
    python -m perf.train      --config configs/perf.yaml
    python -m perf.train      --config configs/perf.yaml --arch mlp     # graph ablation
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from torch_geometric.loader import DataLoader

from common.runtime import set_seed
from common.schema import read_jsonl, write_json
from .features import FeatureBuilder
from .metrics import all_metrics, headline, write_predictions
from .model import PerfGAT

SPLITS = ("train", "val", "test", "test_project")


def load(cfg):
    pdir = Path(cfg["data"]["processed_dir"])
    tasks = {t["key"]: t for t in read_jsonl(pdir / "tasks.jsonl")}
    windows = list(read_jsonl(pdir / "windows.jsonl"))
    fb = FeatureBuilder(cfg, tasks, windows)
    built = {sp: [] for sp in SPLITS}
    for w in windows:
        built[w["split"]].append(fb.window(w))
    print("[data] windows:", {k: len(v) for k, v in built.items()},
          "pairs:", {k: sum(len(b[2]) for b in v) for k, v in built.items()})
    return fb, built


def masked_mse(pred, y):
    m = ~torch.isnan(y)
    return ((pred - torch.nan_to_num(y)) ** 2 * m).sum() / m.sum().clamp(min=1)


@torch.no_grad()
def predict(model, datas, dev):
    model.eval()
    out = []
    for d in datas:
        out.append(model(d.to(dev)).cpu().numpy())
    return out


def rows_for(fb, items, preds, split):
    rows = []
    for (d, _, keys, cold), P in zip(items, preds):
        Y = fb.unscale(d.y.cpu().numpy())
        Pu = fb.unscale(P)
        for k, y, p, c in zip(keys, Y, Pu, cold):
            rows.append({"key": k, "split": split, "cold": bool(c), "y": y.tolist(), "pred": p.tolist()})
    return rows


def run_seed(cfg, seed, fb, built, dev):
    set_seed(seed)
    tc = cfg["train"]
    tr = [b[0] for b in built["train"]]
    va = [b[0] for b in built["val"]]
    model = PerfGAT(tr[0].x.shape[1], tr[0].pair_feat.shape[1], len(fb.names), cfg["model"]).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    loader = DataLoader(tr, batch_size=tc["batch_windows"], shuffle=True, exclude_keys=["keys"])
    best, best_state, bad, ep = float("inf"), None, 0, 0
    for ep in range(tc["epochs"]):
        model.train()
        for b in loader:
            b = b.to(dev)
            loss = masked_mse(model(b), b.y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        pv = predict(model, va, dev)
        v = float(np.mean([np.abs(p - d.y.cpu().numpy()).mean() for p, d in zip(pv, va)]))
        if v < best - 1e-5:
            best, best_state, bad = v, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= tc["patience"]:
                break
    model.load_state_dict(best_state)
    out_dir = Path(tc["out_dir"]) / f"seed{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state": best_state, "d_in": tr[0].x.shape[1], "d_pair": tr[0].pair_feat.shape[1],
                "n_targets": len(fb.names), "model_cfg": cfg["model"]}, out_dir / "best.pt")
    res = {"seed": seed, "best_val_zMAE": best, "epochs": ep + 1}
    for sp in ("test", "test_project"):
        if not built[sp]:
            continue
        rows = rows_for(fb, built[sp], predict(model, [b[0] for b in built[sp]], dev), sp)
        write_predictions(out_dir / f"pred_{sp}.jsonl", rows)
        res[sp] = all_metrics(rows, fb.names)
    write_json(res, out_dir / "metrics.json")
    print(f"  seed {seed}: {ep + 1} epochs; " + "; ".join(
        f"{sp}: " + ", ".join(f"{k} {v:.3f}" for k, v in headline(res[sp], fb.names).items())
        for sp in ("test", "test_project") if sp in res))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/perf.yaml")
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--arch", choices=["gat", "mlp"])
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    if a.arch:
        cfg["model"]["arch"] = a.arch
        cfg["train"]["out_dir"] += f"_{a.arch}"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fb, built = load(cfg)
    res = []
    for s in (a.seeds or cfg["train"]["seeds"]):
        done = Path(cfg["train"]["out_dir"]) / f"seed{s}" / "metrics.json"
        if done.exists():                                   # finished in an earlier session
            print(f"seed {s}: already finished, skipping")
            res.append(json.load(open(done)))
        else:
            res.append(run_seed(cfg, s, fb, built, dev))
    summary = {}
    for sp in ("test", "test_project"):
        hs = [headline(r[sp], fb.names) for r in res if sp in r]
        if hs:
            summary[sp] = {k: {"mean": float(np.mean([h[k] for h in hs])), "std": float(np.std([h[k] for h in hs]))}
                           for k in hs[0]}
    json.dump(summary, open(Path(cfg["train"]["out_dir"]) / "summary.json", "w"), indent=2)
    for sp, m in summary.items():
        print(sp, {k: round(v["mean"], 4) for k, v in m.items()})


if __name__ == "__main__":
    main()
