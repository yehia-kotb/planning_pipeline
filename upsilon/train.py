"""Train and evaluate Υ over several seeds.

    python -m upsilon.data.pairs --config configs/upsilon.yaml
    python -m upsilon.train      --config configs/upsilon.yaml

Per seed: Adam, weighted CE + L2, ReduceLROnPlateau and early stopping on
validation macro-F1; best checkpoint evaluated once on `test` and
`test_project`. Reported both raw and symmetrised (p(i,j) averaged with the
mirrored p(j,i)); `train.symmetrize` picks the headline number.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight

from common.runtime import set_seed, summarise as common_summarise
from common.schema import read_jsonl, write_json
from .features import pair_matrix, task_embeddings
from .metrics import all_metrics, bootstrap_macro_f1, symmetrize, write_predictions
from .model import UpsilonMLP, n_dense_params, upsilon_loss

SPLITS = ["train", "val", "test", "test_project"]


def load(cfg):
    pdir = cfg["data"]["processed_dir"]
    meta = json.load(open(f"{pdir}/meta.json"))
    rows = {sp: list(read_jsonl(f"{pdir}/{sp}.jsonl")) for sp in SPLITS}
    emb = task_embeddings(pdir, cfg["features"])
    X = {sp: pair_matrix(rows[sp], emb, cfg["features"]["pair_mode"]) if rows[sp] else None for sp in SPLITS}
    y = {sp: np.array([r["label"] for r in rows[sp]]) for sp in SPLITS}
    return meta, rows, X, y


@torch.no_grad()
def predict_proba(model, X, dev, bs=4096):
    model.eval()
    out = [torch.softmax(model(torch.tensor(X[s:s + bs], device=dev)), -1).cpu().numpy() for s in range(0, len(X), bs)]
    return np.concatenate(out)


def run_seed(cfg, seed, meta, rows, X, y, dev):
    set_seed(seed)
    tcfg, mcfg = cfg["train"], cfg["model"]
    classes, n_rel = meta["classes"], len(meta["relation_types"])
    C = len(classes)
    out_dir = Path(tcfg["out_dir"]) / f"seed{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    model = UpsilonMLP(X["train"].shape[1], C, mcfg["hidden"], mcfg["batchnorm_layers"], mcfg["dropout"]).to(dev)
    present = np.unique(y["train"])
    w = np.ones(C, dtype=np.float32)
    if tcfg["class_weights"] == "balanced":
        w[present] = compute_class_weight("balanced", classes=present, y=y["train"])
    cw = torch.tensor(w, device=dev)

    opt = torch.optim.Adam(model.parameters(), lr=tcfg["lr"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=tcfg["lr_patience"])
    Xtr = torch.tensor(X["train"], device=dev)
    ytr = torch.tensor(y["train"], device=dev)
    best, bad, hist = -1, 0, []
    for ep in range(tcfg["epochs"]):
        model.train()
        perm = torch.randperm(len(Xtr), device=dev)
        losses = []
        for s in range(0, len(perm), tcfg["batch_size"]):
            b = perm[s:s + tcfg["batch_size"]]
            if len(b) < 2:  # BatchNorm needs >1 sample
                continue
            loss, ce = upsilon_loss(model, model(Xtr[b]), ytr[b], cw, tcfg["l2_mu"])
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(ce)
        pv = predict_proba(model, X["val"], dev)
        if tcfg["symmetrize"]:
            pv = symmetrize(rows["val"], pv, n_rel)
        f = f1_score(y["val"], pv.argmax(1), labels=range(C), average="macro", zero_division=0)
        sched.step(f)
        hist.append({"epoch": ep + 1, "train_ce": float(np.mean(losses)), "val_macro_F1": float(f),
                     "lr": opt.param_groups[0]["lr"]})
        if f > best:
            best, bad = f, 0
            torch.save(model.state_dict(), out_dir / "best.pt")
        else:
            bad += 1
            if bad >= tcfg["patience"]:
                break
    print(f"  seed {seed}: {len(hist)} epochs, best val macro-F1 {best:.4f}")

    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=dev))
    res = {"seed": seed, "best_val_macro_F1": best, "history": hist,
           "dense_params": n_dense_params(X["train"].shape[1], C, mcfg["hidden"])}
    for sp in ["test", "test_project"]:
        if not rows[sp]:
            continue
        p_raw = predict_proba(model, X[sp], dev)
        p_sym = symmetrize(rows[sp], p_raw, n_rel)
        p = p_sym if tcfg["symmetrize"] else p_raw
        pred = p.argmax(1)
        write_predictions(out_dir / f"pred_{sp}.jsonl", rows[sp], y[sp], pred, p)
        groups = [r["unordered_id"] for r in rows[sp]]
        res[sp] = {
            **all_metrics(y[sp], pred, p, classes, rows[sp], n_rel),
            "macro_F1_ci95": bootstrap_macro_f1(y[sp], pred, C, cfg["eval"]["bootstrap"], seed, groups),
            "raw_macro_F1": float(f1_score(y[sp], p_raw.argmax(1), labels=range(C), average="macro", zero_division=0)),
            "raw_mirror_consistency": all_metrics(y[sp], p_raw.argmax(1), p_raw, classes, rows[sp], n_rel)["mirror_consistency"],
        }
    write_json(res, out_dir / "metrics.json")
    return res


def summarise(all_res, keys=("macro_F1", "dependency_F1", "dependency_AP", "direction_acc_on_detected",
                             "mirror_consistency", "unseen_macro_F1", "raw_macro_F1")):
    return common_summarise(all_res, keys, ignore_nan=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/upsilon.yaml")
    ap.add_argument("--seeds", type=int, nargs="*")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    meta, rows, X, y = load(cfg)
    print(f"device={dev} classes={meta['classes']} d_in={X['train'].shape[1]} "
          f"pairs={ {k: len(v) for k, v in rows.items()} }")
    res = []
    for s in (args.seeds or cfg["train"]["seeds"]):
        done = Path(cfg["train"]["out_dir"]) / f"seed{s}" / "metrics.json"
        if done.exists():                                   # finished in an earlier session
            print(f"seed {s}: already finished, skipping")
            res.append(json.load(open(done)))
        else:
            res.append(run_seed(cfg, s, meta, rows, X, y, dev))
    summary = summarise(res)
    json.dump(summary, open(Path(cfg["train"]["out_dir"]) / "summary.json", "w"), indent=2)
    for sp, m in summary.items():
        print(sp, {k: round(v["mean"], 4) for k, v in m.items()})


if __name__ == "__main__":
    main()
