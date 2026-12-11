"""Ω + TF-IDF combination: no training of Ω, only prediction with the saved models.

    python -m omega.ensemble --config configs/omega.yaml

For every finished Ω seed: p = w * p_Omega + (1 - w) * p_TFIDF. The weight w
and the threshold tau are chosen on the VALIDATION split only, then applied
unchanged to test and test_project. Results go to runs/omega_ensemble/:
seed<k>/pred_<split>.jsonl, seed<k>/metrics.json and summary.json, and the
combination is compared with TF-IDF + LR and with Omega alone (paired tests).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from common.schema import write_json

from .baselines import tfidf_lr
from common.stats import holm

from .compare import compare
from .dataset import load_split
from .metrics import (bootstrap_ci, per_type_f1, presence_metrics, tune_threshold,
                      write_predictions)
from .model import OmegaModel, load_backbone
from .train import make_loader, predict

WEIGHTS = [round(w, 2) for w in np.linspace(0, 1, 11)]


def omega_probs(cfg, seed, splits, K, dev):
    mcfg = cfg["model"]
    sdir = Path(cfg["train"]["out_dir"]) / f"seed{seed}"
    corpus = [r["text"] for r in splits["train"]] + [s for r in splits["train"] for s in r["statements"].values()]
    tok, enc = load_backbone(mcfg["backbone"], corpus)
    if (sdir / "tokenizer").exists() and mcfg["backbone"] != "tiny-random":
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(sdir / "tokenizer")
    model = OmegaModel(enc, K, len(tok), mcfg).to(dev)
    model.load_state_dict(torch.load(sdir / "best.pt", map_location=dev))
    out = {}
    for sp in ["val", "test", "test_project"]:
        if splits.get(sp):
            out[sp] = predict(model, make_loader(splits[sp], tok, K, mcfg, cfg["train"]["batch_size"], False), dev)[0]
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/omega.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pdir = cfg["data"]["processed_dir"]
    inv = json.load(open(f"{pdir}/inventory.json"))
    K, names = inv["K"], inv["names"]
    splits = {sp: load_split(pdir, sp) for sp in ["train", "val", "test", "test_project"]}
    Y = {sp: np.array([r["y"] for r in rows]) for sp, rows in splits.items() if rows}
    run_dir = Path(cfg["train"]["out_dir"])
    out_root = run_dir.parent / f"{run_dir.name}_ensemble"
    base_dir = run_dir.parent / "baselines" / "tfidf_lr"

    # TF-IDF + LR: same procedure and seed as omega.baselines, so test predictions match its row
    fn, hp = tfidf_lr([r["text"] for r in splits["train"]], Y["train"],
                      [r["text"] for r in splits["val"]], Y["val"], cfg["seed"])
    p_tf = {sp: fn([r["text"] for r in splits[sp]])[1] for sp in ["val", "test", "test_project"] if splits.get(sp)}
    print(f"TF-IDF + LR refitted {hp}; device={dev}")

    seeds = [s for s in cfg["train"]["seeds"] if (run_dir / f"seed{s}" / "best.pt").exists()]
    all_res, tests = [], {}
    for s in seeds:
        p_om = omega_probs(cfg, s, splits, K, dev)
        best = (-1.0, None, None)
        for w in WEIGHTS:
            pv = w * p_om["val"] + (1 - w) * p_tf["val"]
            tau = tune_threshold(Y["val"], pv)
            f = presence_metrics(Y["val"], pv >= tau)["micro_F1"]
            if f > best[0] + 1e-9:
                best = (f, w, tau)
        f_val, w, tau = best
        res = {"seed": s, "w_omega": float(w), "tau": float(tau), "val_micro_F1": f_val}
        sdir = out_root / f"seed{s}"
        sdir.mkdir(parents=True, exist_ok=True)
        for sp in ["test", "test_project"]:
            if not splits.get(sp):
                continue
            prob = w * p_om[sp] + (1 - w) * p_tf[sp]
            P = (prob >= tau).astype(int)
            path = sdir / f"pred_{sp}.jsonl"
            write_predictions(path, [r["req_id"] for r in splits[sp]], Y[sp], P, prob)
            res[sp] = {**presence_metrics(Y[sp], P), "ci95": bootstrap_ci(Y[sp], P, cfg["eval"]["bootstrap"], s),
                       "per_type_F1": per_type_f1(Y[sp], P, names)}
            if (base_dir / f"pred_{sp}.jsonl").exists():
                tests[(s, sp, "vs_tfidf")] = compare(path, base_dir / f"pred_{sp}.jsonl")
            if (run_dir / f"seed{s}" / f"pred_{sp}.jsonl").exists():
                tests[(s, sp, "vs_omega")] = compare(path, run_dir / f"seed{s}" / f"pred_{sp}.jsonl")
        write_json(res, sdir / "metrics.json")
        all_res.append(res)
        print(f"  seed {s}: w_omega={w:.1f} tau={tau:.2f} val micro-F1 {f_val:.4f} | " +
              " | ".join(f"{sp} micro-F1 {res[sp]['micro_F1']:.4f}" for sp in ["test", "test_project"] if sp in res))

    keys = ("micro_F1", "macro_F1", "jaccard", "exact_match")
    summary = {"n_seeds": len(all_res), "w_omega_per_seed": [r["w_omega"] for r in all_res]}
    for sp in ["test", "test_project"]:
        rs = [r[sp] for r in all_res if sp in r]
        if rs:
            summary[sp] = {k: {"mean": float(np.mean([r[k] for r in rs])), "std": float(np.std([r[k] for r in rs]))}
                           for k in keys}
    # paired tests per seed (per-requirement F1), Holm-adjusted over all comparisons
    adj = holm({f"{s}|{sp}|{c}": t["F1"]["wilcoxon_p"] for (s, sp, c), t in tests.items()})
    summary["tests"] = {f"{s}|{sp}|{c}": {"F1_diff": t["F1"]["mean_diff"], "ci95": t["F1"]["diff_ci95"],
                                         "p": t["F1"]["wilcoxon_p"], "p_holm": adj[f"{s}|{sp}|{c}"], "A12": t["F1"]["A12"]}
                        for (s, sp, c), t in tests.items()}
    write_json(summary, out_root / "summary.json")

    print("\n== Omega + TF-IDF combination (mean +- std over seeds) ==")
    print("weights of Omega chosen on validation:", summary["w_omega_per_seed"])
    for sp in ["test", "test_project"]:
        if sp in summary:
            print(f"{sp:13s} " + "  ".join(f"{k} {summary[sp][k]['mean']:.4f}+-{summary[sp][k]['std']:.4f}" for k in keys))
    print("\n== paired tests, per-requirement F1 (positive diff = combination better) ==")
    for name, t in summary["tests"].items():
        s, sp, c = name.split("|")
        print(f"seed {s} {sp:13s} {c:9s} diff {t['F1_diff']:+.4f}  95% CI [{t['ci95'][0]:+.4f}, {t['ci95'][1]:+.4f}]  "
              f"p_holm {t['p_holm']:.3g}  A12 {t['A12']:.3f}")


if __name__ == "__main__":
    main()
