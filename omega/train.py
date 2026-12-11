"""Train and evaluate Ω over several seeds.

    python -m omega.train --config configs/omega.yaml

Per seed: train with early stopping on validation micro-F1, tune the
threshold tau on validation, then evaluate the best checkpoint once on
`test` (chronological) and `test_project` (project-disjoint).

Outputs in <out_dir>/seed<k>/ : best.pt, tokenizer/, metrics.json,
pred_<split>.jsonl, statements_<split>.jsonl ; and <out_dir>/summary.json
with mean +- std across seeds.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
import yaml

from common.runtime import set_seed, summarise as common_summarise
from common.schema import write_json
from torch.utils.data import DataLoader

from .dataset import OmegaDataset, collate, load_split
from .metrics import (bootstrap_ci, per_type_f1, presence_metrics, rouge_l, tune_threshold,
                      write_predictions)
from .model import OmegaModel, load_backbone, omega_loss


def make_loader(rows, tok, K, mcfg, bs, shuffle):
    ds = OmegaDataset(rows, tok, K, mcfg["max_len"], mcfg["max_statement_len"])
    fn = partial(collate, pad_id=tok.pad_token_id, eos_id=tok.eos_token_id, bos_id=tok.pad_token_id)
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, collate_fn=fn)


def to(batch, dev):
    return {k: v.to(dev) for k, v in batch.items()}


@torch.no_grad()
def predict(model, loader, dev, tok=None, max_stmt=32, generate=False):
    model.eval()
    probs, attrs, gens = [], [], []
    for batch in loader:
        batch = to(batch, dev)
        out = model(batch["input_ids"], batch["attention_mask"])
        probs.append(torch.sigmoid(out["presence_logits"]).cpu())
        attrs.append(out["attr"][..., 0].cpu())
        if generate and batch["gen_b"].numel() > 0:
            z = out["Z"][batch["gen_b"], batch["gen_k"]]
            ids = model.generate(z, tok.pad_token_id, tok.eos_token_id, max_stmt)
            refs = batch["gen_out"].clamp(min=0)
            for j in range(ids.size(0)):
                gens.append((tok.decode(ids[j], skip_special_tokens=True),
                             tok.decode(refs[j], skip_special_tokens=True)))
    return torch.cat(probs).numpy(), torch.cat(attrs).numpy(), gens


def attr_mae(rows, attr_pred):
    """MAE on the original story-point scale, present + known slots only."""
    err = [abs(math.expm1(attr_pred[i, k]) - a)
           for i, r in enumerate(rows) for k, (a, y) in enumerate(zip(r["attr"], r["y"])) if y and a is not None]
    return float(np.mean(err)) if err else float("nan")


def run_seed(cfg, seed, splits, K, names, dev):
    set_seed(seed)
    mcfg, tcfg = cfg["model"], cfg["train"]
    out_dir = Path(tcfg["out_dir"]) / f"seed{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    corpus = [r["text"] for r in splits["train"]] + [s for r in splits["train"] for s in r["statements"].values()]
    tok, enc = load_backbone(mcfg["backbone"], corpus, save_dir=str(out_dir / "tokenizer"))
    if mcfg["backbone"] != "tiny-random":
        tok.save_pretrained(out_dir / "tokenizer")
    model = OmegaModel(enc, K, len(tok), mcfg).to(dev)

    Ytr = np.array([r["y"] for r in splits["train"]])
    pw = None
    if tcfg["pos_weight"] == "auto":
        pos = Ytr.sum(0).clip(min=1)
        pw = torch.tensor(((len(Ytr) - pos) / pos).clip(1, 10), dtype=torch.float, device=dev)

    bs = tcfg["batch_size"]
    tr = make_loader(splits["train"], tok, K, mcfg, bs, True)
    va = make_loader(splits["val"], tok, K, mcfg, bs, False)

    enc_params = list(model.encoder.parameters())
    enc_ids = {id(p) for p in enc_params}
    head_params = [p for p in model.parameters() if id(p) not in enc_ids]
    opt = torch.optim.AdamW([{"params": enc_params, "lr": tcfg["lr_encoder"]},
                             {"params": head_params, "lr": tcfg["lr_heads"]}], weight_decay=tcfg["weight_decay"])
    total = tcfg["epochs"] * len(tr)
    warm = int(tcfg["warmup_frac"] * total)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm else max(0.0, (total - s) / max(1, total - warm)))

    Yva = np.array([r["y"] for r in splits["val"]])
    best_f, best_tau, bad, history, start_ep = -1, 0.5, 0, [], 0

    # Mixed precision (fp16) on CUDA, e.g. a Colab T4. T5 models can overflow in
    # fp16; after 3 non-finite losses AMP is switched off for the rest of the run.
    use_amp = bool(tcfg.get("amp", False)) and dev == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    n_bad_loss = 0

    # Resume after a disconnect (Colab): last.pt is written after every epoch.
    last = out_dir / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]), opt.load_state_dict(ck["opt"]), sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        best_f, best_tau, bad, history, start_ep = ck["best_f"], ck["best_tau"], ck["bad"], ck["history"], ck["epoch"]
        use_amp = ck.get("use_amp", use_amp)
        random.setstate(ck["py_rng"]), np.random.set_state(ck["np_rng"]), torch.set_rng_state(ck["torch_rng"].cpu())
        print(f"  seed {seed}: resuming after epoch {start_ep} (best val micro-F1 {best_f:.4f})")
        if bad >= tcfg["patience"]:
            start_ep = tcfg["epochs"]                       # early stopping had already triggered

    for ep in range(start_ep, tcfg["epochs"]):
        model.train()
        t0, parts = time.time(), []
        for batch in tr:
            batch = to(batch, dev)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                out = model(batch["input_ids"], batch["attention_mask"])
                loss, p = omega_loss(model, out, batch, tcfg, pw)
            if not torch.isfinite(loss):
                n_bad_loss += 1
                if use_amp and n_bad_loss >= 3:
                    use_amp = False
                    scaler = torch.amp.GradScaler("cuda", enabled=False)
                    print("  WARNING: non-finite losses under fp16; continuing in fp32")
                opt.zero_grad()
                continue
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
            scaler.step(opt), scaler.update()
            sched.step()
            parts.append(p)
        prob, _, _ = predict(model, va, dev)
        tau = tune_threshold(Yva, prob)
        f = presence_metrics(Yva, prob >= tau)["micro_F1"]
        avg = {k: float(np.mean([p[k] for p in parts])) for k in parts[0]}
        history.append({"epoch": ep + 1, "val_micro_F1": f, "tau": tau, **avg, "sec": time.time() - t0})
        print(f"  seed {seed} ep {ep + 1:2d} loss {avg} val micro-F1 {f:.4f} (tau={tau:.2f}) "
              f"[{time.time() - t0:.0f}s{', fp16' if use_amp else ''}]", flush=True)
        if f > best_f:
            best_f, best_tau, bad = f, tau, 0
            torch.save(model.state_dict(), out_dir / "best.tmp")
            (out_dir / "best.tmp").replace(out_dir / "best.pt")
        else:
            bad += 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": ep + 1, "best_f": best_f, "best_tau": best_tau,
                    "bad": bad, "history": history, "use_amp": use_amp, "py_rng": random.getstate(),
                    "np_rng": np.random.get_state(), "torch_rng": torch.get_rng_state()}, last.with_suffix(".tmp"))
        last.with_suffix(".tmp").replace(last)               # atomic: a disconnect never leaves half a file
        if bad >= tcfg["patience"]:
            break

    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=dev))
    results = {"seed": seed, "tau": best_tau, "best_val_micro_F1": best_f, "history": history}
    for sp in ["test", "test_project"]:
        rows = splits.get(sp) or []
        if not rows:
            continue
        ld = make_loader(rows, tok, K, mcfg, bs, False)
        prob, attr, gens = predict(model, ld, dev, tok, mcfg["max_statement_len"], generate=True)
        Y = np.array([r["y"] for r in rows])
        P = prob >= best_tau
        write_predictions(out_dir / f"pred_{sp}.jsonl", [r["req_id"] for r in rows], Y, P, prob)
        with open(out_dir / f"statements_{sp}.jsonl", "w") as f:
            for g, ref in gens:
                f.write(json.dumps({"generated": g, "reference": ref}) + "\n")
        results[sp] = {
            **presence_metrics(Y, P),
            "ci95": bootstrap_ci(Y, P, cfg["eval"]["bootstrap"], seed),
            "per_type_F1": per_type_f1(Y, P, names),
            "attr_MAE_story_points": attr_mae(rows, attr),
            "statement_ROUGE_L": rouge_l([g for g, _ in gens], [r for _, r in gens]),
        }
    write_json(results, out_dir / "metrics.json")
    # free GPU memory before the next seed
    del model, opt
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return results


def summarise(all_res, keys=("micro_F1", "macro_F1", "jaccard", "exact_match",
                            "attr_MAE_story_points", "statement_ROUGE_L")):
    return common_summarise(all_res, keys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/omega.yaml")
    ap.add_argument("--seeds", type=int, nargs="*")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pdir = cfg["data"]["processed_dir"]
    inv = json.load(open(f"{pdir}/inventory.json"))
    K, names = inv["K"], inv["names"]
    splits = {sp: load_split(pdir, sp) for sp in ["train", "val", "test", "test_project"]}
    print(f"device={dev} K={K} sizes=" + str({k: len(v) for k, v in splits.items()}))

    seeds = args.seeds or cfg["train"]["seeds"]
    all_res = []
    for s in seeds:
        done = Path(cfg["train"]["out_dir"]) / f"seed{s}" / "metrics.json"
        if done.exists():                                   # finished in an earlier session
            print(f"seed {s}: already finished, skipping ({done})")
            all_res.append(json.load(open(done)))
        else:
            all_res.append(run_seed(cfg, s, splits, K, names, dev))
    summary = summarise(all_res)
    Path(cfg["train"]["out_dir"]).mkdir(parents=True, exist_ok=True)
    json.dump(summary, open(Path(cfg["train"]["out_dir"]) / "summary.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
