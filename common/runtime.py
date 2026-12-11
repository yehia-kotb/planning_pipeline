"""Helpers shared by the training and comparison scripts of all modules."""
from __future__ import annotations

import argparse
import json
import random

import numpy as np


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU and, if present, GPU)."""
    import torch
    random.seed(seed), np.random.seed(seed), torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def summarise(all_res, keys, splits=("test", "test_project"), ignore_nan=False):
    """Mean and standard deviation of each metric over seeds, per test split."""
    mean, std = (np.nanmean, np.nanstd) if ignore_nan else (np.mean, np.std)
    out = {}
    for sp in splits:
        rs = [r[sp] for r in all_res if sp in r]
        if rs:
            vals = {k: [r.get(k, np.nan) if ignore_nan else r[k] for r in rs] for k in keys}
            out[sp] = {k: {"mean": float(mean(v)), "std": float(std(v))} for k, v in vals.items()}
    return out


def compare_cli(compare_fn) -> None:
    """Command line `python -m <module>.compare A B`: print compare_fn(A, B) as JSON."""
    ap = argparse.ArgumentParser()
    ap.add_argument("a", help="prediction file of method A")
    ap.add_argument("b", help="prediction file of method B")
    args = ap.parse_args()
    print(json.dumps(compare_fn(args.a, args.b), indent=2))
