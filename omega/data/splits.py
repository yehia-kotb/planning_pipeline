"""Chronological + project-disjoint splits (paper Section VII-B).

* `test_project`: every requirement of `n_test_projects` held-out projects.
* `train` / `val` / `test`: the remaining projects, split by creation date.
* Duplicate groups are never split: the group goes to the split of its
  earliest member, and copies that would land in a different split are
  removed (they duplicate an item that is already elsewhere).
"""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
import pandas as pd


def assign_splits(reqs: list[dict], cfg: dict, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    projects = sorted({r["project"] for r in reqs})
    n_hold = min(cfg["n_test_projects"], max(0, len(projects) - 1))
    held = {str(p) for p in rng.choice(projects, size=n_hold, replace=False)} if n_hold else set()

    dates = pd.to_datetime([r["created"] for r in reqs], utc=True, errors="coerce", format="mixed")
    in_pool = np.array([r["project"] not in held for r in reqs])
    pool_dates = dates[in_pool]
    t1 = pd.Timestamp(cfg["t1"], tz="UTC") if cfg.get("t1") else pool_dates.sort_values()[int(cfg["train_frac"] * len(pool_dates))]
    t2 = pd.Timestamp(cfg["t2"], tz="UTC") if cfg.get("t2") else pool_dates.sort_values()[int((cfg["train_frac"] + cfg["val_frac"]) * len(pool_dates)) - 1]

    for r, d in zip(reqs, dates):
        r["_date"] = d
        if r["project"] in held:
            r["split"] = "test_project"
        elif d < t1:
            r["split"] = "train"
        elif d < t2:
            r["split"] = "val"
        else:
            r["split"] = "test"

    groups = defaultdict(list)
    for r in reqs:
        groups[r["dup_group"]].append(r)
    kept, removed = [], 0
    for g in groups.values():
        target = min(g, key=lambda r: r["_date"])["split"]
        for r in g:
            if r["split"] == target:
                kept.append(r)
            else:
                removed += 1
    for r in kept:
        r.pop("_date", None)
    print(f"[split] t1={t1.date()} t2={t2.date()} held-out projects={sorted(held)}")
    print(f"[split] removed {removed} duplicate copies that crossed splits")
    print("[split] sizes:", dict(Counter(r["split"] for r in kept)))
    return kept
