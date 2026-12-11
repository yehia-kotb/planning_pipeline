"""Load graphs, compute targets, make project folds, build per-fold features."""
from __future__ import annotations

import json

import numpy as np
import torch
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import Data

from .features import TextEncoder, plan_criticality, structural_features
from .graph import remove_cycles
from .model import EDGE_DIM
from .targets import compute_target, leakage_warnings

REL = {"FS": 2, "SS": 3, "FF": 4, "SF": 5}


def load_graphs(cfg) -> list[dict]:
    tcfg = cfg["targets"]
    graphs, n_back, skipped = [], 0, 0
    for line in open(cfg["graphs_file"]):
        g = json.loads(line)
        ids = [n["id"] for n in g["nodes"]]
        g["edges"], nb = remove_cycles(ids, g["edges"])
        n_back += nb
        if len(ids) < tcfg["min_nodes"]:
            skipped += 1
            continue
        y, crit = compute_target(g, tcfg["target"], min_actual_coverage=tcfg["min_actual_coverage"])
        if y is None:
            skipped += 1
            continue
        g["y"] = [y[i] for i in ids]
        g["critical"] = [bool(crit[i]) for i in ids]
        graphs.append(g)
    print(f"[data] {len(graphs)} projects for target '{tcfg['target']}' "
          f"({skipped} skipped, {n_back} back edges removed)")
    for w in leakage_warnings(tcfg["target"], cfg["features"]["groups"]):
        print("WARNING:", w)
    return graphs


def make_folds(graphs, cfg):
    """Project-level k-fold; inside each training part, val_frac of projects
    are held out for early stopping. Fixed across seeds."""
    tc = cfg["train"]
    rng = np.random.default_rng(cfg["seed"])
    idx = np.arange(len(graphs))
    folds = []
    for tr, te in KFold(tc["k_folds"], shuffle=True, random_state=cfg["seed"]).split(idx):
        tr = rng.permutation(tr)
        n_va = max(1, int(tc["val_frac"] * len(tr)))
        folds.append({"train": tr[n_va:].tolist(), "val": tr[:n_va].tolist(), "test": te.tolist()})
    return folds


def fold_features(graphs, fold, cfg):
    """Return {i: X_i} for every graph, with the text encoder and scaler
    fitted on the fold's TRAINING projects only."""
    groups = cfg["features"]["groups"]
    S = {i: structural_features(g, groups) for i, g in enumerate(graphs)}
    T = {}
    if "text" in groups:
        fc = cfg["features"]
        enc = TextEncoder(fc["text_backend"], fc["text_dim"], fc.get("sbert_model"))
        enc.fit([n["name"] for i in fold["train"] for n in graphs[i]["nodes"]])
        T = {i: enc.transform([n["name"] for n in g["nodes"]]) for i, g in enumerate(graphs)}
    X = {i: np.hstack([a for a in (S[i], T.get(i)) if a is not None and a.size]) for i in S}
    scaler = StandardScaler().fit(np.vstack([X[i] for i in fold["train"]]))
    return {i: scaler.transform(x).astype(np.float32) for i, x in X.items()}


def to_pyg(g, X) -> Data:
    pos = {n["id"]: k for k, n in enumerate(g["nodes"])}
    src, dst, attr = [], [], []
    for e in g["edges"]:
        u, v = pos[e["src"]], pos[e["dst"]]
        rel = REL.get(e.get("type", "FS"), 2)
        for a, b, d in ((u, v, 0), (v, u, 1)):
            src.append(a), dst.append(b)
            row = [0.0] * EDGE_DIM
            row[d] = 1.0
            row[rel] = 1.0
            attr.append(row)
    return Data(x=torch.tensor(X), edge_index=torch.tensor([src, dst], dtype=torch.long).reshape(2, -1),
                edge_attr=torch.tensor(attr, dtype=torch.float).reshape(-1, EDGE_DIM),
                y=torch.tensor(g["y"], dtype=torch.float),
                prior=torch.tensor(plan_criticality(g), dtype=torch.float))
