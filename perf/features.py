"""Features and graphs for performance estimation. Everything that is fitted
(vocabularies, text encoder, target z-scores) is fitted on TRAIN windows only.

Employee features (input of Θ), computed from history known at window start t:
    log #history tasks, mean / std log-duration, mean defects known at t,
    log tenure days, log #resolved tasks ever, log days since last resolution,
    cold-start flag, share of history per issue type and per component
Task features: text embedding, type / priority one-hot, components multi-hot,
    log story points + missing flag
History edge features (employee <-> past task): z log-duration of the past
    task, defects known at t, age of the past task, direction flag
Pair features e'_uv (leave-the-target-out by construction: v is in the
    future, so it is never in u's history): employee mean log-duration and
    defects, share and mean log-duration of past tasks of v's type, share of
    past tasks in v's components, cold-start flag
"""
from __future__ import annotations

import bisect
import math
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from aleph.features import TextEncoder

EDGE_DIM = 4


class WindowData(Data):
    def __inc__(self, key, value, *args, **kwargs):
        if key in ("pair_u", "pair_v"):
            return self.num_nodes
        return super().__inc__(key, value, *args, **kwargs)


class FeatureBuilder:
    def __init__(self, cfg, tasks: dict, windows: list):
        self.cfg, self.tasks = cfg, tasks
        fc = cfg["features"]
        train_keys = [k for w in windows if w["split"] == "train" for k in w["targets"]]
        tr = [tasks[k] for k in train_keys]
        self.types = [t for t, _ in Counter(t["type"] for t in tr).most_common(fc["top_types"])]
        self.prios = [p for p, _ in Counter(t["priority"] for t in tr).most_common(fc["top_priorities"])]
        self.comps = [c for c, _ in Counter(c for t in tr for c in t["components"]).most_common(fc["top_components"])]
        self.names = cfg["targets"]["names"]
        Y = np.array([[t[n] for n in self.names] for t in tr], dtype=float)
        self.mu, self.sd = Y.mean(0), Y.std(0) + 1e-6
        self.global_logdur = float(self.mu[0])
        self.enc = TextEncoder(fc["text_backend"], fc["text_dim"], fc.get("sbert_model")).fit([t["text"] for t in tr])
        self.text = dict(zip(tasks, self.enc.transform([t["text"] for t in tasks.values()])))

        # per-employee sorted resolution / creation times for "ever" statistics
        self.res_times, self.first_seen = defaultdict(list), {}
        for t in tasks.values():
            self.res_times[t["assignee"]].append(pd.Timestamp(t["resolved"]))
            c = pd.Timestamp(t["created"])
            self.first_seen[t["assignee"]] = min(self.first_seen.get(t["assignee"], c), c)
        for v in self.res_times.values():
            v.sort()

    # ------------------------------------------------------------------
    def _onehot(self, val, vocab):
        v = [0.0] * (len(vocab) + 1)
        v[vocab.index(val) if val in vocab else len(vocab)] = 1.0
        return v

    def task_vec(self, t):
        comps = [1.0 if c in t["components"] else 0.0 for c in self.comps]
        sp = t.get("story_points")
        return np.concatenate([self.text[t["key"]], self._onehot(t["type"], self.types),
                               self._onehot(t["priority"], self.prios), comps,
                               [math.log1p(sp) if sp is not None else 0.0, float(sp is None)]]).astype(np.float32)

    def defects_known(self, t, at):
        return sum(1 for d in t["defect_dates"] if pd.Timestamp(d) < at)

    def emp_stats(self, emp, hist, at):
        n = len(hist)
        ld = [h["log_duration_hours"] for h in hist]
        df = [self.defects_known(h, at) for h in hist]
        rs = self.res_times.get(emp, [])
        n_ever = bisect.bisect_left(rs, at)
        last = rs[n_ever - 1] if n_ever else None
        fs = self.first_seen.get(emp)
        tenure = max(0.0, (at - fs).days) if fs is not None and fs < at else 0.0
        type_share = np.zeros(len(self.types) + 1)
        comp_share = np.zeros(len(self.comps))
        for h in hist:
            type_share[self.types.index(h["type"]) if h["type"] in self.types else len(self.types)] += 1
            for c in h["components"]:
                if c in self.comps:
                    comp_share[self.comps.index(c)] += 1
        if n:
            type_share /= n
            comp_share /= n
        vec = [math.log1p(n), float(np.mean(ld)) if n else self.global_logdur, float(np.std(ld)) if n > 1 else 0.0,
               float(np.mean(df)) if n else 0.0, math.log1p(tenure), math.log1p(n_ever),
               math.log1p((at - last).days) if last is not None else 8.0, float(n == 0)]
        return np.concatenate([vec, type_share, comp_share]).astype(np.float32), ld, df

    def pair_vec(self, hist, ld, df, v):
        n = len(hist)
        same_t = [h["log_duration_hours"] for h in hist if h["type"] == v["type"]]
        same_c = [h for h in hist if set(h["components"]) & set(v["components"])]
        mean_ld = float(np.mean(ld)) if n else self.global_logdur
        return np.array([mean_ld, float(np.mean(df)) if n else 0.0,
                         len(same_t) / n if n else 0.0,
                         float(np.mean(same_t)) if same_t else mean_ld,
                         math.log1p(len(same_t)), len(same_c) / n if n else 0.0, float(n == 0)], dtype=np.float32)

    # ------------------------------------------------------------------
    def window(self, w, all_pairs: bool = False, candidates: list | None = None):
        """Return (WindowData for the GAT, flat feature rows for the baselines,
        keys, cold flags). With all_pairs=True every target task is paired with
        EVERY employee active in the window (for the assignment module M);
        keys are then (task, employee) and targets are NaN for non-assignees."""
        at = pd.Timestamp(w["start"])
        H = self.cfg["windows"]["history_days"]
        hist = [self.tasks[k] for k in w["history"]]
        tgts = [self.tasks[k] for k in w["targets"]]
        hist_by = defaultdict(list)
        for h in hist:
            hist_by[h["assignee"]].append(h)
        emps = sorted(({h["assignee"] for h in hist} | {t["assignee"] for t in tgts} | set(candidates or []))
                      - {None})
        eidx = {e: i for i, e in enumerate(emps)}
        estats = {e: self.emp_stats(e, hist_by[e], at) for e in emps}

        d_emp = len(estats[emps[0]][0])
        d_task = len(self.task_vec(tgts[0]))
        self.d_emp, self.d_task = d_emp, d_task       # column layout of the flat rows
        task_nodes = hist + tgts
        X = np.zeros((len(emps) + len(task_nodes), d_emp + d_task + 1), dtype=np.float32)
        for e, i in eidx.items():
            X[i, :d_emp] = estats[e][0]
        for j, t in enumerate(task_nodes):
            X[len(emps) + j, d_emp:d_emp + d_task] = self.task_vec(t)
            X[len(emps) + j, -1] = 1.0                      # node-type flag (task)

        src, dst, attr = [], [], []
        for j, h in enumerate(hist):
            u, v = eidx[h["assignee"]], len(emps) + j
            z = (h["log_duration_hours"] - self.mu[0]) / self.sd[0]
            age = (at - pd.Timestamp(h["resolved"])).days / H
            dk = math.log1p(self.defects_known(h, at))
            for a, b, d in ((u, v, 0.0), (v, u, 1.0)):
                src.append(a), dst.append(b), attr.append([z, dk, age, d])

        pu, pv, pf, Y, flat, keys, cold = [], [], [], [], [], [], []
        for j, t in enumerate(tgts):
            for e in ((candidates or emps) if all_pairs else [t["assignee"]]):
                hv = hist_by[e]
                _, ld, df = estats[e]
                pvec = self.pair_vec(hv, ld, df, t)
                pu.append(eidx[e]), pv.append(len(emps) + len(hist) + j), pf.append(pvec)
                if e == t["assignee"]:
                    Y.append([(t[n] - m) / s for n, m, s in zip(self.names, self.mu, self.sd)])
                else:
                    Y.append([float("nan")] * len(self.names))
                flat.append(np.concatenate([estats[e][0], self.task_vec(t), pvec]))
                keys.append((t["key"], e) if all_pairs else t["key"])
                cold.append(len(hv) == 0)

        data = WindowData(
            x=torch.tensor(X), edge_index=torch.tensor([src, dst], dtype=torch.long).reshape(2, -1),
            edge_attr=torch.tensor(attr, dtype=torch.float).reshape(-1, EDGE_DIM),
            pair_u=torch.tensor(pu), pair_v=torch.tensor(pv), pair_feat=torch.tensor(np.array(pf)),
            y=torch.tensor(Y, dtype=torch.float), num_nodes=X.shape[0])
        data.keys = keys
        data.cold = torch.tensor(cold)
        return data, np.array(flat, dtype=np.float32), keys, cold

    def unscale(self, Z):
        return Z * self.sd + self.mu
