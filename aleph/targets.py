"""Criticality targets for ℵ, and a guard against targets the inputs determine.

  longest_path  : paper Eq. (ground_truth_criticality): l_i / max_j l_j, with
                  l_i = edges on the longest path to a sink. EXACTLY computable
                  from the graph -> learning it can at best tie an algorithm.
  planned_float : 1 - TF_i / T from CPM on PLANNED durations. Exactly
                  computable if planned durations are an input feature.
  actual_float  : 1 - TF_i / T from CPM on ACTUAL durations (Ghent tracking
                  data). Not computable at planning time: "which activities
                  will turn out critical?" Recommended for the paper.

Each target also yields a binary label `critical` (TF <= eps * T).
"""
from __future__ import annotations

from .graph import cpm, longest_path_edges


def compute_target(g: dict, target: str, eps: float = 1e-6, min_actual_coverage: float = 0.9):
    ids = [n["id"] for n in g["nodes"]]
    if target == "longest_path":
        h = longest_path_edges(ids, g["edges"])
        m = max(h.values()) or 1
        y = {n: h[n] / m for n in ids}
        crit = {n: h[n] == m for n in ids}
        return y, crit

    key = "planned_duration" if target == "planned_float" else "actual_duration"
    durs = {n["id"]: n.get(key) for n in g["nodes"]}
    known = [d for d in durs.values() if d is not None]
    if len(known) < min_actual_coverage * len(ids) or not known:
        return None, None
    fill = sorted(known)[len(known) // 2]           # median for the few missing
    durs = {k: (v if v is not None else fill) for k, v in durs.items()}
    r = cpm(ids, g["edges"], durs)
    T = r["T"] or 1.0
    y = {n: 1.0 - min(1.0, r["TF"][n] / T) for n in ids}
    crit = {n: r["TF"][n] <= eps * T for n in ids}
    return y, crit


def leakage_warnings(target: str, features: list[str]) -> list[str]:
    w = []
    graph_feats = {"degree6", "structure"}
    if target == "longest_path" and graph_feats & set(features):
        w.append("target 'longest_path' is an exact function of the input graph; a GAT can only "
                 "approximate what a linear-time algorithm computes exactly (the 'longest_path' "
                 "baseline will score perfectly). Use it only as a sanity check, not as RQ2 evidence.")
    if target == "planned_float" and "planned_duration" in features:
        w.append("target 'planned_float' is an exact function of the graph + planned durations "
                 "(CPM); the 'cpm_plan' baseline will score perfectly.")
    if "plan_cpm" in features and target == "planned_float":
        w.append("feature 'plan_cpm' IS the target 'planned_float'.")
    if "structure" in features and target == "longest_path":
        w.append("feature 'structure' contains the normalised height, which IS the target.")
    return w
