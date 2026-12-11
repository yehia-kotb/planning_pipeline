"""Graph utilities for ℵ: cycle removal, typed CPM, longest paths.

Graph format (one JSON object per project, file graphs.jsonl):
    {"project": str, "source": str,
     "nodes": [{"id": str, "name": str, "planned_duration": float|null, "actual_duration": float|null}],
     "edges": [{"src": id, "dst": id, "type": "FS"|"SS"|"FF"|"SF", "lag": float}]}
An edge src -> dst means src is the predecessor.
"""
from __future__ import annotations

from collections import defaultdict, deque


def remove_cycles(node_ids: list[str], edges: list[dict]) -> tuple[list[dict], int]:
    """Iterative DFS; drop back edges so the graph becomes a DAG (paper Stage 1).
    Deterministic: nodes and successors are visited in input order."""
    succ = defaultdict(list)
    for k, e in enumerate(edges):
        succ[e["src"]].append((e["dst"], k))
    state = {n: 0 for n in node_ids}  # 0 new, 1 on stack, 2 done
    back = set()
    for root in node_ids:
        if state[root]:
            continue
        stack = [(root, iter(succ[root]))]
        state[root] = 1
        while stack:
            node, it = stack[-1]
            nxt = next(it, None)
            if nxt is None:
                state[node] = 2
                stack.pop()
                continue
            v, k = nxt
            if state.get(v, 2) == 1:
                back.add(k)
            elif state.get(v) == 0:
                state[v] = 1
                stack.append((v, iter(succ[v])))
    return [e for k, e in enumerate(edges) if k not in back], len(back)


def topo_order(node_ids, edges):
    indeg = {n: 0 for n in node_ids}
    succ = defaultdict(list)
    for e in edges:
        succ[e["src"]].append(e["dst"])
        indeg[e["dst"]] += 1
    q = deque(n for n in node_ids if indeg[n] == 0)
    out = []
    while q:
        n = q.popleft()
        out.append(n)
        for m in succ[n]:
            indeg[m] -= 1
            if indeg[m] == 0:
                q.append(m)
    if len(out) != len(node_ids):
        raise ValueError("graph has a cycle; call remove_cycles first")
    return out


def cpm(node_ids, edges, dur: dict) -> dict:
    """Critical Path Method with FS/SS/FF/SF relations and lags.
    Returns ES, EF, LS, LF, TF per node and the project duration T."""
    order = topo_order(node_ids, edges)
    preds, succs = defaultdict(list), defaultdict(list)
    for e in edges:
        preds[e["dst"]].append(e)
        succs[e["src"]].append(e)
    ES, EF = {}, {}
    for j in order:
        d = dur[j]
        es = 0.0
        for e in preds[j]:
            i, lag, t = e["src"], e.get("lag", 0.0) or 0.0, e.get("type", "FS")
            es = max(es, {"FS": EF[i] + lag, "SS": ES[i] + lag,
                          "FF": EF[i] + lag - d, "SF": ES[i] + lag - d}[t])
        ES[j], EF[j] = es, es + d
    T = max(EF.values()) if EF else 0.0
    LS, LF = {}, {}
    for i in reversed(order):
        d = dur[i]
        lf = T
        for e in succs[i]:
            j, lag, t = e["dst"], e.get("lag", 0.0) or 0.0, e.get("type", "FS")
            lf = min(lf, {"FS": LS[j] - lag, "SS": LS[j] - lag + d,
                          "FF": LF[j] - lag, "SF": LF[j] - lag + d}[t])
        LF[i], LS[i] = lf, lf - d
    TF = {n: max(0.0, LS[n] - ES[n]) for n in node_ids}
    return {"ES": ES, "EF": EF, "LS": LS, "LF": LF, "TF": TF, "T": T}


def longest_path_edges(node_ids, edges, reverse=False) -> dict:
    """Max number of edges from each node to any sink (reverse=False, the
    paper's l_i) or from any source to the node (reverse=True)."""
    order = topo_order(node_ids, edges)
    succ, pred = defaultdict(list), defaultdict(list)
    for e in edges:
        succ[e["src"]].append(e["dst"])
        pred[e["dst"]].append(e["src"])
    h = {n: 0 for n in node_ids}
    if not reverse:
        for n in reversed(order):
            h[n] = max((h[m] + 1 for m in succ[n]), default=0)
    else:
        for n in order:
            h[n] = max((h[m] + 1 for m in pred[n]), default=0)
    return h
