"""Build labelled task pairs for the dependency module Υ.

    python -m upsilon.data.pairs --config configs/upsilon.yaml --list-links
    python -m upsilon.data.pairs --config configs/upsilon.yaml

Labels. For relation types R (Jira: [FS]; Ghent: [FS, SS, FF, SF]) the
classes are
    0            none
    1..|R|       <type>:i->j   (task i comes first)
    |R|+1..2|R|  <type>:j->i   (task j comes first)
Every unordered pair {a, b} appears in BOTH orders, (a, b) and (b, a), with
mirrored labels, and the two orders always land in the same split.

Why not the paper's 5-class spectrum on ordered pairs? If a must finish
before b, the ordered pair (b, a) has no correct label among
{none, SS, SF, FS, FF} with b as the first argument. The direction has to be
part of the label (or pairs must be put in a canonical order).

Splits. Every TASK gets one split (held-out project -> test_project;
otherwise by its creation date). A pair is kept only if both tasks share a
split, so no task appears in two splits (entity-disjoint, paper G5).

Outputs in processed_dir: {train,val,test,test_project}.jsonl,
tasks.jsonl, meta.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from common.schema import clean_text, iter_issues, normalise_for_dedup, write_jsonl


# ---------------------------------------------------------------------------
# Link -> precedence edges
# ---------------------------------------------------------------------------
def compile_rules(rules):
    return [(re.compile(r["match"], re.I), r["type"], r["order"]) for r in rules]


def match_link(link, rules):
    phrase = (link.get("outward") or "").strip()
    name = (link.get("name") or "").strip()
    for rx, typ, order in rules:
        if (phrase and rx.search(phrase)) or (not phrase and rx.search(name)):
            return typ, order
    return None


def precedence_edges(issues, rules):
    """Return {(first, second): type} and counts. Each Jira link is stored on
    both issues (out on one, in on the other); both views give the same edge."""
    edges, seen_types = {}, Counter()
    conflicts = 0
    for r in issues:
        for l in r.get("links") or []:
            m = match_link(l, rules)
            if not m or not l.get("other"):
                continue
            typ, order = m
            src, dst = (r["key"], l["other"]) if l["dir"] == "out" else (l["other"], r["key"])
            first, second = (src, dst) if order == "forward" else (dst, src)
            if first == second:
                continue
            if (second, first) in edges:
                conflicts += 1
                continue
            edges[(first, second)] = typ
            seen_types[typ] += 1
    # drop pairs that ended up with both directions
    for a, b in list(edges):
        if (b, a) in edges:
            edges.pop((a, b)), edges.pop((b, a), None)
            conflicts += 1
    return edges, conflicts


def list_links(issues):
    c = Counter((l.get("name"), l.get("outward"), l.get("dir")) for r in issues for l in (r.get("links") or []))
    print(f"{'count':>8}  name | outward phrase | dir")
    for (n, o, d), k in c.most_common(60):
        print(f"{k:8d}  {n} | {o} | {d}")


# ---------------------------------------------------------------------------
# Candidate groups
# ---------------------------------------------------------------------------
def candidate_groups(issues, cfg):
    if cfg["pair_scope"] == "siblings":
        g = defaultdict(list)
        for r in issues:
            if r.get("is_subtask") and r.get("parent_key"):
                g[r["parent_key"]].append(r)
        groups = list(g.items())
    elif cfg["pair_scope"] == "project_window":
        by_proj = defaultdict(list)
        for r in issues:
            if r.get("created"):
                by_proj[r["project"]].append(r)
        groups, W = [], pd.Timedelta(days=cfg["window_days"])
        for p, rs in by_proj.items():
            rs.sort(key=lambda r: r["created"])
            ts = pd.to_datetime([r["created"] for r in rs], utc=True, format="mixed")
            start = 0
            # consecutive windows of window_days; pairs only inside a window
            while start < len(rs):
                end = start
                while end < len(rs) and ts[end] - ts[start] <= W:
                    end += 1
                groups.append((f"{p}@{ts[start].date()}", rs[start:end]))
                start = end
    else:
        raise ValueError(cfg["pair_scope"])
    return [(gid, rs) for gid, rs in groups if cfg["min_group_size"] <= len(rs) <= cfg["max_group_size"]]


# ---------------------------------------------------------------------------
# Splits by task
# ---------------------------------------------------------------------------
def task_splits(tasks: dict, scfg: dict, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    projects = sorted({t["project"] for t in tasks.values()})
    if scfg["mode"] == "project":
        perm = list(rng.permutation(projects))
        n = len(perm)
        n_tr, n_va = int(scfg["train_frac"] * n), int(scfg["val_frac"] * n)
        sp = {p: "train" for p in perm[:n_tr]} | {p: "val" for p in perm[n_tr:n_tr + n_va]} | \
             {p: "test_project" for p in perm[n_tr + n_va:]}
        print(f"[split] project mode: {Counter(sp.values())}")
        return {k: sp[t["project"]] for k, t in tasks.items()}

    n_hold = min(scfg["n_test_projects"], max(0, len(projects) - 1))
    held = {str(p) for p in rng.choice(projects, size=n_hold, replace=False)} if n_hold else set()
    keys = list(tasks)
    dates = pd.to_datetime([tasks[k]["created"] for k in keys], utc=True, errors="coerce", format="mixed")
    pool = sorted(d for k, d in zip(keys, dates) if tasks[k]["project"] not in held and not pd.isna(d))
    t1 = pd.Timestamp(scfg["t1"], tz="UTC") if scfg.get("t1") else pool[int(scfg["train_frac"] * len(pool))]
    t2 = pd.Timestamp(scfg["t2"], tz="UTC") if scfg.get("t2") else pool[int((scfg["train_frac"] + scfg["val_frac"]) * len(pool)) - 1]
    out = {}
    for k, d in zip(keys, dates):
        if tasks[k]["project"] in held:
            out[k] = "test_project"
        elif pd.isna(d):
            out[k] = None
        else:
            out[k] = "train" if d < t1 else ("val" if d < t2 else "test")
    print(f"[split] t1={t1.date()} t2={t2.date()} held-out projects={sorted(held)}")
    return out


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/upsilon.yaml")
    ap.add_argument("--list-links", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    dcfg, scfg = cfg["data"], cfg["splits"]
    rng = np.random.default_rng(cfg["seed"])

    if args.list_links:
        list_links(iter_issues(dcfg["issue_files"]))
        return

    # One streaming pass (2.8M issues do not fit in Colab's RAM): links -> precedence
    # edges, and a slim copy of only the issues that can form candidate pairs.
    scope = dcfg["pair_scope"]
    fields = ["key", "project", "is_subtask", "parent_key", "created", "title"]
    slim, n_seen = [], 0

    def stream():
        nonlocal n_seen
        for r in iter_issues(dcfg["issue_files"]):
            n_seen += 1
            if n_seen % 500000 == 0:
                print(f"[load] {n_seen} issues read", flush=True)
            if (scope == "siblings" and r.get("is_subtask") and r.get("parent_key")) or \
               (scope == "project_window" and r.get("created")):
                x = {k: r.get(k) for k in fields}
                if dcfg["text"] == "title_description":
                    x["description"] = (r.get("description") or "")[:3000]
                slim.append(x)
            yield {"key": r["key"], "links": r.get("links")}

    rules = compile_rules(dcfg["precedence_links"])
    edges, conflicts = precedence_edges(stream(), rules)
    print(f"[load] {n_seen} issues; {len(slim)} kept as pair candidates (scope '{scope}')")
    issues = slim
    R = dcfg["relation_types"]
    classes = ["none"] + [f"{t}:i->j" for t in R] + [f"{t}:j->i" for t in R]
    fwd = {t: 1 + i for i, t in enumerate(R)}
    bwd = {t: 1 + len(R) + i for i, t in enumerate(R)}
    print(f"[edges] {len(edges)} precedence edges ({conflicts} contradictory pairs dropped)")

    groups = candidate_groups(issues, dcfg)
    tasks = {r["key"]: r for _, rs in groups for r in rs}
    split_of = task_splits(tasks, scfg, cfg["seed"])

    def text(r):
        t = clean_text(r.get("title"), 300)
        if dcfg["text"] == "title_description":
            t = (t + ". " + clean_text(r.get("description"), 1000)).strip(". ")
        return t

    # ---- enumerate unordered pairs inside each group ----------------------
    pos, neg, dropped_cross = defaultdict(list), defaultdict(list), 0
    in_scope_edges = 0
    for gid, rs in groups:
        for a, b in itertools.combinations(rs, 2):
            ka, kb = a["key"], b["key"]
            sa, sb = split_of.get(ka), split_of.get(kb)
            lab = None
            if (ka, kb) in edges:
                lab = (ka, kb, edges[(ka, kb)])
            elif (kb, ka) in edges:
                lab = (kb, ka, edges[(kb, ka)])
            if lab:
                in_scope_edges += 1
            if sa is None or sa != sb:
                dropped_cross += 1
                continue
            item = {"group": gid, "project": a["project"], "a": ka, "b": kb, "lab": lab}
            (pos if lab else neg)[sa].append(item)
    print(f"[pairs] {in_scope_edges}/{len(edges)} precedence edges fall inside the candidate scope "
          f"'{dcfg['pair_scope']}' ({in_scope_edges / max(1, len(edges)):.1%}); "
          f"{dropped_cross} pairs dropped because their tasks are in different splits")

    # ---- negatives: sampled in train, all (or a ratio) in val/test ---------
    out = Path(dcfg["processed_dir"])
    out.mkdir(parents=True, exist_ok=True)
    norm = {k: normalise_for_dedup(text(t)) for k, t in tasks.items()}
    train_title_pairs = set()
    meta = {"classes": classes, "relation_types": R, "pair_scope": dcfg["pair_scope"],
            "n_edges": len(edges), "edges_in_scope": in_scope_edges, "splits": {}}
    used_tasks = set()
    for sp in ["train", "val", "test", "test_project"]:
        P, N = pos[sp], neg[sp]
        ratio = dcfg["train_neg_ratio"] if sp == "train" else dcfg["eval_neg"]
        if ratio != "all" and len(N) > ratio * len(P):
            idx = rng.choice(len(N), size=int(ratio * len(P)), replace=False)
            N = [N[i] for i in sorted(idx)]
        rows = []
        for it in P + N:
            a, b = it["a"], it["b"]
            if it["lab"]:
                first, second, typ = it["lab"]
                lab_ab = fwd[typ] if first == a else bwd[typ]
                lab_ba = bwd[typ] if first == a else fwd[typ]
            else:
                lab_ab = lab_ba = 0
            uid = f"{a}|{b}"
            for i, j, lab in ((a, b, lab_ab), (b, a, lab_ba)):
                rows.append({"pair_id": f"{i}|{j}", "unordered_id": uid, "i": i, "j": j, "label": lab,
                             "group": it["group"], "project": it["project"]})
                used_tasks.update((i, j))
        if sp == "train":
            train_title_pairs = {(norm[r["i"]], norm[r["j"]]) for r in rows}
        for r in rows:
            r["title_pair_seen_in_train"] = (norm[r["i"]], norm[r["j"]]) in train_title_pairs
        write_jsonl(rows, out / f"{sp}.jsonl")
        labs = Counter(classes[r["label"]] for r in rows)
        meta["splits"][sp] = {
            "n_pairs": len(rows), "n_tasks": len({r["i"] for r in rows}),
            "n_projects": len({r["project"] for r in rows}), "labels": dict(labs),
            "frac_title_pair_seen_in_train": float(np.mean([r["title_pair_seen_in_train"] for r in rows])) if rows else None,
        }
    write_jsonl(({"key": k, "text": text(tasks[k]), "split": split_of[k], "project": tasks[k]["project"]}
                 for k in sorted(used_tasks)), out / "tasks.jsonl")
    json.dump(meta, open(out / "meta.json", "w"), indent=2)
    print(json.dumps(meta["splits"], indent=2))


if __name__ == "__main__":
    main()
