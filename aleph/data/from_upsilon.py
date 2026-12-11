"""Turn Υ predictions into graphs.jsonl, so ℵ can run on predicted
dependencies (end-to-end pipeline, RQ5).

    python -m aleph.data.from_upsilon --config configs/upsilon.yaml \
        --pred runs/upsilon/seed1/pred_test.jsonl --out data/aleph/graphs_from_upsilon_test.jsonl

One graph per candidate group (e.g. per parent requirement). A predicted
class "T:i->j" gives the edge i -> j of type T; "T:j->i" gives j -> i.
Graphs carry no durations, so only `longest_path` can be computed on them,
or a trained ℵ model can be applied with features that need no durations.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import yaml

from common.schema import read_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/upsilon.yaml")
    ap.add_argument("--pred", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pdir = Path(yaml.safe_load(open(a.config))["data"]["processed_dir"])
    classes = json.load(open(pdir / "meta.json"))["classes"]
    rows = {r["pair_id"]: r for r in read_jsonl(pdir / f"{a.split}.jsonl")}
    names = {t["key"]: t["text"] for t in read_jsonl(pdir / "tasks.jsonl")}

    nodes, edges = defaultdict(set), defaultdict(dict)
    for p in map(json.loads, open(a.pred)):
        r = rows[p["pair_id"]]
        g = r["group"]
        nodes[g].update((r["i"], r["j"]))
        c = classes[p["pred"]]
        if c == "none":
            continue
        typ, d = c.split(":")
        src, dst = (r["i"], r["j"]) if d == "i->j" else (r["j"], r["i"])
        edges[g][(src, dst)] = typ            # both orders give the same edge once symmetrised
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for g in sorted(nodes):
            f.write(json.dumps({"project": g, "source": "upsilon_pred",
                                "nodes": [{"id": n, "name": names.get(n, n), "planned_duration": None,
                                           "actual_duration": None} for n in sorted(nodes[g])],
                                "edges": [{"src": s, "dst": d, "type": t, "lag": 0.0}
                                          for (s, d), t in edges[g].items()]}) + "\n")
    print(f"wrote {len(nodes)} graphs to {a.out}")


if __name__ == "__main__":
    main()
