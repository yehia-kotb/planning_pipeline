"""End-to-end data preparation for Ω.

    python -m omega.data.prepare --config configs/omega.yaml

Steps: load issues -> build requirements -> duplicate groups -> splits ->
task inventory (fit on train only) -> labels -> data/processed/<split>.jsonl

Each output record:
    req_id, project, repo, source, created, split, text,
    y            : list[int]  (K presence labels)
    attr         : list[float|null] (sum of sub-task story points per type)
    statements   : {k: target statement for present type k}
    subtask_types: list[int]  (type of every sub-task, in order)
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

from common.schema import load_issues, write_jsonl

from .build_requirements import assign_duplicate_groups, build, text_length_stats
from .splits import assign_splits
from .task_inventory import TaskInventory


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/omega.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    dcfg, scfg, icfg = cfg["data"], cfg["splits"], cfg["inventory"]
    out = Path(dcfg["processed_dir"])
    out.mkdir(parents=True, exist_ok=True)

    issues = load_issues(dcfg["issue_files"])
    reqs = build(issues, dcfg)
    assign_duplicate_groups(reqs, dcfg["near_dup_threshold"])
    reqs = assign_splits(reqs, scfg, cfg["seed"])

    # ---- task inventory: fit on TRAIN sub-task titles only -------------
    train_titles = [s["title"] for r in reqs if r["split"] == "train" for s in r["subtasks"]]
    inv = TaskInventory(icfg["method"], icfg["K"], cfg["seed"], icfg.get("rules_file"),
                        icfg.get("svd_dim", 100), icfg.get("min_df", 3)).fit(train_titles)
    K = inv.K

    all_titles = [s["title"] for r in reqs for s in r["subtasks"]]
    types = inv.predict(all_titles)
    i = 0
    counts = Counter()
    for r in reqs:
        ts = types[i:i + len(r["subtasks"])].tolist()
        i += len(r["subtasks"])
        r["subtask_types"] = ts
        counts.update(ts)
        y = [0] * K
        attr = [None] * K
        statements = {}
        for s, k in zip(r["subtasks"], ts):
            y[k] = 1
            if s.get("story_points") is not None:
                attr[k] = (attr[k] or 0.0) + float(s["story_points"])
            statements.setdefault(str(k), s["title"])  # first sub-task of that type
        r.update(y=y, attr=attr, statements=statements)
    inv.save(out, counts)

    # ---- write splits ------------------------------------------------------
    keep = ["req_id", "project", "repo", "source", "created", "split", "dup_group", "text",
            "y", "attr", "statements", "subtask_types"]
    stats = {"K": K, "type_names": inv.names, "splits": {}}
    for sp in ["train", "val", "test", "test_project"]:
        rows = [{k: r[k] for k in keep} for r in reqs if r["split"] == sp]
        write_jsonl(rows, out / f"{sp}.jsonl")
        if rows:
            Y = np.array([r["y"] for r in rows])
            stats["splits"][sp] = {
                "n_requirements": len(rows),
                "n_projects": len({r["project"] for r in rows}),
                "mean_types_per_req": float(Y.sum(1).mean()),
                "label_density": float(Y.mean()),
                "type_prevalence": Y.mean(0).round(4).tolist(),
                "attr_coverage": float(np.mean([a is not None for r in rows for a, yy in zip(r["attr"], r["y"]) if yy])),
                **text_length_stats(rows),
            }
    json.dump(stats, open(out / "stats.json", "w"), indent=2)
    print(json.dumps({sp: {k: v for k, v in s.items() if k != "type_prevalence"} for sp, s in stats["splits"].items()}, indent=2))


if __name__ == "__main__":
    main()
