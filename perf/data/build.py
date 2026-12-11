"""Build the data for performance estimation (Θ + Φ).

    python -m perf.data.build --config configs/perf.yaml

Problem (reformulated, see README): given employee u and a NEW task v created
at time t, predict v's outcomes (duration, defects) if u does it, using only
information available at t.

For every project the timeline is cut into windows [t, t + window_days):
  * targets : resolved, assigned tasks CREATED in the window
  * history : assigned tasks RESOLVED in [t - history_days, t); their outcomes
              are known at t and become edge features of the message graph
Defects of history tasks are counted only if the defect was CREATED before t,
so no future information enters the history.

Outputs in processed_dir: tasks.jsonl (one row per task, with outcome data),
windows.jsonl (one row per window: project, start, split, history, targets),
meta.json
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from common.schema import clean_text, write_jsonl


def _ts(x):
    return pd.Timestamp(x).tz_localize(None) if pd.Timestamp(x).tzinfo is None else pd.Timestamp(x).tz_convert(None)


def iter_issues(paths):
    """Stream issues from the exported files without holding them all in memory.
    The same key in several files is kept once (first file wins), as in load_issues."""
    from common.schema import read_jsonl
    seen = set()
    for p in paths:
        for r in read_jsonl(p):
            k = r.get("key")
            if not k or k in seen:
                continue
            seen.add(k)
            yield r


def _target_hours(r, dc, tc):
    """Duration in hours if r is a usable target task, else None (cheap check, no text)."""
    if r.get("issue_type") not in dc["_types"] or not r.get("assignee") or not r.get("created") or not r.get("resolved"):
        return None
    try:
        c, s = _ts(r["created"]), _ts(r["resolved"])
    except (ValueError, TypeError):
        return None
    days = (s - c).total_seconds() / 86400
    if days < 0 or days > dc["max_duration_days"]:
        return None
    if tc["duration_source"] == "effort":
        return r["effort_minutes"] / 60.0 if r.get("effort_minutes") else None
    return days * 24


def build_tasks(paths, cfg):
    """Two streaming passes (the full Jira + TAWOS export does not fit in Colab's RAM):
      1. count usable tasks per project, choose projects, remember defect creation dates
      2. build task records for the chosen projects only."""
    dc, tc = cfg["data"], cfg["targets"]
    dc["_types"] = set(dc["target_issue_types"])
    rx = [re.compile(p, re.I) for p in tc["defect_phrases"]]
    dtypes = set(tc["defect_issue_types"])

    per, defect_created, n = Counter(), {}, 0
    for r in iter_issues(paths):
        n += 1
        if r.get("issue_type") in dtypes and r.get("created"):
            defect_created[r["key"]] = r["created"]
        if _target_hours(r, dc, tc) is not None:
            per[r["project"]] += 1
        if n % 500000 == 0:
            print(f"[pass 1] {n} issues read", flush=True)
    eligible = sorted(p for p, c in per.items() if c >= dc["min_tasks_per_project"])
    rng = np.random.default_rng(cfg["seed"])
    max_p = dc.get("max_projects", 40)        # default if the key is missing from an older config
    if max_p and len(eligible) > max_p:
        chosen = set(rng.choice(eligible, max_p, replace=False).tolist())
    else:
        chosen = set(eligible)
    print(f"[pass 1] {n} issues; {len(eligible)} projects have >= {dc['min_tasks_per_project']} usable tasks; "
          f"using {len(chosen)} (max_projects={max_p}); {len(defect_created)} defect issues", flush=True)

    tasks = []
    for r in iter_issues(paths):
        if r.get("project") not in chosen:
            continue
        hours = _target_hours(r, dc, tc)
        if hours is None:
            continue
        c = _ts(r["created"])
        defect_dates = set()
        for l in r.get("links") or []:
            bc = defect_created.get(l.get("other"))
            if bc is None:
                continue
            phrase = (l.get("outward") if l["dir"] == "out" else l.get("inward")) or l.get("name") or ""
            if any(x.search(phrase) for x in rx):
                bc = _ts(bc)
                if c <= bc <= c + pd.Timedelta(days=tc["defect_horizon_days"]):
                    defect_dates.add(bc.isoformat())
        tasks.append({
            "key": r["key"], "project": r["project"], "assignee": str(r["assignee"]),
            "created": c.isoformat(), "resolved": _ts(r["resolved"]).isoformat(),
            "type": r.get("issue_type"), "priority": r.get("priority"), "components": r.get("components") or [],
            "story_points": r.get("story_points"),
            "text": (clean_text(r.get("title"), 300) + ". " + clean_text(r.get("description"), 600)).strip(". "),
            "log_duration_hours": math.log1p(hours), "defect_dates": sorted(defect_dates),
            "defects": len(defect_dates),
        })
    dc.pop("_types", None)
    print(f"[tasks] {len(tasks)} resolved+assigned tasks in {len(chosen)} projects; "
          f"{np.mean([t['defects'] > 0 for t in tasks]):.1%} have >=1 linked defect", flush=True)
    return tasks


def build_windows(tasks, cfg):
    """History of a window = past tasks of the employees who appear in its targets
    (most recent `max_history_per_employee` each). In the bipartite graph every past
    task links to ONE employee, so other employees' history cannot reach the scored
    pairs; leaving it out changes nothing but memory and time."""
    W, H = pd.Timedelta(days=cfg["windows"]["window_days"]), pd.Timedelta(days=cfg["windows"]["history_days"])
    cap = cfg["windows"].get("max_history_per_employee", 100) or 10**9
    by_proj = defaultdict(list)
    for t in tasks:
        by_proj[t["project"]].append(t)
    windows = []
    for p, ts in by_proj.items():
        cr = pd.to_datetime([t["created"] for t in ts], format="ISO8601")
        rs = pd.to_datetime([t["resolved"] for t in ts], format="ISO8601")
        start = cr.min().normalize()
        end = cr.max()
        while start <= end:
            tgt_idx = np.where((cr >= start) & (cr < start + W))[0]
            if len(tgt_idx):
                emps = {ts[i]["assignee"] for i in tgt_idx}
                h_idx = np.where((rs < start) & (rs >= start - H))[0]
                per_emp = defaultdict(list)
                for i in h_idx[np.argsort(rs[h_idx].values)[::-1]]:      # most recent first
                    e = ts[i]["assignee"]
                    if e in emps and len(per_emp[e]) < cap:
                        per_emp[e].append(ts[i]["key"])
                windows.append({"project": p, "start": start.isoformat(),
                                "history": [k for v in per_emp.values() for k in v],
                                "targets": [ts[i]["key"] for i in tgt_idx]})
            start += W
    print(f"[windows] {len(windows)} windows; mean history {np.mean([len(w['history']) for w in windows]):.0f} tasks, "
          f"mean targets {np.mean([len(w['targets']) for w in windows]):.0f}", flush=True)
    return windows


def assign_splits(windows, cfg):
    sc = cfg["splits"]
    rng = np.random.default_rng(cfg["seed"])
    projects = sorted({w["project"] for w in windows})
    n_hold = min(sc["n_test_projects"], max(0, len(projects) - 1))
    held = {str(p) for p in rng.choice(projects, n_hold, replace=False)} if n_hold else set()
    pool = sorted(pd.Timestamp(w["start"]) for w in windows if w["project"] not in held)
    t1 = pd.Timestamp(sc["t1"]) if sc.get("t1") else pool[int(sc["train_frac"] * len(pool))]
    t2 = pd.Timestamp(sc["t2"]) if sc.get("t2") else pool[int((sc["train_frac"] + sc["val_frac"]) * len(pool)) - 1]
    for w in windows:
        s = pd.Timestamp(w["start"])
        w["split"] = "test_project" if w["project"] in held else ("train" if s < t1 else "val" if s < t2 else "test")
    print(f"[split] t1={t1.date()} t2={t2.date()} held-out projects={sorted(held)}")
    print("[split] windows:", dict(Counter(w["split"] for w in windows)),
          "target tasks:", {sp: sum(len(w["targets"]) for w in windows if w["split"] == sp)
                            for sp in ("train", "val", "test", "test_project")})
    return windows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/perf.yaml")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    out = Path(cfg["data"]["processed_dir"])
    out.mkdir(parents=True, exist_ok=True)
    tasks = build_tasks(cfg["data"]["issue_files"], cfg)
    windows = assign_splits(build_windows(tasks, cfg), cfg)
    write_jsonl(tasks, out / "tasks.jsonl")
    write_jsonl(windows, out / "windows.jsonl")

    # Each task has one creation date, so it is a target in exactly one window.
    tk = {t["key"]: t for t in tasks}
    train_emps = {tk[k]["assignee"] for w in windows if w["split"] == "train" for k in w["targets"]}
    meta = {"targets": cfg["targets"]["names"], "n_tasks": len(tasks), "n_windows": len(windows),
            "splits": {}}
    for sp in ("train", "val", "test", "test_project"):
        keys = [k for w in windows if w["split"] == sp for k in w["targets"]]
        if keys:
            meta["splits"][sp] = {
                "n_targets": len(keys),
                "frac_employee_unseen_in_train": float(np.mean([tk[k]["assignee"] not in train_emps for k in keys])),
                "mean_log_duration": float(np.mean([tk[k]["log_duration_hours"] for k in keys])),
                "frac_with_defect": float(np.mean([tk[k]["defects"] > 0 for k in keys])),
            }
    json.dump(meta, open(out / "meta.json", "w"), indent=2)
    print(json.dumps(meta["splits"], indent=2))


if __name__ == "__main__":
    main()
