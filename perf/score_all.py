"""Score EVERY (active employee, new task) pair of the test windows with a
trained Φ, as input for the assignment module M.

    python -m perf.score_all --config configs/perf.yaml --seed 1 \
        --out data/assign/candidates.jsonl

One row per (task, employee):
    window, project, start, split, task, employee, is_assignee,
    pred_log_duration, pred_defects                 (Φ)
    hist_log_duration, hist_defects                 (employee's past averages:
                                                     the "fixed-skill" input)
    actual_log_duration, actual_defects             (only for the real assignee)
    experience, tenure_days, n_resolved             (rule in perf/experience.py)
    priority, story_points, type
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import yaml

from common.schema import read_jsonl
from .experience import ExperienceRule
from .features import FeatureBuilder
from .model import PerfGAT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/perf.yaml")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--splits", nargs="*", default=["test", "test_project"])
    ap.add_argument("--out", default="data/assign/candidates.jsonl")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    pdir = Path(cfg["data"]["processed_dir"])
    tasks = {t["key"]: t for t in read_jsonl(pdir / "tasks.jsonl")}
    windows = list(read_jsonl(pdir / "windows.jsonl"))
    fb = FeatureBuilder(cfg, tasks, windows)
    ck = torch.load(Path(cfg["train"]["out_dir"]) / f"seed{a.seed}" / "best.pt", map_location="cpu", weights_only=False)
    model = PerfGAT(ck["d_in"], ck["d_pair"], ck["n_targets"], ck["model_cfg"])
    model.load_state_dict(ck["state"])
    model.eval()
    rule = ExperienceRule(cfg["experience"])
    names = fb.names
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(a.out, "w") as f:
        for wi, w in enumerate(windows):
            if w["split"] not in a.splits:
                continue
            d, flat, keys, cold = fb.window(w, all_pairs=True)
            with torch.no_grad():
                P = fb.unscale(model(d).numpy())
            pair0 = fb.d_emp + fb.d_task
            for (tk, emp), p, fl, c in zip(keys, P, flat, cold):
                t = tasks[tk]
                tenure, n_res = math.expm1(fl[4]), int(round(math.expm1(fl[5])))
                row = {"window": wi, "project": w["project"], "start": w["start"], "split": w["split"],
                       "task": tk, "employee": emp, "is_assignee": emp == t["assignee"], "cold": bool(c),
                       "pred_log_duration": float(p[0]), "pred_defects": float(max(0.0, p[1])) if len(p) > 1 else 0.0,
                       "hist_log_duration": float(fl[pair0 + 0]), "hist_defects": float(fl[pair0 + 1]),
                       "actual_log_duration": t["log_duration_hours"] if emp == t["assignee"] else None,
                       "actual_defects": t["defects"] if emp == t["assignee"] else None,
                       "experience": rule.classify(tenure, n_res), "tenure_days": tenure, "n_resolved": n_res,
                       "priority": t["priority"], "story_points": t["story_points"], "type": t["type"]}
                f.write(json.dumps(row) + "\n")
                n += 1
    print(f"wrote {n} candidate pairs to {a.out} (targets: {names})")


if __name__ == "__main__":
    main()
