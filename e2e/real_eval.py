"""End-to-end evaluation on REAL requirements (RQ5), CPU, no training.

    python -m e2e.real_eval --config configs/e2e.yaml --n 30

Takes real parent issues (Story/Epic/...) from Omega's held-out splits whose
project is one of Phi's projects, so that the developers' history is known.
Each requirement was really decomposed into sub-tasks, which were really
assigned and resolved. For each requirement the pipeline is run twice:

  predicted : Omega's tasks -> Upsilon -> Phi -> aleph -> M   (the full pipeline)
  oracle    : the REAL sub-tasks -> Upsilon -> Phi -> aleph -> M
              (perfect decomposition; isolates the error that Omega adds)

and compared with what happened:
  * Omega    : task-type F1 / Jaccard, number of tasks, total story points
  * Upsilon  : predicted dependencies vs links recorded between the real sub-tasks
  * Phi      : duration error for the real sub-task with its real assignee
  * M        : rank of the real assignee (MRR, hit@1)
  * plan     : predicted makespan / total hours vs the real elapsed time
               (first sub-task created -> last resolved) and the real sum of
               durations; Spearman correlation across requirements, for the
               predicted and the oracle plans (error propagation from Omega).
Outputs: <out_dir>/real_eval/per_requirement.csv and summary.json
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

from aleph.graph import remove_cycles
from aleph.targets import compute_target
from assign.ahp import ahp_from_config
from assign.jira_eval import build_window, ranking_metrics
from assign.solvers import greedy
from common.schema import iter_issues, read_jsonl
from .loaders import OmegaPredictor, PhiPredictor, UpsilonPredictor
from .run import schedule


def ts(x):
    return pd.Timestamp(x).tz_localize(None) if pd.Timestamp(x).tzinfo else pd.Timestamp(x)


def plan(tasks, project, at, ups, phi, acfg, beta, real_assignee=None):
    """Upsilon -> Phi -> aleph -> M (greedy) for tasks [{key, statement, story_points}]."""
    keys = [t["key"] for t in tasks]
    rel = ups(keys, [t["statement"] for t in tasks])
    edges = []
    for r in rel:
        if r["label"] == "none":
            continue
        typ, d = r["label"].split(":")
        src, dst = (r["i"], r["j"]) if d == "i->j" else (r["j"], r["i"])
        edges.append({"src": src, "dst": dst, "type": typ, "lag": 0.0})
    edges, _ = remove_cycles(keys, edges)
    new = [{"key": t["key"], "project": project, "assignee": (real_assignee or {}).get(t["key"]),
            "created": at.isoformat(), "resolved": None, "type": "Sub-task", "priority": "Major",
            "components": [], "story_points": round(t["story_points"], 1) if t.get("story_points") else None,
            "text": t["statement"], "log_duration_hours": float("nan"), "defects": float("nan"),
            "defect_dates": []} for t in tasks]
    rows, n_hist = phi(project, at, new)
    for k in keys:                                   # keep Phi's task table small
        phi.tasks.pop(k, None)
    exp_h = {k: float(np.mean([math.expm1(r["pred_log_duration"]) for r in rows if r["task"] == k])) for k in keys}
    y, _ = compute_target({"nodes": [{"id": k, "planned_duration": exp_h[k]} for k in keys], "edges": edges},
                          "planned_float")
    W = build_window(rows, acfg, acfg["rates"], beta, y)
    asg = greedy(W["S"]["phi"], W["load"], W["cap"], W["order"])
    emp_of = {W["tasks"][j]: (W["emps"][i] if i >= 0 else None) for j, i in enumerate(asg)}
    byk = {(r["task"], r["employee"]): r for r in rows}
    hrs = {k: math.expm1(byk[(k, e)]["pred_log_duration"]) if e else exp_h[k] for k, e in emp_of.items()}
    st, fi = schedule(keys, edges, emp_of, hrs, y)
    return {"edges": edges, "rows": rows, "W": W, "makespan": max(fi.values()), "total_hours": sum(hrs.values()),
            "n_hist": n_hist, "n_emps": len(W["emps"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/e2e.yaml")
    ap.add_argument("--n", type=int, default=30, help="number of requirements")
    ap.add_argument("--splits", nargs="*", default=["test", "test_project"])
    ap.add_argument("--min_children", type=int, default=3)
    ap.add_argument("--max_children", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--history_project", default=None, help="smoke test only: use this Phi project's history")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    ocfg = yaml.safe_load(open(cfg["omega_config"]))
    pcfg = yaml.safe_load(open(cfg["perf_config"]))
    acfg = yaml.safe_load(open(cfg["assign_config"]))
    beta = ahp_from_config(acfg["ahp"])["weights"]
    out = Path(cfg["out_dir"]) / "real_eval"
    out.mkdir(parents=True, exist_ok=True)

    # ---- requirements: held-out, in a Phi project, with enough sub-tasks -----------------
    perf_projects = {t["project"] for t in read_jsonl(Path(pcfg["data"]["processed_dir"]) / "tasks.jsonl")}
    pdir = Path(ocfg["data"]["processed_dir"])
    cand = [r for sp in a.splits if (pdir / f"{sp}.jsonl").exists() for r in read_jsonl(pdir / f"{sp}.jsonl")
            if (a.history_project or r["project"] in perf_projects)
            and a.min_children <= len(r["subtask_types"]) <= a.max_children]
    print(f"[data] {len(cand)} held-out requirements in Phi's {len(perf_projects)} projects "
          f"with {a.min_children}-{a.max_children} sub-tasks", flush=True)
    if not cand:
        raise SystemExit("no requirement qualifies; lower --min_children or check that Omega and Phi share projects")
    rng = np.random.default_rng(a.seed)
    cand = [cand[i] for i in sorted(rng.choice(len(cand), min(a.n, len(cand)), replace=False))]
    want = {r["req_id"] for r in cand}

    # ---- the real sub-tasks (one streaming pass over the raw issues) ----------------------
    kids = defaultdict(list)
    n = 0
    for r in iter_issues(ocfg["data"]["issue_files"]):
        n += 1
        if r.get("parent_key") in want:
            kids[r["parent_key"]].append(r)
        if n % 500000 == 0:
            print(f"  [raw] {n} issues read", flush=True)
    print(f"[raw] {n} issues read; sub-tasks found for {len(kids)} of {len(want)} requirements", flush=True)

    omega = OmegaPredictor(cfg["omega_config"], cfg["seed"])
    ups = UpsilonPredictor(cfg["upsilon_config"], cfg["seed"])
    phi = PhiPredictor(cfg["perf_config"], cfg["seed"])
    smoke_at = None
    if a.history_project:                            # smoke test: toy requirements and toy Phi data differ in dates
        smoke_at = max(ts(t["resolved"]) for t in phi.tasks.values() if t["project"] == a.history_project)

    res, ranks_all = [], []
    fcsv = open(out / "per_requirement.csv", "w", newline="")
    wr = None
    for idx, req in enumerate(cand):
        subs = kids.get(req["req_id"], [])
        if len(subs) < 2:
            continue
        project = a.history_project or req["project"]
        at = ts(req["created"]) if not a.history_project else smoke_at
        # ---- Omega -------------------------------------------------------------------
        pt = omega(req["text"])
        gold = set(np.flatnonzero(req["y"]).tolist())
        pred = {t["type_id"] for t in pt}
        tp = len(gold & pred)
        f1 = 2 * tp / (len(gold) + len(pred)) if gold or pred else 1.0
        jac = tp / len(gold | pred) if gold | pred else 1.0
        sp_real = [s.get("story_points") for s in subs if s.get("story_points") is not None]
        # ---- real outcome ------------------------------------------------------------
        done = [s for s in subs if s.get("resolved") and s.get("created")]
        real_elapsed = real_sum = None
        if done:
            c0 = min(ts(s["created"]) for s in subs if s.get("created"))
            real_elapsed = (max(ts(s["resolved"]) for s in done) - c0).total_seconds() / 3600
            real_sum = sum(max(0.0, (ts(s["resolved"]) - ts(s["created"])).total_seconds() / 3600) for s in done)
        # ---- the two plans -------------------------------------------------------------
        P = plan([{"key": f"P{idx}-{n}", "statement": t["statement"], "story_points": t["story_points"]}
                  for n, t in enumerate(pt)], project, at, ups, phi, acfg, beta)
        okeys = {s["key"]: f"O{idx}-{n}" for n, s in enumerate(subs)}
        real_as = {okeys[s["key"]]: str(s["assignee"]) for s in subs if s.get("assignee")}
        O = plan([{"key": okeys[s["key"]], "statement": (s.get("title") or "").strip() or "task",
                   "story_points": s.get("story_points")} for s in subs],
                 project, at, ups, phi, acfg, beta, real_assignee=real_as)
        # ---- Upsilon vs recorded links between the real sub-tasks ------------------------
        sk = set(okeys)
        real_links = {frozenset((okeys[s["key"]], okeys[l["other"]])) for s in subs
                      for l in (s.get("links") or []) if l.get("other") in sk and l["other"] != s["key"]}
        pred_links = {frozenset((e["src"], e["dst"])) for e in O["edges"]}
        # ---- Phi on real sub-tasks with their real assignee + rank of that assignee ----------
        act = {okeys[s["key"]]: math.log1p(max(0.0, (ts(s["resolved"]) - ts(s["created"])).total_seconds() / 3600))
               for s in done if s.get("assignee")}
        err = [abs(r["pred_log_duration"] - act[r["task"]]) for r in O["rows"]
               if r["task"] in act and r["employee"] == real_as.get(r["task"])]
        for r in O["rows"]:
            if r["task"] in act and r["employee"] == real_as.get(r["task"]):
                r["is_assignee"], r["actual_log_duration"] = True, act[r["task"]]
        W = build_window(O["rows"], acfg, acfg["rates"], beta, None)
        rk = [x[0] for x in ranking_metrics(W, "phi")[0]]
        ranks_all += rk
        row = {"req_id": req["req_id"], "project": req["project"], "created": str(at.date()),
               "n_real": len(subs), "n_pred": len(pt), "type_f1": f1, "type_jaccard": jac,
               "sp_real": sum(sp_real) if sp_real else None, "sp_pred": sum(t["story_points"] for t in pt),
               "real_links": len(real_links), "pred_links": len(pred_links), "links_hit": len(real_links & pred_links),
               "phi_mae_log_h": float(np.mean(err)) if err else None, "n_phi": len(err),
               "mrr": float(np.mean([1 / x for x in rk])) if rk else None, "n_rank": len(rk),
               "n_candidates": O["n_emps"],
               "real_elapsed_h": real_elapsed, "real_sum_h": real_sum,
               "pred_makespan_h": P["makespan"], "pred_total_h": P["total_hours"],
               "oracle_makespan_h": O["makespan"], "oracle_total_h": O["total_hours"]}
        res.append(row)
        if wr is None:
            wr = csv.DictWriter(fcsv, fieldnames=list(row))
            wr.writeheader()
        wr.writerow(row)
        fcsv.flush()
        print(f"  [{len(res)}/{len(cand)}] {req['req_id']}: {len(subs)} real / {len(pt)} predicted tasks, "
              f"type F1 {f1:.2f}, makespan pred {P['makespan']:.0f} h / oracle {O['makespan']:.0f} h / "
              f"real {real_elapsed if real_elapsed is None else round(real_elapsed)} h", flush=True)
    fcsv.close()

    # ---- summary -----------------------------------------------------------------------------
    def col(k):
        return np.array([r[k] for r in res if r[k] is not None], float)

    def rho(x, y):
        m = [(r[x], r[y]) for r in res if r[x] is not None and r[y] is not None]
        if len(m) < 5:
            return None, len(m)
        s = spearmanr([u for u, _ in m], [v for _, v in m])
        return float(s.statistic), len(m)

    def mae_log(x, y):
        m = [abs(math.log1p(r[x]) - math.log1p(r[y])) for r in res if r[x] is not None and r[y] is not None]
        return float(np.mean(m)) if m else None

    rl, ph = sum(r["real_links"] for r in res), sum(r["pred_links"] for r in res)
    hit = sum(r["links_hit"] for r in res)
    errs = col("phi_mae_log_h")
    ra = np.array(ranks_all, float)
    S = {"n_requirements": len(res), "projects": sorted({r["project"] for r in res}),
         "omega": {"type_f1": float(col("type_f1").mean()), "type_jaccard": float(col("type_jaccard").mean()),
                   "n_real_mean": float(col("n_real").mean()), "n_pred_mean": float(col("n_pred").mean()),
                   "sp_rho": rho("sp_pred", "sp_real")},
         "upsilon": {"real_links": rl, "predicted_links": ph, "correct": hit,
                     "precision": hit / ph if ph else None, "recall": hit / rl if rl else None},
         "phi": {"mae_log_hours_mean_over_requirements": float(errs.mean()) if len(errs) else None,
                 "n_tasks": int(sum(r["n_phi"] for r in res))},
         "m": {"n_tasks": len(ra), "hit1": float(np.mean(ra == 1)) if len(ra) else None,
               "mrr": float(np.mean(1 / ra)) if len(ra) else None,
               "mean_candidates": float(col("n_candidates").mean()),
               "random_mrr_approx": float(np.mean([np.mean(1 / np.arange(1, r["n_candidates"] + 1)) for r in res]))},
         "plan": {"makespan_vs_real_elapsed": {"predicted_rho": rho("pred_makespan_h", "real_elapsed_h"),
                                               "oracle_rho": rho("oracle_makespan_h", "real_elapsed_h"),
                                               "predicted_mae_log": mae_log("pred_makespan_h", "real_elapsed_h"),
                                               "oracle_mae_log": mae_log("oracle_makespan_h", "real_elapsed_h")},
                  "total_hours_vs_real_sum": {"predicted_rho": rho("pred_total_h", "real_sum_h"),
                                              "oracle_rho": rho("oracle_total_h", "real_sum_h"),
                                              "predicted_mae_log": mae_log("pred_total_h", "real_sum_h"),
                                              "oracle_mae_log": mae_log("oracle_total_h", "real_sum_h")},
                  "median_real_elapsed_h": float(np.median(col("real_elapsed_h"))) if len(col("real_elapsed_h")) else None,
                  "median_pred_makespan_h": float(np.median(col("pred_makespan_h"))),
                  "median_oracle_makespan_h": float(np.median(col("oracle_makespan_h")))}}
    json.dump(S, open(out / "summary.json", "w"), indent=2)
    print("\n" + json.dumps(S, indent=2))
    print("wrote", out / "summary.json")


if __name__ == "__main__":
    main()
