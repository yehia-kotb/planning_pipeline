"""End-to-end run: one requirement in, a staffed and scheduled plan out.

    python -m e2e.run --config configs/e2e.yaml --input examples/requirement.yaml

Every stage receives the PREDICTED output of the previous one:

  1. Ω  requirement text           -> task set (types, statements, story points)
  2. Υ  task pairs                  -> dependency graph (made acyclic)
  3. Φ  (employee, task) pairs      -> predicted duration and defects per employee
  4. ℵ  graph + expected durations  -> criticality (CPM float), or the paper's
                                       longest-path formula (aleph_mode)
  5. M  AHP scores + capacity       -> assignment (paper greedy and exact MILP)
     + a schedule that respects the dependencies and one-task-at-a-time employees

Why Φ runs before ℵ here: CPM criticality needs durations, and in this
pipeline only Φ predicts them (expected duration = mean over candidate
employees). With aleph_mode: longest_path the paper's order is kept and Φ's
durations are not used for criticality.

Outputs in <out_dir>/<input name>/: report.md and result.json.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from aleph.graph import remove_cycles, topo_order
from aleph.targets import compute_target
from assign.ahp import ahp_from_config
from assign.jira_eval import build_window
from assign.solvers import greedy, milp_assign
from .loaders import OmegaPredictor, PhiPredictor, UpsilonPredictor


def schedule(keys, edges, assign_emp, hours, crit):
    """Serial schedule: most critical ready task first; FS/SS/FF/SF respected;
    each employee works on one task at a time. Times in hours from plan start."""
    preds = defaultdict(list)
    for e in edges:
        preds[e["dst"]].append(e)
    start, finish, free = {}, {}, defaultdict(float)
    remaining = set(keys)
    topo_order(keys, edges)  # raises if a cycle slipped through
    while remaining:
        ready = [k for k in remaining if all(e["src"] in finish for e in preds[k])]
        k = max(ready, key=lambda x: (crit.get(x, 0.0), x))
        d = hours[k]
        est = 0.0
        for e in preds[k]:
            s, f = start[e["src"]], finish[e["src"]]
            est = max(est, {"FS": f, "SS": s, "FF": f - d, "SF": s - d}[e.get("type", "FS")])
        emp = assign_emp[k]
        st = max(est, free[emp] if emp else 0.0)
        start[k], finish[k] = st, st + d
        if emp:
            free[emp] = finish[k]
        remaining.remove(k)
    return start, finish


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/e2e.yaml")
    ap.add_argument("--input", required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    inp = yaml.safe_load(open(a.input))
    name = Path(a.input).stem
    out_dir = Path(cfg["out_dir"]) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    at = pd.Timestamp(inp["date"])
    R = {"input": inp}

    # ---------------- 1. Ω ------------------------------------------------
    omega = OmegaPredictor(cfg["omega_config"], cfg["seed"])
    tasks = omega(inp["requirement"])
    for n, t in enumerate(tasks):
        t["key"] = f"NEW-{n + 1}"
    R["omega"] = {"tau": omega.tau, "tasks": tasks}
    print(f"[Ω] {len(tasks)} tasks: " + "; ".join(f"{t['key']} {t['statement']!r} (p={t['prob']:.2f})" for t in tasks))

    # ---------------- 2. Υ ------------------------------------------------
    ups = UpsilonPredictor(cfg["upsilon_config"], cfg["seed"])
    rel = ups([t["key"] for t in tasks], [t["statement"] for t in tasks])
    edges = []
    for r in rel:
        if r["label"] == "none":
            continue
        typ, d = r["label"].split(":")
        src, dst = (r["i"], r["j"]) if d == "i->j" else (r["j"], r["i"])
        edges.append({"src": src, "dst": dst, "type": typ, "lag": 0.0, "confidence": r["confidence"]})
    keys = [t["key"] for t in tasks]
    edges, n_back = remove_cycles(keys, edges)
    R["upsilon"] = {"pairs": rel, "edges": edges, "back_edges_removed": n_back}
    print(f"[Υ] {len(edges)} dependencies: " + ", ".join(f"{e['src']}->{e['dst']} ({e['type']})" for e in edges))

    # ---------------- 3. Φ ------------------------------------------------
    phi = PhiPredictor(cfg["perf_config"], cfg["seed"])
    new = [{"key": t["key"], "project": inp["project"], "assignee": None, "created": at.isoformat(),
            "resolved": None, "type": inp.get("issue_type", "Sub-task"), "priority": inp.get("priority", "Major"),
            "components": inp.get("components", []), "story_points": round(t["story_points"], 1) or None,
            "text": t["statement"], "log_duration_hours": float("nan"), "defects": float("nan"),
            "defect_dates": []} for t in tasks]
    rows, n_hist = phi(inp["project"], at, new, inp.get("employees"))
    emps = sorted({r["employee"] for r in rows})
    print(f"[Φ] scored {len(emps)} employees x {len(tasks)} tasks (history: {n_hist} past tasks)")
    exp_hours = {k: float(np.mean([math.expm1(r["pred_log_duration"]) for r in rows if r["task"] == k])) for k in keys}

    # ---------------- 4. ℵ ------------------------------------------------
    g = {"nodes": [{"id": k, "planned_duration": exp_hours[k]} for k in keys], "edges": edges}
    mode = cfg["aleph_mode"]
    y, is_crit = compute_target(g, "planned_float" if mode == "cpm_expected" else "longest_path")
    R["aleph"] = {"mode": mode, "criticality": y, "critical": is_crit, "expected_hours": exp_hours}
    print("[ℵ] criticality: " + ", ".join(f"{k} {y[k]:.2f}{'*' if is_crit[k] else ''}" for k in keys))

    # ---------------- 5. M ------------------------------------------------
    acfg = yaml.safe_load(open(cfg["assign_config"]))
    ahp = ahp_from_config(acfg["ahp"])
    W = build_window(rows, acfg, acfg["rates"], ahp["weights"], y)
    plans = {
        "greedy (paper)": greedy(W["S"]["phi"], W["load"], W["cap"], W["order"]),
        "milp (exact)": milp_assign(W["S"]["phi"], W["load"], W["cap"], acfg["jira"]["milp_mu"])[0],
    }
    byk = {(r["task"], r["employee"]): r for r in rows}
    R["assign"] = {"ahp": {k: v for k, v in ahp.items() if k != "per_expert"},
                   "capacity_tasks_per_employee": int(W["cap"][0]) if acfg["jira"]["capacity_mode"] == "tasks" else None,
                   "plans": {}}
    for pname, asg in plans.items():
        emp_of = {W["tasks"][j]: (W["emps"][i] if i >= 0 else None) for j, i in enumerate(asg)}
        hrs = {k: (math.expm1(byk[(k, e)]["pred_log_duration"]) if e else exp_hours[k]) for k, e in emp_of.items()}
        st, fi = schedule(keys, edges, emp_of, hrs, y)
        items = []
        for k in sorted(keys, key=lambda x: st[x]):
            e = emp_of[k]
            r = byk.get((k, e), {})
            rate = acfg["rates"].get(r.get("experience"), 0)
            items.append({"task": k, "statement": next(t["statement"] for t in tasks if t["key"] == k),
                          "employee": e, "experience": r.get("experience"), "criticality": y[k],
                          "pred_hours": hrs[k], "pred_cost": hrs[k] * rate, "pred_defects": r.get("pred_defects"),
                          "start_h": st[k], "finish_h": fi[k],
                          "after": [x["src"] for x in edges if x["dst"] == k]})
        R["assign"]["plans"][pname] = {
            "items": items, "makespan_h": max(fi.values()), "total_hours": sum(hrs.values()),
            "total_cost": sum(i["pred_cost"] for i in items),
            "total_defects": sum(i["pred_defects"] or 0 for i in items)}

    # top candidates per task (what M chose from)
    top = {}
    S = W["S"]["phi"]
    for j, k in enumerate(W["tasks"]):
        order = np.argsort(S[j])[:3]
        top[k] = [{"employee": W["emps"][i], "score": float(S[j, i]),
                   "pred_hours": math.expm1(byk[(k, W["emps"][i])]["pred_log_duration"]),
                   "pred_defects": byk[(k, W["emps"][i])]["pred_defects"],
                   "experience": byk[(k, W["emps"][i])]["experience"]} for i in order if np.isfinite(S[j, i])]
    R["phi_top3"] = top

    json.dump(R, open(out_dir / "result.json", "w"), indent=2, default=str)
    (out_dir / "report.md").write_text(render(R, cfg))
    print(f"\nreport: {out_dir / 'report.md'}")
    for pname, p in R["assign"]["plans"].items():
        print(f"\n== {pname}: makespan {p['makespan_h']:.0f} h, cost {p['total_cost']:.0f}, defects {p['total_defects']:.2f}")
        for i in p["items"]:
            print(f"  {i['task']:6s} -> {i['employee']:14s} ({i['experience']:9s}) "
                  f"h {i['start_h']:6.0f}-{i['finish_h']:6.0f}  crit {i['criticality']:.2f}  {i['statement']}")


def render(R, cfg) -> str:
    inp = R["input"]
    L = [f"# End-to-end plan: {inp.get('title', 'requirement')}", "",
         f"**Project:** {inp['project']}  ·  **Planning date:** {inp['date']}", "",
         "## Input requirement", "", f"> {inp['requirement'].strip()}", "",
         "## 1. Ω: tasks", "", f"Decision threshold τ = {R['omega']['tau']:.2f}", "",
         "| Task | Statement | Type | Probability | Story points |", "|---|---|---|---|---|"]
    for t in R["omega"]["tasks"]:
        L.append(f"| {t['key']} | {t['statement']} | {t['type']} | {t['prob']:.2f} | {t['story_points']:.1f} |")
    L += ["", "## 2. Υ: dependencies", ""]
    if R["upsilon"]["edges"]:
        L += ["| Before | After | Relation | Confidence |", "|---|---|---|---|"]
        L += [f"| {e['src']} | {e['dst']} | {e['type']} | {e['confidence']:.2f} |" for e in R["upsilon"]["edges"]]
    else:
        L.append("No dependencies predicted.")
    if R["upsilon"]["back_edges_removed"]:
        L.append(f"\n{R['upsilon']['back_edges_removed']} edge(s) removed to break cycles.")
    L += ["", f"## 3–4. Φ and ℵ: expected duration and criticality (mode: {R['aleph']['mode']})", "",
          "| Task | Expected hours (mean over employees) | Criticality | Critical |", "|---|---|---|---|"]
    for k, v in R["aleph"]["criticality"].items():
        L.append(f"| {k} | {R['aleph']['expected_hours'][k]:.1f} | {v:.2f} | {'yes' if R['aleph']['critical'][k] else ''} |")
    L += ["", "### Best three candidates per task (Φ + AHP score, lower is better)", ""]
    for k, c in R["phi_top3"].items():
        L.append(f"- **{k}**: " + "; ".join(f"{x['employee']} ({x['experience']}, {x['pred_hours']:.0f} h, "
                                            f"{x['pred_defects']:.2f} defects, score {x['score']:.2f})" for x in c))
    ah = R["assign"]["ahp"]
    L += ["", "## 5. M: assignment and schedule", "",
          "AHP weights: " + ", ".join(f"{c} {w:.2f}" for c, w in zip(ah["criteria"], ah["weights"])) + f" (CR = {ah['CR']:.3f})"]
    if R["assign"]["capacity_tasks_per_employee"]:
        L.append(f"Capacity: at most {R['assign']['capacity_tasks_per_employee']} task(s) per employee.")
    for pname, p in R["assign"]["plans"].items():
        L += ["", f"### {pname}", "",
              f"Makespan **{p['makespan_h']:.0f} h** · predicted cost **{p['total_cost']:.0f}** · "
              f"predicted defects **{p['total_defects']:.2f}**", "",
              "| Task | Statement | Employee | Experience | After | Start (h) | Finish (h) | Hours | Cost |",
              "|---|---|---|---|---|---|---|---|---|"]
        for i in p["items"]:
            L.append(f"| {i['task']} | {i['statement']} | {i['employee']} | {i['experience']} | "
                     f"{', '.join(i['after']) or '–'} | {i['start_h']:.0f} | {i['finish_h']:.0f} | "
                     f"{i['pred_hours']:.0f} | {i['pred_cost']:.0f} |")
    L += ["", "---", "Hours are Φ's predicted durations (resolution time unless `duration_source: effort`). "
          "All numbers are model predictions for a plan that has not happened."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
