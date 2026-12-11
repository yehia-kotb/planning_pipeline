"""Evaluate M on the iMOPSE MS-RCPSP benchmark (paper RQ4, outcome-independent check).

    python -m assign.imopse --config configs/assign.yaml

iMOPSE gives tasks (duration, required skill and level, predecessors) and
resources (salary, skills with levels). There is nothing to learn here:
this part tests M's constraint handling and AHP-weighted choice against
published best-known solutions.

Eligibility uses the paper's equations (Section IV-C), with one correction:
    v_exist = prod_j (1 - b_j + b_j * has_j)          has_j = resource HAS skill j
    v_level = prod_j (1 - b_j + b_j * 1[psi_j >= req_j])
    eligible = v_exist * v_level
with b = the task's required skills (binary), req = required levels,
psi = the resource's skill levels. iMOPSE uses skill level 0 (e.g. "Q3: 0"),
so the paper's 1[psi_j > 0] would wrongly exclude a resource that has the
skill at level 0; existence must be "has the skill", not "level > 0".

Solver (schedule-aware version of the paper's greedy): serial schedule
generation. Tasks in precedence-feasible order, highest criticality first
(criticality = CPM latest start, ascending). Each task goes to the eligible
resource minimising
    beta_c * mm(salary * duration) + beta_t * mm(finish time)
where a resource works on one task at a time. Objectives reported as in
iMOPSE: makespan (duration) and total cost.

The parser was checked on the 36 d36 instances of github.com/imopse/iMOPSE
(configurations/problems/MSRCPSP/d36). Some task ids are missing in those files
(removed summary tasks); predecessor ids that do not exist are dropped.
Report final numbers with the official iMOPSE validator.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
import yaml

_SKILL = re.compile(r"Q(\d+)\s*:\s*(\d+)")


def parse_def(path):
    text = Path(path).read_text(errors="ignore")
    res, tasks, section = [], [], None
    for line in text.splitlines():
        s = line.strip()
        if not s or set(s) <= {"="}:
            continue
        low = s.lower()
        if low.startswith("resourceid"):
            section = "R"
            continue
        if low.startswith("taskid"):
            section = "T"
            continue
        if section is None or ":" in s.split()[0]:
            continue
        skills = {int(q): int(l) for q, l in _SKILL.findall(s)}
        head = _SKILL.split(s)[0].split()
        if section == "R" and len(head) >= 2:
            res.append({"id": int(head[0]), "salary": float(head[1]), "skills": skills})
        elif section == "T" and len(head) >= 2:
            tail = s[s.rfind(":") + 1:] if skills else ""
            nums = [int(x) for x in re.findall(r"\d+", tail)]
            preds = nums[1:] if skills else [int(x) for x in head[2:]]
            tasks.append({"id": int(head[0]), "duration": float(head[1]), "skills": skills, "preds": preds})
    ids = {t["id"] for t in tasks}
    for t in tasks:
        t["preds"] = [p for p in t["preds"] if p in ids and p != t["id"]]
    return {"name": Path(path).stem, "resources": res, "tasks": tasks}


def eligibility(inst):
    """Paper equations: matrix E[task, resource] in {0, 1}."""
    Q = 1 + max([q for r in inst["resources"] for q in r["skills"]] + [q for t in inst["tasks"] for q in t["skills"]] + [0])
    psi = np.zeros((len(inst["resources"]), Q))
    has = np.zeros((len(inst["resources"]), Q))
    for i, r in enumerate(inst["resources"]):
        for q, l in r["skills"].items():
            psi[i, q], has[i, q] = l, 1
    E = np.zeros((len(inst["tasks"]), len(inst["resources"])), dtype=bool)
    for j, t in enumerate(inst["tasks"]):
        b = np.zeros(Q)
        req = np.zeros(Q)
        for q, l in t["skills"].items():
            b[q], req[q] = 1, l
        v_exist = np.prod(1 - b + b * has, axis=1)
        v_level = np.prod(1 - b + b * (psi >= req), axis=1)
        E[j] = (v_exist * v_level) > 0
    return E


def latest_starts(inst):
    ids = [t["id"] for t in inst["tasks"]]
    dur = {t["id"]: t["duration"] for t in inst["tasks"]}
    succ = {i: [] for i in ids}
    for t in inst["tasks"]:
        for p in t["preds"]:
            if p in succ:
                succ[p].append(t["id"])
    order = topo(inst)
    ES = {}
    for i in order:
        t = next(x for x in inst["tasks"] if x["id"] == i)
        ES[i] = max([ES[p] + dur[p] for p in t["preds"] if p in ES] + [0.0])
    T = max(ES[i] + dur[i] for i in ids)
    LS = {}
    for i in reversed(order):
        LS[i] = min([LS[s] for s in succ[i]] + [T]) - dur[i]
    return LS


def topo(inst):
    preds = {t["id"]: set(p for p in t["preds"]) for t in inst["tasks"]}
    done, order = set(), []
    while len(order) < len(preds):
        ready = sorted(i for i, p in preds.items() if i not in done and p <= done)
        if not ready:
            raise ValueError("cycle in precedence relations")
        for i in ready:
            done.add(i), order.append(i)
    return order


def schedule(inst, E, choose, rng=None):
    """Serial schedule generation; `choose(j, cand, finish, cost)` picks a resource."""
    LS = latest_starts(inst)
    pos = {t["id"]: j for j, t in enumerate(inst["tasks"])}
    free = np.zeros(len(inst["resources"]))
    fin, assign = {}, {}
    remaining = {t["id"] for t in inst["tasks"]}
    while remaining:
        ready = [i for i in remaining if all(p in fin for p in inst["tasks"][pos[i]]["preds"] if p in pos)]
        i = min(ready, key=lambda x: (LS[x], x))               # most critical ready task
        t = inst["tasks"][pos[i]]
        cand = np.where(E[pos[i]])[0]
        if len(cand) == 0:
            raise ValueError(f"task {i} has no eligible resource")
        est = max([fin[p] for p in t["preds"] if p in fin] + [0.0])
        start = np.maximum(est, free[cand])
        finish = start + t["duration"]
        cost = np.array([inst["resources"][r]["salary"] * t["duration"] for r in cand])
        k = choose(pos[i], cand, finish, cost)
        r = cand[k]
        free[r] = finish[k]
        fin[i] = float(finish[k])
        assign[i] = (int(inst["resources"][r]["id"]), float(start[k]))
        remaining.remove(i)
    makespan = max(fin.values())
    total = sum(inst["resources"][[x["id"] for x in inst["resources"]].index(a[0])]["salary"] *
                inst["tasks"][pos[i]]["duration"] for i, a in assign.items())
    return {"duration": makespan, "cost": total, "assignment": assign}


def mm(x):
    return (x - x.min()) / (x.max() - x.min()) if x.max() > x.min() else np.zeros_like(x)


def ahp_choice(beta_cost):
    return lambda j, cand, finish, cost: int(np.argmin(beta_cost * mm(cost) + (1 - beta_cost) * mm(finish)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/assign.yaml")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    ic = cfg["imopse"]
    files = sorted(Path(ic["dir"]).glob("*.def"))
    if not files:
        print(f"no .def files in {ic['dir']}")
        return
    best = {}
    if ic.get("best_known_csv"):
        for r in csv.DictReader(open(ic["best_known_csv"])):
            best[r["instance"]] = (float(r["duration"]), float(r["cost"]))
    from .ahp import ahp_from_config
    ahp = ahp_from_config(cfg["ahp"])
    w = dict(zip(ahp["criteria"], ahp["weights"]))
    # iMOPSE has two objectives: cost and duration (no defects). Renormalise the AHP weights.
    b_ahp = w.get("financial_cost", 0.5) / (w.get("financial_cost", 0.5) + w.get("duration", 0.5))
    b_ahp = round(b_ahp, 6)   # equal weights must give exactly 0.5 (ties in the min-max score)
    rng = np.random.default_rng(cfg["seed"])
    rows = []
    for f in files:
        inst = parse_def(f)
        E = eligibility(inst)
        methods = {
            "cheapest": lambda j, c, fi, co: int(np.argmin(co + 1e-9 * fi)),
            "earliest_finish": lambda j, c, fi, co: int(np.argmin(fi + 1e-9 * co)),
            "ahp": ahp_choice(b_ahp),
            **{f"beta_cost={b}": ahp_choice(b) for b in ic["beta_sweep"]},
        }
        out = {"instance": inst["name"], "tasks": len(inst["tasks"]), "resources": len(inst["resources"]),
               "eligible_pairs": float(E.mean())}
        for name, fn in methods.items():
            s = schedule(inst, E, fn)
            out[name] = {"duration": s["duration"], "cost": s["cost"]}
        rs = [schedule(inst, E, lambda j, c, fi, co: int(rng.integers(len(c)))) for _ in range(ic["random_repeats"])]
        out["random"] = {"duration": float(np.mean([s["duration"] for s in rs])), "cost": float(np.mean([s["cost"] for s in rs]))}
        if inst["name"] in best:
            bd, bc = best[inst["name"]]
            for name in list(methods) + ["random"]:
                out[name]["gap_duration_%"] = 100 * (out[name]["duration"] - bd) / bd
                out[name]["gap_cost_%"] = 100 * (out[name]["cost"] - bc) / bc
        rows.append(out)
        print(f"{inst['name']:28s} " + "  ".join(f"{m}: D={out[m]['duration']:.0f} C={out[m]['cost']:.0f}"
                                                 for m in ("random", "cheapest", "earliest_finish", "ahp")))
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    json.dump({"ahp_beta_cost": b_ahp, "instances": rows}, open(out_dir / "imopse_results.json", "w"), indent=2)
    print(f"AHP cost weight after renormalising to (cost, duration): {b_ahp:.3f}")


if __name__ == "__main__":
    main()
