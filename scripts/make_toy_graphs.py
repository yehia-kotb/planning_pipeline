"""FAKE project schedules for smoke-testing ℵ (never report these numbers).

Layered random DAGs with typed relations. Actual durations deviate from
planned ones by a factor that depends on the activity category, so the
activity name carries real signal about which activities will slip and
become critical.
"""
import argparse
import json
import math
import random

CATS = {  # category -> (names, mean log-overrun)
    "earthwork": (["Excavation", "Grading", "Backfill"], 0.35),
    "concrete": (["Concrete pour", "Formwork", "Foundation slab"], 0.10),
    "steel": (["Steel erection", "Rebar placement"], 0.00),
    "mep": (["HVAC installation", "Electrical wiring", "Plumbing rough-in"], 0.30),
    "it": (["Network setup", "Software integration", "System testing"], 0.40),
    "finish": (["Painting", "Flooring", "Final inspection"], -0.05),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/toy_aleph/graphs.jsonl")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    import os
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        for p in range(a.n):
            layers = [[] for _ in range(rng.randint(4, 7))]
            nodes, k = [], 0
            for li, layer in enumerate(layers):
                for _ in range(rng.randint(2, 6)):
                    cat = rng.choice(list(CATS))
                    names, over = CATS[cat]
                    plan = float(rng.randint(2, 20))
                    act = round(plan * math.exp(rng.gauss(over, 0.25)), 1)
                    nid = str(k + 1)
                    k += 1
                    layer.append(nid)
                    nodes.append({"id": nid, "name": f"{rng.choice(names)} {li + 1}",
                                  "planned_duration": plan, "actual_duration": act})
            edges = []
            for li in range(1, len(layers)):
                for v in layers[li]:
                    for u in rng.sample(layers[li - 1], k=min(len(layers[li - 1]), rng.randint(1, 2))):
                        t = rng.choices(["FS", "SS", "FF", "SF"], [0.85, 0.08, 0.06, 0.01])[0]
                        edges.append({"src": u, "dst": v, "type": t, "lag": float(rng.choice([0, 0, 0, 1, 2]))})
            f.write(json.dumps({"project": f"P{p:03d}", "source": "toy", "nodes": nodes, "edges": edges}) + "\n")
    print("wrote", a.n, "toy projects to", a.out)


if __name__ == "__main__":
    main()
