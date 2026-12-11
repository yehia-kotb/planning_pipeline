"""FAKE MS-RCPSP instances in the iMOPSE .def layout, for smoke tests only."""
import argparse
import os
import random


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/toy_imopse")
    ap.add_argument("--n", type=int, default=3)
    a = ap.parse_args()
    os.makedirs(a.dir, exist_ok=True)
    rng = random.Random(0)
    for k in range(a.n):
        nt, nr, nq = 30 + 10 * k, 6 + k, 4
        lines = [f"Project name:\ttoy_{k}", f"Tasks:\t{nt}", f"Resources:\t{nr}", "Precedence relations:\t?",
                 f"Number of skill types:\t{nq}", "=" * 60, "ResourceID\tSalary\tSkills"]
        for r in range(nr):
            skills = rng.sample(range(nq), 2)
            lines.append(f"{r + 1}\t\t{rng.uniform(15, 60):.1f}\t" + "\t".join(f"Q{q}: {rng.randint(1, 3)}" for q in skills))
        lines += ["=" * 60, "TaskID\tDuration\tSkills\tPredecessor IDs"]
        for t in range(nt):
            q = rng.randrange(nq)
            preds = sorted(rng.sample(range(1, t + 1), min(t, rng.randint(0, 2)))) if t else []
            lines.append(f"{t + 1}\t\t{rng.randint(5, 40)}\tQ{q}: 1\t" + " ".join(map(str, preds)))
        lines.append("=" * 60)
        open(f"{a.dir}/toy_{k}.def", "w").write("\n".join(lines) + "\n")
    print("wrote", a.n, "toy instances to", a.dir)


if __name__ == "__main__":
    main()
