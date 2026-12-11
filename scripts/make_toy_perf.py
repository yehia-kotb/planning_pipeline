"""FAKE issue history for smoke-testing performance estimation (never report).

Employees have a hidden speed and quality per issue type, join at different
times (so the test period has new, cold-start employees), and cause bugs
that are linked back with a "causes" link.
"""
import argparse
import math
import random
from datetime import datetime, timedelta

from common.schema import empty_issue, write_jsonl

TYPES = ["Story", "Task", "Bug", "Improvement"]
PRIOS = ["Minor", "Major", "Critical"]
COMPS = ["core", "ui", "api", "db"]
WORDS = {"core": "engine scheduler cache", "ui": "page button layout", "api": "endpoint rest client", "db": "schema query index"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw/toy_perf_issues.jsonl.gz")
    ap.add_argument("--projects", type=int, default=5)
    ap.add_argument("--tasks", type=int, default=700)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    rows, start = [], datetime(2018, 1, 1)
    for p in range(a.projects):
        proj = f"PERF{p}"
        emps = []
        for e in range(14):
            emps.append({"id": f"{proj}-dev{e}", "join": rng.randint(0, 900),
                         "speed": {t: rng.gauss(0, 0.5) for t in TYPES},
                         "quality": rng.gauss(0, 0.6), "comp": rng.choice(COMPS)})
        for i in range(a.tasks):
            day = rng.randint(0, 3 * 365)
            created = start + timedelta(days=day, hours=rng.randint(0, 23))
            active = [e for e in emps if e["join"] <= day] or emps[:1]
            t, comp = rng.choice(TYPES), rng.choice(COMPS)
            # managers tend to give work to people who know the component
            pool = [e for e in active if e["comp"] == comp] if rng.random() < 0.5 else active
            emp = rng.choice(pool or active)
            sp = rng.choice([1, 2, 3, 5, 8])
            skill = emp["speed"][t] + (0.4 if emp["comp"] == comp else 0.0)
            hours = 6 * sp * math.exp(-skill + rng.gauss(0, 0.4))
            resolved = created + timedelta(hours=hours * 3)  # calendar time ~ 3x work time
            key = f"{proj}-{i + 1}"
            r = empty_issue()
            r.update(source="toy", repo="Toy", project=proj, key=key, issue_type=t, is_subtask=False,
                     title=f"{t} on {comp}: {rng.choice(WORDS[comp].split())} {rng.choice(['update', 'fix', 'add', 'refactor'])}",
                     description="", created=created.isoformat(), resolved=resolved.isoformat(),
                     story_points=float(sp), assignee=emp["id"], status="Closed", resolution="Fixed",
                     priority=rng.choice(PRIOS), components=[comp], effort_minutes=hours * 60)
            rows.append(r)
            lam = 0.25 * math.exp(-emp["quality"]) * (1.3 if t == "Story" else 1.0)
            n_bugs = min(5, sum(1 for _ in range(10) if rng.random() < lam / 10 * 3))
            for b in range(n_bugs):
                bc = resolved + timedelta(days=rng.randint(1, 60))
                bk = f"{key}b{b}"
                bug = empty_issue()
                bug.update(source="toy", repo="Toy", project=proj, key=bk, issue_type="Defect", is_subtask=False,
                           title=f"Regression in {comp}", created=bc.isoformat(), resolved=None,
                           assignee=None, priority="Major", components=[comp])
                link = {"name": "Problem/Incident", "outward": "causes", "inward": "is caused by"}
                r["links"].append({**link, "dir": "out", "other": bk})
                bug["links"].append({**link, "dir": "in", "other": key})
                rows.append(bug)
    print("wrote", write_jsonl(rows, a.out), "issues to", a.out)


if __name__ == "__main__":
    main()
