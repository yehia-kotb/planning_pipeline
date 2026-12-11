"""Generate a SMALL FAKE issue file in the common format, for smoke tests only.

The numbers this produces mean nothing; never report them. Requirement
texts contain cue words that make some task types more likely, so a working
model should beat the trivial baseline on it.
"""
import argparse
import random
from datetime import datetime, timedelta

from common.schema import empty_issue, write_jsonl

TYPES = {
    "testing": ["Write unit tests for {f}", "Add integration tests for {f}", "QA verification of {f}"],
    "docs": ["Update documentation for {f}", "Write user guide section on {f}", "Add javadoc to {f}"],
    "ui": ["Implement UI page for {f}", "Add button and dialog for {f}", "Style the {f} screen with CSS"],
    "api": ["Expose REST endpoint for {f}", "Implement backend service for {f}", "Add API validation for {f}"],
    "db": ["Create database migration for {f}", "Add index to {f} table", "Update schema for {f}"],
    "security": ["Add permission checks to {f}", "Encrypt {f} credentials", "Add auth to {f}"],
}
CUES = {
    "ui": ["user can see", "screen", "click", "form"],
    "api": ["external clients", "integration", "service call", "endpoint"],
    "db": ["store", "persist", "history", "records"],
    "security": ["only admins", "secure", "role", "sensitive"],
    "docs": ["documented", "users should understand"],
}
ORDER = {"db": 0, "api": 1, "ui": 2, "security": 2, "testing": 3, "docs": 4}
FEATURES = ["invoice export", "user profile", "search filter", "audit log", "payment refund",
            "notification settings", "report scheduler", "file upload", "team dashboard", "password reset"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw/toy_issues.jsonl.gz")
    ap.add_argument("--n-projects", type=int, default=8)
    ap.add_argument("--per-project", type=int, default=70)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    rows, start = [], datetime(2016, 1, 1)
    for p in range(a.n_projects):
        proj = f"TOY{p}"
        for i in range(a.per_project):
            f = rng.choice(FEATURES)
            active = {t for t in CUES if rng.random() < 0.35} | {"testing"}
            cues = [rng.choice(CUES[t]) for t in active if t in CUES]
            text = f"As a user I want {f} so that {' and '.join(cues) or 'it works'}. " \
                   f"The {f} must handle edge cases and be reliable."
            created = start + timedelta(days=rng.randint(0, 6 * 365))
            key = f"{proj}-{i * 10}"
            parent = empty_issue()
            parent.update(source="toy", repo="Toy", project=proj, key=key, issue_type="Story",
                          is_subtask=False, title=f"{f.title()} feature", description=text,
                          created=created.isoformat(), story_points=float(rng.choice([1, 2, 3, 5, 8])))
            rows.append(parent)
            subs = []
            for j, t in enumerate(sorted(active)):
                s = empty_issue()
                s.update(source="toy", repo="Toy", project=proj, key=f"{key}{j + 1}", issue_type="Sub-task",
                         is_subtask=True, parent_key=key, title=rng.choice(TYPES[t]).format(f=f),
                         created=(created + timedelta(days=1)).isoformat(),
                         story_points=float(rng.choice([1, 2, 3])) if rng.random() < 0.6 else None,
                         assignee=f"u{rng.randint(1, 30)}")
                s["_type"] = t
                subs.append(s)
            # Precedence: db -> api -> ui -> testing; security -> testing; testing -> docs
            for x in subs:
                for z in subs:
                    if x is z:
                        continue
                    if (ORDER[x["_type"]] < ORDER[z["_type"]] and rng.random() < 0.8) or \
                       (x["_type"] == "security" and z["_type"] == "testing" and rng.random() < 0.8):
                        link = {"name": "Blocker", "outward": "blocks", "inward": "is blocked by"}
                        x["links"].append({**link, "dir": "out", "other": z["key"]})
                        z["links"].append({**link, "dir": "in", "other": x["key"]})
                    elif rng.random() < 0.05:
                        link = {"name": "Relates", "outward": "relates to", "inward": "relates to"}
                        x["links"].append({**link, "dir": "out", "other": z["key"]})
            for s in subs:
                s.pop("_type")
                rows.append(s)
    print("wrote", write_jsonl(rows, a.out), "toy issues to", a.out)


if __name__ == "__main__":
    main()
