"""Export issues from the Public Jira Dataset (Montgomery et al., MSR 2022).

Usually run for you by `python -m common.fetch jira`. Manual use:

    python -m common.jira_adapter --list                  # repositories and sizes
    python -m common.jira_adapter --probe Apache          # numeric custom fields on stories
    python -m common.jira_adapter --out data/raw/jira_issues.jsonl.gz --auto-sp

Two ways to read the dump:
  * a running MongoDB with the dump restored (default, --mongo URI), or
  * --bson-dir DIR: read <collection>.bson / .bson.gz files directly, without
    MongoDB (works when the dump is a folder of BSON files, not an .archive).

Each collection is one Jira repository (Apache, MongoDB, ...); each document
is a Jira REST API issue with a `fields` object.

Story points sit in a repository-specific custom field. --auto-sp picks, per
repository, the numeric custom field filled most often on Story issues whose
values are mostly on the story-point scale (0, 0.5, 1, 2, 3, 5, 8, 13, 20, 21,
40, 100), and writes the choice to the config. Fields set by hand in
configs/data.yaml (jira.story_point_fields) take precedence.
"""
from __future__ import annotations

import argparse
import gzip
import itertools
from collections import Counter
from pathlib import Path

import yaml

from .schema import empty_issue, write_jsonl

SP_SCALE = {0, 0.5, 1, 2, 3, 5, 8, 13, 20, 21, 40, 100}


def _get(d, *path):
    for p in path:
        if not isinstance(d, dict):
            return None
        d = d.get(p)
    return d


def _user_id(u):
    if not isinstance(u, dict):
        return None
    # The anonymised release replaces identifiers; take whichever survives.
    return u.get("key") or u.get("name") or u.get("accountId") or u.get("displayName")


def convert(doc: dict, repo: str, sp_fields: list[str]) -> dict:
    f = doc.get("fields", {}) or {}
    r = empty_issue()
    r["source"] = "jira"
    r["repo"] = repo
    r["project"] = _get(f, "project", "key")
    r["key"] = doc.get("key")
    r["issue_type"] = _get(f, "issuetype", "name")
    r["is_subtask"] = bool(_get(f, "issuetype", "subtask"))
    r["parent_key"] = _get(f, "parent", "key")
    r["title"] = f.get("summary")
    r["description"] = f.get("description")
    r["created"] = f.get("created")
    r["resolved"] = f.get("resolutiondate")
    r["assignee"] = _user_id(f.get("assignee"))
    r["status"] = _get(f, "status", "name")
    r["resolution"] = _get(f, "resolution", "name")
    r["priority"] = _get(f, "priority", "name")
    r["components"] = [c.get("name") for c in (f.get("components") or []) if isinstance(c, dict)]
    ts = f.get("timespent") or _get(f, "timetracking", "timeSpentSeconds")
    r["effort_minutes"] = float(ts) / 60.0 if isinstance(ts, (int, float)) else None
    for l in f.get("issuelinks") or []:
        t = l.get("type") or {}
        if "outwardIssue" in l:
            d, other = "out", _get(l, "outwardIssue", "key")
        elif "inwardIssue" in l:
            d, other = "in", _get(l, "inwardIssue", "key")
        else:
            continue
        r["links"].append({"name": t.get("name"), "outward": t.get("outward"),
                           "inward": t.get("inward"), "dir": d, "other": other})
    for sp in sp_fields:
        v = f.get(sp)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            r["story_points"] = float(v)
            break
    return r


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------
class MongoSource:
    def __init__(self, uri, db):
        from pymongo import MongoClient
        self.db = MongoClient(uri)[db]

    def collections(self):
        return sorted(c for c in self.db.list_collection_names() if not c.startswith("system."))

    def count(self, c):
        return self.db[c].estimated_document_count()

    def docs(self, c, stories_only=False, limit=0):
        q = {"fields.issuetype.name": "Story"} if stories_only else {}
        cur = self.db[c].find(q, {"key": 1, "fields": 1})
        return cur.limit(limit) if limit else cur


class BsonDirSource:
    def __init__(self, path):
        self.files = {}
        for p in Path(path).rglob("*.bson*"):
            if p.name.endswith((".bson", ".bson.gz")) and not p.name.startswith("system."):
                self.files[p.name.split(".bson")[0]] = p

    def collections(self):
        return sorted(self.files)

    def count(self, c):
        return None

    def docs(self, c, stories_only=False, limit=0):
        from bson import decode_file_iter
        p = self.files[c]
        fh = gzip.open(p, "rb") if p.suffix == ".gz" else open(p, "rb")
        it = decode_file_iter(fh)
        if stories_only:
            it = (d for d in it if _get(d, "fields", "issuetype", "name") == "Story")
        return itertools.islice(it, limit) if limit else it


# ---------------------------------------------------------------------------
def numeric_custom_fields(src, repo, n=3000):
    counts, values = Counter(), {}
    total = 0
    for doc in src.docs(repo, stories_only=True, limit=n):
        total += 1
        for k, v in (doc.get("fields") or {}).items():
            if k.startswith("customfield_") and isinstance(v, (int, float)) and not isinstance(v, bool):
                counts[k] += 1
                values.setdefault(k, []).append(v)
    return total, counts, values


def detect_story_points(src, repo):
    total, counts, values = numeric_custom_fields(src, repo)
    best, best_score = None, 0.0
    for k, c in counts.items():
        on_scale = sum(v in SP_SCALE for v in values[k]) / len(values[k])
        if c >= 20 and on_scale >= 0.8:
            score = c * on_scale
            if score > best_score:
                best, best_score = k, score
    return best, total, (counts.get(best, 0) if best else 0)


def probe(src, repo):
    total, counts, values = numeric_custom_fields(src, repo)
    print(f"{repo}: {total} Story issues sampled")
    for k, c in counts.most_common(15):
        vals = values[k]
        on = sum(v in SP_SCALE for v in vals) / len(vals)
        print(f"  {k:24s} filled={c:5d} on-story-point-scale={on:.0%} values={sorted(set(vals))[:12]}")
    best, _, _ = detect_story_points(src, repo)
    print(f"  -> auto choice: {best}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mongo", default="mongodb://localhost:27017")
    ap.add_argument("--db", default="JiraRepos")
    ap.add_argument("--bson-dir", help="read BSON files directly instead of MongoDB")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--probe")
    ap.add_argument("--repos", nargs="*", help="collections to export (default: config jira.repos, else all)")
    ap.add_argument("--auto-sp", action="store_true", help="detect story-point fields and save them in the config")
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--out", default="data/raw/jira_issues.jsonl.gz")
    args = ap.parse_args()

    src = BsonDirSource(args.bson_dir) if args.bson_dir else MongoSource(args.mongo, args.db)
    if args.list:
        for c in src.collections():
            print(c, src.count(c))
        return
    if args.probe:
        probe(src, args.probe)
        return

    cfg = yaml.safe_load(open(args.config)) or {}
    jc = cfg.setdefault("jira", {}) or {}
    cfg["jira"] = jc
    sp_map = jc.get("story_point_fields") or {}
    repos = args.repos or jc.get("repos") or src.collections()

    if args.auto_sp:
        for repo in repos:
            if repo in sp_map:
                continue
            best, total, filled = detect_story_points(src, repo)
            if best:
                sp_map[repo] = best
            print(f"[story points] {repo}: {best or 'none found'} ({filled}/{total} stories filled)")
        jc["story_point_fields"] = sp_map
        yaml.safe_dump(cfg, open(args.config, "w"), sort_keys=False)

    def rows():
        for repo in repos:
            sp = sp_map.get(repo, [])
            sp = [sp] if isinstance(sp, str) else sp
            n = 0
            for doc in src.docs(repo):
                yield convert(doc, repo, sp)
                n += 1
            print(f"[export] {repo}: {n} issues", flush=True)

    n = write_jsonl(rows(), args.out)
    print(f"wrote {n} issues to {args.out}")


if __name__ == "__main__":
    main()
