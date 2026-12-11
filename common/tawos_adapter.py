"""Export issues from the TAWOS dataset (Tawosi et al., MSR 2022).

Usually run for you by `python -m common.fetch tawos`. Manual use, after
loading the MySQL dump (mysql tawos < TAWOS.sql):

    python -m common.tawos_adapter --describe     # tables, resolved columns, link names
    python -m common.tawos_adapter --out data/raw/tawos_issues.jsonl.gz

Table and column names are RESOLVED automatically: for each field the first
name that exists in your copy is used (see ALTERNATIVES); anything set in the
`tawos:` block of configs/data.yaml is tried first. Missing optional fields
become empty. --describe shows what was chosen.

Sub-task -> parent: a parent column is used if one exists; otherwise links
whose name looks like a sub-task/parent link. Which side of such a link is
the parent is decided by issue TYPE (the sub-task side is the child), and
only if both sides have the same kind of type by the Direction column.
"""
from __future__ import annotations

import argparse
import os
import re

import yaml

from .schema import empty_issue, write_jsonl

TABLES = {"issue": ["Issue", "issue", "Issues", "issues"],
          "project": ["Project", "project", "Projects"],
          "link": ["Issue_Link", "issue_link", "IssueLink", "Link"]}
ALTERNATIVES = {
    "issue": {
        "id": ["ID", "Id", "id"],
        "key": ["Issue_Key", "Key", "Jira_Key"],
        "title": ["Title", "Summary"],
        "description": ["Description_Text", "Description"],
        "type": ["Type", "Issue_Type"],
        "status": ["Status"],
        "resolution": ["Resolution"],
        "created": ["Creation_Date", "Created", "Creation_Time"],
        "resolved": ["Resolution_Date", "Resolved", "Resolution_Time"],
        "story_points": ["Story_Point", "Story_Points", "StoryPoint"],
        "assignee": ["Assignee_ID", "Assignee"],
        "project_id": ["Project_ID", "ProjectId"],
        "priority": ["Priority"],
        "effort_minutes": ["Total_Effort_Minutes", "In_Progress_Minutes", "Timespent", "Time_Spent"],
        "parent": ["Parent_ID", "Parent_Issue_ID", "Parent"],
    },
    "project": {"id": ["ID", "Id"], "key": ["Project_Key", "Key", "Name"], "repo": ["Repository_ID", "Repository"]},
    "link": {"src": ["Issue_ID", "Source_Issue_ID"], "dst": ["Target_Issue_ID", "Target_ID", "Linked_Issue_ID"],
             "name": ["Name", "Type", "Link_Type"], "direction": ["Direction"]},
}
REQUIRED = {"issue": ["id", "key", "title", "type", "created"], "project": ["id"], "link": ["src", "dst", "name"]}
SUBTASK_TYPES = {"sub-task", "subtask", "technical task", "sub task"}
PARENT_LINK = re.compile(r"sub.?task|parent", re.I)


def _connect(args):
    import pymysql
    return pymysql.connect(host=args.host, user=args.user, password=args.password or os.environ.get("TAWOS_PW", ""),
                           database=args.db, charset="utf8mb4", cursorclass=pymysql.cursors.DictCursor)


def resolve(conn, user_cfg: dict) -> dict:
    """Pick existing table/column names; user config first, then ALTERNATIVES."""
    with conn.cursor() as cur:
        cur.execute("SHOW TABLES")
        tables = [list(r.values())[0] for r in cur.fetchall()]
        low = {t.lower(): t for t in tables}
        out = {"tables": {}, "cols": {}}
        for logical, cands in TABLES.items():
            pref = user_cfg.get(f"{logical}_table")
            name = next((low[c.lower()] for c in ([pref] if pref else []) + cands if c and c.lower() in low), None)
            if name is None:
                raise SystemExit(f"TAWOS: no {logical} table among {tables}; set tawos.{logical}_table in configs/data.yaml")
            out["tables"][logical] = name
            cur.execute(f"SHOW COLUMNS FROM `{name}`")
            cols = {r["Field"].lower(): r["Field"] for r in cur.fetchall()}
            user_cols = user_cfg.get({"issue": "cols", "project": "project_cols", "link": "link_cols"}[logical]) or {}
            chosen = {}
            for field, alts in ALTERNATIVES[logical].items():
                cand = ([user_cols[field]] if user_cols.get(field) else []) + alts
                chosen[field] = next((cols[c.lower()] for c in cand if c.lower() in cols), None)
            missing = [f for f in REQUIRED[logical] if chosen[f] is None]
            if missing:
                raise SystemExit(f"TAWOS: table {name} has no column for {missing}; columns are {list(cols.values())}")
            out["cols"][logical] = chosen
        if user_cfg.get("parent_column"):
            out["cols"]["issue"]["parent"] = user_cfg["parent_column"]
    return out


def _select(cols: dict) -> str:
    return ", ".join(f"`{c}` AS `{k}`" if c else f"NULL AS `{k}`" for k, c in cols.items())


def describe(conn, R):
    print("tables:", R["tables"])
    for k, v in R["cols"].items():
        print(f"{k} columns:", {f: c for f, c in v.items()})
    with conn.cursor() as cur:
        lc, lt = R["cols"]["link"], R["tables"]["link"]
        cur.execute(f"SELECT `{lc['name']}` n, COUNT(*) c FROM `{lt}` GROUP BY n ORDER BY c DESC")
        print("link names:", [(r["n"], r["c"]) for r in cur.fetchall()])
        ic, it = R["cols"]["issue"], R["tables"]["issue"]
        cur.execute(f"SELECT `{ic['type']}` n, COUNT(*) c FROM `{it}` GROUP BY n ORDER BY c DESC")
        print("issue types:", [(r["n"], r["c"]) for r in cur.fetchall()])


def export(conn, R, user_cfg):
    ic, pc, lc = R["cols"]["issue"], R["cols"]["project"], R["cols"]["link"]
    it, pt, lt = R["tables"]["issue"], R["tables"]["project"], R["tables"]["link"]
    sub_types = {s.lower() for s in (user_cfg.get("subtask_type_names") or [])} | SUBTASK_TYPES
    with conn.cursor() as cur:
        cur.execute(f"SELECT {_select(pc)} FROM `{pt}`")
        projects = {r["id"]: (r["key"], r["repo"]) for r in cur.fetchall()}
        cur.execute(f"SELECT {_select(ic)} FROM `{it}`")
        issues = cur.fetchall()
        by_id = {r["id"]: r for r in issues}
        is_sub = {r["id"]: str(r["type"] or "").lower() in sub_types for r in issues}

        cur.execute(f"SELECT {_select(lc)} FROM `{lt}`")
        links = cur.fetchall()
        links_of, parent_of = {}, {}
        names = user_cfg.get("parent_link_names")
        for l in links:
            d = "out" if str(l.get("direction") or "out").lower().startswith("out") else "in"
            links_of.setdefault(l["src"], []).append(
                {"name": l["name"], "outward": None, "inward": None, "dir": d,
                 "other": by_id[l["dst"]]["key"] if l["dst"] in by_id else None})
            is_parent_link = (l["name"] in names) if names else bool(PARENT_LINK.search(str(l["name"] or "")))
            if not ic["parent"] and is_parent_link and l["src"] in by_id and l["dst"] in by_id:
                s, t = l["src"], l["dst"]
                if is_sub[s] and not is_sub[t]:
                    parent_of[s] = t
                elif is_sub[t] and not is_sub[s]:
                    parent_of[t] = s
                elif d == "out":
                    parent_of[t] = s
                else:
                    parent_of[s] = t
        print(f"[tawos] {len(issues)} issues, {len(links)} links, "
              f"{sum(1 for r in issues if r['parent'] is not None) if ic['parent'] else len(parent_of)} sub-task->parent relations")

        for row in issues:
            r = empty_issue()
            pkey, repo = projects.get(row["project_id"], (None, None))
            pid = row["parent"] if ic["parent"] else parent_of.get(row["id"])
            r.update(source="tawos", repo=str(repo), project=pkey, key=row["key"], issue_type=row["type"],
                     is_subtask=is_sub[row["id"]] or pid is not None,
                     parent_key=by_id[pid]["key"] if pid in by_id else None,
                     title=row["title"], description=row["description"],
                     created=row["created"], resolved=row["resolved"],
                     story_points=float(row["story_points"]) if row["story_points"] is not None else None,
                     assignee=row["assignee"], status=row["status"], resolution=row["resolution"],
                     links=links_of.get(row["id"], []), priority=row["priority"],
                     effort_minutes=float(row["effort_minutes"]) if row["effort_minutes"] is not None else None)
            yield r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--user", default="root")
    ap.add_argument("--password", default=None)
    ap.add_argument("--db", default="tawos")
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--describe", action="store_true")
    ap.add_argument("--out", default="data/raw/tawos_issues.jsonl.gz")
    args = ap.parse_args()
    user_cfg = (yaml.safe_load(open(args.config)) or {}).get("tawos") or {}
    conn = _connect(args)
    R = resolve(conn, user_cfg)
    if args.describe:
        describe(conn, R)
        return
    n = write_jsonl(export(conn, R, user_cfg), args.out)
    print(f"wrote {n} issues to {args.out}")


if __name__ == "__main__":
    main()
