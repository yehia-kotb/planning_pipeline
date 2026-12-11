"""Read the Ghent OR&S real-project library (DSLIB) into graphs.jsonl for ℵ.

    python -m aleph.data.ghent --dir data/ghent --out data/aleph/graphs.jsonl
    python -m aleph.data.ghent --inspect "data/ghent/C2011-05 Telecom System Agnes.xlsx"

Format (checked on DSLIB v3.4, 231 workbooks, one per project):
  * sheet "Baseline Schedule": two header rows; the second has
    ID | Name | WBS | Predecessors | Successors | Baseline Start | Baseline End | Duration | ...
    Rows include SUMMARY rows (the project itself and work packages): a row
    is a summary if another row's WBS starts with its WBS + "."; they are dropped.
    Durations are strings such as "5d", "4h"; converted to HOURS (hours_per_day).
    Predecessors look like "2FS", "3SS+2d", "1;4FF" (type defaults to FS).
  * tracking sheets "Project Control - TP1", "TP2", ... (145 of 231 projects):
    header row with ID | Name | ... | Actual Start | Actual Duration | ... | Tracking.
    Actual durations are taken from the LAST tracking period, for activities
    whose Tracking status is "Finished" (or 100 % complete).
Header rows are detected automatically (the row with an "ID" and a "Name" cell).
"""
from __future__ import annotations

import argparse
import json
import re
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore", message="Unknown extension", module="openpyxl")
warnings.filterwarnings("ignore", message="Data Validation extension", module="openpyxl")

_PRED = re.compile(r"(\d+)\s*(FS|SS|FF|SF)?\s*([+-]\s*\d+(?:[.,]\d+)?\s*[a-zA-Z]*)?", re.I)
_DUR = re.compile(r"(-?\d+(?:[.,]\d+)?)\s*([a-zA-Z]*)")
_TP = re.compile(r"TP\s*(\d+)\s*$", re.I)


def to_hours(v, hours_per_day=8.0):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    if isinstance(v, (int, float)):
        return float(v) * hours_per_day          # bare numbers are days
    m = _DUR.search(str(v).strip())
    if not m:
        return None
    x = float(m.group(1).replace(",", "."))
    u = m.group(2).lower()
    if u.startswith("h"):
        return x
    if u.startswith("w"):
        return x * 5 * hours_per_day
    if u.startswith("mo"):
        return x * 20 * hours_per_day
    if u.startswith("m"):                          # minutes
        return x / 60.0
    return x * hours_per_day                       # "d" or no unit


def parse_predecessors(cell, hours_per_day=8.0):
    if cell is None or (isinstance(cell, float) and pd.isna(cell)):
        return []
    out = []
    for m in _PRED.finditer(str(cell)):
        lag = 0.0
        if m.group(3):
            g = m.group(3).replace(" ", "")
            sign = -1.0 if g.startswith("-") else 1.0
            lag = sign * (to_hours(g.lstrip("+-"), hours_per_day) or 0.0)
        out.append((str(int(m.group(1))), (m.group(2) or "FS").upper(), lag))
    return out


def read_sheet(xl, sheet):
    """Parse a sheet whose header row is detected automatically."""
    raw = xl.parse(sheet, header=None, nrows=12)
    hdr = None
    for i in range(len(raw)):
        cells = [str(c).strip().lower() for c in raw.iloc[i].tolist()]
        if "id" in cells and "name" in cells:
            hdr = i
            break
    if hdr is None:
        return None
    df = xl.parse(sheet, header=hdr)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def find_col(df, *names):
    low = {c.lower(): c for c in df.columns}
    for n in names:
        if n.lower() in low:
            return low[n.lower()]
    for n in names:
        for c in df.columns:
            if n.lower() in c.lower():
                return c
    return None


def _id(v):
    try:
        return str(int(float(v)))
    except (TypeError, ValueError):
        return None


def read_project(path: Path, hours_per_day=8.0) -> dict | None:
    xl = pd.ExcelFile(path)
    base_name = next((s for s in xl.sheet_names if "baseline schedule" in s.lower()), xl.sheet_names[0])
    base = read_sheet(xl, base_name)
    if base is None:
        return None
    c_id, c_name, c_wbs = find_col(base, "ID"), find_col(base, "Name"), find_col(base, "WBS")
    c_pred, c_dur = find_col(base, "Predecessors"), find_col(base, "Duration")
    rows = [r for _, r in base.iterrows() if _id(r[c_id]) is not None]
    wbs = {_id(r[c_id]): str(r[c_wbs]).strip() if c_wbs and not pd.isna(r[c_wbs]) else "" for r in rows}
    norm = {i: re.sub(r"(\.0)+$", "", w) for i, w in wbs.items()}     # "1.0" (the project row) -> "1"
    all_wbs = list(norm.values())
    summary = {i for i, w in norm.items() if w and any(o.startswith(w + ".") for o in all_wbs)}
    summary |= {"0"} & set(wbs)                                         # ProTrack: ID 0 is the project itself

    nodes, edges = [], []
    ids = {i for i in wbs if i not in summary}
    for r in rows:
        aid = _id(r[c_id])
        if aid in summary:
            continue
        nodes.append({"id": aid, "name": str(r[c_name]), "wbs": wbs[aid],
                      "planned_duration": to_hours(r[c_dur], hours_per_day), "actual_duration": None})
        for pid, typ, lag in parse_predecessors(r[c_pred] if c_pred else None, hours_per_day):
            if pid in ids and pid != aid:
                edges.append({"src": pid, "dst": aid, "type": typ, "lag": lag})

    tps = sorted(((int(_TP.search(s).group(1)), s) for s in xl.sheet_names if _TP.search(s)))
    n_finished = 0
    if tps:
        tp = read_sheet(xl, tps[-1][1])
        if tp is not None:
            a_id, a_dur = find_col(tp, "ID"), find_col(tp, "Actual Duration")
            a_trk, a_pct = find_col(tp, "Tracking"), find_col(tp, "Percentage Completed", "Percentage Com")
            actual = {}
            for _, r in tp.iterrows():
                aid = _id(r[a_id])
                if aid is None or a_dur is None:
                    continue
                done = (a_trk and str(r[a_trk]).strip().lower() == "finished") or \
                       (a_pct and not pd.isna(r[a_pct]) and float(r[a_pct]) >= 0.999)
                if done:
                    actual[aid] = to_hours(r[a_dur], hours_per_day)
            for n in nodes:
                n["actual_duration"] = actual.get(n["id"])
                n_finished += n["actual_duration"] is not None
    return {"project": path.stem, "source": "ghent", "nodes": nodes, "edges": edges,
            "n_tracking_periods": len(tps), "n_summary_rows_dropped": len(summary),
            "actual_coverage": n_finished / max(1, len(nodes))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect")
    ap.add_argument("--dir", default="data/ghent")
    ap.add_argument("--out", default="data/aleph/graphs.jsonl")
    ap.add_argument("--hours-per-day", type=float, default=8.0)
    ap.add_argument("--config", default=None, help="unused; kept for older notebooks")
    a = ap.parse_args()
    if a.inspect:
        g = read_project(Path(a.inspect), a.hours_per_day)
        print(json.dumps({k: v for k, v in g.items() if k not in ("nodes", "edges")}, indent=2))
        print("nodes:", len(g["nodes"]), "edges:", len(g["edges"]))
        for n in g["nodes"][:8]:
            print("  ", n)
        return
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    ok, skipped, with_actual = 0, 0, 0
    tmp = Path(a.out + ".partial")
    with open(tmp, "w") as f:
        for p in sorted(Path(a.dir).rglob("*.xlsx")):
            if p.name.startswith(("._", "~$")) or "analysis_sheet" in p.name.lower():
                continue
            try:
                g = read_project(p, a.hours_per_day)
            except Exception as e:  # noqa: BLE001 - report and continue with the other projects
                print(f"skip {p.name}: {type(e).__name__}: {e}")
                skipped += 1
                continue
            if g is None or len(g["nodes"]) < 3:
                skipped += 1
                continue
            f.write(json.dumps(g) + "\n")
            ok += 1
            with_actual += g["actual_coverage"] >= 0.9
    tmp.replace(a.out)                       # only a complete file gets the final name
    print(f"wrote {ok} projects to {a.out} ({skipped} skipped); "
          f"{with_actual} have actual durations for >= 90% of activities")


if __name__ == "__main__":
    main()
