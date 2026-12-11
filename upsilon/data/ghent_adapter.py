"""Convert Ghent OR&S real-project schedules into the common issue format, so
Υ can be trained on all four relation types (FS, SS, FF, SF).

    python -m upsilon.data.ghent_adapter --inspect data/ghent/C2011-05.xlsx
    python -m upsilon.data.ghent_adapter --dir data/ghent --out data/raw/ghent_issues.jsonl.gz

Each activity becomes one "issue" whose parent_key is the project, so
pair_scope: siblings pairs all activities of a project. Precedence relations
become typed links (name = FS | SS | FF | SF).

Note: the database is distributed as one Excel workbook per
project. Sheet and column names differ between versions, so they are set by
the arguments below. Run --inspect on one file first. Predecessor cells are
parsed in the usual "12FS+2d;14SS" notation (type defaults to FS; lags
are ignored because Υ predicts only the relation type).

Use with configs/upsilon.yaml:
    relation_types: [FS, SS, FF, SF]
    precedence_links: [{match: '^FS$', type: FS, order: forward},
                       {match: '^SS$', type: SS, order: forward},
                       {match: '^FF$', type: FF, order: forward},
                       {match: '^SF$', type: SF, order: forward}]
    splits.mode: project
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

from common.schema import empty_issue, write_jsonl

_TOKEN = re.compile(r"(\d+)\s*(FS|SS|FF|SF)?", re.I)


def parse_predecessors(cell) -> list[tuple[str, str]]:
    if cell is None or (isinstance(cell, float) and pd.isna(cell)):
        return []
    return [(m.group(1), (m.group(2) or "FS").upper()) for m in _TOKEN.finditer(str(cell))]


def convert_file(path: Path, sheet, id_col, name_col, pred_col):
    df = pd.read_excel(path, sheet_name=sheet)
    proj = path.stem
    rows, ids = [], {str(x).strip() for x in df[id_col]}
    for _, a in df.iterrows():
        aid = str(a[id_col]).strip()
        r = empty_issue()
        r.update(source="ghent", repo="Ghent", project=proj, key=f"{proj}#{aid}", issue_type="Activity",
                 is_subtask=True, parent_key=proj, title=str(a[name_col]), created=None)
        for pid, typ in parse_predecessors(a.get(pred_col)):
            if pid in ids:
                # predecessor -> this activity ; stored as an outward link on the predecessor side
                r["links"].append({"name": typ, "outward": None, "inward": None, "dir": "in",
                                   "other": f"{proj}#{pid}"})
        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect")
    ap.add_argument("--dir")
    ap.add_argument("--out", default="data/raw/ghent_issues.jsonl.gz")
    ap.add_argument("--sheet", default="Baseline Schedule")
    ap.add_argument("--id-col", default="ID")
    ap.add_argument("--name-col", default="Name")
    ap.add_argument("--pred-col", default="Predecessors")
    a = ap.parse_args()
    if a.inspect:
        xl = pd.ExcelFile(a.inspect)
        print("sheets:", xl.sheet_names)
        for s in xl.sheet_names[:4]:
            print(f"--- {s}\n", xl.parse(s).head(8).to_string()[:1500])
        return
    rows = []
    for p in sorted(Path(a.dir).glob("*.xls*")):
        try:
            rows += convert_file(p, a.sheet, a.id_col, a.name_col, a.pred_col)
        except Exception as e:  # noqa: BLE001 - report and continue with other projects
            print(f"skip {p.name}: {e}")
    print("wrote", write_jsonl(rows, a.out), "activities to", a.out)


if __name__ == "__main__":
    main()
