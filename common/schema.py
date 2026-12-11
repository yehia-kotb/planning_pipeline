"""Common intermediate format shared by the Jira and TAWOS adapters.

Every adapter writes one JSON object per issue with exactly these keys.
Downstream code (build_requirements.py) only ever reads this format, so a
new data source only needs a new adapter.
"""
from __future__ import annotations

import gzip
import json
import os
import re
from pathlib import Path
from typing import Iterable, Iterator

ISSUE_FIELDS = [
    "source",        # "jira" or "tawos"
    "repo",          # e.g. "Apache", "MongoDB"
    "project",       # Jira project key, e.g. "HADOOP"
    "key",           # issue key, e.g. "HADOOP-1234"
    "issue_type",    # e.g. "Story", "Sub-task", "Epic"
    "is_subtask",    # bool
    "parent_key",    # key of the parent issue for sub-tasks, else None
    "title",
    "description",
    "created",       # ISO-8601 string
    "resolved",      # ISO-8601 string or None
    "story_points",  # float or None
    "assignee",      # anonymised id or None
    "status",
    "resolution",
    "links",         # list of {"name", "outward", "inward", "dir": "out"|"in", "other": key}
    "priority",      # e.g. "Major"
    "components",    # list of component names
    "effort_minutes",  # logged work (Jira timespent / TAWOS effort), or None
]


def empty_issue() -> dict:
    r = {k: None for k in ISSUE_FIELDS}
    r["links"] = []
    r["components"] = []
    return r


def write_jsonl(rows: Iterable[dict], path: str | Path) -> int:
    """Write to <path>.partial and rename at the end, so an interrupted run
    (e.g. a Colab disconnect) never leaves a half-written file that looks finished."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    opener = gzip.open if path.suffix == ".gz" else open
    n = 0
    with opener(tmp, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
            n += 1
    os.replace(tmp, path)
    return n


def write_json(obj, path: str | Path, **kw) -> None:
    """Atomic json.dump (used for metrics.json, which marks a finished seed)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=kw.pop("indent", 2), **kw)
    os.replace(tmp, path)


def read_jsonl(path: str | Path) -> Iterator[dict]:
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


# ---------------------------------------------------------------------------
# Text cleaning for Jira wiki markup / HTML
# ---------------------------------------------------------------------------
_CODE_BLOCK = re.compile(r"\{(code|noformat)[^}]*\}.*?\{\1\}", re.S | re.I)
_HTML_TAG = re.compile(r"<[^>]+>")
_URL = re.compile(r"https?://\S+")
_JIRA_MARKUP = re.compile(r"\{[a-z]+(:[^}]*)?\}|\[~[^\]]+\]|!\S+?!|h[1-6]\.\s")
_WS = re.compile(r"\s+")


def clean_text(text: str | None, max_chars: int = 4000) -> str:
    """Remove code blocks, markup, URLs and extra whitespace."""
    if not text:
        return ""
    t = _CODE_BLOCK.sub(" [CODE] ", text)
    t = _HTML_TAG.sub(" ", t)
    t = _URL.sub(" [URL] ", t)
    t = _JIRA_MARKUP.sub(" ", t)
    t = _WS.sub(" ", t).strip()
    return t[:max_chars]


def normalise_for_dedup(text: str) -> str:
    t = text.lower()
    t = re.sub(r"[^a-z0-9 ]+", " ", t)
    return _WS.sub(" ", t).strip()


def iter_issues(paths: list[str]):
    """Stream issues without holding them all in memory; the same key in several
    files is kept once (first file wins), as in load_issues."""
    seen = set()
    for p in paths:
        for r in read_jsonl(p):
            k = r.get("key")
            if not k or k in seen:
                continue
            seen.add(k)
            yield r


def load_issues(paths: list[str]) -> list[dict]:
    """Load issues; if the same issue key appears in several sources, keep the
    first source listed (put the Jira dump first, it is the richer one)."""
    seen, out, dropped = set(), [], 0
    for p in paths:
        for r in read_jsonl(p):
            if not r.get("key"):
                continue
            if r["key"] in seen:
                dropped += 1
                continue
            seen.add(r["key"])
            out.append(r)
    print(f"[load] {len(out)} issues ({dropped} cross-source duplicates by key dropped)")
    return out
