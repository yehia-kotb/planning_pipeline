"""Turn exported issues into requirement records and remove duplicates.

A requirement is a parent issue (story, epic, task, ...) that has at least
`min_subtasks` sub-tasks. Its text is the title plus the cleaned description;
its sub-tasks are what Ω has to predict.
"""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from common.schema import clean_text, normalise_for_dedup


def build(issues: list[dict], cfg: dict) -> list[dict]:
    by_key = {r["key"]: r for r in issues}
    children = defaultdict(list)
    for r in issues:
        if r.get("is_subtask") and r.get("parent_key") in by_key:
            children[r["parent_key"]].append(r)

    allowed_types = set(cfg.get("parent_types") or [])
    reqs = []
    for pkey, subs in children.items():
        p = by_key[pkey]
        if allowed_types and p.get("issue_type") not in allowed_types:
            continue
        if len(subs) < cfg["min_subtasks"] or not p.get("created"):
            continue
        text = (clean_text(p.get("title"), 300) + ". " + clean_text(p.get("description"), cfg["max_chars"])).strip(". ")
        if len(text.split()) < cfg["min_words"]:
            continue
        subs = sorted(subs, key=lambda s: s.get("created") or "")
        reqs.append({
            "req_id": pkey,
            "source": p["source"], "repo": p["repo"], "project": p["project"],
            "issue_type": p.get("issue_type"),
            "created": str(p["created"]),
            "text": text,
            "story_points": p.get("story_points"),
            "subtasks": [{
                "key": s["key"], "title": clean_text(s.get("title"), 300),
                "story_points": s.get("story_points"), "assignee": s.get("assignee"),
                "created": s.get("created"), "resolved": s.get("resolved"),
            } for s in subs],
        })

    per_proj = Counter(r["project"] for r in reqs)
    keep = {p for p, c in per_proj.items() if c >= cfg["min_requirements_per_project"]}
    reqs = [r for r in reqs if r["project"] in keep]
    print(f"[build] {len(reqs)} requirements from {len(keep)} projects "
          f"(min_subtasks={cfg['min_subtasks']}, min_req/project={cfg['min_requirements_per_project']})")
    return reqs


# ---------------------------------------------------------------------------
# Duplicate grouping (exact after normalisation + near-duplicates by TF-IDF)
# ---------------------------------------------------------------------------
class _UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[max(a, b)] = min(a, b)


def assign_duplicate_groups(reqs: list[dict], threshold: float, chunk: int = 500) -> None:
    """Add `dup_group` to every requirement. Members of one group are exact
    duplicates (after normalisation, across everything) or near duplicates
    (cosine >= threshold on word 1-2gram TF-IDF, compared WITHIN each repository:
    comparing all pairs across 2.7M Jira issues is too slow and memory-hungry,
    and copies of the same issue in Jira and TAWOS are already removed by key)."""
    import time
    n = len(reqs)
    uf = _UF(n)
    norm = [normalise_for_dedup(r["text"]) for r in reqs]
    first = {}
    for i, t in enumerate(norm):
        if t in first:
            uf.union(first[t], i)
        else:
            first[t] = i
    if threshold < 1.0 and n > 1:
        blocks = defaultdict(list)
        for i, r in enumerate(reqs):
            blocks[r.get("repo")].append(i)
        t0 = time.time()
        for b_i, (repo, idx) in enumerate(sorted(blocks.items(), key=lambda kv: str(kv[0]))):
            if len(idx) < 2:
                continue
            docs = [norm[i] for i in idx]
            try:
                X = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_df=0.5, stop_words="english",
                                    sublinear_tf=True).fit_transform(docs)
            except ValueError:            # all words filtered out (tiny or empty block)
                continue
            for s in range(0, len(idx), chunk):
                sims = X[s:s + chunk] @ X.T
                sims.data[sims.data < threshold] = 0
                sims.eliminate_zeros()
                sims = sims.tocoo()
                for i, j in zip(sims.row, sims.col):
                    i += s
                    if i < j:
                        uf.union(idx[i], idx[j])
            print(f"[dedup] {repo}: {len(idx)} requirements checked ({time.time() - t0:.0f}s so far)", flush=True)
    for i, r in enumerate(reqs):
        r["dup_group"] = int(uf.find(i))
    sizes = Counter(r["dup_group"] for r in reqs)
    n_dup = sum(c for c in sizes.values() if c > 1)
    print(f"[dedup] {n_dup} requirements are in {sum(1 for c in sizes.values() if c > 1)} duplicate groups", flush=True)


def text_length_stats(reqs):
    lens = np.array([len(r["text"].split()) for r in reqs])
    return {"mean_words": float(lens.mean()), "median_words": float(np.median(lens)), "max_words": int(lens.max())}
