"""Build the task inventory T* (K task types) and map every sub-task to a type.

The inventory is FITTED ON TRAINING SUB-TASKS ONLY. Validation and test
sub-tasks are mapped to the nearest existing type, so no information from
later periods or held-out projects shapes T*.

Two methods:
  * `tfidf_kmeans` (default): TF-IDF on sub-task titles -> SVD -> k-means.
    Fully data-driven; writes top terms and example titles for every cluster
    to inventory.json / inventory_review.csv so the types can be named and
    checked by hand (report this in the paper).
  * `rules`: a YAML file of {type_name: [regex, ...]}; unmatched sub-tasks go
    to "other". Fully interpretable and easy for reviewers to audit.
"""
from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import yaml
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

# Ticket-number noise such as "HADOOP-123", version strings, and digits.
_NOISE = re.compile(r"\b[A-Z][A-Z0-9]+-\d+\b|\bv?\d+(\.\d+)*\b")


def _prep(title: str) -> str:
    return _NOISE.sub(" ", title or "").lower()


class TaskInventory:
    def __init__(self, method: str, K: int, seed: int, rules_path: str | None = None,
                 svd_dim: int = 100, min_df: int = 3):
        self.method, self.K, self.seed = method, K, seed
        self.rules_path, self.svd_dim, self.min_df = rules_path, svd_dim, min_df
        self.names: list[str] = []

    # ---------------- fitting ----------------
    def fit(self, train_titles: list[str]) -> "TaskInventory":
        if self.method == "rules":
            rules = yaml.safe_load(open(self.rules_path))
            self.rules = [(name, [re.compile(p, re.I) for p in pats]) for name, pats in rules.items()]
            self.names = [n for n, _ in self.rules] + ["other"]
            self.K = len(self.names)
            lab = self.predict(train_titles)
            self.sizes = [int((lab == k).sum()) for k in range(self.K)]
            self.examples = [[t for t, l in zip(train_titles, lab) if l == k][:10] for k in range(self.K)]
            self.top_terms = [[p.pattern for p in pats] for _, pats in self.rules] + [["(no rule matched)"]]
            return self

        docs = [_prep(t) for t in train_titles]
        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=min(self.min_df, max(1, len(docs) // 50)),
                                   stop_words="english", sublinear_tf=True)
        X = self.vec.fit_transform(docs)
        dim = max(2, min(self.svd_dim, X.shape[1] - 1, X.shape[0] - 1))
        self.svd = TruncatedSVD(n_components=dim, random_state=self.seed)
        Z = normalize(self.svd.fit_transform(X))
        self.km = KMeans(n_clusters=self.K, n_init=10, random_state=self.seed).fit(Z)

        # Name each cluster by its top TF-IDF terms (for review, not for training).
        labels = self.km.labels_
        terms = np.array(self.vec.get_feature_names_out())
        self.names, self.top_terms, self.examples, self.sizes = [], [], [], []
        for k in range(self.K):
            idx = np.where(labels == k)[0]
            mean = np.asarray(X[idx].mean(axis=0)).ravel()
            top = terms[mean.argsort()[::-1][:8]].tolist()
            self.top_terms.append(top)
            self.names.append(f"T{k:02d}:" + "_".join(top[:3]))
            self.examples.append([train_titles[i] for i in idx[:10]])
            self.sizes.append(int(len(idx)))
        return self

    # ---------------- mapping ----------------
    def predict(self, titles: list[str]) -> np.ndarray:
        if self.method == "rules":
            out = []
            for t in titles:
                k = next((i for i, (_, pats) in enumerate(self.rules) if any(p.search(t or "") for p in pats)),
                         len(self.rules))
                out.append(k)
            return np.array(out)
        Z = normalize(self.svd.transform(self.vec.transform([_prep(t) for t in titles])))
        return self.km.predict(Z)

    # ---------------- reporting ----------------
    def save(self, out_dir: Path, all_assignments: Counter):
        out_dir.mkdir(parents=True, exist_ok=True)
        info = {"method": self.method, "K": self.K, "names": self.names,
                "subtasks_per_type_all_splits": {self.names[k]: all_assignments.get(k, 0) for k in range(self.K)}}
        info.update(top_terms=self.top_terms, train_sizes=self.sizes, examples=self.examples)
        json.dump(info, open(out_dir / "inventory.json", "w"), indent=2)
        if True:  # review table for both methods (rules: the regexes instead of top terms)
            with open(out_dir / "inventory_review.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["type_id", "auto_name", "train_size", "top_terms", "example_titles", "your_name", "keep?"])
                for k in range(self.K):
                    w.writerow([k, self.names[k], self.sizes[k], " | ".join(self.top_terms[k]),
                                " || ".join(self.examples[k][:5]), "", ""])
