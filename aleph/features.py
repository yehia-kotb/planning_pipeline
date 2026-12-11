"""Node features for ℵ. Feature groups (configs/aleph.yaml -> features):

  degree6          paper Eq. (node_features): in/out degree / d_max, source,
                   sink, total degree / d_max, out / (total + eps)
  structure        depth from source and height to sink (edges), both / max,
                   and log(#nodes)
  planned_duration log1p(planned duration) and planned / project max
  plan_cpm         planned-CPM criticality 1 - TF/T (strong prior for actual_float)
  text             embedding of the activity name (tfidf_svd fitted on the
                   TRAINING projects of the fold, or a pretrained sbert model)
"""
from __future__ import annotations

import math

import numpy as np

from .graph import cpm, longest_path_edges


def _degree6(ids, edges):
    din = {n: 0 for n in ids}
    dout = {n: 0 for n in ids}
    for e in edges:
        dout[e["src"]] += 1
        din[e["dst"]] += 1
    dmax = max([din[n] + dout[n] for n in ids] + [1])
    return {n: [din[n] / dmax, dout[n] / dmax, float(din[n] == 0), float(dout[n] == 0),
                (din[n] + dout[n]) / dmax, dout[n] / (din[n] + dout[n] + 1e-6)] for n in ids}


def structural_features(g: dict, groups: list[str]) -> np.ndarray:
    """All non-text features for one graph, rows in node order."""
    ids = [n["id"] for n in g["nodes"]]
    cols = {n: [] for n in ids}
    if "degree6" in groups:
        d6 = _degree6(ids, g["edges"])
        for n in ids:
            cols[n] += d6[n]
    if "structure" in groups:
        h = longest_path_edges(ids, g["edges"])
        dpt = longest_path_edges(ids, g["edges"], reverse=True)
        mh, md = max(h.values()) or 1, max(dpt.values()) or 1
        for n in ids:
            cols[n] += [dpt[n] / md, h[n] / mh, math.log(len(ids))]
    if "planned_duration" in groups or "plan_cpm" in groups:
        pd_ = {x["id"]: x.get("planned_duration") for x in g["nodes"]}
        known = [v for v in pd_.values() if v is not None] or [1.0]
        med, mx = sorted(known)[len(known) // 2], max(known) or 1.0
        pd_ = {k: (v if v is not None else med) for k, v in pd_.items()}
        if "planned_duration" in groups:
            for n in ids:
                cols[n] += [math.log1p(pd_[n]), pd_[n] / mx]
        if "plan_cpm" in groups:
            r = cpm(ids, g["edges"], pd_)
            T = r["T"] or 1.0
            for n in ids:
                cols[n] += [1.0 - min(1.0, r["TF"][n] / T)]
    return np.array([cols[n] for n in ids], dtype=np.float32)


def plan_criticality(g: dict) -> np.ndarray:
    """1 - TF/T from CPM on PLANNED durations (missing durations -> median).
    Used as the prior of the residual model and by the cpm_plan baseline."""
    ids = [n["id"] for n in g["nodes"]]
    d = {n["id"]: n.get("planned_duration") for n in g["nodes"]}
    known = [v for v in d.values() if v is not None] or [1.0]
    med = sorted(known)[len(known) // 2]
    r = cpm(ids, g["edges"], {k: (v if v is not None else med) for k, v in d.items()})
    T = r["T"] or 1.0
    return np.array([1.0 - min(1.0, r["TF"][i] / T) for i in ids], dtype=np.float32)


class TextEncoder:
    """Fitted on training-project activity names only."""

    def __init__(self, backend: str, dim: int, sbert_model: str | None = None):
        self.backend, self.dim, self.sbert_model = backend, dim, sbert_model

    def fit(self, names: list[str]):
        if self.backend == "tfidf_svd":
            from sklearn.decomposition import TruncatedSVD
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True).fit(names)
            X = self.vec.transform(names)
            k = max(2, min(self.dim, X.shape[1] - 1, X.shape[0] - 1))
            self.svd = TruncatedSVD(k, random_state=0).fit(X)
        else:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(self.sbert_model)
        return self

    def transform(self, names: list[str]) -> np.ndarray:
        if self.backend == "tfidf_svd":
            from sklearn.preprocessing import normalize
            return normalize(self.svd.transform(self.vec.transform(names))).astype(np.float32)
        return np.asarray(self.model.encode(names, normalize_embeddings=True), dtype=np.float32)
