"""Task embeddings and pair features for Υ.

backend sbert     : pretrained sentence embedding (paper: 384-d MiniLM).
backend tfidf_svd : TF-IDF + SVD to `dim`, FITTED ON TRAIN TASKS ONLY
                    (offline fallback, also a useful ablation).
Embeddings are cached in <processed_dir>/emb_<backend>.npz.

pair_mode concat           : x_ij = e_i ⊕ e_j                (paper, 2*dim)
pair_mode concat_diff_prod : e_i ⊕ e_j ⊕ |e_i-e_j| ⊕ e_i*e_j (4*dim)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from common.schema import read_jsonl


def fit_text_encoder(processed_dir: str, fcfg: dict):
    """Return a function texts -> embeddings, fitted exactly as during training
    (tfidf_svd on TRAIN task texts with fixed seeds, or the pretrained sbert)."""
    tasks = list(read_jsonl(Path(processed_dir) / "tasks.jsonl"))
    if fcfg["backend"] == "sbert":
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer(fcfg["sbert_model"])
        return lambda texts: np.asarray(m.encode(list(texts), batch_size=256, normalize_embeddings=True),
                                        dtype=np.float32)
    if fcfg["backend"] == "tfidf_svd":
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.preprocessing import normalize
        train = [t["text"] for t in tasks if t["split"] == "train"]
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True).fit(train)
        Xtr = vec.transform(train)
        dim = min(fcfg["dim"], Xtr.shape[1] - 1, Xtr.shape[0] - 1)
        svd = TruncatedSVD(dim, random_state=0).fit(Xtr)
        return lambda texts: normalize(svd.transform(vec.transform(list(texts)))).astype(np.float32)
    raise ValueError(fcfg["backend"])


def task_embeddings(processed_dir: str, fcfg: dict) -> dict[str, np.ndarray]:
    cache = Path(processed_dir) / f"emb_{fcfg['backend']}_{fcfg['dim']}.npz"
    tasks = list(read_jsonl(Path(processed_dir) / "tasks.jsonl"))
    keys = [t["key"] for t in tasks]
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if list(z["keys"]) == keys:
            return dict(zip(keys, z["emb"]))
    emb = fit_text_encoder(processed_dir, fcfg)([t["text"] for t in tasks])
    np.savez(cache, keys=np.array(keys, dtype=object), emb=emb)
    return dict(zip(keys, emb))


def pair_matrix(rows, emb, mode: str) -> np.ndarray:
    A = np.stack([emb[r["i"]] for r in rows])
    B = np.stack([emb[r["j"]] for r in rows])
    if mode == "concat":
        return np.hstack([A, B])
    if mode == "concat_diff_prod":
        return np.hstack([A, B, np.abs(A - B), A * B])
    raise ValueError(mode)
