"""Analytic Hierarchy Process (paper Section III-C, Eq. ahp_eigen).

    python -m assign.ahp --config configs/assign.yaml

* weights = normalised principal eigenvector of the pairwise matrix A
* CI = (lambda_max - n) / (n - 1), CR = CI / RI(n); judgments acceptable if CR < 0.1
* several experts: element-wise GEOMETRIC mean of their matrices (aggregation
  of individual judgments, which keeps reciprocity), then the eigenvector
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import yaml

RI = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}


def _num(x):
    """Numbers or strings such as "1/3" (Saaty's scale is easier to write that way)."""
    if isinstance(x, str):
        from fractions import Fraction
        return float(Fraction(x.strip()))
    return float(x)


def to_matrix(m) -> np.ndarray:
    """Accept a full matrix or only the upper triangle (row-wise list)."""
    if isinstance(m[0], (list, tuple)):
        m = np.array([[_num(x) for x in row] for row in m], dtype=float)
    else:
        m = [_num(x) for x in m]
    if isinstance(m, np.ndarray) and m.ndim == 2:
        A = m.copy()
    else:
        k = len(m)
        n = int(round((1 + (1 + 8 * k) ** 0.5) / 2))
        A, it = np.ones((n, n)), iter(m)
        for i in range(n):
            for j in range(i + 1, n):
                A[i, j] = next(it)
    n = A.shape[0]
    for i in range(n):
        A[i, i] = 1.0
        for j in range(i + 1, n):
            A[j, i] = 1.0 / A[i, j]
    return A


def eigen_weights(A: np.ndarray) -> dict:
    vals, vecs = np.linalg.eig(A)
    k = int(np.argmax(vals.real))
    w = np.abs(vecs[:, k].real)
    w /= w.sum()
    n = A.shape[0]
    lam = float(vals[k].real)
    ci = (lam - n) / (n - 1) if n > 1 else 0.0
    cr = ci / RI[n] if RI.get(n) else 0.0
    return {"weights": w.tolist(), "lambda_max": lam, "CI": ci, "CR": cr}


def aggregate(matrices) -> np.ndarray:
    Ms = np.stack([to_matrix(m) for m in matrices])
    return np.exp(np.log(Ms).mean(0))


def ahp_from_config(acfg: dict) -> dict:
    mats = acfg["experts"]
    per = [eigen_weights(to_matrix(m)) for m in mats]
    agg = eigen_weights(aggregate(mats))
    agg["criteria"] = acfg["criteria"]
    agg["per_expert"] = per
    agg["consistent"] = agg["CR"] < acfg.get("max_cr", 0.1)
    bad = [i for i, p in enumerate(per) if p["CR"] >= acfg.get("max_cr", 0.1)]
    if bad:
        print(f"WARNING: experts {bad} have CR >= {acfg.get('max_cr', 0.1)}; ask them to revise their judgments")
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/assign.yaml")
    a = ap.parse_args()
    res = ahp_from_config(yaml.safe_load(open(a.config))["ahp"])
    print(json.dumps({k: v for k, v in res.items() if k != "per_expert"}, indent=2))


if __name__ == "__main__":
    main()
