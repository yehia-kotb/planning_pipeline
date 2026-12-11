"""Statistics shared by the paired comparisons of all modules (paper Section VII-E)."""
from __future__ import annotations

import numpy as np
from scipy.stats import wilcoxon


def a12(x, y):
    """Vargha-Delaney A12: probability that a value of x exceeds a value of y (ties count half)."""
    x, y = np.asarray(x), np.asarray(y)
    gt = (x[:, None] > y[None, :]).sum()
    eq = (x[:, None] == y[None, :]).sum()
    return float((gt + 0.5 * eq) / (len(x) * len(y)))


def holm(pvals: dict) -> dict:
    """Holm-adjusted p-values for a dict {name: p}."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def wilcoxon_p(a, b) -> float:
    """Two-sided Wilcoxon signed-rank p-value; 1.0 when the paired values never differ."""
    a, b = np.asarray(a), np.asarray(b)
    if not np.any(a != b):
        return 1.0
    try:
        return float(wilcoxon(a, b).pvalue)
    except ValueError:
        return 1.0
