"""Conformal recall control for code suggestion lists.

Human coders review a suggested code list. The failure that costs money and
compliance is a *missed* code, so we calibrate a probability cut-off λ so the
suggestion set C(x) = {ℓ : p_ℓ(x) >= λ} misses at most an α fraction of the true
codes on average (Conformal Risk Control, Angelopoulos et al. 2022):

    L_i(λ) = |Y_i \\ C_λ(x_i)| / |Y_i|        non-decreasing in λ, in [0, 1]
    λ̂ = max{λ : n/(n+1) R̂(λ) + 1/(n+1) <= α}   ⇒   E[L_test(λ̂)] <= α

The suggestion set is separate from the auto-code set (per-label F1 thresholds):
auto-codes are high-precision; the conformal set guarantees recall for review.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

GRID = np.linspace(0.0, 1.0, 2001)


@dataclass
class RecallCalibration:
    alpha: float
    lam: float
    n: int
    calib_miss_rate: float
    mean_set_size: float
    feasible: bool

    def to_dict(self) -> dict:
        return asdict(self)


def miss_curve(probs: np.ndarray, y: np.ndarray) -> np.ndarray:
    """(n, G) fraction of gold codes missed at each threshold, vectorized via sorted positives."""
    n_pos = y.sum(1)
    out = np.zeros((len(y), len(GRID)))
    for i in range(len(y)):
        if n_pos[i] == 0:
            continue
        pos = np.sort(probs[i, y[i] == 1])
        out[i] = np.searchsorted(pos, GRID, side="left") / n_pos[i]   # positives with p < λ
    return out


def calibrate_recall(probs: np.ndarray, y: np.ndarray, alpha: float) -> RecallCalibration:
    keep = y.sum(1) > 0
    probs, y = probs[keep], y[keep]
    n = len(y)
    loss = miss_curve(probs, y)
    ok = n / (n + 1) * loss.mean(0) + 1 / (n + 1) <= alpha
    if not ok.any():
        return RecallCalibration(alpha, 0.0, n, 0.0, float(probs.shape[1]), False)
    k = int(np.flatnonzero(ok)[-1])   # largest λ (smallest sets) still satisfying the bound
    lam = float(GRID[k])
    return RecallCalibration(alpha, lam, n, float(loss[:, k].mean()), float((probs >= lam).sum(1).mean()), True)


def evaluate_recall(probs: np.ndarray, y: np.ndarray, lam: float) -> dict:
    keep = y.sum(1) > 0
    pred = probs[keep] >= lam
    yk = y[keep]
    miss = ((yk == 1) & ~pred).sum(1) / yk.sum(1)
    return {"miss_rate": float(miss.mean()), "mean_set_size": float(pred.sum(1).mean()),
            "full_recall_fraction": float(np.mean(miss == 0))}
