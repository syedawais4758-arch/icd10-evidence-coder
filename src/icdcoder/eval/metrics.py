"""Coding metrics: flat, hierarchical, ranking, evidence faithfulness, guideline compliance."""
from __future__ import annotations

import numpy as np

from ..ontology.guidelines import GuidelineEngine
from ..ontology.icd10cm import Ontology


def prf(pred: list[set[str]], gold: list[set[str]]) -> dict:
    tp = sum(len(p & g) for p, g in zip(pred, gold))
    fp = sum(len(p - g) for p, g in zip(pred, gold))
    fn = sum(len(g - p) for p, g in zip(pred, gold))
    p = tp / max(1, tp + fp)
    r = tp / max(1, tp + fn)
    return {"precision": p, "recall": r, "f1": 2 * p * r / max(1e-12, p + r)}


def macro_f1(pred: list[set[str]], gold: list[set[str]]) -> float:
    labels = set().union(*gold) if gold else set()
    f1s = []
    for lab in labels:
        tp = sum(lab in p and lab in g for p, g in zip(pred, gold))
        fp = sum(lab in p and lab not in g for p, g in zip(pred, gold))
        fn = sum(lab not in p and lab in g for p, g in zip(pred, gold))
        f1s.append(2 * tp / max(1, 2 * tp + fp + fn))
    return float(np.mean(f1s)) if f1s else 0.0


def hierarchical_prf(pred: list[set[str]], gold: list[set[str]], ont: Ontology) -> dict:
    """Kiritchenko et al. hP/hR/hF: augment both sets with ancestors, so E11.65 vs gold E11.22
    earns partial credit (shared E11, E11.x chain) while I10 vs E11.22 earns none."""
    def aug(s: set[str]) -> set[str]:
        out = set(s)
        for c in s:
            out.update(ont.ancestors(c))
        return out

    return prf([aug(p) for p in pred], [aug(g) for g in gold])


def precision_at_k(probs: np.ndarray, y: np.ndarray, k: int) -> float:
    top = np.argsort(-probs, axis=1)[:, :k]
    return float(np.mean([y[i, top[i]].sum() / k for i in range(len(y))]))


def evidence_hit_rate(pred_evidence: list[dict[str, list[tuple[int, int]]]],
                      gold_evidence: list[dict[str, list[tuple[int, int]]]]) -> float:
    """Fraction of correctly predicted codes whose top attention span overlaps a gold evidence span."""
    hits = total = 0
    for pe, ge in zip(pred_evidence, gold_evidence):
        for code, spans in pe.items():
            if code not in ge or not spans:
                continue
            total += 1
            s, e = spans[0]
            hits += any(s < ge_e and ge_s < e for ge_s, ge_e in ge[code])
    return hits / max(1, total)


def guideline_violation_rate(pred: list[set[str]], engine: GuidelineEngine) -> float:
    return float(np.mean([engine.violation_count(sorted(p)) > 0 for p in pred])) if pred else 0.0


def tune_thresholds(probs: np.ndarray, y: np.ndarray, grid=np.linspace(0.05, 0.95, 19), min_support: int = 3) -> np.ndarray:
    """Per-label F1-optimal thresholds on a dev set; global optimum for rare labels."""
    glob = max(grid, key=lambda t: _f1(probs >= t, y))
    th = np.full(probs.shape[1], glob)
    for j in range(probs.shape[1]):
        if y[:, j].sum() >= min_support:
            th[j] = max(grid, key=lambda t: _f1(probs[:, j : j + 1] >= t, y[:, j : j + 1]))
    return th


def _f1(pred: np.ndarray, y: np.ndarray) -> float:
    tp = (pred & (y == 1)).sum()
    return 2 * tp / max(1, pred.sum() + y.sum())
