import numpy as np

from icdcoder.eval.metrics import evidence_hit_rate, hierarchical_prf, macro_f1, precision_at_k, prf, tune_thresholds
from icdcoder.inference.conformal import calibrate_recall, evaluate_recall
from icdcoder.ontology.icd10cm import Ontology


def _probs(n, L=40, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.uniform(size=(n, L)) < 0.08).astype(int)
    y[np.arange(n), rng.integers(0, L, n)] = 1
    p = np.clip(np.where(y == 1, rng.beta(4, 2, (n, L)), rng.beta(1, 6, (n, L))), 0, 1)
    return p, y


def test_conformal_recall_guarantee_holds_on_fresh_data():
    misses = []
    for seed in range(30):
        p_cal, y_cal = _probs(300, seed=seed)
        p_te, y_te = _probs(300, seed=seed + 1000)
        cal = calibrate_recall(p_cal, y_cal, 0.05)
        assert cal.feasible
        misses.append(evaluate_recall(p_te, y_te, cal.lam)["miss_rate"])
    assert np.mean(misses) <= 0.05 + 0.005


def test_smaller_alpha_gives_bigger_sets():
    p, y = _probs(400)
    assert calibrate_recall(p, y, 0.02).mean_set_size >= calibrate_recall(p, y, 0.1).mean_set_size


def test_prf_and_macro():
    pred, gold = [{"A", "B"}, {"C"}], [{"A"}, {"C", "D"}]
    m = prf(pred, gold)
    assert m["precision"] == 2 / 3 and m["recall"] == 2 / 3
    assert 0 < macro_f1(pred, gold) < 1


def test_hierarchical_partial_credit():
    ont = Ontology.default()
    flat = prf([{"E11.65"}], [{"E11.22"}])["f1"]
    hier = hierarchical_prf([{"E11.65"}], [{"E11.22"}], ont)["f1"]
    assert flat == 0 and hier > 0.3


def test_precision_at_k_and_thresholds():
    p, y = _probs(200)
    assert 0 < precision_at_k(p, y, 3) <= 1
    th = tune_thresholds(p, y)
    assert th.shape == (p.shape[1],) and ((th > 0) & (th < 1)).all()


def test_evidence_hit_rate():
    assert evidence_hit_rate([{"A": [(0, 5)]}], [{"A": [(3, 10)]}]) == 1.0
    assert evidence_hit_rate([{"A": [(0, 2)]}], [{"A": [(3, 10)]}]) == 0.0
