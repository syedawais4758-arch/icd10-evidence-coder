"""Train the label-attention coder end to end and produce a full evaluation report.

    icd train --encoder emilyalsentzer/Bio_ClinicalBERT --epochs 4

Splits (disjoint seeds): train / dev (threshold tuning) / calib (conformal) / test (report).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from ..data.synth import make_dataset
from ..eval.metrics import (
    evidence_hit_rate,
    guideline_violation_rate,
    hierarchical_prf,
    macro_f1,
    precision_at_k,
    prf,
    tune_thresholds,
)
from ..inference.coder import assertion_status, evidence_spans, predict
from ..inference.conformal import calibrate_recall, evaluate_recall
from ..ontology.guidelines import GuidelineEngine
from ..ontology.icd10cm import Ontology
from .plm_icd import AsymmetricLoss, CoderConfig, LabelAttentionCoder, chunk_encode


def multi_hot(enc_codes: list[list[str]], labels: list[str]) -> np.ndarray:
    idx = {c: i for i, c in enumerate(labels)}
    y = np.zeros((len(enc_codes), len(labels)), dtype=np.float32)
    for i, cs in enumerate(enc_codes):
        for c in cs:
            if c in idx:
                y[i, idx[c]] = 1
    return y


def train(encoder: str, out: str, n_train: int = 2000, n_eval: int = 400, epochs: int = 4, batch_size: int = 16,
          lr_encoder: float = 3e-5, lr_head: float = 1e-3, loss: str = "asl", alpha: float = 0.05,
          chunk_len: int = 128, max_chunks: int = 4, desc_init: bool = True, seed: int = 0) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ont = Ontology.default()
    engine = GuidelineEngine(ont)
    labels = ont.billable

    train_ds = make_dataset(n_train, seed=seed)
    dev_ds = make_dataset(n_eval, seed=seed + 1)
    cal_ds = make_dataset(n_eval, seed=seed + 2)
    test_ds = make_dataset(n_eval, seed=seed + 3)

    tok = AutoTokenizer.from_pretrained(encoder)
    model = LabelAttentionCoder(CoderConfig(encoder, labels, chunk_len=chunk_len, max_chunks=max_chunks)).to(device)
    if desc_init:
        model.init_from_descriptions(tok, [ont[c].description for c in labels])

    y_train = torch.tensor(multi_hot([e.codes for e in train_ds], labels))
    criterion = AsymmetricLoss() if loss == "asl" else torch.nn.BCEWithLogitsLoss(reduction="none")
    enc_params = list(model.encoder.parameters())
    head_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    opt = torch.optim.AdamW([{"params": enc_params, "lr": lr_encoder}, {"params": head_params, "lr": lr_head}],
                            weight_decay=0.01)
    steps = epochs * -(-n_train // batch_size)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)

    history, t0 = [], time.time()
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n_train)
        losses = []
        for i in range(0, n_train, batch_size):
            idx = perm[i : i + batch_size].tolist()
            ids, mask, _ = chunk_encode(tok, [train_ds[k].text for k in idx], chunk_len, max_chunks)
            # bf16 only on GPU; CPUs without native bf16 run autocast ~20x slower than fp32
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                logits, _ = model(ids.to(device), mask.to(device))
            yb = y_train[idx].to(device)
            l = criterion(logits.float(), yb)
            l = l.sum(-1).mean() if loss != "asl" else l
            l.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            losses.append(l.item())
        dev_probs, _, _ = predict(model, tok, [e.text for e in dev_ds])
        dev_f1 = prf([set(np.array(labels)[r >= 0.5]) for r in dev_probs], [set(e.codes) for e in dev_ds])["f1"]
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), "dev_micro_f1@0.5": dev_f1})
        print(json.dumps(history[-1]), flush=True)

    # ---- thresholds on dev, conformal on calib, everything reported on test
    y_dev = multi_hot([e.codes for e in dev_ds], labels)
    dev_probs, _, _ = predict(model, tok, [e.text for e in dev_ds])
    thresholds = tune_thresholds(dev_probs, y_dev)

    y_cal = multi_hot([e.codes for e in cal_ds], labels)
    cal_probs, _, _ = predict(model, tok, [e.text for e in cal_ds])
    recall_cal = calibrate_recall(cal_probs, y_cal, alpha)

    test_texts = [e.text for e in test_ds]
    y_test = multi_hot([e.codes for e in test_ds], labels)
    probs, attns, offs = predict(model, tok, test_texts, with_attention=True)
    lab = np.array(labels)
    gold = [set(e.codes) for e in test_ds]
    raw = [set(lab[p >= thresholds]) for p in probs]

    pred_ev, filtered = [], []
    for i, (p, a, o) in enumerate(zip(probs, attns, offs)):
        ev, keep = {}, set()
        for j in np.flatnonzero(p >= thresholds):
            spans = evidence_spans(a[j], o, test_texts[i])
            ev[labels[j]] = spans
            if not spans or assertion_status(test_texts[i], *spans[0]) == "present":
                keep.add(labels[j])
        pred_ev.append(ev)
        filtered.append(keep)
    post = [set(engine.apply(sorted(p)).codes) for p in filtered]

    report = {
        "encoder": encoder, "labels": len(labels), "loss": loss, "epochs": epochs, "desc_init": desc_init,
        "train_size": n_train, "train_seconds": round(time.time() - t0, 1), "history": history,
        "test": {
            "raw_model": {**prf(raw, gold), "macro_f1": macro_f1(raw, gold)},
            "with_assertion_filter": prf(filtered, gold),
            "with_assertion_and_guidelines": {**prf(post, gold), "macro_f1": macro_f1(post, gold),
                                              "hierarchical": hierarchical_prf(post, gold, ont)},
            "precision_at_5": precision_at_k(probs, y_test, 5),
            "evidence_hit_rate": evidence_hit_rate(pred_ev, [e.evidence for e in test_ds]),
            "guideline_violation_rate_raw": guideline_violation_rate(raw, engine),
            "guideline_violation_rate_final": guideline_violation_rate(post, engine),
            "conformal_recall": {"calibration": recall_cal.to_dict(), "test": evaluate_recall(probs, y_test, recall_cal.lam)},
        },
    }
    model.save(out, tok)
    Path(out, "inference.json").write_text(json.dumps({"thresholds": thresholds.tolist(),
                                                       "recall_calibration": recall_cal.to_dict()}))
    Path(out, "report.json").write_text(json.dumps(report, indent=2))
    try:
        import mlflow

        with mlflow.start_run(run_name="plm-icd"):
            mlflow.log_params({"encoder": encoder, "epochs": epochs, "loss": loss, "desc_init": desc_init})
            fin = report["test"]["with_assertion_and_guidelines"]
            mlflow.log_metrics({"micro_f1": fin["f1"], "macro_f1": fin["macro_f1"],
                                "evidence_hit_rate": report["test"]["evidence_hit_rate"]})
    except Exception:  # tracking is optional
        pass
    return report
