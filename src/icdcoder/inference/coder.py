"""Inference: probabilities -> auto-codes + conformal suggestions -> evidence -> assertion -> guidelines."""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from ..models.plm_icd import LabelAttentionCoder, chunk_encode
from ..ontology.guidelines import GuidelineEngine
from ..ontology.icd10cm import Ontology

_NEG_PRE = re.compile(r"\b(no evidence of|denies( history of)?|negative for|without|no history of|no)\s*$", re.I)
_FAMILY = re.compile(r"\b(mother|father|sister|brother|family history)\b", re.I)
_RULED_OUT = re.compile(r"^\W*(was|were|has been)?\s*ruled out", re.I)


def assertion_status(text: str, start: int, end: int) -> str:
    """NegEx-style assertion of the evidence span within its sentence: present | negated | family | ruled_out."""
    s = max(text.rfind(". ", 0, start) + 2, 0)
    e = text.find(".", end)
    pre, post = text[s:start], text[end : e if e != -1 else len(text)]
    if _FAMILY.search(pre):
        return "family"
    if _NEG_PRE.search(pre.strip() + " ") or _NEG_PRE.search(pre):
        return "negated"
    if _RULED_OUT.search(post):
        return "ruled_out"
    return "present"


@torch.no_grad()
def predict(model: LabelAttentionCoder, tokenizer, texts: list[str], batch_size: int = 16, with_attention: bool = False):
    model.eval()
    probs, attns, offs = [], [], []
    for i in range(0, len(texts), batch_size):
        ids, mask, off = chunk_encode(tokenizer, texts[i : i + batch_size], model.cfg.chunk_len, model.cfg.max_chunks)
        logits, attn = model(ids.to(model.out_bias.device), mask.to(model.out_bias.device))
        probs.append(torch.sigmoid(logits).float().cpu().numpy())
        if with_attention:
            attns += list(attn.float().cpu().numpy())
            offs += list(off.numpy())
    return np.concatenate(probs), attns, offs


def evidence_spans(attn: np.ndarray, offsets: np.ndarray, text: str, rel: float = 0.25) -> list[tuple[int, int]]:
    """Top-attended token, grown over contiguous tokens with attention >= rel * max, snapped to word bounds."""
    valid = offsets[:, 0] >= 0
    a = np.where(valid, attn, 0.0)
    if a.max() <= 0:
        return []
    k = int(a.argmax())
    lo = hi = k
    while lo - 1 >= 0 and valid[lo - 1] and a[lo - 1] >= rel * a[k]:
        lo -= 1
    while hi + 1 < len(a) and valid[hi + 1] and a[hi + 1] >= rel * a[k]:
        hi += 1
    s, e = int(offsets[lo, 0]), int(offsets[hi, 1])
    while s > 0 and text[s - 1].isalnum():
        s -= 1
    while e < len(text) and text[e].isalnum():
        e += 1
    return [(s, e)]


@dataclass
class CodedResult:
    codes: list[dict]
    suggestions: list[dict]
    suppressed: list[dict] = field(default_factory=list)
    guideline_actions: list[dict] = field(default_factory=list)
    guideline_violations: list[str] = field(default_factory=list)
    recall_guarantee: str | None = None


class ICDCoder:
    def __init__(self, artifact_dir: str | Path, device: str | None = None):
        p = Path(artifact_dir)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.tok = LabelAttentionCoder.load(p, map_location=self.device)
        self.model.to(self.device)
        self.labels = self.model.cfg.labels
        meta = json.loads((p / "inference.json").read_text())
        self.thresholds = np.array(meta["thresholds"])
        self.recall_cal = meta.get("recall_calibration")
        self.ont = Ontology.default()
        self.engine = GuidelineEngine(self.ont)

    def code(self, text: str, top_suggestions: int = 15) -> CodedResult:
        probs, attns, offs = predict(self.model, self.tok, [text], with_attention=True)
        p, attn, off = probs[0], attns[0], offs[0]
        auto, suppressed = [], []
        for j in np.flatnonzero(p >= self.thresholds):
            code = self.labels[j]
            spans = evidence_spans(attn[j], off, text)
            status = assertion_status(text, *spans[0]) if spans else "present"
            row = {"code": code, "description": self.ont[code].description if code in self.ont else "",
                   "probability": round(float(p[j]), 4), "evidence": [{"start": s, "end": e, "text": text[s:e]} for s, e in spans],
                   "assertion": status}
            (auto if status == "present" else suppressed).append(row)
        g = self.engine.apply([r["code"] for r in auto])
        by_code = {r["code"]: r for r in auto}
        final = []
        for c in g.codes:
            row = by_code.get(c) or {"code": c, "description": self.ont[c].description, "probability": None,
                                     "evidence": [], "assertion": "derived_by_guideline"}
            final.append(row)
        lam = self.recall_cal["lam"] if self.recall_cal and self.recall_cal["feasible"] else None
        order = np.argsort(-p)
        sugg = [{"code": self.labels[j], "probability": round(float(p[j]), 4)}
                for j in order if lam is not None and p[j] >= lam][:max(top_suggestions, 1)]
        guarantee = (f"suggestion list misses <= {self.recall_cal['alpha']:.0%} of true codes on average "
                     f"(conformal risk control, n={self.recall_cal['n']})") if lam is not None else None
        return CodedResult(final, sugg, suppressed, [asdict(a) for a in g.actions], g.violations, guarantee)
