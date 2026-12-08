"""Contrastive code retriever (bi-encoder) for search and long-tail candidates.

The classifier only scores codes in its label space. Coders also need to find
codes by free text ("acute on chronic HFpEF"), and production label spaces have
tens of thousands of codes, most never seen in training. We fine-tune a
bi-encoder with in-batch-negative InfoNCE on (surface form -> code description)
pairs (synonyms, abbreviations, and the descriptions themselves), then index
all code descriptions for nearest-neighbour search.
"""
from __future__ import annotations

import random
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from ..ontology.icd10cm import Ontology


class CodeRetriever:
    def __init__(self, model_name: str, ontology: Ontology, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.ont = ontology
        self.codes = ontology.billable
        self._index: torch.Tensor | None = None

    def _embed(self, texts: list[str], grad: bool = False) -> torch.Tensor:
        enc = self.tok(texts, padding=True, truncation=True, max_length=64, return_tensors="pt").to(self.device)
        with torch.set_grad_enabled(grad):
            h = self.model(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).float()
            return F.normalize((h * m).sum(1) / m.sum(1), dim=-1)

    def split_pairs(self) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
        """Train on descriptions + all but the last synonym; hold the last synonym out for eval."""
        train, held = [], []
        for c in self.codes:
            code = self.ont[c]
            train.append((code.description.lower(), code.description))
            syns = list(code.synonyms)
            if len(syns) >= 2:
                held.append((syns[-1], c))
                syns = syns[:-1]
            train += [(s, code.description) for s in syns]
        return train, held

    def fit(self, epochs: int = 3, batch_size: int = 32, lr: float = 3e-5, temperature: float = 0.05, seed: int = 0) -> list[float]:
        rng = random.Random(seed)
        pairs, _ = self.split_pairs()
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr)
        self.model.train()
        losses = []
        for _ in range(epochs):
            rng.shuffle(pairs)
            for i in range(0, len(pairs), batch_size):
                batch = pairs[i : i + batch_size]
                # de-duplicate targets so in-batch negatives are true negatives
                seen, uniq = set(), []
                for q, d in batch:
                    if d not in seen:
                        seen.add(d)
                        uniq.append((q, d))
                if len(uniq) < 2:
                    continue
                q = self._embed([x for x, _ in uniq], grad=True)
                d = self._embed([y for _, y in uniq], grad=True)
                logits = q @ d.T / temperature
                target = torch.arange(len(uniq), device=self.device)
                loss = (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2
                loss.backward()
                opt.step()
                opt.zero_grad()
                losses.append(loss.item())
        self.model.eval()
        self._index = None
        return losses

    @torch.no_grad()
    def build_index(self) -> None:
        descs = [self.ont[c].description for c in self.codes]
        self._index = torch.cat([self._embed(descs[i : i + 128]) for i in range(0, len(descs), 128)])

    @torch.no_grad()
    def search(self, query: str, k: int = 5) -> list[tuple[str, float]]:
        if self._index is None:
            self.build_index()
        sims = (self._embed([query]) @ self._index.T).squeeze(0)
        top = sims.topk(min(k, len(self.codes)))
        return [(self.codes[i], float(s)) for s, i in zip(top.values, top.indices)]

    def recall_at_k(self, k: int = 5) -> float:
        """Recall@k on held-out synonyms (never seen during contrastive training)."""
        _, held = self.split_pairs()
        hits = sum(code in [x for x, _ in self.search(q, k)] for q, code in held)
        return hits / max(1, len(held))

    def save(self, path: str | Path) -> None:
        self.model.save_pretrained(path)
        self.tok.save_pretrained(path)
