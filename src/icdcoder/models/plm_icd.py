"""PLM-ICD style coder: pretrained encoder + segment pooling + label-wise attention.

Huang et al., "PLM-ICD: Automatic ICD Coding with Pretrained Language Models" (2022)
and Vu et al., LAAT (2020). Long notes are split into chunks, encoded independently,
and concatenated back into one token sequence H ∈ R^{N×d}. Every label ℓ has its own
attention distribution over tokens:

    Z   = tanh(W H)               N × a
    A_ℓ = softmax(u_ℓ · Z)         N          (label-wise attention)
    v_ℓ = A_ℓ H                    d
    ŷ_ℓ = σ(w_ℓ · v_ℓ + b_ℓ)

A_ℓ is the evidence: the tokens the model used to assign code ℓ, mapped back to
character spans of the note.

Rare / unseen codes: label queries u_ℓ and output vectors w_ℓ are initialised from
the encoder's embedding of the code description (`init_from_descriptions`), so a
code with no training examples starts from a meaningful prior.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


@dataclass
class CoderConfig:
    encoder_name: str
    labels: list[str]
    attn_dim: int = 512
    chunk_len: int = 128
    max_chunks: int = 8
    dropout: float = 0.1


class LabelAttentionCoder(nn.Module):
    def __init__(self, cfg: CoderConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = AutoModel.from_pretrained(cfg.encoder_name)
        h = self.encoder.config.hidden_size
        n_labels = len(cfg.labels)
        self.drop = nn.Dropout(cfg.dropout)
        self.proj = nn.Linear(h, cfg.attn_dim)
        self.label_queries = nn.Linear(cfg.attn_dim, n_labels, bias=False)
        self.out_weight = nn.Parameter(torch.empty(n_labels, h))
        self.out_bias = nn.Parameter(torch.zeros(n_labels))
        nn.init.xavier_uniform_(self.label_queries.weight)
        nn.init.xavier_uniform_(self.out_weight)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        """input_ids/attention_mask: (B, C, T) chunked. Returns logits (B, L), attention (B, L, C*T)."""
        b, c, t = input_ids.shape
        out = self.encoder(input_ids=input_ids.view(b * c, t), attention_mask=attention_mask.view(b * c, t))
        hidden = self.drop(out.last_hidden_state.view(b, c * t, -1))           # B, N, d
        mask = attention_mask.view(b, c * t).bool()
        z = torch.tanh(self.proj(hidden))                                      # B, N, a
        scores = self.label_queries(z).transpose(1, 2)                         # B, L, N
        scores = scores.masked_fill(~mask[:, None, :], torch.finfo(scores.dtype).min)
        attn = scores.softmax(-1)                                              # B, L, N
        v = attn @ hidden                                                      # B, L, d
        logits = (v * self.out_weight).sum(-1) + self.out_bias
        return logits, attn

    @torch.no_grad()
    def init_from_descriptions(self, tokenizer, descriptions: list[str], batch_size: int = 64) -> None:
        """Seed u_ℓ and w_ℓ with the encoder's mean-pooled embedding of each code description."""
        self.eval()
        embs = []
        for i in range(0, len(descriptions), batch_size):
            enc = tokenizer(descriptions[i : i + batch_size], padding=True, truncation=True, max_length=64,
                            return_tensors="pt").to(self.out_weight.device)
            h = self.encoder(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).float()
            embs.append((h * m).sum(1) / m.sum(1))
        e = torch.cat(embs)                                                    # L, d
        self.out_weight.copy_(F.normalize(e, dim=-1) * self.out_weight.norm(dim=-1, keepdim=True).mean())
        q = torch.tanh(self.proj(e))                                           # L, a
        self.label_queries.weight.copy_(F.normalize(q, dim=-1) * self.label_queries.weight.norm(dim=-1, keepdim=True).mean())
        self.train()

    # ------------------------------------------------------------------ io
    def save(self, path: str | Path, tokenizer) -> None:
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), p / "model.pt")
        (p / "coder_config.json").write_text(json.dumps(self.cfg.__dict__, indent=2))
        tokenizer.save_pretrained(p)

    @classmethod
    def load(cls, path: str | Path, map_location: str = "cpu") -> tuple[LabelAttentionCoder, object]:
        p = Path(path)
        cfg = CoderConfig(**json.loads((p / "coder_config.json").read_text()))
        model = cls(cfg)
        model.load_state_dict(torch.load(p / "model.pt", map_location=map_location, weights_only=True))
        return model.eval(), AutoTokenizer.from_pretrained(p)


def chunk_encode(tokenizer, texts: list[str], chunk_len: int, max_chunks: int):
    """Tokenize without truncation, split into fixed-length chunks, keep char offsets for evidence."""
    enc = tokenizer(texts, add_special_tokens=False, return_offsets_mapping=True)
    cls_id, sep_id, pad_id = tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.pad_token_id
    body = chunk_len - 2
    n_chunks = min(max_chunks, max(1, max(-(-len(ids) // body) for ids in enc["input_ids"])))
    B = len(texts)
    ids = torch.full((B, n_chunks, chunk_len), pad_id, dtype=torch.long)
    mask = torch.zeros((B, n_chunks, chunk_len), dtype=torch.long)
    offsets = torch.full((B, n_chunks, chunk_len, 2), -1, dtype=torch.long)
    for i, (tok, off) in enumerate(zip(enc["input_ids"], enc["offset_mapping"])):
        for c in range(n_chunks):
            piece, poff = tok[c * body : (c + 1) * body], off[c * body : (c + 1) * body]
            if not piece:
                break
            row = [cls_id] + piece + [sep_id]
            ids[i, c, : len(row)] = torch.tensor(row)
            mask[i, c, : len(row)] = 1
            offsets[i, c, 1 : 1 + len(poff)] = torch.tensor(poff)
    return ids, mask, offsets.view(B, n_chunks * chunk_len, 2)


class AsymmetricLoss(nn.Module):
    """ASL (Ridnik et al., 2021) for long-tailed multi-label: down-weights easy negatives,
    which dominate ICD coding (each note has ~5 positives out of thousands of codes)."""

    def __init__(self, gamma_neg: float = 4.0, gamma_pos: float = 0.0, clip: float = 0.05):
        super().__init__()
        self.gn, self.gp, self.clip = gamma_neg, gamma_pos, clip

    def forward(self, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        p = torch.sigmoid(logits)
        p_neg = (p - self.clip).clamp(min=0) if self.clip else p
        loss_pos = y * torch.log(p.clamp(min=1e-8)) * (1 - p) ** self.gp
        loss_neg = (1 - y) * torch.log((1 - p_neg).clamp(min=1e-8)) * p_neg ** self.gn
        return -(loss_pos + loss_neg).sum(-1).mean()
