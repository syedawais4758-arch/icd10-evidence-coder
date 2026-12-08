"""Shape / gradient / save-load tests with a tiny real HF encoder (RUN_MODEL_TESTS=1)."""
import numpy as np
import pytest
import torch

pytestmark = pytest.mark.model
TINY = "prajjwal1/bert-tiny"


def test_forward_attention_and_offsets():
    from transformers import AutoTokenizer

    from icdcoder.models.plm_icd import CoderConfig, LabelAttentionCoder, chunk_encode

    tok = AutoTokenizer.from_pretrained(TINY)
    m = LabelAttentionCoder(CoderConfig(TINY, ["A", "B", "C"], attn_dim=32, chunk_len=16, max_chunks=3))
    m.init_from_descriptions(tok, ["diabetes", "hypertension", "asthma"])
    texts = ["Patient with known type 2 diabetes mellitus and hypertension, stable on therapy today.", "Asthma."]
    ids, mask, off = chunk_encode(tok, texts, 16, 3)
    logits, attn = m(ids, mask)
    assert logits.shape == (2, 3) and attn.shape == (2, 3, ids.shape[1] * 16)
    assert torch.allclose(attn.sum(-1), torch.ones(2, 3), atol=1e-4)
    assert (attn[~mask.view(2, -1).bool()[:, None, :].expand_as(attn)] < 1e-6).all()
    s, e = off[0][1].tolist()
    assert texts[0][s:e].lower() == "patient"
    logits.sum().backward()
    assert m.label_queries.weight.grad is not None


def test_train_save_load_roundtrip(tmp_path):
    from icdcoder.inference.coder import ICDCoder
    from icdcoder.models.train import train

    rep = train(TINY, str(tmp_path / "coder"), n_train=64, n_eval=32, epochs=1, batch_size=16, max_chunks=2)
    assert "conformal_recall" in rep["test"]
    coder = ICDCoder(tmp_path / "coder")
    out = coder.code("Patient with known HTN and CKD stage 3a. No evidence of pneumonia.")
    assert isinstance(out.codes, list) and isinstance(out.suggestions, list)
    assert np.isfinite(coder.thresholds).all()
