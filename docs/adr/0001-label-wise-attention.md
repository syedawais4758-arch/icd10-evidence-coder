# ADR-0001: Label-wise attention over a pretrained clinical encoder

**Status:** Accepted

**Context.** ICD coding is extreme multi-label classification over long notes, and coders must
see *why* a code was assigned. A [CLS]-pooled classifier gives no evidence and truncates at 512 tokens.

**Decision.** PLM-ICD architecture: chunk the note, encode chunks independently with a clinical
encoder (Bio_ClinicalBERT by default), concatenate token states, and give every code its own
attention distribution (LAAT). The argmax-attended region is returned as the evidence span.

**Consequences.** Evidence comes from the same computation that produced the prediction (not a
post-hoc explainer). We measure this with `evidence_hit_rate`: the share of correct codes whose
top attention span overlaps the gold mention. Attention is not guaranteed to be faithful, which
is why the metric is reported every run rather than assumed.
