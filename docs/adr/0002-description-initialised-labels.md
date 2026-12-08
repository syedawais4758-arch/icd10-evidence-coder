# ADR-0002: Initialise label queries from code descriptions

Real ICD distributions are long-tailed: most of ~74k ICD-10-CM codes are rare. Randomly initialised
label vectors cannot learn rare codes. We seed each label's attention query u_ℓ and output vector
w_ℓ with the encoder's mean-pooled embedding of the official description, giving every code a
semantic prior before it sees a single positive. Toggle with `--no-desc-init` for ablation.
Loss is Asymmetric Loss (gamma_neg=4, clip=0.05) because negatives outnumber positives ~20:1.
