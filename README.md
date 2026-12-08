# icd10-evidence-coder

**Neuro-symbolic ICD-10-CM coding with evidence spans, coding-guideline enforcement and a recall guarantee.**
Every suggested code comes with:
- the note text that supports it, taken from label-wise attention;
- an assertion check (negated, family-history and ruled-out mentions are dropped);
- an audit log of every ICD-10-CM Official Guidelines rule applied.

The review list is calibrated with conformal risk control so that, on average, at most α of the true codes are missed.

```
 note ─► chunk (offsets kept) ─► Bio_ClinicalBERT ─► H (N×d)
                                             │
                     label-wise attention  A_ℓ = softmax(u_ℓ·tanh(WH))   (u_ℓ initialised from code descriptions)
                                             │
              p_ℓ ─┬─► auto-codes (per-label F1 thresholds on dev)
                   └─► review set  {ℓ : p_ℓ ≥ λ̂}   (CRC on calib: E[missed-code rate] ≤ α)
                                             │
       evidence spans (top-attention tokens → char offsets) ─► assertion filter (NegEx-style)
                                             │
       GuidelineEngine R1–R9 (HTN+CKD → I12, HTN+HF → I11.0, combination codes, Excludes1,
       specificity, BMI, sepsis, billable)  ── every rewrite logged
                                             │
        contrastive bi-encoder (InfoNCE) for free-text code search / unseen synonyms
```

## Design highlights

| Component | Detail | Code |
|---|---|---|
| PLM-ICD / LAAT coder | Long-note chunking, label-wise attention, Asymmetric Loss for extreme label imbalance | [models/plm_icd.py](src/icdcoder/models/plm_icd.py) |
| Zero/few-shot codes | Label queries and output vectors initialised from encoder embeddings of code descriptions | `init_from_descriptions` |
| Evidence | Attention mapped back to character spans of the original note | [inference/coder.py](src/icdcoder/inference/coder.py) |
| Assertion | Negation, family history and ruled-out triggers in the evidence window drop the code | `assertion_status` |
| Guidelines | Section I.C rules as explicit, logged rewrites | [ontology/guidelines.py](src/icdcoder/ontology/guidelines.py) |
| Recall guarantee | Conformal risk control on missed-code rate | [inference/conformal.py](src/icdcoder/inference/conformal.py) |
| Code search | Bi-encoder trained with in-batch InfoNCE, evaluated on held-out synonyms | [models/retriever.py](src/icdcoder/models/retriever.py) |
| Metrics | Micro/macro F1, P@k, hierarchical (category-level) F1, empirical miss rate vs α | [eval/metrics.py](src/icdcoder/eval/metrics.py) |

## Results

Setup:
- **Encoder:** `emilyalsentzer/Bio_ClinicalBERT` with label-wise attention over 64 ICD-10-CM codes, Asymmetric Loss, description-initialised label queries.
- **Data:** 1,200 synthetic training encounters, 3 epochs, CPU (63 min).
- **Splits:** separate dev (thresholds), calibration (conformal) and test sets of 400 notes each, every one generated from a different seed.
- **Reproduce:** `nox -s train -- --n-train 1200 --epochs 3`. Results are in `artifacts/coder/report.json`.

**Coding accuracy on the test set, after each pipeline stage**

| Stage | Precision | Recall | Micro-F1 | Macro-F1 |
|---|---|---|---|---|
| Label-attention model (per-label thresholds from dev) | 0.909 | **0.986** | 0.946 | 0.889 |
| + assertion filter (negated / family history / ruled out) | 0.910 | 0.986 | 0.946 | |
| + ICD-10-CM Guidelines engine (R1–R9) | **0.928** | 0.968 | **0.948** | **0.916** |
| Hierarchical (category-level) F1, final | 0.942 | 0.977 | **0.959** | |

Learning curve, dev micro-F1 @ 0.5: 0.384 → 0.789 → 0.883 over epochs 1–3. Training is still improving at the end, so this run is compute-limited, not converged.

**What each stage contributes**

| Check | Result |
|---|---|
| Codes whose top-attention evidence span overlaps the gold evidence | **99.6%** |
| Code sets violating an Official Guideline rule: raw model → final | **18.3% → 0.0%** |
| Precision@5 | 0.741, against a ceiling of 0.754 (notes average 3.98 codes) |
| Conformal review set (α = 0.05): λ̂ calibrated on 400 notes | missed-code rate on test **0.040** ≤ 0.05 |
| Review set size | 3.9 codes per note; 84.8% of notes have *every* gold code in the set |

Reading it honestly:
- **The guidelines engine trades 1.8 points of recall for 1.9 points of precision and zero rule violations.** Nearly 1 in 5 raw code sets broke a rule a certified coder would never break, such as I10 coded alongside CKD, E11.9 next to a specific diabetic complication, or type 1 and type 2 diabetes together. The engine rewrites them, and each rewrite is logged and auditable. Note that "0% violations" is measured by the same rule set that does the rewriting, so it shows the engine is applied consistently, not that the rules are complete. The gain that matters independently is the precision rise against gold labels. The small recall cost most likely comes from combination-code rewrites on notes whose gold labels kept the conditions as separate codes.
- **The assertion filter barely moves the numbers here**, because Bio_ClinicalBERT already learned to ignore most negated and family-history mentions in this synthetic data. It stays in the pipeline as a deterministic guard, which matters more on real notes with longer negation scopes than the model saw in training.
- **The attention evidence is real evidence:** 99.6% of correct codes point at the span that actually supports them. A reviewer is shown *where*, not just *what*.
- **The recall guarantee held** on unseen notes (0.040 against α = 0.05) with a short review list, about the number of true codes per note.
- **Code search learns clinical vocabulary.** The bi-encoder (`nox -s train-retriever`) is fine-tuned with in-batch InfoNCE on code descriptions and synonyms. On *held-out* synonyms, phrasings never seen in training, recall@5 rose from **0.605 to 0.868**. This is what lets `/v1/search` map a clinician's informal phrasing to the right code.
- **Caveat:** synthetic notes are far cleaner than MIMIC discharge summaries, where published PLM-ICD micro-F1 is around 0.6. These numbers validate the pipeline and its guarantees, not production accuracy.

## Data

- **Synthetic (default).** Encounters are generated with gold evidence spans plus deliberate distractors: negated, family-history and ruled-out mentions. Exact-match code labels are therefore insufficient, and assertion handling is measurable.
- **MIMIC-IV (credentialed).** `load_mimic(notes_csv, diagnoses_csv)` joins MIMIC-IV-Note discharge summaries to `diagnoses_icd` (ICD-10 only). The rest of the pipeline is unchanged.

## Quickstart

Tasks are [nox](https://nox.thea.codes) sessions, each in its own virtualenv, and CI runs the same sessions:

```bash
pip install nox
nox -l                              # list sessions
nox                                 # default: lint + tests on Python 3.11 and 3.12
nox -s train-fast                   # bert-small, quick end-to-end
nox -s train -- --epochs 5          # Bio_ClinicalBERT; args after -- pass through to `icd train`
nox -s train-retriever              # code search bi-encoder
icd code note.txt                   # codes + evidence + guideline log + review set
nox -s serve
```

| Method | Path | Purpose |
|---|---|---|
| POST | `/v1/code` | Note → auto-codes, review set (α), evidence spans, guideline audit |
| POST | `/v1/guidelines/apply` | Apply R1–R9 to any code list (works with any upstream coder) |
| GET | `/v1/codes/{code}` | Ontology lookup |
| GET | `/v1/search?q=` | Semantic code search |
| GET | `/metrics` | Prometheus |

## Engineering

- `nox -s tests` (fast, on Python 3.11 and 3.12) and `nox -s model_tests`. The model tests train `prajjwal1/bert-tiny` coders end to end.
- **CI:** a matrix over the nox sessions, a model-test job with a Hugging Face cache, and an image build.
- **Docker:** multi-stage. Wheels are built in a builder stage, and the runtime stage has no compilers, runs as non-root, and caches models in a volume.
- **Compose:** API, MLflow and Prometheus.
- ADRs: [docs/adr/](docs/adr/)
  1. label-wise attention
  2. description-initialised labels
  3. neuro-symbolic post-processing
  4. conformal recall control

Stack: Python 3.12, PyTorch, Hugging Face Transformers (Bio_ClinicalBERT), FastAPI, MLflow (optional).

*Synthetic notes by default. Not a substitute for a certified coder.*
