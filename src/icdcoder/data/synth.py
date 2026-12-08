"""Synthetic coded encounters with gold evidence spans.

Each note mentions a sampled set of conditions in realistic surface forms
(abbreviations, stage qualifiers, acuity) and also contains *distractor*
mentions that a coder must not code: negated ("no evidence of pneumonia"),
family history ("mother with type 1 diabetes") and ruled-out diagnoses.
Gold codes are produced by applying the guideline engine to the true
conditions, so a model must learn combination coding from text, and every gold
code carries the character span of its evidence for attention-faithfulness evaluation.

Real data: MIMIC-IV hosp `diagnoses_icd` (icd_version=10) joined to MIMIC-IV-Note
discharge summaries via hadm_id gives the same (text, codes) format; see
`load_mimic` below.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from ..ontology.guidelines import GuidelineEngine
from ..ontology.icd10cm import Ontology

# condition -> list of (surface form, code)
CONDITIONS: dict[str, list[tuple[str, str]]] = {
    "t2dm": [("type 2 diabetes mellitus", "E11.9"), ("T2DM", "E11.9"), ("DM2", "E11.9"), ("non-insulin dependent diabetes", "E11.9")],
    "t2dm_hyper": [("type 2 diabetes with hyperglycemia", "E11.65"), ("poorly controlled T2DM with hyperglycemia", "E11.65")],
    "t2dm_neuro": [("diabetic peripheral neuropathy due to type 2 diabetes", "E11.40"), ("T2DM complicated by neuropathy", "E11.40")],
    "t1dm": [("type 1 diabetes mellitus", "E10.9"), ("T1DM", "E10.9")],
    "htn": [("hypertension", "I10"), ("HTN", "I10"), ("essential hypertension", "I10")],
    "hld": [("hyperlipidemia", "E78.5"), ("HLD", "E78.5"), ("dyslipidemia", "E78.5")],
    "ckd": [("CKD stage 3a", "N18.31"), ("chronic kidney disease stage 3b", "N18.32"), ("CKD stage 4", "N18.4"),
            ("ESRD on hemodialysis", "N18.6"), ("CKD 3", "N18.30"), ("chronic kidney disease", "N18.9")],
    "hf": [("chronic HFrEF", "I50.22"), ("chronic systolic heart failure", "I50.22"),
           ("acute on chronic systolic heart failure", "I50.23"), ("chronic diastolic heart failure", "I50.32"),
           ("acute on chronic HFpEF", "I50.33"), ("CHF", "I50.9")],
    "afib": [("atrial fibrillation", "I48.91"), ("afib", "I48.91"), ("paroxysmal atrial fibrillation", "I48.0")],
    "cad": [("coronary artery disease", "I25.10"), ("CAD", "I25.10")],
    "copd": [("COPD", "J44.9"), ("chronic obstructive pulmonary disease", "J44.9"), ("COPD exacerbation", "J44.1"), ("AECOPD", "J44.1")],
    "asthma": [("asthma", "J45.909"), ("asthma exacerbation", "J45.901")],
    "pna": [("community acquired pneumonia", "J18.9"), ("pneumonia", "J18.9")],
    "aki": [("acute kidney injury", "N17.9"), ("AKI", "N17.9")],
    "uti": [("urinary tract infection", "N39.0"), ("UTI", "N39.0")],
    "sepsis": [("sepsis", "A41.9")],
    "hypothyroid": [("hypothyroidism", "E03.9")],
    "gerd": [("GERD", "K21.9"), ("gastroesophageal reflux disease", "K21.9")],
    "osa": [("obstructive sleep apnea", "G47.33"), ("OSA", "G47.33")],
    "depression": [("major depressive disorder", "F32.9"), ("depression", "F32.A")],
    "gad": [("generalized anxiety disorder", "F41.1")],
    "oa_knee": [("primary osteoarthritis of the right knee", "M17.11"), ("left knee osteoarthritis", "M17.12")],
    "lbp": [("low back pain", "M54.50")],
    "anemia": [("anemia", "D64.9")],
    "hypoK": [("hypokalemia", "E87.6")],
    "hypoNa": [("hyponatremia", "E87.1")],
    "obesity": [("morbid obesity with BMI 42", "E66.01;Z68.41"), ("obesity", "E66.9")],
    "smoker": [("current every day cigarette smoker", "F17.210"), ("former smoker", "Z87.891")],
    "insulin": [("on long-term insulin therapy", "Z79.4")],
    "anticoag": [("on chronic anticoagulation", "Z79.01")],
}
# mutually exclusive condition groups (one note gets at most one)
EXCLUSIVE = [{"t2dm", "t2dm_hyper", "t2dm_neuro", "t1dm"}]

NEG_TEMPLATES = ["No evidence of {}.", "Denies history of {}.", "Negative for {}.", "{} was ruled out."]
FAM_TEMPLATES = ["Mother with {}.", "Family history significant for {} in father."]
PRESENT_TEMPLATES = [
    "Patient with known {}.", "History of {}.", "{} - stable, continue current management.",
    "Presents with {}.", "Assessment: {}.", "Chronic {} followed by PCP.",
]


@dataclass
class Encounter:
    text: str
    codes: list[str]
    evidence: dict[str, list[tuple[int, int]]] = field(default_factory=dict)  # raw code -> spans
    distractor_codes: list[str] = field(default_factory=list)


def _sample_conditions(rng: random.Random, k: int) -> list[str]:
    keys = list(CONDITIONS)
    chosen: list[str] = []
    rng.shuffle(keys)
    for key in keys:
        if len(chosen) == k:
            break
        if any(key in g and g & set(chosen) for g in EXCLUSIVE):
            continue
        chosen.append(key)
    if "insulin" in chosen and not ({"t2dm", "t2dm_hyper", "t2dm_neuro", "t1dm"} & set(chosen)):
        chosen.remove("insulin")
    return chosen


def make_encounter(rng: random.Random, ontology: Ontology, engine: GuidelineEngine) -> Encounter:
    present = _sample_conditions(rng, rng.randint(2, 6))
    absent = [k for k in CONDITIONS if k not in present]
    distractors = rng.sample(absent, rng.randint(0, 2))

    sentences: list[tuple[str, list[str] | None, str | None]] = []  # (sentence, codes, surface)
    for key in present:
        surface, code = rng.choice(CONDITIONS[key])
        tmpl = rng.choice(PRESENT_TEMPLATES)
        sent = tmpl.format(surface)
        sentences.append((sent[0].upper() + sent[1:], code.split(";"), surface))
    distractor_codes = []
    for key in distractors:
        surface, code = rng.choice(CONDITIONS[key])
        tmpl = rng.choice(NEG_TEMPLATES + FAM_TEMPLATES)
        sent = tmpl.format(surface)
        sentences.append((sent[0].upper() + sent[1:], None, surface))
        distractor_codes += code.split(";")
    rng.shuffle(sentences)

    age, sex = rng.randint(28, 92), rng.choice(["male", "female"])
    text = f"{age} year old {sex} admitted for evaluation. HOSPITAL COURSE: "
    evidence: dict[str, list[tuple[int, int]]] = {}
    raw_codes: list[str] = []
    for sent, codes, surface in sentences:
        start = len(text)
        text += sent + " "
        if codes:
            off = start + sent.lower().index(surface.lower())
            for c in codes:
                raw_codes.append(c)
                evidence.setdefault(c, []).append((off, off + len(surface)))
    text += "DISPOSITION: discharged home in stable condition."

    gold = engine.apply(raw_codes)
    # map evidence of rewritten codes onto their replacements (e.g. I10 -> I12.9)
    for act in gold.actions:
        spans = [s for r in act.removed for s in evidence.get(r, [])]
        for a in act.added:
            evidence.setdefault(a, []).extend(spans)
    evidence = {c: v for c, v in evidence.items() if c in gold.codes}
    return Encounter(text, gold.codes, evidence, sorted(set(distractor_codes) - set(gold.codes)))


def make_dataset(n: int, seed: int = 0, ontology: Ontology | None = None) -> list[Encounter]:
    ont = ontology or Ontology.default()
    engine = GuidelineEngine(ont)
    rng = random.Random(seed)
    return [make_encounter(rng, ont, engine) for _ in range(n)]


def load_mimic(notes_csv: str, diagnoses_csv: str, limit: int | None = None) -> list[Encounter]:
    """MIMIC-IV (credentialed): discharge notes + diagnoses_icd (ICD-10 only), joined on hadm_id."""
    import pandas as pd

    dx = pd.read_csv(diagnoses_csv, usecols=["hadm_id", "icd_code", "icd_version"])
    dx = dx[dx.icd_version == 10]
    dx["icd_code"] = dx.icd_code.str.strip().map(lambda c: c if len(c) <= 3 else f"{c[:3]}.{c[3:]}")
    codes = dx.groupby("hadm_id").icd_code.apply(lambda s: sorted(set(s)))
    notes = pd.read_csv(notes_csv, usecols=["hadm_id", "text"], nrows=limit)
    notes = notes[notes.hadm_id.isin(codes.index)]
    return [Encounter(r.text, codes[r.hadm_id]) for r in notes.itertuples(index=False)]
