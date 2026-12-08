"""ICD-10-CM ontology: codes, hierarchy, billability.

Ships a curated subset of real ICD-10-CM codes (common inpatient/outpatient
chronic disease, cardiorenal and respiratory codes) so the project runs out of
the box. For production, load the full CMS release:

    Ontology.from_cms_order_file("icd10cm-order-2026.txt")

CMS order-file format (fixed width): order(5) sp code(7) sp billable(1) sp short(60) sp long.
Hierarchy is implied by the code string: E11.22 -> E11.2 -> E11.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path


@dataclass(frozen=True)
class Code:
    code: str
    description: str
    billable: bool
    synonyms: tuple[str, ...] = ()

    @property
    def chapter_block(self) -> str:
        return self.code[:3]


# (code, billable, description, synonyms)
_SUBSET: list[tuple[str, bool, str, tuple[str, ...]]] = [
    # --- Diabetes (E08-E13)
    ("E10", False, "Type 1 diabetes mellitus", ()),
    ("E10.9", True, "Type 1 diabetes mellitus without complications", ("T1DM", "type 1 diabetes", "insulin-dependent diabetes")),
    ("E11", False, "Type 2 diabetes mellitus", ()),
    ("E11.2", False, "Type 2 diabetes mellitus with kidney complications", ()),
    ("E11.21", True, "Type 2 diabetes mellitus with diabetic nephropathy", ("diabetic nephropathy",)),
    ("E11.22", True, "Type 2 diabetes mellitus with diabetic chronic kidney disease", ("diabetic CKD", "diabetic kidney disease")),
    ("E11.4", False, "Type 2 diabetes mellitus with neurological complications", ()),
    ("E11.40", True, "Type 2 diabetes mellitus with diabetic neuropathy, unspecified", ("diabetic neuropathy",)),
    ("E11.6", False, "Type 2 diabetes mellitus with other specified complications", ()),
    ("E11.65", True, "Type 2 diabetes mellitus with hyperglycemia", ("uncontrolled diabetes with hyperglycemia", "poorly controlled T2DM")),
    ("E11.9", True, "Type 2 diabetes mellitus without complications", ("T2DM", "type 2 diabetes", "DM2", "NIDDM")),
    # --- Thyroid / metabolic
    ("E03", False, "Other hypothyroidism", ()),
    ("E03.9", True, "Hypothyroidism, unspecified", ("hypothyroidism",)),
    ("E66", False, "Overweight and obesity", ()),
    ("E66.0", False, "Obesity due to excess calories", ()),
    ("E66.01", True, "Morbid (severe) obesity due to excess calories", ("morbid obesity", "severe obesity")),
    ("E66.9", True, "Obesity, unspecified", ("obesity",)),
    ("E78", False, "Disorders of lipoprotein metabolism and other lipidemias", ()),
    ("E78.0", False, "Pure hypercholesterolemia", ()),
    ("E78.00", True, "Pure hypercholesterolemia, unspecified", ("hypercholesterolemia",)),
    ("E78.5", True, "Hyperlipidemia, unspecified", ("hyperlipidemia", "HLD", "dyslipidemia")),
    ("E87", False, "Other disorders of fluid, electrolyte and acid-base balance", ()),
    ("E87.1", True, "Hypo-osmolality and hyponatremia", ("hyponatremia",)),
    ("E87.6", True, "Hypokalemia", ("hypokalemia",)),
    # --- Mental health
    ("F17", False, "Nicotine dependence", ()),
    ("F17.2", False, "Nicotine dependence", ()),
    ("F17.21", False, "Nicotine dependence, cigarettes", ()),
    ("F17.210", True, "Nicotine dependence, cigarettes, uncomplicated", ("current smoker", "tobacco use disorder")),
    ("F32", False, "Depressive episode", ()),
    ("F32.A", True, "Depression, unspecified", ("depression",)),
    ("F32.9", True, "Major depressive disorder, single episode, unspecified", ("major depressive disorder", "MDD")),
    ("F41", False, "Other anxiety disorders", ()),
    ("F41.1", True, "Generalized anxiety disorder", ("GAD", "generalized anxiety")),
    # --- Nervous system
    ("G47", False, "Sleep disorders", ()),
    ("G47.3", False, "Sleep apnea", ()),
    ("G47.33", True, "Obstructive sleep apnea (adult) (pediatric)", ("OSA", "obstructive sleep apnea")),
    # --- Circulatory (I00-I99)
    ("I10", True, "Essential (primary) hypertension", ("HTN", "hypertension", "high blood pressure")),
    ("I11", False, "Hypertensive heart disease", ()),
    ("I11.0", True, "Hypertensive heart disease with heart failure", ()),
    ("I12", False, "Hypertensive chronic kidney disease", ()),
    ("I12.0", True, "Hypertensive chronic kidney disease with stage 5 chronic kidney disease or end stage renal disease", ()),
    ("I12.9", True, "Hypertensive chronic kidney disease with stage 1 through stage 4 chronic kidney disease, or unspecified chronic kidney disease", ()),
    ("I13", False, "Hypertensive heart and chronic kidney disease", ()),
    ("I13.0", True, "Hypertensive heart and chronic kidney disease with heart failure and stage 1 through stage 4 chronic kidney disease, or unspecified chronic kidney disease", ()),
    ("I13.2", True, "Hypertensive heart and chronic kidney disease with heart failure and with stage 5 chronic kidney disease, or end stage renal disease", ()),
    ("I21", False, "Acute myocardial infarction", ()),
    ("I21.4", True, "Non-ST elevation (NSTEMI) myocardial infarction", ("NSTEMI",)),
    ("I25", False, "Chronic ischemic heart disease", ()),
    ("I25.1", False, "Atherosclerotic heart disease of native coronary artery", ()),
    ("I25.10", True, "Atherosclerotic heart disease of native coronary artery without angina pectoris", ("CAD", "coronary artery disease")),
    ("I48", False, "Atrial fibrillation and flutter", ()),
    ("I48.0", True, "Paroxysmal atrial fibrillation", ("paroxysmal afib", "PAF")),
    ("I48.9", False, "Unspecified atrial fibrillation and atrial flutter", ()),
    ("I48.91", True, "Unspecified atrial fibrillation", ("atrial fibrillation", "afib", "AF")),
    ("I50", False, "Heart failure", ()),
    ("I50.2", False, "Systolic (congestive) heart failure", ()),
    ("I50.22", True, "Chronic systolic (congestive) heart failure", ("chronic HFrEF", "chronic systolic heart failure")),
    ("I50.23", True, "Acute on chronic systolic (congestive) heart failure", ("acute on chronic HFrEF", "acute on chronic systolic CHF")),
    ("I50.3", False, "Diastolic (congestive) heart failure", ()),
    ("I50.32", True, "Chronic diastolic (congestive) heart failure", ("chronic HFpEF", "chronic diastolic heart failure")),
    ("I50.33", True, "Acute on chronic diastolic (congestive) heart failure", ("acute on chronic HFpEF",)),
    ("I50.9", True, "Heart failure, unspecified", ("CHF", "heart failure", "congestive heart failure")),
    # --- Respiratory
    ("J18", False, "Pneumonia, unspecified organism", ()),
    ("J18.9", True, "Pneumonia, unspecified organism", ("pneumonia", "CAP", "community acquired pneumonia")),
    ("J44", False, "Other chronic obstructive pulmonary disease", ()),
    ("J44.0", True, "Chronic obstructive pulmonary disease with (acute) lower respiratory infection", ()),
    ("J44.1", True, "Chronic obstructive pulmonary disease with (acute) exacerbation", ("COPD exacerbation", "AECOPD")),
    ("J44.9", True, "Chronic obstructive pulmonary disease, unspecified", ("COPD", "chronic obstructive pulmonary disease")),
    ("J45", False, "Asthma", ()),
    ("J45.9", False, "Other and unspecified asthma", ()),
    ("J45.90", False, "Unspecified asthma", ()),
    ("J45.901", True, "Unspecified asthma with (acute) exacerbation", ("asthma exacerbation",)),
    ("J45.909", True, "Unspecified asthma, uncomplicated", ("asthma",)),
    ("J96", False, "Respiratory failure, not elsewhere classified", ()),
    ("J96.0", False, "Acute respiratory failure", ()),
    ("J96.01", True, "Acute respiratory failure with hypoxia", ("acute hypoxic respiratory failure", "AHRF")),
    # --- Digestive / musculoskeletal
    ("K21", False, "Gastro-esophageal reflux disease", ()),
    ("K21.9", True, "Gastro-esophageal reflux disease without esophagitis", ("GERD", "acid reflux")),
    ("M17", False, "Osteoarthritis of knee", ()),
    ("M17.1", False, "Unilateral primary osteoarthritis of knee", ()),
    ("M17.11", True, "Unilateral primary osteoarthritis, right knee", ("right knee osteoarthritis", "OA right knee")),
    ("M17.12", True, "Unilateral primary osteoarthritis, left knee", ("left knee osteoarthritis", "OA left knee")),
    ("M54", False, "Dorsalgia", ()),
    ("M54.5", False, "Low back pain", ()),
    ("M54.50", True, "Low back pain, unspecified", ("low back pain", "LBP", "lumbago")),
    # --- Genitourinary
    ("N17", False, "Acute kidney failure", ()),
    ("N17.9", True, "Acute kidney failure, unspecified", ("AKI", "acute kidney injury")),
    ("N18", False, "Chronic kidney disease (CKD)", ()),
    ("N18.3", False, "Chronic kidney disease, stage 3 (moderate)", ()),
    ("N18.30", True, "Chronic kidney disease, stage 3 unspecified", ("CKD stage 3", "CKD 3")),
    ("N18.31", True, "Chronic kidney disease, stage 3a", ("CKD stage 3a", "CKD 3a")),
    ("N18.32", True, "Chronic kidney disease, stage 3b", ("CKD stage 3b", "CKD 3b")),
    ("N18.4", True, "Chronic kidney disease, stage 4 (severe)", ("CKD stage 4", "CKD 4")),
    ("N18.5", True, "Chronic kidney disease, stage 5", ("CKD stage 5", "CKD 5")),
    ("N18.6", True, "End stage renal disease", ("ESRD", "end stage renal disease")),
    ("N18.9", True, "Chronic kidney disease, unspecified", ("CKD", "chronic kidney disease")),
    ("N39", False, "Other disorders of urinary system", ()),
    ("N39.0", True, "Urinary tract infection, site not specified", ("UTI", "urinary tract infection")),
    # --- Infection / sepsis / symptoms
    ("A41", False, "Other sepsis", ()),
    ("A41.9", True, "Sepsis, unspecified organism", ("sepsis",)),
    ("R65", False, "Symptoms and signs specifically associated with systemic inflammation and infection", ()),
    ("R65.2", False, "Severe sepsis", ()),
    ("R65.20", True, "Severe sepsis without septic shock", ("severe sepsis",)),
    ("R65.21", True, "Severe sepsis with septic shock", ("septic shock",)),
    ("D64", False, "Other anemias", ()),
    ("D64.9", True, "Anemia, unspecified", ("anemia",)),
    ("U07", False, "Emergency use of U07", ()),
    ("U07.1", True, "COVID-19", ("COVID-19", "SARS-CoV-2 infection")),
    # --- Factors influencing health status (Z codes)
    ("Z68", False, "Body mass index [BMI]", ()),
    ("Z68.3", False, "Body mass index [BMI] 30-39, adult", ()),
    ("Z68.35", True, "Body mass index [BMI] 35.0-35.9, adult", ()),
    ("Z68.4", False, "Body mass index [BMI] 40 or greater, adult", ()),
    ("Z68.41", True, "Body mass index [BMI] 40.0-44.9, adult", ()),
    ("Z79", False, "Long term (current) drug therapy", ()),
    ("Z79.0", False, "Long term (current) use of anticoagulants and antithrombotics/antiplatelets", ()),
    ("Z79.01", True, "Long term (current) use of anticoagulants", ("on chronic anticoagulation",)),
    ("Z79.4", True, "Long term (current) use of insulin", ("insulin dependent", "on insulin")),
    ("Z79.8", False, "Other long term (current) drug therapy", ()),
    ("Z79.84", True, "Long term (current) use of oral hypoglycemic drugs", ("on oral hypoglycemics",)),
    ("Z87", False, "Personal history of other diseases and conditions", ()),
    ("Z87.8", False, "Personal history of other specified conditions", ()),
    ("Z87.89", False, "Personal history of other specified conditions", ()),
    ("Z87.891", True, "Personal history of nicotine dependence", ("former smoker", "quit smoking")),
]


def parent_of(code: str) -> str | None:
    """E11.22 -> E11.2 -> E11 -> None."""
    if "." not in code:
        return None
    stem = code[:-1]
    return stem.rstrip(".") if stem.endswith(".") else stem


@dataclass
class Ontology:
    codes: dict[str, Code] = field(default_factory=dict)

    @classmethod
    def default(cls) -> Ontology:
        return cls({c: Code(c, d, b, s) for c, b, d, s in _SUBSET})

    @classmethod
    def from_cms_order_file(cls, path: str | Path) -> Ontology:
        codes = {}
        for line in Path(path).read_text(encoding="latin-1").splitlines():
            if len(line) < 16:
                continue
            raw, billable, long_desc = line[6:13].strip(), line[14] == "1", line[77:].strip()
            code = raw if len(raw) <= 3 else f"{raw[:3]}.{raw[3:]}"
            codes[code] = Code(code, long_desc, billable)
        return cls(codes)

    def __contains__(self, code: str) -> bool:
        return code in self.codes

    def __getitem__(self, code: str) -> Code:
        return self.codes[code]

    @cached_property
    def billable(self) -> list[str]:
        return sorted(c for c, v in self.codes.items() if v.billable)

    def ancestors(self, code: str) -> list[str]:
        out, p = [], parent_of(code)
        while p:
            out.append(p)
            p = parent_of(p)
        return out

    def children(self, code: str) -> list[str]:
        return sorted(c for c in self.codes if parent_of(c) == code)

    def is_billable(self, code: str) -> bool:
        return code in self.codes and self.codes[code].billable

    def most_specific_descendants(self, code: str) -> list[str]:
        """Billable leaves under a (possibly non-billable) category."""
        return sorted(c for c in self.billable if c == code or code in self.ancestors(c))
