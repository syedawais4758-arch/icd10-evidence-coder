"""ICD-10-CM Official Guidelines as an auditable post-processing engine.

Neural coders routinely violate rules a certified coder never would: coding
I10 together with CKD, leaving E11.9 next to a diabetic complication, mixing
type 1 and type 2 diabetes. We encode a subset of the Official Guidelines for
Coding and Reporting (Section I.C) as explicit, logged rewrites, so every change
to the model's raw output is explainable.

Rules implemented (FY2026 guideline text paraphrased):
  R1  I.C.9.a.2  Hypertension + CKD  -> I12.- (presumed causal) + N18.x stage
  R2  I.C.9.a.1  Hypertension + heart failure -> I11.0 + I50.-
  R3  I.C.9.a.3  Hypertension + heart failure + CKD -> I13.0 / I13.2 + I50.- + N18.x
  R4  I.A.15     "With": diabetes + CKD presumed linked -> E11.22 + N18.x
  R5  Excludes1  E10.- and E11.- are mutually exclusive
  R6  Specificity: drop an unspecified code when a more specific code in the same
                   category is present (E11.9 with E11.xx, I50.9 with I50.2x/3x,
                   N18.9 / N18.30 with a staged N18 code)
  R7  I.C.21.c.3 BMI (Z68.-) only reported with an associated weight diagnosis
  R8  I.C.1.d    Severe sepsis R65.2- requires an underlying systemic infection code
  R9  Billable: non-billable category codes are never emitted
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .icd10cm import Ontology

_CKD_EARLY = {"N18.30", "N18.31", "N18.32", "N18.4", "N18.9"}
_CKD_LATE = {"N18.5", "N18.6"}
_HF = {"I50.22", "I50.23", "I50.32", "I50.33", "I50.9"}


@dataclass
class Action:
    rule: str
    removed: list[str] = field(default_factory=list)
    added: list[str] = field(default_factory=list)
    note: str = ""


@dataclass
class GuidelineResult:
    codes: list[str]
    actions: list[Action]
    violations: list[str]


class GuidelineEngine:
    def __init__(self, ontology: Ontology):
        self.ont = ontology

    def apply(self, codes: list[str]) -> GuidelineResult:
        s = set(codes)
        actions: list[Action] = []

        def swap(rule: str, remove: set[str], add: set[str], note: str):
            rm, ad = sorted(remove & s), sorted(add - s)
            if rm or ad:
                s.difference_update(remove)
                s.update(add)
                actions.append(Action(rule, rm, ad, note))

        ckd = s & (_CKD_EARLY | _CKD_LATE)
        hf = s & _HF
        htn = "I10" in s or s & {"I11.0", "I12.0", "I12.9", "I13.0", "I13.2"}
        if htn and ckd and hf:
            late = bool(ckd & _CKD_LATE)
            swap("R3 I.C.9.a.3", {"I10", "I11.0", "I12.0", "I12.9"}, {"I13.2" if late else "I13.0"},
                 "hypertension with heart failure and CKD: combination code, plus I50.- and N18.x")
        elif htn and ckd:
            late = bool(ckd & _CKD_LATE)
            swap("R1 I.C.9.a.2", {"I10"}, {"I12.0" if late else "I12.9"},
                 "hypertension with CKD is presumed causal: I12.- plus N18.x stage")
        elif htn and hf:
            swap("R2 I.C.9.a.1", {"I10"}, {"I11.0"}, "hypertension with heart failure: I11.0 plus I50.-")

        if ckd and s & {"E11.9", "E11.22", "E11.21"}:
            swap("R4 I.A.15", {"E11.9"}, {"E11.22"}, "'with' convention: diabetes and CKD presumed linked")

        if s & {c for c in s if c.startswith("E10")} and s & {c for c in s if c.startswith("E11")}:
            t2 = {c for c in s if c.startswith("E11")}
            t1 = {c for c in s if c.startswith("E10")}
            keep_t2 = len(t2) >= len(t1)
            swap("R5 Excludes1", t1 if keep_t2 else t2, set(),
                 "E10 and E11 are Excludes1; kept the type with more supporting codes, needs coder review")

        self._specificity(s, actions)

        if any(c.startswith("Z68") for c in s) and not any(c.startswith("E66") for c in s):
            swap("R7 I.C.21.c.3", {c for c in s if c.startswith("Z68")}, set(),
                 "BMI codes require an associated weight diagnosis")

        violations = []
        if s & {"R65.20", "R65.21"} and not any(c.startswith(("A41", "A40", "U07")) for c in s):
            violations.append("R8 I.C.1.d: severe sepsis coded without the underlying systemic infection")

        non_billable = {c for c in s if not self.ont.is_billable(c)}
        swap("R9 billable", non_billable, set(), "category codes are not reportable")

        return GuidelineResult(sorted(s), actions, violations)

    def _specificity(self, s: set[str], actions: list[Action]) -> None:
        pairs = [
            ("E11.9", lambda c: c.startswith("E11.") and c != "E11.9"),
            ("I50.9", lambda c: c.startswith(("I50.2", "I50.3"))),
            ("N18.9", lambda c: c.startswith("N18.") and c != "N18.9"),
            ("N18.30", lambda c: c in {"N18.31", "N18.32"}),
            ("J44.9", lambda c: c in {"J44.0", "J44.1"}),
            ("J45.909", lambda c: c == "J45.901"),
            ("I48.91", lambda c: c == "I48.0"),
            ("F32.A", lambda c: c == "F32.9"),
        ]
        for unspecified, more_specific in pairs:
            if unspecified in s and any(more_specific(c) for c in s):
                s.discard(unspecified)
                actions.append(Action("R6 specificity", [unspecified], [], "a more specific code in the category is present"))

    def violation_count(self, codes: list[str]) -> int:
        """Number of rule rewrites a raw prediction set needs (lower = more guideline-compliant)."""
        r = self.apply(codes)
        return len(r.actions) + len(r.violations)
