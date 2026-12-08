# ADR-0003: Neural predictions, symbolic guarantees

The model proposes; explicit components dispose:
1. **Assertion filter** (NegEx-style) on the evidence span suppresses negated, family-history and
   ruled-out mentions, and logs each suppression with the span that caused it.
2. **Guideline engine** applies the ICD-10-CM Official Guidelines rules we encode (hypertension/CKD/HF
   combination codes, diabetes "with" convention, Excludes1, specificity, BMI, billability). Every rewrite
   is returned as an `Action` with the rule id, so auditors can trace the final code set back to model output.
3. Rules are unit-tested against the guideline text (`tests/unit/test_guidelines.py`) and are
   idempotent: applying them to their own output is a no-op.
