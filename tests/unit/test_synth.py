from icdcoder.data.synth import make_dataset
from icdcoder.ontology.guidelines import GuidelineEngine
from icdcoder.ontology.icd10cm import Ontology


def test_gold_codes_billable_and_compliant():
    ont = Ontology.default()
    eng = GuidelineEngine(ont)
    for e in make_dataset(200, seed=0):
        assert e.codes and all(ont.is_billable(c) for c in e.codes)
        assert eng.apply(e.codes).codes == e.codes


def test_evidence_spans_point_to_mentions():
    for e in make_dataset(100, seed=1):
        for code, spans in e.evidence.items():
            assert code in e.codes
            for s, t in spans:
                assert 0 <= s < t <= len(e.text) and e.text[s:t].strip()


def test_distractors_not_in_gold():
    ds = make_dataset(300, seed=2)
    assert any(e.distractor_codes for e in ds)
    assert all(not set(e.distractor_codes) & set(e.codes) for e in ds)
