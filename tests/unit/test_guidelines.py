import pytest

from icdcoder.ontology.guidelines import GuidelineEngine
from icdcoder.ontology.icd10cm import Ontology


@pytest.fixture(scope="module")
def eng():
    return GuidelineEngine(Ontology.default())


@pytest.mark.parametrize("raw,expected", [
    (["I10", "N18.31"], ["I12.9", "N18.31"]),                       # R1
    (["I10", "N18.6"], ["I12.0", "N18.6"]),                         # R1 late stage
    (["I10", "I50.22"], ["I11.0", "I50.22"]),                       # R2
    (["I10", "I50.32", "N18.4"], ["I13.0", "I50.32", "N18.4"]),     # R3
    (["I10", "I50.9", "N18.5"], ["I13.2", "I50.9", "N18.5"]),       # R3 late stage
    (["E11.9", "N18.32"], ["E11.22", "N18.32"]),                    # R4
    (["E11.9", "E11.65"], ["E11.65"]),                              # R6
    (["I50.9", "I50.23"], ["I50.23"]),                              # R6
    (["N18.9", "N18.31"], ["N18.31"]),                              # R6
    (["Z68.41"], []),                                               # R7
    (["E66.01", "Z68.41"], ["E66.01", "Z68.41"]),                   # R7 ok
    (["E11", "E11.9"], ["E11.9"]),                                  # R9
])
def test_rules(eng, raw, expected):
    assert eng.apply(raw).codes == expected


def test_excludes1_type1_type2(eng):
    r = eng.apply(["E10.9", "E11.65", "E11.40"])
    assert r.codes == ["E11.40", "E11.65"] and any(a.rule.startswith("R5") for a in r.actions)


def test_severe_sepsis_without_infection_is_flagged(eng):
    assert eng.apply(["R65.20"]).violations
    assert not eng.apply(["A41.9", "R65.20"]).violations


def test_idempotent(eng):
    for raw in (["I10", "I50.22", "N18.31", "E11.9"], ["E11.65", "J44.1", "J44.9"]):
        once = eng.apply(raw).codes
        assert eng.apply(once).codes == once
