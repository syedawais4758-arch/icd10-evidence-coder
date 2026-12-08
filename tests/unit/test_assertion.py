import pytest

from icdcoder.inference.coder import assertion_status


@pytest.mark.parametrize("sentence,term,expected", [
    ("Patient with known COPD.", "COPD", "present"),
    ("No evidence of pneumonia.", "pneumonia", "negated"),
    ("Denies history of afib.", "afib", "negated"),
    ("Mother with type 1 diabetes mellitus.", "type 1 diabetes mellitus", "family"),
    ("Sepsis was ruled out.", "Sepsis", "ruled_out"),
    ("Negative for UTI.", "UTI", "negated"),
])
def test_assertion(sentence, term, expected):
    text = "Admitted for evaluation. " + sentence + " Discharged home."
    s = text.index(term)
    assert assertion_status(text, s, s + len(term)) == expected
