from icdcoder.ontology.icd10cm import Ontology, parent_of


def test_parent_chain():
    assert parent_of("E11.22") == "E11.2"
    assert parent_of("E11.2") == "E11"
    assert parent_of("E11") is None
    assert parent_of("F32.A") == "F32"


def test_all_parents_exist_and_are_non_billable():
    ont = Ontology.default()
    for code in ont.codes:
        for anc in ont.ancestors(code):
            assert anc in ont, f"{code}: missing ancestor {anc}"
            assert not ont[anc].billable or anc == "I10"


def test_billable_descendants():
    ont = Ontology.default()
    assert ont.most_specific_descendants("N18.3") == ["N18.30", "N18.31", "N18.32"]
    assert not ont.is_billable("E11") and ont.is_billable("E11.9")


def test_cms_order_file_parser(tmp_path):
    line = "00001 E1122   1 Type 2 diabetes w diabetic chronic kidney disease             Type 2 diabetes mellitus with diabetic chronic kidney disease"
    p = tmp_path / "order.txt"
    p.write_text(line + "\n")
    ont = Ontology.from_cms_order_file(p)
    assert ont["E11.22"].billable and ont["E11.22"].description.startswith("Type 2 diabetes mellitus with")
