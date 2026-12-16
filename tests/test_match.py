import pandas as pd
import pytest

pytest.importorskip("edsnlp")

from synocc.match import build_pipeline, find_terms, strip_punctuation


def test_strip_punctuation():
    assert strip_punctuation("malnutrition, severe") == "malnutrition severe"
    assert strip_punctuation("hypertension ( arterielle ) sai") == (
        "hypertension arterielle sai"
    )
    assert strip_punctuation("syndrome hypopnées-apnées") == "syndrome hypopnées-apnées"


def test_punctuation_variant():
    thesaurus = pd.DataFrame(
        {
            "source": "gold",
            "code": ["E43", "Z713"],
            "libelle": ["malnutrition, severe", "surveillance, dietetique"],
            "term_id": [0, 1],
        }
    )
    text = "Malnutrition sévère, surveillance diététique."
    assert find_terms(build_pipeline(thesaurus), text) == []
    assert find_terms(build_pipeline(thesaurus, strip_punct=True), text) == [0, 1]
    # la forme d'origine reste cherchée
    assert find_terms(
        build_pipeline(thesaurus, strip_punct=True), "malnutrition, sévère"
    ) == [0]
