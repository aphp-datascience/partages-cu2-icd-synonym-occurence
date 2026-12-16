import pandas as pd
import pytest

from synocc import thesaurus as th
from synocc.report import own_confirmed, shared_verdicts, with_sources


def _local(tmp_path, text, name="local.csv"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_local_pool_only(tmp_path):
    path = _local(
        tmp_path, "code;libelle\nK80.2;Lithiase vésiculaire\nI10;hta\nI10;ht\n"
    )
    df = th.build([path], public=False)
    # « ht » a moins de trois caractères alphanumériques
    assert df[["source", "code", "libelle"]].values.tolist() == [
        ["local", "K802", "Lithiase vésiculaire"],
        ["local", "I10", "hta"],
    ]
    assert df["term_id"].tolist() == [0, 1]


def test_local_source_column_and_shared_terms(tmp_path):
    a = _local(tmp_path, "source,code,libelle\nchu_x,K802,calcul vesicule\n", "a.csv")
    b = _local(tmp_path, "code,libelle\nK802,Calcul Vésicule\nI10,hta\n", "b.csv")
    df = th.build([a, b], public=False)
    assert set(df["source"]) == {"chu_x", "local"}
    # un même terme, à la casse et aux accents près, n'a qu'un identifiant
    ids = df.groupby("source")["term_id"].first()
    assert ids["chu_x"] == ids["local"]


def test_reserved_source_names(tmp_path):
    path = _local(tmp_path, "source,code,libelle\nhector,K802,calcul vesicule\n")
    with pytest.raises(SystemExit):
        th.build([path], public=False)


def test_public_ids_do_not_depend_on_local_pool(tmp_path):
    path = _local(tmp_path, "code,libelle\nK802,un terme qui n'existe nulle part\n")
    public = th.build()
    both = th.build([path])
    assert th.fingerprint(public) != th.fingerprint(both)
    head = both.iloc[: len(public)].reset_index(drop=True)
    pd.testing.assert_frame_equal(head, public)
    assert set(public["source"]) == set(th.PUBLIC_SOURCES)


def test_source_order():
    assert th.source_order(["local", "aac", "tous", "chu_x", "hector"]) == [
        "tous",
        "hector",
        "aac",
        "chu_x",
        "local",
    ]


def test_own_confirmed_and_shared_export():
    verdicts = pd.DataFrame(
        {
            "source": ["hector", "local", "local", "tous", "tous"],
            "code": ["K802", "K802", "I10", "K802", "I10"],
            "term_id": [0, 0, 1, 0, 1],
            "libelle": ["calcul vesicule", "calcul vesicule", "hta"]
            + ["calcul vesicule", "hta"],
            "verdict": ["confirme"] * 5,
            "n_rum_code": [3] * 5,
        }
    )
    verdicts = with_sources(verdicts)
    assert own_confirmed(verdicts) == {"local": 1}  # « hta » n'est que local
    shared = shared_verdicts(verdicts)
    assert "tous" not in set(shared["source"])
    assert not [c for c in shared.columns if c.startswith("n_")]
