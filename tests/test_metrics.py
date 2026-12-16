import pandas as pd
import pytest

from synocc.metrics import compute, compute_chunked, merge


def _row(df, **where):
    for col, value in where.items():
        df = df[df[col] == value]
    assert len(df) == 1
    return df.iloc[0]


def test_rum_level_and_document_type():
    # r1 porte K802 et I10, en deux documents ; r2 porte K801, en un seul.
    notes = pd.DataFrame(
        {
            "note_id": ["a", "b", "c"],
            "note_type": ["CRH", "CRO", "CRH"],
            "rum_id": ["r1", "r1", "r2"],
            "codes": [["K80.2", "I10"], ["K80.2", "I10"], ["K801"]],
        }
    )
    thesaurus = pd.DataFrame(
        {
            "source": ["gold", "gold", "aac", "gold"],
            "code": ["K802", "I10", "I10", "Z000"],
            "libelle": ["calcul vesicule", "hta", "hypertension", "bilan"],
            "term_id": [0, 1, 2, 3],
        }
    )
    # « calcul vesicule » est dans le CRO de r1 et dans le CRH de r2 ; « bilan »
    # est partout mais son code n'est porté par aucun RUM.
    matches = pd.DataFrame({"note_id": ["a", "b", "c"], "term_ids": [[3], [0, 3], [0]]})
    t = compute(notes, matches, thesaurus)

    rum = t["rappel_par_rum"]
    exact = _row(rum, source="gold", niveau="exact")
    assert (exact.n_paires, exact.n_couvertes, exact.n_retrouvees) == (3, 2, 1)
    # K801 n'a pas de synonyme mais sa catégorie K80 en a un, vu dans r2.
    cat = _row(rum, source="gold", niveau="categorie")
    assert (cat.n_paires, cat.n_couvertes, cat.n_retrouvees) == (3, 3, 2)
    assert _row(rum, source="aac", niveau="exact").n_retrouvees == 0
    assert _row(rum, source="tous", niveau="exact").n_retrouvees == 1
    # seule gold retrouve quelque chose : tout ce qu'elle retrouve lui est propre
    assert _row(rum, source="gold", niveau="exact").n_retrouvees_seule == 1
    assert _row(rum, source="tous", niveau="exact").n_retrouvees_seule == 0

    by_type = t["rappel_par_type_de_document"]
    assert (
        _row(by_type, source="gold", niveau="exact", note_type="CRO").n_retrouvees == 1
    )
    assert (
        _row(by_type, source="gold", niveau="exact", note_type="CRH").n_retrouvees == 0
    )

    resume = _row(t["synonymes_resume"], source="gold", niveau="exact")
    assert (resume.n_synonymes, resume.n_evaluables, resume.n_retrouves) == (3, 2, 1)
    assert resume.n_vus_tous_codes == 2  # « calcul vesicule » et « bilan »

    detail = t["synonymes_detail"]
    calcul = _row(detail, source="gold", code="K802")
    assert (calcul.n_rum_retrouve_exact, calcul.n_rum_retrouve_categorie) == (1, 2)
    assert calcul.n_rum_tous_codes == 2


def test_chunks_add_up(tmp_path):
    # Par tranches de RUM ou d'un bloc, les comptes sont les mêmes.
    notes = pd.DataFrame(
        {
            "note_id": [f"n{i}" for i in range(12)],
            "note_type": ["CRH", "CRO"] * 6,
            "rum_id": [i // 2 for i in range(12)],
            "codes": [["K802", "I10"] if i % 4 < 2 else ["K801"] for i in range(12)],
            "note_text": ["texte"] * 12,
        }
    )
    thesaurus = pd.DataFrame(
        {
            "source": ["gold", "gold", "aac", "gold"],
            "code": ["K802", "I10", "I10", "Z000"],
            "libelle": ["calcul vesicule", "hta", "hypertension", "bilan"],
            "term_id": [0, 1, 2, 3],
        }
    )
    matches = pd.DataFrame(
        {
            "note_id": notes["note_id"],
            "term_ids": [[i % 4, 3] if i % 3 else [] for i in range(12)],
        }
    )
    (tmp_path / "notes").mkdir()
    (tmp_path / "matches").mkdir()
    notes.to_parquet(tmp_path / "notes" / "part-0.parquet")
    matches.iloc[:5].to_parquet(tmp_path / "matches" / "part-0.parquet")
    matches.iloc[5:].to_parquet(tmp_path / "matches" / "part-1.parquet")

    whole = compute(notes, matches, thesaurus)
    chunked = compute_chunked(
        [(tmp_path / "notes", tmp_path / "matches")], thesaurus, chunk_notes=3
    )
    for name, df in whole.items():
        keys = [c for c in df.columns if df[c].dtype == object]
        pd.testing.assert_frame_equal(
            df.sort_values(keys).reset_index(drop=True),
            chunked[name][df.columns].sort_values(keys).reset_index(drop=True),
            check_dtype=False,
        )


def test_merge_adds_periods(tmp_path):
    # Deux périodes réunies après coup = les deux calculées ensemble.
    thesaurus = pd.DataFrame(
        {
            "source": ["gold", "gold", "aac"],
            "code": ["K802", "I10", "I10"],
            "libelle": ["calcul vesicule", "hta", "hypertension"],
            "term_id": [0, 1, 2],
        }
    )
    notes = pd.DataFrame(
        {
            "note_id": ["a", "b", "c", "d"],
            "note_type": ["CRH", "CRO", "CRH", "CRH"],
            "rum_id": ["r1", "r1", "r2", "r3"],
            "codes": [["K802", "I10"], ["K802", "I10"], ["K801"], ["I10"]],
        }
    )
    matches = pd.DataFrame(
        {"note_id": ["a", "b", "c", "d"], "term_ids": [[1], [0], [0], [2]]}
    )
    for name, rows in (("p1", slice(0, 2)), ("p2", slice(2, 4))):
        (tmp_path / name).mkdir()
        tables = compute(notes.iloc[rows], matches.iloc[rows], thesaurus)
        for table, df in tables.items():
            if table == "synonymes_detail":
                df.to_parquet(tmp_path / name / f"{table}.parquet", index=False)
            else:
                df.to_csv(tmp_path / name / f"{table}.csv", index=False)

    whole = compute(notes, matches, thesaurus)
    merged = merge([tmp_path / "p1", tmp_path / "p2"])
    for name, df in whole.items():
        keys = [c for c in ("source", "niveau", "note_type", "code") if c in df]
        pd.testing.assert_frame_equal(
            df.sort_values(keys).reset_index(drop=True),
            merged[name][df.columns].sort_values(keys).reset_index(drop=True),
            check_dtype=False,
        )


def test_found_only_by_one_source():
    # « hta » est dans gold et aac, « hypertension » seulement dans aac.
    notes = pd.DataFrame(
        {
            "note_id": ["a", "b"],
            "note_type": ["CRH", "CRH"],
            "rum_id": ["r1", "r2"],
            "codes": [["I10"], ["I10"]],
        }
    )
    thesaurus = pd.DataFrame(
        {
            "source": ["gold", "aac", "aac"],
            "code": ["I10", "I10", "I10"],
            "libelle": ["hta", "hta", "hypertension"],
            "term_id": [0, 0, 1],
        }
    )
    matches = pd.DataFrame({"note_id": ["a", "b"], "term_ids": [[0], [1]]})
    rum = compute(notes, matches, thesaurus)["rappel_par_rum"]
    aac = _row(rum, source="aac", niveau="exact")
    gold = _row(rum, source="gold", niveau="exact")
    assert (aac.n_retrouvees, aac.n_retrouvees_seule) == (2, 1)
    assert (gold.n_retrouvees, gold.n_retrouvees_seule) == (1, 0)


def test_csv_notes_and_thesaurus_check(tmp_path):
    from synocc import thesaurus as th
    from synocc.metrics import load_matches, load_notes
    from synocc.storage import Folder

    path = tmp_path / "notes.csv"
    path.write_text(
        "note_id,note_type,sejour_id,codes,note_text\n"
        '007,CRH,s1,K802|I10,"une ligne,\npuis une autre"\n',
        encoding="utf-8",
    )
    notes = load_notes(path, "sejour_id")
    assert notes.loc[0, "note_id"] == "007" and notes.loc[0, "rum_id"] == "s1"

    folder = Folder(tmp_path / "matches")
    folder.mkdir()
    matches = pd.DataFrame({"note_id": ["007"], "term_ids": [[0]]})
    matches.to_parquet(tmp_path / "matches" / "part-000000.parquet")
    folder.write_text("une autre empreinte", th.FINGERPRINT_FILE)
    with pytest.raises(SystemExit):
        load_matches(tmp_path / "matches", "empreinte du thesaurus")
