"""Étape 2 — calcule les proportions de synonymes retrouvés, par RUM et par document.

    python -m synocc.metrics --notes notes.parquet --matches out/matches \
        --thesaurus out/thesaurus.parquet --out out/metrics

Le codage CIM-10 est porté par une unité de codage (le RUM, ou le séjour), pas par
le document : l'unité de mesure est donc la paire (RUM, code), « retrouvée » dès
qu'un synonyme du code apparaît dans au moins un document du RUM. Ici « RUM » désigne
l'unité de codage donnée en entrée, quelle qu'elle soit. Tout est décliné à deux
niveaux : code exact, et catégorie (trois premiers caractères).

Les RUM sont traités par tranches et les comptes additionnés : un RUM entier tombe
dans une seule tranche, donc un « nombre de RUM » se somme sans double compte. Pour
plusieurs années, réunir les métriques de chacune : `--merge out/2022/metrics
out/2023/metrics --out out/toutes/metrics`.
"""

import argparse

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from synocc import thesaurus as th
from synocc.codes import category, split_codes
from synocc.storage import Folder, notes_dataset

ALL = th.ALL  # réunion des sources
COUNT_TABLES = ("rappel_par_rum", "rappel_par_type_de_document", "rappel_par_document")
LEVELS = {"exact": "code", "categorie": "cat"}


def load_notes(path, rum_col: str) -> pd.DataFrame:
    """Les notes sans le texte. Sans colonne RUM, chaque note forme son propre RUM."""
    dataset = notes_dataset(path)
    cols = ["note_id", "note_type", "codes"]
    if rum_col in dataset.schema.names:
        cols.append(rum_col)
    notes = dataset.to_table(columns=cols).to_pandas()
    # `synocc.match` écrit les identifiants en chaînes : les jointures se font dessus
    notes["note_id"] = notes["note_id"].astype(str)
    notes["note_type"] = notes["note_type"].fillna("").astype(str)
    if rum_col not in notes.columns:
        print(f"⚠️  colonne `{rum_col}` absente : chaque note est traitée comme un RUM.")
        notes[rum_col] = notes["note_id"]
    return notes.rename(columns={rum_col: "rum_id"})


def rum_codes(notes: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par (RUM, code) : les codes d'un RUM sont la réunion de ses notes."""
    df = notes[["rum_id"]].assign(codes=notes["codes"].map(split_codes))
    df = df.explode("codes").dropna()
    df = df.rename(columns={"codes": "code"}).drop_duplicates()
    df["cat"] = df["code"].map(category)
    return df.reset_index(drop=True)


def with_union(thesaurus: pd.DataFrame) -> pd.DataFrame:
    thesaurus = thesaurus.assign(cat=thesaurus["code"].map(category))
    union = thesaurus.assign(source=ALL).drop_duplicates(["code", "term_id"])
    return pd.concat([thesaurus, union], ignore_index=True)


def compatible_hits(notes, matches, thesaurus, codes, chunk_size=20000) -> pd.DataFrame:
    """Les occurrences d'un synonyme dans une note dont le RUM porte sa catégorie.

    Une ligne par (note, source, code du synonyme, terme) ; `exact` dit si le RUM
    porte le code lui-même et pas seulement un code de la même catégorie.
    """
    rum_cats = codes[["rum_id", "cat"]].drop_duplicates()
    exact = set(zip(codes["rum_id"], codes["code"]))
    # Un terme générique porte des dizaines de codes : la jointure terme -> code
    # est faite par tranches de notes, et sur les seules catégories du corpus.
    thesaurus = thesaurus[thesaurus["cat"].isin(set(rum_cats["cat"]))]
    thesaurus = thesaurus[["source", "code", "cat", "term_id"]]
    matches = matches.merge(notes[["note_id", "note_type", "rum_id"]], on="note_id")
    note_ids = matches["note_id"].unique()
    chunks = []
    for start in range(0, len(note_ids), chunk_size):
        chunk = matches[matches["note_id"].isin(note_ids[start : start + chunk_size])]
        chunk = chunk.merge(thesaurus, on="term_id").merge(
            rum_cats, on=["rum_id", "cat"]
        )
        chunks.append(chunk)
    columns = list(matches.columns) + ["source", "code", "cat"]
    hits = (
        pd.concat(chunks, ignore_index=True)
        if chunks
        else pd.DataFrame(columns=columns)
    )
    # typé : sur un lot sans occurrence, une colonne vide ne filtrerait plus rien
    hits["exact"] = np.fromiter(
        (key in exact for key in zip(hits["rum_id"], hits["code"])), bool, len(hits)
    )
    return hits


def _recall(units, found, keys, thesaurus, level_col, by=()):
    """Nombre de `units` retrouvées, par source.

    `couverts` = unités dont le code a au moins un synonyme dans la source : sans
    synonyme, rien ne peut être retrouvé, et ce n'est pas un échec de la recherche.
    """
    by = list(by)
    rows = []
    for source, pool in thesaurus.groupby("source"):
        covered = units[units[level_col].isin(set(pool[level_col]))]
        hit = found[found["source"] == source][keys].drop_duplicates()
        hit = covered.merge(hit, on=keys)
        total = units.groupby(by).size() if by else pd.Series({0: len(units)})
        n_cov = covered.groupby(by).size() if by else pd.Series({0: len(covered)})
        n_hit = hit.groupby(by).size() if by else pd.Series({0: len(hit)})
        df = pd.DataFrame(
            {"n_paires": total, "n_couvertes": n_cov, "n_retrouvees": n_hit}
        )
        df = df.fillna(0).astype(int).rename_axis(by or None).reset_index(drop=not by)
        df.insert(0, "source", source)
        rows.append(df)
    return pd.concat(rows, ignore_index=True)


def _found_only_by(found, col) -> pd.DataFrame:
    """Par source, les paires (RUM, code) qu'elle est la seule à retrouver : ce que
    la liste apporte que les autres n'apportent pas. Rien pour `tous`."""
    pairs = found[found["source"] != ALL][["rum_id", col, "source"]].drop_duplicates()
    n_sources = pairs.groupby(["rum_id", col])["source"].transform("size")
    only = pairs[n_sources == 1].groupby("source").size()
    return only.rename("n_retrouvees_seule").reset_index()


def _level_first(df):
    head = ["source", "niveau"]
    return df[head + [c for c in df.columns if c not in head]]


def recall_tables(notes, codes, hits, thesaurus):
    """Trois vues, chacune aux deux niveaux : par RUM, par type de document dans le
    RUM, et par document isolé."""
    rum, by_type, by_doc = [], [], []
    rum_types = notes[["rum_id", "note_type"]].drop_duplicates()
    docs = notes[["note_id", "note_type", "rum_id"]]
    for level, col in LEVELS.items():
        found = hits[hits["exact"]] if level == "exact" else hits
        units = codes[["rum_id", col]].drop_duplicates()

        # (RUM, code) retrouvé dans au moins un document du RUM
        df = _recall(units, found, ["rum_id", col], thesaurus, col)
        df = df.merge(_found_only_by(found, col), on="source", how="left")
        df["n_retrouvees_seule"] = df["n_retrouvees_seule"].fillna(0).astype(int)
        rum.append(df.assign(niveau=level))

        # (RUM, code) retrouvé dans au moins un document de ce type, parmi les RUM
        # qui ont un document de ce type
        df = _recall(
            units.merge(rum_types, on="rum_id"),
            found,
            ["rum_id", "note_type", col],
            thesaurus,
            col,
            by=["note_type"],
        )
        n_rum = rum_types.groupby("note_type").size().rename("n_rum")
        by_type.append(df.merge(n_rum, on="note_type").assign(niveau=level))

        # (document, code du RUM) retrouvé dans ce document précis
        df = _recall(
            units.merge(docs, on="rum_id"),
            found,
            ["note_id", col],
            thesaurus,
            col,
            by=["note_type"],
        )
        n_docs = docs.groupby("note_type").size().rename("n_documents")
        by_doc.append(df.merge(n_docs, on="note_type").assign(niveau=level))
    return tuple(
        _level_first(pd.concat(dfs, ignore_index=True))
        for dfs in (rum, by_type, by_doc)
    )


def synonym_counts(notes, matches, codes, hits, thesaurus):
    """La vue centrée sur la liste : pour chaque synonyme, dans combien de RUM
    portant son code est-il vu ?"""
    detail = thesaurus.copy()
    n_code = codes.groupby("code")["rum_id"].nunique().rename("n_rum_code")
    n_cat = codes.groupby("cat")["rum_id"].nunique().rename("n_rum_categorie")
    detail = detail.merge(n_code, on="code", how="left")
    detail = detail.merge(n_cat, on="cat", how="left")

    keys = ["source", "code", "term_id"]
    found_cat = (
        hits.groupby(keys)["rum_id"].nunique().rename("n_rum_retrouve_categorie")
    )
    found_exact = (
        hits[hits["exact"]]
        .groupby(keys)["rum_id"]
        .nunique()
        .rename("n_rum_retrouve_exact")
    )
    detail = detail.merge(found_exact, on=keys, how="left")
    detail = detail.merge(found_cat, on=keys, how="left")

    # Occurrences du terme quel que soit le codage du RUM : rapportées à
    # `n_rum_retrouve_*`, elles disent si le terme est spécifique de son code.
    seen = matches.merge(notes[["note_id", "rum_id"]], on="note_id")
    seen = seen.groupby("term_id").agg(
        n_rum_tous_codes=("rum_id", "nunique"),
        n_documents_tous_codes=("note_id", "nunique"),
    )
    detail = detail.merge(seen, on="term_id", how="left")
    counts = [c for c in detail.columns if c.startswith("n_")]
    detail[counts] = detail[counts].fillna(0).astype("int64")
    return detail


def synonym_summary(detail):
    """Quelle part des synonymes est vue au moins une fois dans un RUM codé avec
    leur code ?"""
    rows = []
    for level, level_col in LEVELS.items():
        n_rum = "n_rum_code" if level == "exact" else "n_rum_categorie"
        n_found = f"n_rum_retrouve_{level}"
        for source, df in detail.groupby("source"):
            evaluable = df[df[n_rum] > 0]
            found = evaluable[evaluable[n_found] > 0]
            rows.append(
                {
                    "source": source,
                    "niveau": level,
                    "n_synonymes": len(df),
                    # évaluable = son code (ou sa catégorie) est porté par au moins un RUM
                    "n_evaluables": len(evaluable),
                    "n_retrouves": len(found),
                    "n_vus_tous_codes": int((df["n_rum_tous_codes"] > 0).sum()),
                    "n_codes_evaluables": evaluable[level_col].nunique(),
                    "n_codes_avec_synonyme_retrouve": found[level_col].nunique(),
                }
            )
    summary = pd.DataFrame(rows)
    summary["pct_retrouves_evaluables"] = (
        100 * summary["n_retrouves"] / summary["n_evaluables"]
    )
    summary["pct_codes_retrouves"] = (
        100 * summary["n_codes_avec_synonyme_retrouve"] / summary["n_codes_evaluables"]
    )
    return summary


def count(notes, matches, thesaurus) -> dict:
    """Les comptes d'un lot de RUM entiers ; `thesaurus` est passé par `with_union`."""
    matches = (
        matches.explode("term_ids").dropna().rename(columns={"term_ids": "term_id"})
    )
    matches["term_id"] = matches["term_id"].astype("int64")
    codes = rum_codes(notes)
    hits = compatible_hits(notes, matches, thesaurus, codes)
    rum, by_type, by_doc = recall_tables(notes, codes, hits, thesaurus)
    return {
        "rappel_par_rum": rum,
        "rappel_par_type_de_document": by_type,
        "rappel_par_document": by_doc,
        "synonymes_detail": synonym_counts(notes, matches, codes, hits, thesaurus),
    }


def add(total, part):
    """Additionne les comptes de deux lots de RUM disjoints."""
    if total is None:
        return part
    out = {}
    for name, df in part.items():
        if name == "synonymes_detail":  # mêmes lignes, dans l'ordre du thésaurus
            counts = [c for c in df.columns if c.startswith("n_")]
            out[name] = total[name].copy()
            out[name][counts] += df[counts].to_numpy()
        else:
            both = pd.concat([total[name], df], ignore_index=True)
            keys = [c for c in both.columns if not c.startswith("n_")]
            out[name] = both.groupby(keys, sort=False, as_index=False).sum()
    return out


def finalize(tables) -> dict:
    """Les proportions, calculées une fois tous les comptes réunis."""
    out = {}
    for name, df in tables.items():
        if name == "synonymes_detail":
            continue
        df = df.copy()
        df["pct_retrouvees"] = 100 * df["n_retrouvees"] / df["n_paires"]
        df["pct_retrouvees_couvertes"] = 100 * df["n_retrouvees"] / df["n_couvertes"]
        if "n_retrouvees_seule" in df.columns:
            df["n_retrouvees_seule"] = df["n_retrouvees_seule"].fillna(0).astype(int)
            df["pct_retrouvees_seule"] = 100 * df["n_retrouvees_seule"] / df["n_paires"]
        extra = [c for c in ("n_rum", "n_documents") if c in df.columns]
        out[name] = df[[c for c in df.columns if c not in extra] + extra]
    detail = tables["synonymes_detail"]
    out["synonymes_resume"] = synonym_summary(detail)
    out["synonymes_detail"] = detail.drop(columns="cat")
    return out


def compute(notes, matches, thesaurus) -> dict:
    """`matches` : une ligne par note avec la liste `term_ids`."""
    return finalize(count(notes, matches, with_union(thesaurus)))


def load_matches(path, fingerprint=None) -> pa.Table:
    """Toutes les occurrences d'un dossier, gardées en Arrow : une liste d'entiers
    par note y tient dix fois moins de place que dans pandas.

    Avec `fingerprint`, vérifie que la recherche a été faite avec ce thésaurus.
    """
    folder = Folder(path)
    parts = [folder.read_table(n) for n in folder.names() if n.endswith(".parquet")]
    if not parts:
        raise SystemExit(f"{path} : aucune occurrence, lancer d'abord synocc.match")
    written = folder.read_text(th.FINGERPRINT_FILE)
    if fingerprint and written is not None and written.strip() != fingerprint:
        raise SystemExit(
            f"{path} : recherche faite avec un autre thésaurus que --thesaurus"
        )
    return pa.concat_tables(parts)


def _matches_of(matches: pa.Table, note_ids) -> pd.DataFrame:
    wanted = pc.is_in(matches["note_id"], value_set=pa.array(note_ids, pa.string()))
    return matches.filter(wanted).to_pandas()


def compute_chunked(pairs, thesaurus, rum_col="rum_id", chunk_notes=150_000) -> dict:
    """`pairs` : des couples (dossier de notes, dossier d'occurrences), sans RUM en
    commun. Chaque couple est découpé en tranches de RUM d'environ `chunk_notes`
    notes, pour ne jamais tenir toutes les occurrences en mémoire."""
    fingerprint = th.fingerprint(thesaurus)
    thesaurus = with_union(thesaurus)
    total = None
    for notes_path, matches_path in pairs:
        notes = load_notes(notes_path, rum_col)
        all_matches = load_matches(matches_path, fingerprint)
        n_chunks = max(1, -(-len(notes) // chunk_notes))
        chunk = pd.util.hash_array(notes["rum_id"].to_numpy()) % n_chunks
        for k in range(n_chunks):
            part = notes[chunk == k]
            matches = _matches_of(all_matches, part["note_id"])
            total = add(total, count(part, matches, thesaurus))
            print(f"\r{notes_path} : tranche {k + 1}/{n_chunks}", end="", flush=True)
        print()
    return finalize(total)


def merge(dirs) -> dict:
    """Réunit des métriques déjà calculées sur des périodes sans RUM en commun."""
    total = None
    for path in dirs:
        folder = Folder(path)
        part = {}
        for name in COUNT_TABLES:
            df = folder.read_csv(f"{name}.csv")
            part[name] = df[[c for c in df.columns if not c.startswith("pct_")]]
        detail = folder.read_parquet("synonymes_detail.parquet")
        part["synonymes_detail"] = detail.assign(cat=detail["code"].map(category))
        if total is not None:
            keys = ["source", "code", "term_id"]
            if not detail[keys].equals(total["synonymes_detail"][keys]):
                raise ValueError(f"{path} : calculé avec un autre thésaurus")
        total = add(total, part)
    return finalize(total)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--notes", nargs="+", default=[])
    parser.add_argument("--matches", nargs="+", default=[])
    parser.add_argument(
        "--merge",
        nargs="+",
        metavar="DOSSIER",
        help="réunit des dossiers de métriques déjà calculés, au lieu de recalculer",
    )
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--thesaurus",
        help="le même que pour synocc.match ; défaut : le seul pool public",
    )
    parser.add_argument(
        "--unit-col",
        "--rum-col",
        dest="rum_col",
        default="rum_id",
        help="colonne de l'unité de codage (RUM ou séjour)",
    )
    parser.add_argument(
        "--chunk-notes",
        type=int,
        default=150_000,
        help="taille d'une tranche, en notes : à baisser si la mémoire manque",
    )
    args = parser.parse_args()
    if args.merge:
        tables = merge(args.merge)
    elif not args.notes or len(args.notes) != len(args.matches):
        parser.error("autant de dossiers --notes que de dossiers --matches")
    else:
        tables = compute_chunked(
            list(zip(args.notes, args.matches)),
            th.load(args.thesaurus),
            args.rum_col,
            args.chunk_notes,
        )
    out = Folder(args.out)
    out.mkdir()
    for name, df in tables.items():
        if name == "synonymes_detail":  # une ligne par synonyme : trop gros pour un csv
            out.write_parquet(df, f"{name}.parquet")
        else:
            out.write_csv(df.round(2), f"{name}.csv")
            print(f"\n== {name}\n{df.round(1).to_string(index=False)}")


if __name__ == "__main__":
    main()
