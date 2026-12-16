"""Étape 0 — assemble le thésaurus à chercher : le pool public et le pool local.

    python -m synocc.thesaurus --local mes_synonymes.csv --out out/thesaurus.parquet

Le pool public (`data/public_synonyms.parquet`) réunit cinq sources : `hector`,
`thesam`, `aac`, `mistral`, `cepidc`. Le pool local est un fichier de l'établissement
(csv ou parquet) avec les colonnes `code` et `libelle`, et une colonne `source`
facultative (`local` par défaut). Plusieurs fichiers locaux peuvent être donnés.
"""

import argparse
import hashlib
import re
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from synocc.codes import dedup_key, norm_code

PUBLIC = Path(__file__).resolve().parent.parent / "data" / "public_synonyms.parquet"
PUBLIC_SOURCES = ["hector", "thesam", "aac", "mistral", "cepidc"]
ALL = "tous"  # réunion des sources, calculée par synocc.metrics
LOCAL = "local"
# écrite par synocc.match à côté des occurrences, vérifiée par synocc.metrics
FINGERPRINT_FILE = "_thesaurus.sha256"
ICD10 = re.compile(r"^[A-Z][0-9]{2}[0-9A-Z]{0,3}$")
SCHEMA = pa.schema(
    [
        ("source", pa.string()),
        ("code", pa.string()),
        ("libelle", pa.string()),
        ("term_id", pa.int32()),
    ]
)


def source_order(sources) -> list:
    """`tous` d'abord, puis les sources publiques, puis les autres par ordre alphabétique."""
    sources = set(sources)
    known = [s for s in [ALL] + PUBLIC_SOURCES if s in sources]
    return known + sorted(sources - set(known))


def read_local(path, default_source: str = LOCAL) -> pd.DataFrame:
    """Un pool local : csv (séparateur `,` ou `;`) ou parquet."""
    path = Path(path)
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path, sep=None, engine="python", dtype=str, encoding="utf-8")
    df.columns = [c.strip().lower() for c in df.columns]
    missing = {"code", "libelle"} - set(df.columns)
    if missing:
        raise SystemExit(f"{path} : colonnes manquantes {sorted(missing)}")
    if "source" not in df.columns:
        df["source"] = default_source
    df["source"] = df["source"].fillna(default_source).astype(str).str.strip()
    return df[["source", "code", "libelle"]]


def build(local=(), public: bool = True, min_chars: int = 3) -> pd.DataFrame:
    """Le thésaurus : une ligne par (source, code, terme), et un `term_id` par terme.

    Un terme de moins de `min_chars` caractères alphanumériques est écarté : il se
    retrouve partout par hasard. Un même terme porté par plusieurs sources ou codes
    n'est cherché qu'une fois, sous un seul `term_id`. Le pool public vient en
    premier : ses `term_id` ne dépendent pas du pool local.
    """
    frames = [pd.read_parquet(PUBLIC)] if public else []
    locals_ = [read_local(path) for path in local]
    for df in locals_:
        clash = (set(df["source"]) & set(PUBLIC_SOURCES)) | ({ALL} & set(df["source"]))
        if clash:
            raise SystemExit(
                f"nom de source réservé dans le pool local : {sorted(clash)}"
            )
    frames += locals_
    if not frames:
        raise SystemExit("aucun synonyme : donner --local, ou garder le pool public")
    df = pd.concat(frames, ignore_index=True)
    df = df.dropna(subset=["code", "libelle"])
    df["code"] = df["code"].map(norm_code)
    df["libelle"] = df["libelle"].astype(str).str.strip()
    df["key"] = df["libelle"].map(dedup_key)
    n_alnum = df["key"].str.count(r"[a-z0-9]")
    df = df[(n_alnum >= min_chars) & (df["code"] != "")]
    df = df.drop_duplicates(["source", "code", "key"])
    df["term_id"] = pd.factorize(df["key"])[0]
    return df[["source", "code", "libelle", "term_id"]].reset_index(drop=True)


def load(path=None) -> pd.DataFrame:
    """Le thésaurus écrit par cette étape ; sans chemin, le seul pool public."""
    return build() if path is None else pd.read_parquet(path)


def fingerprint(df: pd.DataFrame) -> str:
    """L'empreinte des termes cherchés et de leurs identifiants.

    `synocc.match` l'écrit à côté des occurrences, `synocc.metrics` la vérifie : des
    occurrences comptées avec un autre thésaurus donneraient des chiffres faux sans
    aucune erreur.
    """
    terms = df.drop_duplicates("term_id").sort_values("term_id")
    text = "\n".join(f"{i}\t{t}" for i, t in zip(terms["term_id"], terms["libelle"]))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write(df: pd.DataFrame, out):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pydict({c: df[c].tolist() for c in df.columns}, schema=SCHEMA)
    pq.write_table(table, out, compression="zstd")


def describe(df: pd.DataFrame) -> str:
    summary = df.groupby("source").agg(
        synonymes=("libelle", "size"), codes=("code", "nunique")
    )
    summary = summary.reindex(source_order(summary.index))
    odd = df.loc[~df["code"].str.match(ICD10), "code"].unique()
    text = (
        summary.to_string()
        + f"\ntermes distincts à chercher : {df['term_id'].nunique()}"
    )
    if len(odd):
        text += (
            f"\n⚠️  {len(odd)} codes ne ressemblent pas à un code CIM-10 "
            f"(ex. {', '.join(map(str, odd[:5]))})"
        )
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--local",
        nargs="*",
        default=[],
        metavar="FICHIER",
        help="pool(s) de l'établissement : csv ou parquet, colonnes code, libelle "
        "et source (facultative)",
    )
    parser.add_argument(
        "--no-public", action="store_true", help="ne chercher que le pool local"
    )
    parser.add_argument("--out", default="out/thesaurus.parquet")
    parser.add_argument("--min-chars", type=int, default=3)
    args = parser.parse_args()

    df = build(args.local, public=not args.no_public, min_chars=args.min_chars)
    write(df, args.out)
    print(describe(df))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
