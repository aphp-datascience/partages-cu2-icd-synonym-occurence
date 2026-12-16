"""Compare les verdicts de deux calculs sur les mêmes notes (avec et sans une option).

    python -m synocc.compare --before H/out/2023/metrics \
        --after H/out/2023_sans_ponctuation/metrics --out out/comparaison.csv

Les deux dossiers doivent contenir `synonymes_verdicts.parquet` (écrit par
`synocc.report`, avec les mêmes seuils). La source `gold` d'un calcul plus ancien est
lue comme `hector`, son nom actuel.
"""

import argparse

import pandas as pd

from synocc.match import strip_punctuation
from synocc.report import VERDICTS
from synocc.storage import Folder
from synocc.thesaurus import source_order

KEYS = ["source", "code", "term_id"]
RENAMED = {"gold": "hector"}


def read_verdicts(path) -> pd.DataFrame:
    verdicts = Folder(path).read_parquet("synonymes_verdicts.parquet")
    return verdicts.assign(source=verdicts["source"].replace(RENAMED))


def shares(verdicts: pd.DataFrame) -> pd.DataFrame:
    """Part de chaque verdict parmi les synonymes évaluables, par source."""
    evaluable = verdicts[verdicts["verdict"] != "non_evaluable"]
    table = pd.crosstab(evaluable["source"], evaluable["verdict"], normalize="index")
    columns = [v for v in VERDICTS if v != "non_evaluable"]
    sources = source_order(verdicts["source"].unique())
    return (100 * table).reindex(index=sources, columns=columns, fill_value=0)


def compare(before: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
    cols = KEYS + ["libelle", "verdict"]
    both = before[cols].merge(
        after[KEYS + ["verdict"]], on=KEYS, suffixes=("", "_apres")
    )
    both = both.rename(columns={"verdict": "avant", "verdict_apres": "apres"})
    both["ponctuation"] = both["libelle"].map(strip_punctuation) != both["libelle"]
    return both


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--before", required=True, help="dossier de métriques de référence"
    )
    parser.add_argument(
        "--after", required=True, help="dossier de métriques à comparer"
    )
    parser.add_argument("--out", help="csv local des synonymes dont le verdict change")
    args = parser.parse_args()

    before = read_verdicts(args.before)
    after = read_verdicts(args.after)
    both = compare(before, after)
    pd.set_option("display.width", 200)

    print("== part des verdicts (en % des évaluables) : avant -> après")
    a, b = shares(before), shares(after)
    print(a.round(1).astype(str).add(" -> ").add(b.round(1).astype(str)).to_string())

    print("\n== part des jamais vus, selon que le terme a de la ponctuation")
    never = both.assign(
        avant=both["avant"] == "jamais_vu", apres=both["apres"] == "jamais_vu"
    )
    table = never.groupby(["source", "ponctuation"])[["avant", "apres"]].mean()
    table["n"] = never.groupby(["source", "ponctuation"]).size()
    print((100 * table[["avant", "apres"]]).round(1).join(table["n"]).to_string())

    changed = both[both["avant"] != both["apres"]]
    real = changed[changed["source"] != "tous"]
    print(f"\n== {len(real)} synonymes changent de verdict (hors `tous`)")
    print(pd.crosstab(real["avant"], real["apres"]).to_string())
    # Un terme sans ponctuation est cherché à l'identique : son verdict ne doit pas
    # bouger, sauf s'il partage son identifiant avec une forme ponctuée.
    print(f"dont sans ponctuation : {int((~real['ponctuation']).sum())}")

    if args.out:
        cols = ["source", "code", "libelle", "avant", "apres"]
        real[cols].to_csv(args.out, index=False)
        print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
