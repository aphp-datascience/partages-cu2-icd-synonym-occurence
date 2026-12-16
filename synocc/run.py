"""Enchaîne les quatre étapes : thésaurus, recherche, métriques, rapport.

    python -m synocc.run --notes notes.parquet --local mes_synonymes.csv --out out

Écrit dans `--out` : `thesaurus.parquet`, `matches/`, `metrics/` (dont
`rapport.html` et `synonymes_verdicts_partage.csv`). Se relance sans risque : une
recherche interrompue reprend où elle s'était arrêtée, et les métriques et le rapport
sont recalculés.
"""

import argparse
import subprocess
import sys
from pathlib import Path


def step(module: str, *args):
    print(f"\n== synocc.{module}", flush=True)
    command = [sys.executable, "-m", f"synocc.{module}", *map(str, args)]
    if subprocess.run(command, check=False).returncode:
        raise SystemExit(f"échec de synocc.{module}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--notes", required=True, help="parquet (fichier ou dossier) ou csv"
    )
    parser.add_argument(
        "--local", nargs="*", default=[], metavar="FICHIER", help="pool(s) local(aux)"
    )
    parser.add_argument(
        "--no-public", action="store_true", help="ne chercher que le pool local"
    )
    parser.add_argument("--out", default="out", help="dossier local des résultats")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--unit-col", default="rum_id", help="colonne de l'unité de codage"
    )
    parser.add_argument("--min-seen", type=int, default=10)
    parser.add_argument("--min-specificity", type=float, default=5.0)
    parser.add_argument("--min-count", type=int, default=10)
    parser.add_argument("--chunk-notes", type=int, default=150_000)
    args = parser.parse_args()

    out = Path(args.out)
    thesaurus = out / "thesaurus.parquet"
    step(
        "thesaurus",
        "--out", thesaurus,
        *(["--local", *args.local] if args.local else []),
        *(["--no-public"] if args.no_public else []),
    )  # fmt: skip
    step(
        "match",
        "--notes", args.notes,
        "--thesaurus", thesaurus,
        "--out", out / "matches",
        "--workers", args.workers,
        "--resume",
    )  # fmt: skip
    step(
        "metrics",
        "--notes", args.notes,
        "--matches", out / "matches",
        "--thesaurus", thesaurus,
        "--unit-col", args.unit_col,
        "--chunk-notes", args.chunk_notes,
        "--out", out / "metrics",
    )  # fmt: skip
    step(
        "report",
        "--metrics", out / "metrics",
        "--min-seen", args.min_seen,
        "--min-specificity", args.min_specificity,
        "--min-count", args.min_count,
    )  # fmt: skip


if __name__ == "__main__":
    main()
