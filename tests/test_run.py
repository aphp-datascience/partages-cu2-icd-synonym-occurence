"""La démonstration de bout en bout, sur le seul pool local (le pool public prend
plusieurs minutes à charger)."""

import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("edsnlp")

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def test_demo_end_to_end(tmp_path):
    command = [
        sys.executable, "-m", "synocc.run",
        "--notes", EXAMPLES / "notes_demo.csv",
        "--local", EXAMPLES / "synonymes_locaux.csv",
        "--no-public",
        "--unit-col", "sejour_id",
        "--out", tmp_path,
    ]  # fmt: skip
    subprocess.run(list(map(str, command)), check=True)
    shared = pd.read_csv(tmp_path / "metrics" / "synonymes_verdicts_partage.csv")
    verdicts = dict(zip(shared["libelle"], shared["verdict"]))
    assert verdicts["lithiase vésiculaire"] == "confirme"
    assert verdicts["calcul de la vésicule"] == "confirme"
    assert verdicts["hta essentielle"] == "confirme"
    assert (tmp_path / "metrics" / "rapport.html").exists()
