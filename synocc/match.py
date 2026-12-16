"""Étape 1 — cherche les termes du thésaurus dans les comptes rendus avec edsnlp.

    python -m synocc.match --notes notes.parquet --thesaurus out/thesaurus.parquet \
        --out out/matches

Écrit un parquet `note_id`, `term_ids` (les termes trouvés dans la note). Aucun
extrait de texte n'est écrit : seuls des identifiants de termes sortent d'ici.
L'empreinte du thésaurus est écrite à côté (`_thesaurus.sha256`).
"""

import argparse
import multiprocessing
import re

import edsnlp
import edsnlp.pipes as eds
import pandas as pd
import pyarrow as pa

from synocc import thesaurus as th
from synocc.storage import Folder, is_remote, notes_dataset

SPAN_GROUP = "synonymes"
SCHEMA = pa.schema([("note_id", pa.string()), ("term_ids", pa.list_(pa.int32()))])

# Construit une fois dans le processus parent, puis hérité par `fork`. Le pipeline
# ne doit pas être sérialisé vers les workers : l'`EDSPhraseMatcher` y perd ses
# réglages (`ignore_space_tokens`), et les résultats changent avec `--workers`.
_NLP = None


# Ponctuation des libellés d'index (« malnutrition, severe »), jamais écrite ainsi
# dans un compte rendu. Le trait d'union et la barre oblique sont gardés.
PUNCTUATION = re.compile(r"[,;:()\[\]\"«»]")


def strip_punctuation(term: str) -> str:
    return " ".join(PUNCTUATION.sub(" ", term).split())


def build_pipeline(
    thesaurus: pd.DataFrame, pollution: bool = False, strip_punct: bool = False
):
    """`eds.normalizer` + `eds.terminology` sur l'attribut NORM.

    NORM efface la casse, les accents, les variantes d'apostrophes et de
    guillemets, des deux côtés (termes et texte). Les sauts de ligne sont ignorés :
    un terme coupé par un retour à la ligne est retrouvé. Les termes sont posés
    dans un groupe de spans et non dans `doc.ents`, qui interdit les chevauchements
    et ferait perdre « calcul vésicule » à l'intérieur de « calcul vésicule
    biliaire ».

    Le retrait de la « pollution » est coupé par défaut : il soustrait à la
    recherche des passages entiers (plus de la moitié d'une note sur des comptes
    rendus synthétiques), et un terme non retrouvé ne se distingue alors plus d'un
    terme masqué.

    Avec `strip_punct`, chaque terme est aussi cherché sans sa ponctuation, sous le
    même identifiant : les résultats contiennent ceux de la recherche sans l'option.
    """
    terms = thesaurus.drop_duplicates("term_id")
    terms = {str(i): [t] for i, t in zip(terms["term_id"], terms["libelle"])}
    if strip_punct:
        for forms in terms.values():
            stripped = strip_punctuation(forms[0])
            if stripped and stripped != forms[0]:
                forms.append(stripped)
    nlp = edsnlp.blank("eds")
    nlp.add_pipe(eds.normalizer(pollution=pollution))
    nlp.add_pipe(
        eds.terminology(
            label="synonyme",
            terms=terms,
            attr="NORM",
            ignore_excluded=True,
            ignore_space_tokens=True,
            span_setter={SPAN_GROUP: True},
        )
    )
    return nlp


def find_terms(nlp, text) -> list:
    doc = nlp(text or "")
    return sorted({int(span.kb_id_) for span in doc.spans[SPAN_GROUP]})


def _process(task):
    index, note_ids, texts = task
    return index, note_ids, [find_terms(_NLP, text) for text in texts]


def _tasks(notes, batch_size: int, done: set):
    """Les tranches de notes à traiter ; celles déjà écrites sont sautées."""
    dataset = notes_dataset(notes)
    batches = dataset.to_batches(
        columns=["note_id", "note_text"], batch_size=batch_size
    )
    for index, batch in enumerate(batches):
        if _part(index) in done:
            continue
        note_ids = [str(i) for i in batch.column("note_id").to_pylist()]
        yield index, note_ids, batch.column("note_text").to_pylist()


def _part(index: int) -> str:
    return f"part-{index:06d}.parquet"


def _write(out: Folder, index: int, note_ids, term_ids):
    table = pa.Table.from_pydict({"note_id": note_ids, "term_ids": term_ids}, SCHEMA)
    out.write_parquet(table, _part(index))


def _open(path, resume: bool, fingerprint: str) -> tuple:
    """Le dossier de sortie et les tranches qu'il contient déjà."""
    out = Folder(path)
    done = {name for name in out.names() if name.startswith("part-")}
    if done and not resume:
        raise SystemExit(f"{path} n'est pas vide : le vider, ou passer --resume")
    previous = out.read_text(th.FINGERPRINT_FILE)
    if done and previous is not None and previous.strip() != fingerprint:
        raise SystemExit(
            f"{path} a été commencé avec un autre thésaurus : le vider avant de relancer"
        )
    out.mkdir()
    out.write_text(fingerprint, th.FINGERPRINT_FILE)
    return out, done


def main():
    global _NLP
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--notes", required=True, help="dossier parquet des notes")
    parser.add_argument("--out", required=True, help="dossier de sortie, local ou HDFS")
    parser.add_argument(
        "--thesaurus",
        help="écrit par synocc.thesaurus ; défaut : le seul pool public",
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="reprend un calcul interrompu (mêmes notes, même --batch-size)",
    )
    parser.add_argument(
        "--pollution",
        action="store_true",
        help="active le retrait de pollution d'edsnlp (les passages retirés ne sont "
        "plus cherchés)",
    )
    parser.add_argument(
        "--strip-punctuation",
        action="store_true",
        help="cherche aussi chaque terme sans sa ponctuation (« malnutrition, severe » "
        "trouvé dans « malnutrition sévère »)",
    )
    args = parser.parse_args()

    thesaurus = th.load(args.thesaurus)
    fingerprint = th.fingerprint(thesaurus)
    # HDFS démarre une machine Java dans ce processus : sur HDFS, le dossier n'est
    # ouvert qu'une fois les workers créés, pour qu'ils n'en héritent pas par `fork`.
    early = not is_remote(args.out) or args.workers <= 1
    if early:
        out, done = _open(args.out, args.resume, fingerprint)

    _NLP = build_pipeline(
        thesaurus,
        pollution=args.pollution,
        strip_punct=args.strip_punctuation,
    )
    n_notes = 0
    if args.workers > 1:
        with multiprocessing.get_context("fork").Pool(args.workers) as pool:
            if not early:
                out, done = _open(args.out, args.resume, fingerprint)
            tasks = _tasks(args.notes, args.batch_size, done)
            for index, note_ids, term_ids in pool.imap_unordered(_process, tasks):
                _write(out, index, note_ids, term_ids)
                n_notes += len(note_ids)
                print(f"\r{n_notes} notes", end="", flush=True)
    else:
        tasks = _tasks(args.notes, args.batch_size, done)
        for index, note_ids, term_ids in map(_process, tasks):
            _write(out, index, note_ids, term_ids)
            n_notes += len(note_ids)
            print(f"\r{n_notes} notes", end="", flush=True)
    print(f"\n{n_notes} notes traitées -> {args.out}")


if __name__ == "__main__":
    main()
