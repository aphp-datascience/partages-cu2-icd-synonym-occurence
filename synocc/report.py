"""Étape 3 — donne un verdict à chaque synonyme et met le tout dans une page HTML.

    python -m synocc.report --metrics out/metrics

La question posée à chaque synonyme : le retrouve-t-on, dans les comptes rendus, sous
un RUM (l'unité de codage donnée en entrée) qui porte son code ? Le verdict de chacun
est écrit dans `synonymes_verdicts.parquet`, à côté des métriques ; la page
(`rapport.html`, un seul fichier sans ressource extérieure) en donne le décompte et
les lignes les plus parlantes. `synonymes_verdicts_partage.csv` donne les mêmes
verdicts sans aucun compte, pour être partagé.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from synocc.storage import Folder, is_remote
from synocc.thesaurus import ALL, source_order

SHARED = "synonymes_verdicts_partage.csv"
N_CODES = 300  # codes les plus fréquents gardés par source

# verdict -> (colonne de tri, nombre de lignes embarquées dans la page par source)
VERDICTS = {
    "confirme": ("n_rum_retrouve_exact", 500),
    "confirme_categorie": ("n_rum_retrouve_categorie", 500),
    "trop_generique": ("n_rum_tous_codes", 500),
    "suspect": ("n_rum_tous_codes", 1500),
    "vu_hors_code": ("n_rum_tous_codes", 300),
    "jamais_vu": ("n_rum_code", 500),
    "non_evaluable": ("n_rum_code", 0),
}


def classify(detail: pd.DataFrame, min_seen: int, min_specificity: float):
    """Le verdict de chaque synonyme, dans l'ordre où les cas sont examinés.

    `specificite` : parmi les RUM où le terme apparaît, part (en %) de ceux qui
    portent un code de sa catégorie. Un terme retrouvé sous son code mais présent
    partout (« douleur ») n'est pas une confirmation.
    """
    seen = detail["n_rum_tous_codes"]
    in_cat = detail["n_rum_retrouve_categorie"]
    specificity = (100 * in_cat / seen.where(seen > 0)).round(2)
    verdict = np.select(
        [
            (in_cat > 0) & (specificity < min_specificity),
            detail["n_rum_retrouve_exact"] > 0,
            in_cat > 0,
            # vu souvent, jamais sous son code ni sa catégorie
            seen >= min_seen,
            seen > 0,
            detail["n_rum_categorie"] > 0,
        ],
        [
            "trop_generique",
            "confirme",
            "confirme_categorie",
            "suspect",
            "vu_hors_code",
            "jamais_vu",
        ],
        default="non_evaluable",  # ni le code ni sa catégorie dans le corpus
    )
    return detail.assign(specificite=specificity, verdict=verdict)


def with_sources(verdicts: pd.DataFrame) -> pd.DataFrame:
    """Ajoute `sources` : les listes qui portent ce terme pour ce code."""
    real = verdicts[verdicts["source"] != ALL]
    rank = real["source"].map(source_order(real["source"].unique()).index)
    real = real.assign(rank=rank).sort_values("rank")
    sources = real.groupby(["code", "term_id"])["source"].agg(", ".join)
    return verdicts.merge(sources.rename("sources"), on=["code", "term_id"], how="left")


def verdict_rows(verdicts: pd.DataFrame) -> dict:
    """Par source, les lignes les plus parlantes de chaque verdict, en tableaux
    compacts : la liste entière ne tient pas dans une page."""
    cols = ["code", "libelle", "n_rum_code", "n_rum_retrouve_exact"]
    cols += ["n_rum_retrouve_categorie", "n_rum_tous_codes", "specificite", "sources"]
    names = list(VERDICTS)
    rows = {}
    for source, df in verdicts.groupby("source"):
        rows[source] = []
        for verdict, (by, limit) in VERDICTS.items():
            top = df[df["verdict"] == verdict].nlargest(limit, by)[cols]
            top = json.loads(top.to_json(orient="values"))
            rows[source] += [[names.index(verdict)] + row for row in top]
    return rows


def _records(df: pd.DataFrame) -> list:
    return json.loads(df.to_json(orient="records", double_precision=2))


def note_types(by_type: pd.DataFrame, by_doc: pd.DataFrame, min_count: int):
    """Une ligne par (source, niveau, type) : la vue « dans le RUM » et la vue « dans
    ce document » côte à côte."""
    keys = ["source", "niveau", "note_type"]
    pct = ["pct_retrouvees", "pct_retrouvees_couvertes"]
    in_rum = by_type[keys + ["n_rum", "n_paires", "n_couvertes"] + pct]
    in_doc = by_doc[keys + ["n_documents"] + pct]
    df = in_rum.merge(in_doc, on=keys, suffixes=("_rum", "_doc"))
    kept = df[df["n_rum"] >= min_count]
    return kept, df["note_type"].nunique() - kept["note_type"].nunique()


def code_table(detail: pd.DataFrame, min_count: int) -> pd.DataFrame:
    """Les codes les plus portés, avec leur synonyme le plus souvent retrouvé."""
    detail = detail[detail["n_rum_code"] >= min_count]
    best = detail.sort_values("n_rum_retrouve_exact", ascending=False)
    codes = best.groupby(["source", "code"], sort=False).agg(
        n_rum=("n_rum_code", "first"),
        n_synonymes=("term_id", "size"),
        n_synonymes_vus=("n_rum_retrouve_exact", lambda n: int((n > 0).sum())),
        meilleur=("libelle", "first"),
        n_meilleur=("n_rum_retrouve_exact", "first"),
    )
    codes = codes.reset_index().sort_values("n_rum", ascending=False)
    codes = codes.groupby("source").head(N_CODES).copy()
    codes["pct_meilleur"] = 100 * codes["n_meilleur"] / codes["n_rum"]
    codes.loc[codes["n_meilleur"] == 0, "meilleur"] = ""
    return codes


def own_confirmed(verdicts: pd.DataFrame) -> dict:
    """Par source, les synonymes confirmés qu'aucune autre source ne porte pour ce
    code : ce que la liste apporte à elle seule."""
    real = verdicts[verdicts["source"] != ALL]
    own = real[(real["verdict"] == "confirme") & (real["sources"] == real["source"])]
    return {s: int(n) for s, n in own.groupby("source").size().items()}


def shared_verdicts(verdicts: pd.DataFrame) -> pd.DataFrame:
    """Les verdicts sans aucun compte : ce qui peut sortir de l'établissement."""
    cols = ["source", "code", "libelle", "verdict", "sources"]
    return verdicts.loc[verdicts["source"] != ALL, cols]


def build(metrics: Folder, min_count: int, min_seen: int, min_specificity: float):
    """La page, et la table des verdicts (une ligne par synonyme et par source)."""
    detail = metrics.read_parquet("synonymes_detail.parquet")
    verdicts = with_sources(classify(detail, min_seen, min_specificity))
    counts = verdicts.groupby(["source", "verdict"]).size().rename("n").reset_index()
    types, n_hidden = note_types(
        metrics.read_csv("rappel_par_type_de_document.csv"),
        metrics.read_csv("rappel_par_document.csv"),
        min_count,
    )
    data = {
        "sources": source_order(verdicts["source"].unique()),
        "propres": own_confirmed(verdicts),
        "verdicts": list(VERDICTS),
        "min_count": min_count,
        "min_seen": min_seen,
        "min_specificity": min_specificity,
        "n_types_caches": int(n_hidden),
        "decompte": _records(counts),
        "lignes": verdict_rows(verdicts),
        "rum": _records(metrics.read_csv("rappel_par_rum.csv")),
        "types": _records(types),
        "codes": _records(code_table(verdicts, min_count)),
    }
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    return TEMPLATE.replace("/*DATA*/", payload), verdicts


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--metrics", required=True, help="dossier écrit par l'étape 2")
    parser.add_argument("--out", help="défaut : <metrics>/rapport.html")
    parser.add_argument(
        "--min-seen",
        type=int,
        default=10,
        help="nombre de RUM à partir duquel un terme jamais vu sous son code est suspect",
    )
    parser.add_argument(
        "--min-specificity",
        type=float,
        default=5.0,
        help="en dessous de ce %% de RUM portant sa catégorie, un terme est trop générique",
    )
    parser.add_argument(
        "--min-count",
        type=int,
        default=10,
        help="en dessous de ce nombre de RUM, un compte est masqué dans la page",
    )
    args = parser.parse_args()
    if not args.out and is_remote(args.metrics):
        parser.error("métriques sur HDFS : donner --out, le fichier local de la page")
    metrics = Folder(args.metrics)
    out = Path(args.out) if args.out else Path(args.metrics) / "rapport.html"
    page, verdicts = build(metrics, args.min_count, args.min_seen, args.min_specificity)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    metrics.write_parquet(verdicts, "synonymes_verdicts.parquet")
    metrics.write_csv(shared_verdicts(verdicts), SHARED)
    table = verdicts.groupby(["verdict", "source"]).size().unstack(fill_value=0)
    sources = source_order(verdicts["source"].unique())
    print(table.reindex(index=list(VERDICTS), columns=sources, fill_value=0))
    print(f"\nrapport -> {out}")
    print(f"verdicts -> {args.metrics}/synonymes_verdicts.parquet")
    print(f"verdicts sans comptes, à partager -> {args.metrics}/{SHARED}")


TEMPLATE = r"""<!doctype html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Fiabilité des synonymes CIM-10</title>
<style>
:root {
  --bg: #f7f7f5; --panel: #ffffff; --ink: #1c1d1f; --muted: #6b6f76;
  --line: #e3e3df; --accent: #1f6f8b; --bar: #cfe3ea; --warn: #9a5b00;
  --v0: #2e8b57; --v1: #86c5a0; --v2: #d9903a; --v3: #c8443c;
  --v4: #7d8fa8; --v5: #b5b8bd; --v6: #dcdcd8;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #16181b; --panel: #1f2226; --ink: #e8e8e6; --muted: #9a9fa6;
    --line: #2f3338; --accent: #6fc0da; --bar: #264852; --warn: #e0a84a;
    --v0: #3fa56d; --v1: #2f6b4c; --v2: #d9903a; --v3: #d65a52;
    --v4: #6f83a0; --v5: #5b6068; --v6: #33373d;
  }
}
* { box-sizing: border-box; }
body {
  margin: 0; background: var(--bg); color: var(--ink);
  font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif;
}
main { max-width: 1100px; margin: 0 auto; padding: 24px 16px 64px; }
h1 { font-size: 24px; margin: 0 0 4px; }
h2 { font-size: 18px; margin: 40px 0 4px; }
h2.part { font-size: 13px; text-transform: uppercase; letter-spacing: .06em; color: var(--muted);
  margin-top: 56px; padding-top: 16px; border-top: 1px solid var(--line); }
p { margin: 4px 0 12px; }
.muted { color: var(--muted); }
.controls {
  display: flex; flex-wrap: wrap; gap: 16px; align-items: center; padding: 10px 0; margin: 4px 0;
}
.controls.sticky { position: sticky; top: 0; z-index: 2; background: var(--bg);
  border-bottom: 1px solid var(--line); margin: 12px 0 16px; }
.controls label { font-size: 13px; color: var(--muted); display: flex; gap: 6px; align-items: center; }
select, input[type=search] {
  font: inherit; color: var(--ink); background: var(--panel);
  border: 1px solid var(--line); border-radius: 6px; padding: 4px 8px;
}
.stack { display: flex; height: 26px; border-radius: 6px; overflow: hidden; border: 1px solid var(--line); }
.stack i { display: block; min-width: 1px; }
.legend { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 8px 16px; margin: 14px 0 0; }
.legend div { display: grid; grid-template-columns: 14px 1fr; gap: 2px 8px; align-items: baseline;
  background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 8px 12px; cursor: pointer; }
.dot { width: 10px; height: 10px; border-radius: 2px; display: inline-block; }
.legend b { font-variant-numeric: tabular-nums; }
.legend span { grid-column: 2; font-size: 13px; color: var(--muted); }
.tag { white-space: nowrap; text-align: left; }
.tag .dot { margin-right: 6px; }
.wrap { overflow-x: auto; background: var(--panel); border: 1px solid var(--line); border-radius: 8px; }
table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }
th, td { padding: 6px 10px; text-align: right; border-bottom: 1px solid var(--line); white-space: nowrap; }
th:first-child, td:first-child, td.text, th.text { text-align: left; }
td.text { white-space: normal; min-width: 220px; }
th { font-size: 12px; font-weight: 600; color: var(--muted); cursor: pointer; user-select: none; }
th.sorted { color: var(--accent); }
tr:last-child td { border-bottom: 0; }
tr.current td { font-weight: 600; }
.bar { position: relative; min-width: 110px; }
.bar i { position: absolute; left: 0; top: 4px; bottom: 4px; background: var(--bar); border-radius: 3px; }
.bar em { position: relative; font-style: normal; }
.more { margin: 8px 0; font-size: 13px; color: var(--muted); }
button {
  font: inherit; font-size: 13px; color: var(--accent); background: none;
  border: 1px solid var(--line); border-radius: 6px; padding: 3px 10px; cursor: pointer;
}
.note { color: var(--warn); font-size: 13px; }
</style>
</head>
<body>
<main>
<h1>Fiabilité des synonymes CIM-10</h1>
<p class="muted">Chaque synonyme est-il employé, dans les comptes rendus, sous un RUM qui porte
son code ? Recherche lexicale exacte, à la casse et aux accents près : ni négation, ni flexion.</p>

<div class="controls sticky">
  <label>Source <select id="source"></select></label>
</div>

<h2>Verdict par synonyme</h2>
<p class="muted" id="rules"></p>
<div class="stack" id="stack"></div>
<div class="legend" id="legend"></div>

<h2>Par source</h2>
<p class="muted">Part de chaque verdict parmi les synonymes évaluables de la source, c'est-à-dire
ceux dont le code ou la catégorie est porté par au moins un RUM du corpus. La dernière colonne
compte les synonymes confirmés qu'aucune autre source ne porte pour ce code.</p>
<div class="wrap"><table id="t-decompte"></table></div>

<h2>Parcourir les synonymes</h2>
<p class="muted">« Spécificité » : parmi les RUM où le terme apparaît, part de ceux qui portent
un code de sa catégorie. Cliquer sur un en-tête pour trier.</p>
<div class="controls">
  <label>Verdict <select id="verdict"></select></label>
  <label>Filtrer <input type="search" id="q-lignes" placeholder="code ou terme"></label>
</div>
<div class="wrap"><table id="t-lignes"></table></div>
<div class="more" id="m-lignes"></div>

<h2>Codes les plus fréquents</h2>
<p class="muted">Niveau exact. « Meilleur synonyme » : celui vu dans le plus de RUM portant
le code. Un code fréquent dont aucun synonyme n'est vu est un trou de la liste.</p>
<div class="controls">
  <label><input type="checkbox" id="never"> seulement les codes jamais retrouvés</label>
  <label>Filtrer <input type="search" id="q-codes" placeholder="code ou terme"></label>
</div>
<div class="wrap"><table id="t-codes"></table></div>
<div class="more" id="m-codes"></div>

<h2 class="part">Contexte — la question inverse</h2>
<p class="muted">Pour un code porté par un RUM, retrouve-t-on un de ses synonymes dans les
documents du RUM ? Une paire (RUM, code) est « retrouvée » dès qu'un synonyme du code apparaît.
La dernière colonne compte les paires qu'aucune autre source ne retrouve.</p>
<div class="controls">
  <label>Niveau <select id="niveau">
    <option value="exact">code exact</option>
    <option value="categorie">catégorie (3 caractères)</option>
  </select></label>
  <label>Dénominateur <select id="denom">
    <option value="toutes">toutes les paires</option>
    <option value="couvertes">paires couvertes par la source</option>
  </select></label>
</div>
<div class="wrap"><table id="t-sources"></table></div>

<h2>Par type de document</h2>
<p class="muted">« Dans le RUM » : retrouvé dans au moins un document de ce type, parmi les
RUM qui en ont un. « Par document » : retrouvé dans ce document précis.</p>
<div class="wrap"><table id="t-types"></table></div>
<div class="more" id="m-types"></div>

<p class="note" id="foot"></p>
</main>

<script>
const D = /*DATA*/;
const $ = id => document.getElementById(id);
const nf = new Intl.NumberFormat("fr-FR");
const int = v => v == null ? "" : nf.format(v);
const pct = v => v == null ? "–" : v.toFixed(1).replace(".", ",") + " %";
const small = v => v > 0 && v < D.min_count ? "< " + D.min_count : int(v);
const esc = s => String(s ?? "").replace(/[&<>]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));
const bar = v => v == null ? "–" :
  `<i style="width:${Math.max(0, Math.min(100, v))}%"></i><em>${pct(v)}</em>`;
const sorts = {}, limits = {};

const LABELS = {
  confirme: ["Confirmé", "vu dans un RUM portant son code"],
  confirme_categorie: ["Confirmé à la catégorie", "vu seulement sous un code voisin (mêmes 3 caractères)"],
  trop_generique: ["Trop générique", `vu sous son code, mais moins de ${D.min_specificity} % des RUM où il apparaît portent sa catégorie`],
  suspect: ["Suspect", `vu dans au moins ${D.min_seen} RUM, jamais sous son code ni sa catégorie`],
  vu_hors_code: ["Vu ailleurs, rarement", `vu dans moins de ${D.min_seen} RUM, aucun ne portant sa catégorie : indéterminé`],
  jamais_vu: ["Jamais vu", "son code ou sa catégorie est dans le corpus, le terme nulle part : indéterminé"],
  non_evaluable: ["Non évaluable", "ni son code ni sa catégorie n'est porté par un RUM du corpus"],
};
const dot = i => `<i class="dot" style="background:var(--v${i})"></i>`;

// cols : {key, label, fmt, cls} ; le tri par défaut est celui des lignes reçues.
function table(id, cols, rows, opts = {}) {
  const s = sorts[id];
  if (s) rows = [...rows].sort((a, b) => {
    const x = a[s.key], y = b[s.key];
    const c = typeof x === "string" ? String(x).localeCompare(String(y)) : (x ?? -1) - (y ?? -1);
    return s.desc ? -c : c;
  });
  const limit = limits[id] ?? opts.limit ?? rows.length;
  const head = cols.map(c => `<th class="${c.cls && c.cls !== "bar" ? "text" : ""} ${s && s.key === c.key ? "sorted" : ""}"
    data-key="${c.key}">${c.label}${s && s.key === c.key ? (s.desc ? " ↓" : " ↑") : ""}</th>`).join("");
  const body = rows.slice(0, limit).map(r => `<tr class="${opts.current && opts.current(r) ? "current" : ""}">` +
    cols.map(c => `<td class="${c.cls || ""}">${(c.fmt || esc)(r[c.key], r)}</td>`).join("") + "</tr>").join("");
  $(id).innerHTML = `<thead><tr>${head}</tr></thead><tbody>${body}</tbody>`;
  $(id).querySelectorAll("th").forEach(th => th.onclick = () => {
    const key = th.dataset.key;
    sorts[id] = {key, desc: !(s && s.key === key && s.desc)};
    render();
  });
  const more = $(id.replace("t-", "m-"));
  if (more) {
    more.innerHTML = (rows.length > limit
      ? `${int(limit)} lignes affichées sur ${int(rows.length)} <button>tout afficher</button> ` : "") + (opts.note || "");
    const b = more.querySelector("button");
    if (b) b.onclick = () => { limits[id] = Infinity; render(); };
  }
}

function render() {
  const source = $("source").value, niveau = $("niveau").value;
  const covered = $("denom").value === "couvertes";
  const P = covered ? "pct_retrouvees_couvertes" : "pct_retrouvees";
  const order = s => D.sources.indexOf(s);
  const count = (s, v) => (D.decompte.find(r => r.source === s && r.verdict === v) || {n: 0}).n;
  const total = s => D.verdicts.reduce((n, v) => n + count(s, v), 0);

  // Le verdict de la source choisie
  // Les parts sont rapportées aux synonymes évaluables : les autres ne disent rien.
  const judged = D.verdicts.filter(v => v !== "non_evaluable");
  const evaluable = s => total(s) - count(s, "non_evaluable");
  const n = evaluable(source) || 1;
  const part = v => v === "non_evaluable" ? "hors décompte" : pct(100 * count(source, v) / n);
  $("stack").innerHTML = judged.map(v => [v, D.verdicts.indexOf(v)]).map(([v, i]) =>
    `<i style="width:${100 * count(source, v) / n}%;background:var(--v${i})" title="${LABELS[v][0]}"></i>`).join("");
  $("legend").innerHTML = D.verdicts.map((v, i) =>
    `<div data-v="${v}">${dot(i)}<b>${LABELS[v][0]} — ${int(count(source, v))}
     (${part(v)})</b><span>${esc(LABELS[v][1])}</span></div>`).join("");
  $("legend").querySelectorAll("div").forEach(d => d.onclick = () => {
    $("verdict").value = d.dataset.v; limits["t-lignes"] = undefined; render();
    $("t-lignes").scrollIntoView({block: "center"});
  });

  // Toutes les sources côte à côte, en part de la liste
  const share = D.sources.filter(s => total(s)).map(s => {
    const row = {source: s, n: total(s), evaluables: evaluable(s), propres: D.propres[s]};
    judged.forEach(v => row[v] = 100 * count(s, v) / (evaluable(s) || 1));
    return row;
  });
  table("t-decompte", [
    {key: "source", label: "Source", cls: "text"},
    {key: "n", label: "Synonymes", fmt: int},
    {key: "evaluables", label: "Évaluables", fmt: int},
    ...judged.map(v => ({key: v, label: dot(D.verdicts.indexOf(v)) + " " + LABELS[v][0], fmt: pct})),
    {key: "propres", label: "Confirmés, absents des autres sources", fmt: int},
  ], share, {current: r => r.source === source});

  // Les synonymes, verdict par verdict
  const verdict = $("verdict").value, q = $("q-lignes").value.trim().toLowerCase();
  const lignes = (D.lignes[source] || []).filter(r => (verdict === "" || D.verdicts[r[0]] === verdict)
      && (!q || (r[1] + " " + r[2]).toLowerCase().includes(q)))
    .map(r => ({verdict: r[0], code: r[1], libelle: r[2], n_code: r[3], n_exact: r[4],
                n_cat: r[5], n_tous: r[6], specificite: r[7], sources: r[8]}));
  const embarquees = (D.lignes[source] || []).filter(r => D.verdicts[r[0]] === verdict).length;
  table("t-lignes", [
    {key: "libelle", label: "Synonyme", cls: "text"},
    {key: "code", label: "Code", cls: "tag"},
    {key: "sources", label: "Sources", cls: "tag"},
    {key: "verdict", label: "Verdict", cls: "tag", fmt: i => dot(i) + LABELS[D.verdicts[i]][0]},
    {key: "n_code", label: "RUM du code", fmt: small},
    {key: "n_exact", label: "dont terme vu", fmt: small},
    {key: "n_cat", label: "vu sous la catégorie", fmt: small},
    {key: "n_tous", label: "vu tous codes", fmt: small},
    {key: "specificite", label: "Spécificité", fmt: bar, cls: "bar"},
  ], lignes, {limit: 50, note: verdict && count(source, verdict) > embarquees
      ? `La page embarque les ${int(embarquees)} premières lignes de ce verdict sur ${int(count(source, verdict))} ;
         la liste entière est dans synonymes_verdicts.parquet.` : ""});

  const match = (q, r) => !q || (r.code + " " + (r.meilleur || "")).toLowerCase().includes(q);
  const qc = $("q-codes").value.trim().toLowerCase();
  table("t-codes", [
    {key: "code", label: "Code", cls: "text"},
    {key: "n_rum", label: "RUM", fmt: int},
    {key: "n_synonymes", label: "Synonymes", fmt: int},
    {key: "n_synonymes_vus", label: "dont vus", fmt: int},
    {key: "meilleur", label: "Meilleur synonyme", cls: "text"},
    {key: "n_meilleur", label: "RUM", fmt: small},
    {key: "pct_meilleur", label: "% des RUM du code", fmt: bar, cls: "bar"},
  ], D.codes.filter(r => r.source === source && (!$("never").checked || !r.n_meilleur) && match(qc, r)),
  {limit: 50});

  // Contexte : le rappel côté RUM
  const rum = D.rum.filter(r => r.niveau === niveau)
    .map(r => ({...r, couverture: 100 * r.n_couvertes / r.n_paires}))
    .sort((a, b) => order(a.source) - order(b.source));
  table("t-sources", [
    {key: "source", label: "Source", cls: "text"},
    {key: "n_paires", label: "Paires (RUM, code)", fmt: small},
    {key: "couverture", label: "Couvertes par la source", fmt: bar, cls: "bar"},
    {key: "n_retrouvees", label: "Retrouvées", fmt: small},
    {key: P, label: covered ? "% des couvertes" : "% de toutes", fmt: bar, cls: "bar"},
    {key: "n_retrouvees_seule", label: "Retrouvées par cette seule source",
     fmt: (v, r) => r.source === "tous" || v == null ? "–" : small(v)},
  ], rum, {current: r => r.source === source});

  const types = D.types.filter(r => r.source === source && r.niveau === niveau)
    .sort((a, b) => b.n_rum - a.n_rum);
  table("t-types", [
    {key: "note_type", label: "Type de document", cls: "text"},
    {key: "n_rum", label: "RUM", fmt: int},
    {key: "n_documents", label: "Documents", fmt: int},
    {key: P + "_rum", label: "Retrouvées dans le RUM", fmt: bar, cls: "bar"},
    {key: P + "_doc", label: "Retrouvées par document", fmt: bar, cls: "bar"},
  ], types, {limit: 25});
}

$("source").innerHTML = D.sources.map(s => `<option>${s}</option>`).join("");
$("verdict").innerHTML = `<option value="">tous les verdicts</option>` +
  D.verdicts.filter(v => v !== "non_evaluable").map(v => `<option value="${v}">${LABELS[v][0]}</option>`).join("");
$("verdict").value = "suspect";
["source", "niveau", "denom", "never", "verdict"].forEach(id => $(id).onchange = () => {
  limits["t-lignes"] = undefined; render();
});
["q-codes", "q-lignes"].forEach(id => $(id).oninput = render);
$("rules").textContent = `Seuils de ce rapport : « suspect » à partir de ${D.min_seen} RUM, ` +
  `« trop générique » sous ${D.min_specificity} % de spécificité. Cliquer sur un verdict pour voir ses synonymes.`;
$("foot").textContent = `Comptes inférieurs à ${D.min_count} masqués` +
  (D.n_types_caches ? `, ${D.n_types_caches} types de document de moins de ${D.min_count} RUM écartés` : "") +
  `. Chiffres réels : relire avant toute sortie de l'établissement.`;
render();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
