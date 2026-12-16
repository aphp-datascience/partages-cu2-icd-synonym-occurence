# PARTAGES-CU2: ICD-10 synonyms in real clinical reports

Lists of ICD-10 synonyms are used to search, code and check clinical documents. This tool tells,
for **each synonym of a list**, whether it is actually written in the clinical reports of hospital
stays coded with its code. It runs inside the hospital, on its own reports, and produces a
**verdict per synonym** that can be shared without any patient data.

It tests two pools of synonyms:

- **the public pool**, shipped in this repository (five sources, 647 000 synonyms, 577 000
  distinct terms),
- **your local pool**, a file of synonyms used in your hospital (optional).

It was developed in the PARTAGES project (use case 2, coding assistance for medical information
departments, DIM) and first run on ten years of reports from the AP-HP.

## How it works

1. **Thesaurus.** The public and local pools are merged. A term is searched once, even when
   several sources or codes carry it.
2. **Search.** Every term is searched in every report with [edsnlp](https://github.com/aphp/edsnlp).
   Case, accents, apostrophes and line breaks are ignored. Nothing else is: no inflection, no word
   order, no negation.
3. **Counts.** ICD-10 codes belong to a coding unit (a RUM or a stay), not to a document. For each
   synonym, the tool counts the units whose documents contain it, among those coded with its code,
   with a code of the same 3-character category, and with any code.
4. **Verdicts and report.** Each synonym gets a verdict, and a self-contained HTML page sums it up.

The tool never writes any text excerpt: only term identifiers leave step 2.

## Install

Linux, Python 3.10 to 3.12, [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/aphp-datascience/partages-cu2-icd-synonym-occurence.git
cd partages-cu2-icd-synonym-occurence
uv sync
```

Try it on the invented example in `examples/` (a few seconds, local pool only):

```bash
uv run python -m synocc.run --notes examples/notes_demo.csv \
    --local examples/synonymes_locaux.csv --no-public --unit-col sejour_id --out out/demo
```

Open `out/demo/metrics/rapport.html`.

## Inputs

### Your reports

One row per document, as a **parquet** file or folder.

| column | content |
|---|---|
| `note_id` | document identifier |
| `note_type` | document type (discharge summary, operative report…), as named in your hospital. Required, a constant if you have no types |
| `note_text` | document text |
| `codes` | ICD-10 codes of the coding unit the document belongs to (principal, related and associated diagnoses together), as a list or a string such as `K802\|I10`. The codes of a unit are the union of those of its documents |
| `rum_id` | identifier of that coding unit |

Codes may be written `K80.2` or `K802`.

**Why parquet.** A CSV file (comma-separated, UTF-8, quoted texts) is also read, but keep it for
small tests such as the example. On real volumes it is slow and fragile:

- the counting step reads only three columns of a parquet file, but has to read a whole CSV file
  again, texts included,
- texts contain line breaks, so a CSV file is parsed on a single core,
- one badly quoted text shifts the columns of every following row.

**Which coding unit?** The finest you have:

- **the RUM**, if each document can be linked to the RUM it belongs to,
- **the stay** otherwise: every document of the stay, with the codes of all its RUMs. Pass
  `--unit-col sejour_id` (or any column name).

For single-RUM stays both give the same result. For multi-RUM stays, the stay level is more
lenient: a document can match a code coded in another RUM of the same stay. Say which unit you
used when you share your results. In the report, "RUM" always means the unit you gave.

Without any unit column, each document is its own unit. This is rarely what you want, as a code
is seldom justified by a single document.

**Which documents?** Reports that describe the stay (discharge summaries, progress notes,
emergency reports) carry the coding much more than test reports (imaging, pathology, lab). Keep
them all: the report breaks results down by `note_type`.

A minimal export with [DuckDB](https://duckdb.org), which writes parquet directly (adapt the
table names). DuckDB can read a Postgres or MySQL warehouse with `ATTACH`, or CSV files:

```sql
COPY (
    select d.document_id as note_id, d.document_type as note_type, d.text as note_text,
           d.stay_id as sejour_id, c.codes
    from documents d
    join (select stay_id, string_agg(distinct icd10_code, '|') as codes
          from pmsi_diagnoses group by stay_id) c on c.stay_id = d.stay_id
) TO 'notes.parquet' (FORMAT parquet);
```

On Spark, `spark.sql(query).write.parquet("notes")` does the same and gives a folder.

### Your synonyms (optional)

A CSV file (UTF-8, `,` or `;`) or a parquet file with these columns:

| column | content |
|---|---|
| `code` | ICD-10 code |
| `libelle` | synonym |
| `source` | optional, `local` by default |

The `source` column lets one file hold several lists, which are then reported separately. The
public source names (`hector`, `thesam`, `aac`, `mistral`, `cepidc`) and `tous` are reserved.
Several files can be given. Terms with fewer than 3 letters or digits are dropped.

## Run

```bash
uv run python -m synocc.run --notes /path/to/notes.parquet \
    --local my_synonyms.csv --unit-col sejour_id --workers 8 --out out
```

| option | |
|---|---|
| `--local` | local pool(s). Without it, only the public pool is tested |
| `--no-public` | test the local pool alone |
| `--unit-col` | column of the coding unit (`rum_id` by default) |
| `--workers` | parallel search processes. Loading the public pool takes a few minutes, once for all processes |
| `--chunk-notes` | counts are made by slices of units (150 000 documents by default). Lower it if memory runs out |
| `--min-seen`, `--min-specificity`, `--min-count` | thresholds of the verdicts and of the report, see below |

The search is the long part. It can be interrupted and restarted with the same command: it resumes
where it stopped. It refuses to resume with a different thesaurus: after changing a pool, empty
`out/matches` first.

### Outputs

Everything goes to `--out`:

| file | content | share? |
|---|---|---|
| `metrics/synonymes_verdicts_partage.csv` | one row per (source, code, synonym): verdict and sources carrying it, **no counts** | yes |
| `metrics/rapport.html` | the report. Counts of units below 10 are masked (`--min-count`) | after review |
| `metrics/rappel_par_*.csv`, `metrics/synonymes_resume.csv` | aggregated counts | after review |
| `metrics/synonymes_detail.parquet`, `metrics/synonymes_verdicts.parquet` | counts per synonym, sometimes very small | no |
| `matches/` | term identifiers found in each document | no |
| `thesaurus.parquet` | the merged pools that were searched | if your local pool can be shared |

Check your own rules before anything leaves the hospital.

## Verdicts

Cases are examined in this order.

| verdict | meaning |
|---|---|
| `trop_generique` | seen under its category, but fewer than 5 % of the units where it appears carry that category |
| `confirme` | seen in at least one unit coded with its code |
| `confirme_categorie` | seen only under another code of the same category |
| `suspect` | seen in at least 10 units, never under its code or category |
| `vu_hors_code` | seen in fewer than 10 units, none carrying its category: undetermined |
| `jamais_vu` | its code or category is in the corpus, the term is nowhere: undetermined |
| `non_evaluable` | neither its code nor its category is coded in the corpus |

The thresholds are set with `--min-seen` (10) and `--min-specificity` (5) in `synocc.run` or
`synocc.report`. They are not validated, so change them if your corpus is small.

How to read them:

- `jamais_vu` is not a rejection. Index labels such as "tension, arterielle, elevee" are almost
  never written as such. Most of the public pool is never seen, even over years of reports.
- `confirme` is a lexical occurrence, not an attestation: "pas d'HTA" counts.
- `suspect` mixes truncated terms, ambiguous acronyms and real mentions coded elsewhere (a drug
  linked to a poisoning code).
- `trop_generique` mixes empty words and real symptoms that are seldom coded ("fièvre", "toux").
  Do not remove a synonym of an R code on this verdict alone.

The report also shows what each source brings on its own:

- **confirmed synonyms absent from the other sources**, in the table by source,
- **(unit, code) pairs found by this source only**, in the section on the reverse question.

## The public pool

`data/public_synonyms.parquet` (`source`, `code`, `libelle`):

| source | content | synonyms | codes |
|---|---|---|---|
| `hector` | HECTOR terminology, without GRONES and Thesam | 156 243 | 40 127 |
| `thesam` | Thesam terminology | 19 845 | 5 521 |
| `aac` | the public *Aide au codage* website | 131 974 | 7 020 |
| `mistral` | formulations generated by a Mistral model | 319 391 | 15 976 |
| `cepidc` | real formulations from CépiDc | 19 905 | 5 523 |

`tous` is their union, plus your local pool.

## Step by step

`synocc.run` chains four modules, which can be run on their own:

```bash
uv run python -m synocc.thesaurus --local my_synonyms.csv --out out/thesaurus.parquet
uv run python -m synocc.match --notes notes.parquet --thesaurus out/thesaurus.parquet \
    --out out/matches --workers 8
uv run python -m synocc.metrics --notes notes.parquet --matches out/matches \
    --thesaurus out/thesaurus.parquet --unit-col sejour_id --out out/metrics
uv run python -m synocc.report --metrics out/metrics
```

Give `match` and `metrics` the same thesaurus. `metrics` checks it.

Other options:

- **Several periods.** Run each period on its own, then merge their counts in seconds. Periods must
  not share any unit.
  `uv run python -m synocc.metrics --merge out/2022/metrics out/2023/metrics --out out/all/metrics`
- **HDFS.** In the step-by-step modules, `--notes`, `--matches`, `--out` (of `match` and
  `metrics`) and `--metrics` accept `hdfs://server/path` (with
  `CLASSPATH=$(hadoop classpath --glob)`). The HTML page stays local: name it with
  `synocc.report --out`. `synocc.run` writes locally only.
- **`match --strip-punctuation`** also searches each term without `, ; : ( ) [ ] " « »`.
- **`match --pollution`** turns on edsnlp's pollution removal. It is off by default because it
  hides whole passages from the search.
- **`synocc.compare --before A --after B`** compares the verdicts of two runs on the same reports.

## Tests

```bash
uv run pytest
```

## License

Apache 2.0, see `LICENSE`.
