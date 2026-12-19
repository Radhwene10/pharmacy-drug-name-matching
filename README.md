# Drug name matching: TF-IDF vs fuzzy matching

Given a messy drug name, as a pharmacy system might list it, find the matching product in a clean reference catalogue. This project builds two matchers, measures how often each one finds the right product, and looks at why they fail.

## Results

500 synthetic queries matched against a 5,000-name catalogue.

| Method | Top-1 accuracy | Recall@5 | Failures (top-1) | Time per query |
|---|---|---|---|---|
| A. TF-IDF char n-grams + cosine | **95.0%** | **99.8%** | 25 / 500 | 0.17 ms |
| B. rapidfuzz `token_sort_ratio` | 91.6% | 95.4% | 42 / 500 | 3.75 ms |

- **Top-1 accuracy:** the best candidate has the right CIS code.
- **Recall@5:** the right CIS code is somewhere in the top 5.
- **Time per query:** see the timing note under Limitations; the two timings are not measured the same way.

> The queries are **synthetic**: real catalogue names made messy in code. Real pharmacy data will be harder, so expect lower scores on it.

## Task

- **Input:** a noisy drug name, for example `PELLKCULE 10 ROSUVASTATINE MG, CPD KROA`.
- **Output:** the matching catalogue entry and its CIS code, here `ROSUVASTATINE KRKA 10 mg, comprimé pelliculé`.
- Each method returns its top 5 candidates.

## Data

- **Source:** the French public medicines database (Base de données publique des médicaments, BDPM), specialties file `CIS_bdpm.txt`. A monthly CSV conversion is published on data.gouv.fr: https://www.data.gouv.fr/datasets/base-de-donnees-publique-des-medicaments-en-csv-conversion-mensuelle
- **Columns kept:** CIS code (the product identifier) and the drug name.
- **Catalogue:** names are cleaned (see Preprocessing), exact duplicates of the cleaned name are dropped, then **5,000 names are sampled** with `random_state=42`.
- **Queries:** **500 names are sampled from the catalogue** with `random_state=1` and made messy in code. The true CIS code is kept with each query as ground truth.
- The BDPM is updated regularly, so a newer download gives a different sample and slightly different numbers.

## Noise added to the queries

Applied in this order, with a seeded `random.Random(42)`:

1. **Abbreviate the form** with probability 0.7: `comprimé → CPR`, `gélule → GEL`, `solution → SOL` (plurals too). Names without these words are unchanged.
2. **Otherwise drop the form** with probability 0.4, so 0.3 × 0.4 = **12%** of queries. Everything after the last comma is removed (`DOLIPRANE 1000 mg, comprimé → DOLIPRANE 1000 mg`).
3. **Typos:** each word gets typos with probability 0.3. Words containing a digit (doses) and units (`mg`, `g`, `ml`, `ui`, `µg`, `microgrammes`, `%`) are never touched, and words of 2 characters or fewer are skipped. A word gets 1 typo most of the time (13/17), sometimes 2, 3 or 4. Each typo is a **deletion (20%)** or a **nearby-key replacement on a QWERTY keyboard (80%)**.
4. **Reorder the words** with probability 0.2.
5. **Strip accents and upper-case** everything.

Typos can also hit the abbreviations, giving forms like `CPD`, `CPF`, `XPR` or `CP`. That is realistic for pharmacy data but makes some queries harder.

## Preprocessing

The same function is applied to catalogue names and queries: lower case, `œ → oe`, accents removed (Unicode NFKD, combining marks dropped), repeated spaces collapsed. Nothing more: no abbreviation expansion and no dose parsing.

## Methods

**A. TF-IDF + cosine similarity.** `TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))` fitted on the 5,000 catalogue names. Queries are transformed with the same vectorizer, compared to every catalogue name with cosine similarity, and the 5 highest scores are kept.

**B. rapidfuzz.** `process.extract(query, catalogue, scorer=fuzz.token_sort_ratio, limit=5)`. `token_sort_ratio` sorts the words of both strings alphabetically and then compares the whole strings, so word order does not matter.

## What failed

I read the first 10 failures of each method. Categories overlap.

**TF-IDF (25 failures): right molecule, wrong variant.**
- 9 of 10 failures found the right molecule but the wrong product: wrong lab, wrong dose or wrong form.
- **Typo in the lab name (6 of 10):** `ZENRICA`, `STEAGEN`, `BIOVAAG`, `RVOLUYWN`... When the lab's n-grams are broken, a short lab such as **EG** often wins (4 of 10), because it adds very few unmatched n-grams.
- **Wrong dose (4 of 10):** ROSUVASTATINE 10 mg → 5 mg, LENALIDOMIDE 5 mg → 20 mg, MONTELUKAST 4 mg → 10 mg. A dose like `10` produces only a couple of short n-grams, so it barely affects the score.
- **Truly ambiguous (1 of 10):** `ZYDUS FLUOXETINE MG 20` lost its form, and FLUOXETINE ZYDUS 20 mg exists both as a tablet and as a capsule. No text method can solve this.
- **Near-identical brand (1 of 10):** DAFALGANCAPS vs DAFALGAN, both 500 mg capsules.

**rapidfuzz (42 failures): wrong molecule, mostly after a dropped form.**
- 9 of 10 failures picked a **different molecule** altogether.
- **Dropped form (8 of 10):** `OZIDIA 5 MG` → ORFADIN 5 mg, `VIBRAVEINEUSE` → BETASELEN. `token_sort_ratio` compares whole strings, so a short query is closer to any short catalogue name than to its own long, true name (`... comprimé pelliculé à libération prolongée`). Only 12% of queries have a dropped form, yet they make up most of these failures.
- **Typo in a short drug name:** LYUMJV, PYZCHKVA, ATOXIBAN.
- TF-IDF copes better with dropped forms: cosine similarity is length-normalised, and form words such as `comprime` or `pellicule` are very common, so their IDF weight is low.

## Limitations

- **Synthetic queries.** The noise is my own model of pharmacy data. Real names will have other abbreviations, missing labs and pack sizes, so expect lower scores.
- **Closed world.** Every query has its true product in the catalogue. On real data some items won't be there, so a real system needs a score threshold and a "no match" answer.
- **Ambiguous queries.** When the form is dropped, some queries match several products with the same molecule, lab and dose. Part of the remaining error cannot be fixed from text alone.
- **Timing is not like for like.** TF-IDF is timed as one batch (transform + cosine + sort for all 500 queries, divided by 500) and includes query preprocessing. rapidfuzz is timed one query at a time and excludes preprocessing. The speed gap is real, but its size depends on this setup.
- **One random draw.** The numbers come from one seed; another seed would move them a little.

## Future work (not implemented)

- **Dose rule:** extract the numbers with a regex (`\d+(?:[.,]\d+)?`) and, among the top 5, prefer the first candidate whose doses match the query's. This targets the largest TF-IDF error, and with Recall@5 at 99.8% the right answer is almost always in the top 5 already.
- **Abbreviation dictionary:** expand `CPR`, `GEL`, `SOL`, `LP`... before vectorising.
- **Other rapidfuzz scorers** such as `token_set_ratio` or `WRatio`, which cope better with a query that is a subset of the true name.
- Test on real pharmacy names if any become available.

## How to run

1. Install the requirements:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the script:
   ```bash
   python match_drugs.py
   ```
   It prints sample queries, the results table and the first 10 failures of each method. It also writes `CIS_bdpm.csv`, a UTF-8 copy of the two kept columns.

## Requirements

Python 3, plus:

```
pandas
numpy
scikit-learn
rapidfuzz
```

`re`, `unicodedata`, `random` and `time` come with Python.
