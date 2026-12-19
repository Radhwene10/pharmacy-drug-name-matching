# Project report: matching messy drug names to a reference catalogue

## 1. Summary

Pharmacy systems list products under messy names: upper case, abbreviations, missing words, typos. To link them to a clean reference catalogue, each messy name has to be matched to the right catalogue entry.

I built two matchers and compared them on 500 synthetic messy queries against a 5,000-name extract of the French public medicines database (BDPM):

| Method | Top-1 accuracy | Recall@5 | Failures (top-1) | Time per query |
|---|---|---|---|---|
| A. TF-IDF char n-grams (3–5) + cosine | **95.0%** | **99.8%** | 25 / 500 | 0.17 ms |
| B. rapidfuzz `token_sort_ratio` | 91.6% | 95.4% | 42 / 500 | 3.75 ms |

TF-IDF is better on every measure. Its failures are mostly "right molecule, wrong variant" (wrong lab or wrong dose), while rapidfuzz's failures are mostly "wrong molecule", caused by queries that lost their pharmaceutical form. Because TF-IDF's Recall@5 is 99.8%, a reranking step on its top 5 (for example a dose rule) is the obvious next improvement.

**The queries are synthetic**, so these numbers are an upper bound for real pharmacy data.

## 2. Goal and context

This is a practice project for an ML internship that links pharmacy items to a reference catalogue. The aim is to show I can build a text matching pipeline, measure it properly and explain where it fails.

Out of scope for this version: embeddings, a review interface and real pharmacy data.

## 3. Data

### 3.1 Source

- French public medicines database (BDPM), specialties file `CIS_bdpm.txt`: tab-separated, no header, read as latin-1. A monthly CSV conversion is published on data.gouv.fr: https://www.data.gouv.fr/datasets/base-de-donnees-publique-des-medicaments-en-csv-conversion-mensuelle
- Two columns are kept: **CIS code** (column 0, the product identifier) and **drug name** (column 1), for example `ROSUVASTATINE KRKA 10 mg, comprimé pelliculé`.
- A BDPM name usually contains the molecule or brand, the lab, the dose and, after the last comma, the pharmaceutical form.

### 3.2 Catalogue

1. Rows with an empty name are dropped.
2. Names are cleaned (section 5) and rows with the same cleaned name are deduplicated.
3. **5,000 rows are sampled** with `random_state=42`. This is the catalogue both methods search.

### 3.3 Queries and ground truth

- **500 rows are sampled from the catalogue** with `random_state=1`.
- Each name is made messy (section 4). The original CIS code is kept as the ground truth.
- Because the queries come from the catalogue, the right answer always exists ("closed world").

The BDPM changes every month. A newer download changes both samples, so the exact numbers will move a little.

## 4. Noise model

The noise is meant to look like pharmacy system listings. It uses one seeded generator, `random.Random(42)`, and is applied in this order:

| Step | Probability | What it does | Example |
|---|---|---|---|
| Abbreviate the form | 0.7 | `comprimé(s) → CPR`, `gélule(s) → GEL`, `solution(s) → SOL`, whole words only, any case | `comprimé pelliculé → CPR pelliculé` |
| Otherwise drop the form | 0.3 × 0.4 = 12% | Keep only the text before the last comma | `DOLIPRANE 1000 mg, comprimé → DOLIPRANE 1000 mg` |
| Typos | 0.3 per word | 1 typo (13/17 of the time), 2 (2/17), 3 (1/17) or 4 (1/17); each one is a deletion (20%) or a nearby-key replacement on a QWERTY keyboard (80%) | `ZENTIVA → ZENRIVA` |
| Reorder words | 0.2 | Shuffle all words | `SECABLE 80 RVOLUYWN CPR VALSARTAN PELLICULE MG,` |
| Final formatting | always | Strip accents, upper case | |

Typo protections:
- Words containing a digit are never changed, so doses such as `1000` or `2,5` stay correct.
- Units are never changed: `mg`, `g`, `ml`, `ui`, `µg`, `microgrammes`, `%`.
- Words of 2 characters or fewer are skipped.

Side effects worth knowing:
- Abbreviation runs before the typos, so typos can hit the abbreviation itself: `CPR` becomes `CPD`, `CPF`, `XPR` or `CP`.
- Abbreviation and form-dropping never happen to the same query, because of the `if / elif`.
- A name with none of the three form words is not changed by the abbreviation step.

## 5. Preprocessing

The same `data_processing` function is applied to catalogue names and queries:

1. Lower case, and `œ → oe`.
2. Remove accents: Unicode NFKD normalisation, then drop combining marks.
3. Collapse repeated whitespace and trim.

Nothing more. There is deliberately no abbreviation expansion, stop-word removal or dose parsing, so the comparison measures the matchers themselves.

## 6. Methods

### 6.1 Method A: TF-IDF on character n-grams

- `TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))`, fitted on the 5,000 cleaned catalogue names.
- `char_wb` builds n-grams inside word boundaries, padding each word with spaces. A typo only breaks the few n-grams that contain it, so most of a misspelt word still matches.
- IDF lowers the weight of n-grams that appear in many names (`comprime`, `pellicule`, ` mg `) and raises it for rare ones (molecule and brand names).
- Each query is transformed with the same vectorizer, compared to all catalogue rows with cosine similarity, and the 5 best rows are kept.

### 6.2 Method B: rapidfuzz token_sort_ratio

- `process.extract(query, catalogue, scorer=fuzz.token_sort_ratio, limit=5)` for each query.
- `token_sort_ratio` sorts the words of both strings alphabetically, joins them, and computes a normalised edit-distance similarity (0–100) on the whole strings. Sorting makes it robust to word order.

## 7. Evaluation

- **Top-1 accuracy:** share of queries whose best candidate has the right CIS code.
- **Recall@5:** share of queries whose right CIS code is anywhere in the top 5.
- **Time per query:** total matching time divided by 500.

Results:

| Method | Top-1 accuracy | Recall@5 | Failures (top-1) | Time per query |
|---|---|---|---|---|
| TF-IDF | 95.0% | 99.8% | 25 | 0.17 ms |
| rapidfuzz | 91.6% | 95.4% | 42 | 3.75 ms |

Observations:
- TF-IDF misses the right product in its top 5 for only 1 query in 500. Nearly all its errors are ranking errors inside the top 5, which a reranker can fix.
- rapidfuzz misses 23 queries entirely (4.6%). No reranking of its top 5 can recover those.
- TF-IDF is about 20 times faster in this setup, but see the timing caveat in section 9.

## 8. Error analysis

I read the first 10 failures of each method. The categories overlap, since one query can have several problems.

### 8.1 TF-IDF: 25 failures

| Query | True | Predicted | Cause |
|---|---|---|---|
| PELLKCULE 10 ROSUVASTATINE MG, CPD KROA | ROSUVASTATINE KRKA 10 mg, comprimé pelliculé | ROSUVASTATINE EG 5 mg, comprimé pelliculé | Lab typo, wrong dose |
| MG, EOLPERISONE 10 ARROW PLLICULE XPR | DOMPERIDONE ARROW 10 mg, comprimé pelliculé | PREDNISONE ARROW 5 mg, comprimé sécable | Heavy molecule typo + reorder, wrong dose |
| MDMANTINE BIOVAAG 10 MG | MEMANTINE BIOGARAN 10 mg, comprimé pelliculé sécable | MEMANTINE EG 10 mg, comprimé pelliculé | Lab typo, form dropped |
| LAMOTRIGINE ZENRICA 50 MG, CP DISPERSIBLE / A CTPQUER | LAMOTRIGINE ZENTIVA 50 mg, comprimé dispersible / à croquer | LAMOTRIGINE VIATRIS 50 mg, comprimé dispersible | Lab typo |
| EVEROLIMUS ZENRIVA 5 MG, CPR | EVEROLIMUS ZENTIVA 5 mg, comprimé | EVEROLIMUS EG 5 mg, comprimé | Lab typo |
| MONTELUKAST ARROW LAB 4 MG | MONTELUKAST ARROW LAB 4 mg, granulés en sachet-dose | MONTELUKAST ARROW LAB 10 mg, comprimé pelliculé | Wrong dose, form dropped |
| ZYDUS FLUOXETINE MG 20 | FLUOXETINE ZYDUS 20 mg, comprimé dispersible sécable | FLUOXETINE ZYDUS 20 mg, gélule | Truly ambiguous (form dropped) |
| TEL 500 MG, DAFALGANDAPS | DAFALGANCAPS 500 mg, gélule | DAFALGAN 500 mg, gélule | Near-identical brand + typos |
| LENALIDOMIDE STEAGEN 5 MG, GEL | LENALIDOMIDE STRAGEN 5 mg, gélule | LENALIDOMIDE EG 20 mg, gélule | Lab typo, wrong dose |
| SECABLE 80 RVOLUYWN CPR VALSARTAN PELLICULE MG, | VALSARTAN EVOLUGEN 80 mg, comprimé pelliculé sécable | VALSARTAN ZENTIVA 80 mg, comprimé pelliculé sécable | Heavy lab typo + reorder |

Patterns:
- **Right molecule, wrong variant: 9 of 10.** TF-IDF almost always finds the molecule. It goes wrong on what tells generics of the same molecule apart.
- **Typo in the lab name: 6 of 10.** Once the lab's n-grams are broken, the query's lab no longer matches anything, so the candidate with the fewest *extra* n-grams wins. The two-letter lab **EG** wins in 4 of 10 cases for that reason: cosine similarity is length-normalised, and EG adds almost nothing to the vector.
- **Wrong dose: 4 of 10.** A dose like `10` or `5` produces only one or two short n-grams (` 5 `, ` 10`, `10 `), and those n-grams appear in hundreds of names, so their IDF weight is low. The dose barely moves the score.
- **Truly ambiguous: 1 of 10.** FLUOXETINE ZYDUS 20 mg exists as a dispersible tablet and as a capsule. Once the form is dropped, both answers fit the text.
- **Near-identical brands: 1 of 10.** DAFALGANCAPS vs DAFALGAN; here `GEL` also became `TEL`.

### 8.2 rapidfuzz: 42 failures

| Query | True | Predicted | Cause |
|---|---|---|---|
| OXYCODONE BIKGARAN LP 80 MG | OXYCODONE BIOGARAN LP 80 mg, comprimé pelliculé à libération prolongée | TAMOXIFENE BIOGARAN 10 mg, comprimé | Form dropped |
| BREAKYL 400 MICROGRAMMES | BREAKYL 400 microgrammes, film orodispersible | BYLVAY 400 microgrammes, gélule | Form dropped |
| LYUMJV 100 UNITES/ML | LYUMJEV 100 unités/mL, solution injectable en flacon | TEMODAL 100 mg, gélule | Form dropped + name typo |
| VIBRAVEINEUSE | VIBRAVEINEUSE, solution injectable pour voie IV et perfusion | BETASELEN, gélule | Form dropped |
| CANDESARTAN EG PABO 16 MG, CPR SECABLE | CANDESARTAN EG LABO 16 mg, comprimé sécable | CANDESARTAN EG 4 mg, comprimé sécable | Lab typo, wrong dose |
| SECABLE MG, ZENTIVA ERBINAFINE CPF 250 | TERBINAFINE ZENTIVA 250 mg, comprimé sécable | MEBEVERINE ZENTIVA 200 mg, comprimé sécable | Molecule + abbreviation typos |
| PYZCHKVA 45 MG | PYZCHIVA 45 mg, solution injectable en seringue préremplie | ORPHACOL 50 mg, gélule | Form dropped + name typo |
| OZIDIA 5 MG | OZIDIA 5 mg, comprimé à libération prolongée | ORFADIN 5 mg, gélule | Form dropped |
| MDMANTINE BIOVAAG 10 MG | MEMANTINE BIOGARAN 10 mg, comprimé pelliculé sécable | GABAPENTINE BIOGARAN 100 mg, gélule | Form dropped + typos |
| ATOXIBAN SUN 37,5 MG/5 ML | ATOSIBAN SUN 37,5 mg/5 ml, solution à diluer pour perfusion | AERIUS 0,5 mg/ml, solution buvable | Form dropped + name typo |

Patterns:
- **Wrong molecule: 9 of 10.** Much worse than TF-IDF, and a wrong molecule is a far more serious mistake than a wrong lab.
- **Dropped form: 8 of 10.** Only 12% of queries had their form dropped, yet they make up most of these failures. `token_sort_ratio` compares the whole strings, so the length gap between `OZIDIA 5 MG` and `OZIDIA 5 mg, comprimé à libération prolongée` costs more than the difference between OZIDIA and ORFADIN. Any short catalogue name with a similar dose wins.
- **Typos in short drug names:** LYUMJV, PYZCHKVA, ATOXIBAN. In a short name, one typo is a large share of the characters.
- **The same query, two different failures.** `MDMANTINE BIOVAAG 10 MG` fails in both methods. TF-IDF keeps the molecule and dose and loses the lab; rapidfuzz loses the molecule too.

### 8.3 Why TF-IDF copes better with dropped forms

- Cosine similarity is length-normalised and only rewards shared n-grams, so a query that is a *subset* of the true name still scores high.
- The words lost when the form is dropped (`comprime`, `pellicule`, `gelule`) are common, so their IDF weight is low and losing them costs little.
- Edit-distance similarity on whole strings has no such weighting: every missing character counts the same.

## 9. Limitations

- **Synthetic queries.** The noise is my own model of pharmacy listings. Real names have other abbreviations (`LP`, `INJ`, `BTE`), pack sizes, missing labs and in-house codes. Expect lower scores on real data.
- **Closed world.** Every query's true product is in the catalogue. A real pipeline needs a score threshold and a "no match" output, and should be measured on precision at that threshold.
- **Truly ambiguous queries.** With the form dropped, some queries fit several products with the same molecule, lab and dose. Part of the remaining error is not fixable from text alone; a real system would return several candidates or ask for review.
- **Timing is not like for like.** TF-IDF is timed as one vectorised batch of 500 queries (transform, cosine, full sort), and that time includes query preprocessing. rapidfuzz is timed in a Python loop, one query at a time, with preprocessing done before the timer starts. TF-IDF is clearly faster here, but the 20× ratio depends on this setup. rapidfuzz's `process.cdist` would batch its side too. The TF-IDF fit time on the catalogue is not included.
- **One sample, one seed.** The results come from a single draw. Different seeds, or a newer BDPM file, would move the numbers somewhat.
- **Only 10 failures read per method**, out of 25 and 42. The proportions above describe those 10, not all failures.

## 10. Future work

Not implemented in this version:

1. **Dose rule.** Extract the numbers with a regex such as `\d+(?:[.,]\d+)?`. Among the top 5, pick the first candidate whose dose set equals the query's, and fall back to the original top-1 if none matches. This targets the biggest fixable TF-IDF error, and because Recall@5 is 99.8% the right answer is nearly always available to rerank. Report Top-1 before and after.
2. **Abbreviation dictionary.** Expand `CPR`, `GEL`, `SOL`, `LP`, `INJ`... on both sides before vectorising.
3. **Other rapidfuzz scorers.** `token_set_ratio` or `WRatio` handle a query that is a subset of the target much better than `token_sort_ratio`.
4. **Combine the methods:** TF-IDF for candidate retrieval, then a finer scorer or rules for the final choice.
5. **Real data and a threshold:** evaluate on real pharmacy names and add a "no match" decision.

## 11. Code notes

Small cleanups I spotted. They don't change the method. Note that changing anything that draws from `rng` (for example the `nearbykeys` lists) changes the random stream, so the queries and the numbers above would change slightly. Rerun and update the README if you apply them.

- `nearbykeys[' ']` is never used, because the text is split on spaces before typos are added.
- `'v'` lists itself as a neighbour, so some "typos" change nothing.
- Accented letters (`é`, `è`...) are not in `nearbykeys`, so a replacement typo on them silently does nothing. The real typo rate is slightly below the nominal one.
- Leftover debug output: `print(count)`, `print(test_set[...].head(10))`, `print(abbreviate("comprimé"))`, the separate `print(top_1)` and `print(recall5)`, `i = 0`, and several commented-out prints.
- Top-1 and Recall@5 are computed twice for TF-IDF: once by hand and once in `evaluate()`. Keep `evaluate()` only.
- The comment `# fill in: which item of r?` is stale (the answer, `r[2]`, is the row index).
- For a fair timing, move `data_processing` of the queries outside the TF-IDF timer, or include it in the rapidfuzz timer.
- `np.argpartition` would be faster than a full `np.argsort` for the top 5 on a larger catalogue.

## 12. CV line

> Built a drug-name matching pipeline in Python (pandas, scikit-learn, rapidfuzz) linking noisy pharmacy-style names to a 5,000-product French medicines catalogue (BDPM); a character n-gram TF-IDF model reached 95.0% top-1 accuracy and 99.8% recall@5 on 500 synthetic queries at 0.17 ms/query, beating a fuzzy-matching baseline (91.6% / 95.4%), with error analysis showing remaining errors were mainly lab and dose confusions.
