import re
import unicodedata
import pandas as pd
import random
import numpy as np
import time
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rapidfuzz import process, fuzz
rng = random.Random(42)

meds = pd.read_csv("CIS_bdpm.txt", sep="\t", header=None,
                   encoding='latin-1', dtype=str)
meds = meds[[0, 1]].rename(columns={0: 'cis', 1: "name"})

meds.to_csv("CIS_bdpm.csv", index=False, encoding='utf-8')

count = meds['cis'].nunique()
print(count)

# cleaning the data


def data_processing(input_data):
    input_data = str(input_data).lower().replace("œ", "oe")
    input_data = "".join(c for c in unicodedata.normalize("NFKD", input_data)
                         if not unicodedata.combining(c))
    input_data = re.sub(r"\s+", " ", input_data).strip()
    return input_data


meds = meds.dropna(subset=['name'])
meds['clean'] = meds['name'].apply(data_processing)
meds = meds.drop_duplicates(subset=["clean"])

# add a sample of clean 5000 rows to the catalogue : we used random_state=42 to ensure reproducibility of the results
# reset_index resets the index of the DataFrame after sampling, and drop=True ensures that the old index is not added as a column in the new DataFrame.

catalogue = meds.sample(n=5000, random_state=42).reset_index(drop=True)

# now we are going to select 500 names from the catalogue and add typos, abbreviations, and other variations to create a test set

test_set = catalogue.sample(n=500, random_state=1).reset_index(drop=True)

# nearby key typo dictionary
nearbykeys = {
    'a': ['q', 'w', 's', 'x', 'z'],
    'b': ['v', 'g', 'h', 'n'],
    'c': ['x', 'd', 'f', 'v'],
    'd': ['s', 'e', 'r', 'f', 'c', 'x'],
    'e': ['w', 's', 'd', 'r'],
    'f': ['d', 'r', 't', 'g', 'v', 'c'],
    'g': ['f', 't', 'y', 'h', 'b', 'v'],
    'h': ['g', 'y', 'u', 'j', 'n', 'b'],
    'i': ['u', 'j', 'k', 'o'],
    'j': ['h', 'u', 'i', 'k', 'n', 'm'],
    'k': ['j', 'i', 'o', 'l', 'm'],
    'l': ['k', 'o', 'p'],
    'm': ['n', 'j', 'k', 'l'],
    'n': ['b', 'h', 'j', 'm'],
    'o': ['i', 'k', 'l', 'p'],
    'p': ['o', 'l'],
    'q': ['w', 'a', 's'],
    'r': ['e', 'd', 'f', 't'],
    's': ['w', 'e', 'd', 'x', 'z', 'a'],
    't': ['r', 'f', 'g', 'y'],
    'u': ['y', 'h', 'j', 'i'],
    'v': ['c', 'f', 'g', 'v', 'b'],
    'w': ['q', 'a', 's', 'e'],
    'x': ['z', 's', 'd', 'c'],
    'y': ['t', 'g', 'h', 'u'],
    'z': ['a', 's', 'x'],
    ' ': ['c', 'v', 'b', 'n', 'm']
}

# add typos

# units that must never get a typo, because changing them changes the dose
UNITS = {"mg", "g", "ml", "ui", "µg", "microgrammes", "%"}
# abbreviations
abbrev = {
    "comprimé": "CPR",
    "gélule": "GEL",
    "solution": "SOL",
}


def abbreviate(text):
    # the loops sets the abbrev name to full and short (full -> comprimé and short -> CPR)
    for full, short in abbrev.items():
        # \b at the start and at the end of the word so it doesn't cut it from a longer word and ?s to check for plural
        # ignore case to ignore upper case
        text = re.sub(r"\b"+full+r"s?\b", short, text, flags=re.IGNORECASE)
    return text


def add_typos(text, p):
    # split the name into words
    words = text.split()
    # go through each word along with its position in the list
    for i, word in enumerate(words):
        # skip the word with probability 1 - p
        if rng.random() >= p:
            continue
        # skip words that contain a dose number, like 1000 or 2,5
        if any(c.isdigit() for c in word):
            continue
        # skip units, ignoring punctuation such as "mg,"
        if word.strip(",.;").lower() in UNITS:
            continue
        # choose how many typos: usually 1, rarely up to 4
        n_typos = rng.choice([1]*13 + [2, 2, 3, 4])
        for _ in range(n_typos):
            # stop if the word is too short to change safely
            if len(word) <= 2:
                break
            # pick one random position in the word
            pos = rng.randrange(len(word))
            if rng.random() < 0.2:
                # 20%: delete the letter at that position
                word = word[:pos] + word[pos+1:]
            else:
                # 80%: replace it with a neighbouring key on the keyboard
                ch = word[pos].lower()
                if ch in nearbykeys:
                    word = word[:pos] + \
                        rng.choice(nearbykeys[ch]) + word[pos+1:]
        # save the changed word back into the list
        words[i] = word
    # join the words back into one string
    return " ".join(words)

# testing
# for _ in range(5):
#    print(add_typos("DOLIPRANE 1000 mg, comprime", p=0.5))

# dropping the form (keeps the part before the last comma, which is the name and dose, and drops the form.)


def drop_form(text):
    words = text.rsplit(",", 1)[0]
    return words


def reorder(text):
    words = text.split()
    rng.shuffle(words)
    return " ".join(words)


def make_messy(text):
    if rng.random() < 0.7:
        text = abbreviate(text)
    elif rng.random() < 0.4:
        text = drop_form(text)
    text = add_typos(text, p=0.3)
    if rng.random() < 0.2:
        text = reorder(text)
    text = data_processing(text).upper()
    return text


# testing messy
test_set["query"] = test_set["name"].apply(make_messy)
print(test_set[["name", "query"]].head(10).to_string())

print(abbreviate("comprimé"))


# TF-IDF Vecotorization

vector = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
x_cat = vector.fit_transform(catalogue["clean"])
t0 = time.perf_counter()

x_test = vector.transform(test_set["query"].apply(data_processing))

similarity = cosine_similarity(x_test, x_cat)
# print(similarity)

top_5 = np.argsort(similarity, axis=1)[:, -5:][:, ::-1]

tfidf_ms = (time.perf_counter() - t0) / len(test_set) * 1000
print(f"{tfidf_ms:.2f} ms per query")

# print([top_5])
i = 0
# print(catalogue["name"][top_5[i]].tolist())

# model performance
pred_cis = catalogue["cis"].values[top_5[:, 0]]
top_1 = (pred_cis == test_set["cis"].values).mean()
print(top_1)

# recall
cat_cis = catalogue["cis"].to_numpy()
true_cis = test_set["cis"].to_numpy()

top5_cis = cat_cis[top_5]                           # 500 x 5 CIS codes
recall5 = (top5_cis == true_cis[:, None]).any(axis=1).mean()
# print(type(true_cis), type(cat_cis))
print(recall5)


t0 = time.perf_counter()
fuzz_top5 = []
choices = catalogue["clean"].tolist()
queries = test_set["query"].apply(data_processing).tolist()
for q in queries:
    res = process.extract(q, choices, scorer=fuzz.token_sort_ratio, limit=5)
    fuzz_top5.append([r[2] for r in res])     # fill in: which item of r?
fuzz_top5 = np.array(fuzz_top5)              # 500 x 5
fuzz_ms = (time.perf_counter() - t0) / len(queries) * 1000


def evaluate(top5_rows):
    top5_cis = cat_cis[top5_rows]
    top1 = (top5_cis[:, 0] == true_cis).mean()
    recall5 = (top5_cis == true_cis[:, None]).any(axis=1).mean()
    return top1, recall5


for name, rows, ms in [("TF-IDF", top_5, tfidf_ms), ("rapidfuzz", fuzz_top5, fuzz_ms)]:
    t1, r5 = evaluate(rows)
    print(f"{name:10} Top-1: {t1:.1%}  Recall@5: {r5:.1%}  {ms:.2f} ms/query")


def show_failures(top5_rows, name, n=10):
    pred_rows = top5_rows[:, 0]
    wrong = np.where(cat_cis[pred_rows] != true_cis)[
        0]     # positions of the failed queries
    print(f"\n=== {name}: {len(wrong)} failures ===")
    for i in wrong[:n]:
        print("query :", test_set["query"][i])
        print("true  :", test_set["name"][i])
        print("pred  :", catalogue["name"][pred_rows[i]])
        print()


show_failures(top_5, "TF-IDF")
show_failures(fuzz_top5, "rapidfuzz")
