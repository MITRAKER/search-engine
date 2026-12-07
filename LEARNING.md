# Learning guide: how this search engine was built

This guide grows with the project. Each chapter covers one milestone:
**what** was built, **why** it was designed that way, the **concepts** you
need, and **exercises** so you can rebuild it yourself.

Read the chapters in order, with the code open next to the text. Every claim
here is backed by a test in `tests/`, so when in doubt, read the test.

| Chapter | Topic | Status |
|---|---|---|
| 1 | Project setup | ✅ |
| 2 | The engine, from scratch | ✅ |
| 3 | Engineering like a professional team: CI/CD, quality gates, NASA/JPL rules | ✅ |
| 4 | The same engine on Elasticsearch | ✅ |
| 5 | Measuring search quality on SciFact | ✅ |
| 6 | A web page and an API over both engines | ✅ |

---

## Chapter 1: Project setup

### What was built

- A Python package, `searchengine/`, that needs nothing outside the standard
  library to run.
- `pyproject.toml`: one file that describes the package (name, version,
  dependencies, the `searchengine` command) and configures every tool.
- A 25-document sample dataset in **JSON Lines**, shipped inside the package
  so `pip install` users can try the engine immediately.
- `docker-compose.yml`, which starts Elasticsearch locally (used from Chapter 4).

### Why these choices

- **Pure Python first.** Using no libraries forces you to understand every
  piece. Elasticsearch comes later, so you can compare it with what you built.
- **JSON Lines** (one JSON object per line) instead of one big JSON array: it
  can be read line by line, so a 10 GB file never has to fit in memory.
  Elasticsearch's bulk API uses the same idea.
- **A tiny dataset you can read in a minute.** When a test fails you can work
  out the right answer by hand. The real benchmark comes in Chapter 5.

### Concepts

- **Document**: the unit you search and return, here `{id, title, body}`.
- **Field**: a named part of a document. Fields can be weighted differently.
- **Virtual environment** (`python -m venv .venv`): a private set of packages
  for one project, so projects never fight over versions.
- **Editable install** (`pip install -e .`): Python imports the package
  straight from your working copy, so code changes take effect immediately.

### Exercises

1. Add a `url` field to a few sample documents. Does anything break? Why not?
   (Hint: look at `normalize_document` in `index.py`.)
2. Run `pip install -e .` in a fresh virtual environment, then
   `searchengine "stemming"`. Where does the command come from?
   (Hint: `[project.scripts]` in `pyproject.toml`.)

---

## Chapter 2: The engine, from scratch

The engine is about 1,200 lines across `analyzer.py`, `porter.py`,
`index.py`, `scoring.py` and `spelling.py`. About 700 of them are code; the
rest are the explanations in docstrings and comments.

### 2.1 Analysis: from text to terms (`analyzer.py`)

Before anything is stored, text goes through a pipeline:

```
"The Runners are RUNNING!"
  tokenize          -> the, runners, are, running      (positions 0, 1, 2, 3)
  drop stopwords    -> runners@1, running@3
  stem (Porter)     -> runner@1, run@3
```

- **Tokenize**: find runs of letters, digits and combining marks in any
  script, and lowercase them. "café", "2026", "جستجو" and "हिन्दी" are all
  tokens. Combining marks are the accents typed as separate characters, Hindi
  vowel signs and Arabic vowel marks. They are not letters, but they belong
  inside the word: a tokenizer that only kept letters would cut "हिन्दी" into
  pieces.
- **Stopwords**: drop very common words ("the", "and"). They appear in almost
  every document, so they barely help ranking. We use **Lucene's 33 English
  stopwords**, the exact list Elasticsearch uses.
- **Stemming**: cut suffixes so "running", "runs" and "run" become one term.
- **Positions keep gaps.** "index" in "inverted the index" is at position 2,
  not 1, even though "the" was dropped. Lucene does the same, and it stops the
  phrase "inverted index" from matching "inverted the index".

**The key rule:** the *same* analyzer runs on documents and on queries. If
the query keeps "Running" but the index stored "run", nothing matches. A
mismatch between index-time and search-time analysis is one of the most
common Elasticsearch bugs in real projects.

**Matching Lucene to the last character.** Chapter 4 builds the same pipeline
in Elasticsearch, and the two must produce identical terms. Three details of
Lucene, which is written in Java, needed copying:

- *Lowercasing.* Python's `str.lower()` follows Unicode's full rules: a
  capital sigma at the end of a Greek word becomes the final form "ς", and the
  Turkish dotted capital "İ" becomes "i" plus a combining dot. Java's own
  `String.toLowerCase` does exactly the same. But Lucene's `LowerCaseFilter`
  lowercases one character at a time with `Character.toLowerCase`, Unicode's
  simple mapping, so neither rule applies. `_lowercase` does the same.
- *Length.* Tokens longer than 255 characters are dropped, but Java counts
  length in UTF-16 units, where an emoji or a character such as "𝐀" counts
  twice. `java_length` counts the same way.
- *Stemming.* Lucene's stemmer counts UTF-16 units too. Section 2.2 shows
  what that changes.

`tests/test_es_parity.py` checks our terms against the ones Elasticsearch
produced for 19 tricky texts. We also compared every Unicode code point once
(1,112,032 of them, leaving out surrogates and control codes): the only
differences were characters added to Unicode after the version that Python's
own database knows.

### 2.2 The Porter stemmer (`porter.py`)

The first version of this project used a home-made suffix stripper. It had a
bug that shows why stemmers are hard: "engines" became "engin" but "engine"
stayed "engine", so a search for one never found the other. The fix was to
implement the real thing: Martin Porter's 1980 algorithm, which is also what
Elasticsearch's `porter_stem` filter runs.

The central idea: write any word as consonant groups (C) and vowel groups (V):

```
[C](VC)^m[V]        m is the "measure"

tree    -> [tr][ee]          m = 0
trouble -> [tr](ou bl)[e]    m = 1
private -> [pr](iv)(at)[e]   m = 2
```

Most rules only fire when the stem that remains is long enough, so short
words survive: "rate" keeps its "-ate" because the "r" left over is too
short (m=0), while "activate" loses it ("activ" has m=2).
The algorithm runs five steps: plurals and -ed/-ing (`caresses -> caress`,
`hopping -> hop`), y to i (`happy -> happi`), double suffixes
(`relational -> relate`), -ic/-ful/-ness, then -ance/-ment/-ive and a
final -e.

**How we know it is right:** we sent 36,007 words through Elasticsearch's own
`_analyze` API and compared. Zero differences. 3,107 of them are stored in
`tests/data/porter_golden.json`, so the test runs without Elasticsearch.
This kind of test, where a trusted system provides the expected answers, is
called an **oracle** or **golden** test.

One detail came from a later review: Lucene's stemmer works on Java's UTF-16
units, so a letter beyond U+FFFF, such as "𝐛", counts as two consonants. Our
stemmer does the same for words that contain one, so "bo𝐛ing" becomes
"bo𝐛" in both engines.

### 2.3 The inverted index (`index.py`)

A book's index says "Lucene: pages 12, 48". An inverted index does the same
for terms, and also records the field and position of every occurrence:

```
postings["invert"] = {"1":  {"title": [0], "body": [1, 18]},
                      "15": {"body": [18]}}
          term        doc id  field    positions
```

To search, we only read the posting lists of the query terms, never the whole
collection. That is why search engines stay fast with billions of documents.
We store **positions** because phrase search needs to know which words are
next to each other, and we keep **fields separate** so they can be weighted
at query time.

`add()` analyzes the whole document before changing anything. If any field is
invalid, it raises an error and the index is untouched (there is a test for
this). Databases call this property **atomicity**.

### 2.4 Ranking

Finding the matching documents is the easy part. Putting the **best** ones
first is the hard part. All formulas live in `scoring.py`.

**TF-IDF**, the classic:

- **TF (term frequency)**: a document that says "bm25" 4 times is probably
  more about BM25 than one that says it once. We use `log(1 + tf)` so the
  100th repetition does not count 100 times.
- **IDF (inverse document frequency)**: `log(N / df)`. "search" appears in 12
  of our 25 documents, so it barely tells them apart. "pagerank" appears in
  one, so matching it means a lot.
- Score = sum over the query terms of `tf part x idf`.

**BM25**, the default in Elasticsearch and Lucene, improves on TF-IDF in two ways:

```
                         tf x (k1 + 1)
score = idf  x  ---------------------------------------      idf = log(1 + (N - df + 0.5) / (df + 0.5))
                tf + k1 x (1 - b + b x docLength / avgLength)
```

- **Saturation (`k1 = 1.2`)**: the first occurrence of a word matters a lot,
  the twentieth barely matters. The tf part can never exceed `k1 + 1`. This
  stops keyword-stuffed documents from winning.
- **Length normalization (`b = 0.75`)**: one match in a 20-word document is
  stronger evidence than one match in a 5,000-word document. `b = 0` turns
  this off, `b = 1` normalizes fully.

**BM25F: one score across several fields.** A word in the title should count
more than a word in the body. BM25F multiplies each field's term frequency
and length by the field's weight (title 3, body 1 by default), adds them up
as if they formed one "virtual" field, and then applies BM25 once:

```
tf     = 3 x tf_title     + 1 x tf_body
length = 3 x length_title + 1 x length_body
```

Applying BM25 once (instead of scoring each field and adding the scores) means
saturation works across fields, so a document cannot win just by repeating a
word in both. Elasticsearch's `combined_fields` query uses exactly this model.
Like `combined_fields`, we require every field weight to be at least 1: a
weight says how many times a word counts, and a word counts at least once.

**The statistics, counted the way Lucene counts them.** BM25F needs N, df and
avgdl for the virtual field, and there is more than one sensible way to count
them across fields. We follow Lucene's `CombinedFieldQuery`, the code behind
`combined_fields`:

- **df** is the *largest per-field* df. "apache" in one document's title and
  in another document's body has df 1, not 2.
- **N** is the largest per-field number of documents with at least one word
  in that field. Two empty titles out of three documents do not make N
  smaller.
- **avgdl** is the weighted total length divided by N.

**Lengths are stored in one byte.** Lucene keeps each document's field length
(its *norm*) in a single byte to save memory. Lengths 0 to 23 are stored as
they are. Above that, Lucene keeps 4 significant bits of (length - 24), so 24
to 40 also survive exactly, 41 becomes 24 + 16 = 40, and 375 becomes
24 + 320 = 344. BM25 scores with the stored value. `lucene_length` in `scoring.py` does the same. With
several fields Lucene adds up the weighted lengths in 32-bit floats and stores
the sum in one byte again; the weighted total behind avgdl loses its fraction
after each field, because Lucene adds it into a whole number. Each detail
moves the scores of long documents by up to a few percent. If you prefer the
textbook formula with exact lengths, use `SearchOptions(lucene_norms=False)`.

**Scores are computed in 32-bit floats.** Lucene keeps scores in 32-bit floats
(about 7 significant digits) and rounds after every addition, multiplication
and division. For BM25, our engine does the same (the `_lucene_*` functions in
`scoring.py`): the idf, the weight (1 + k1) * idf, the average length,
1 / (k1 * (1 - b + b * dl / avgdl)), the weighted frequency, and then
weight - weight / (1 + freq * that), each rounded to 32 bits. The last one is
BM25's tf part, rewritten so that rounding can never make a score drop when tf
grows, or rise when the document gets longer. Where does 1 + k1 come from?
Elasticsearch's BM25 keeps an older form of the formula, with (k1 + 1) on top,
by passing 1 + k1 to Lucene as a boost: its `_explain` output shows "boost
2.2". One 32-bit step done in a 64-bit Python float, then rounded to 32 bits,
gives exactly Java's 32-bit answer, because a 64-bit float has more than twice
the digits. `array("f")` rounds a whole list at once, so each step runs over
all the matching documents together, and a document's length part is worked
out once per query, however many of the query's words it holds. Rounded only
at the end, a third of our scores were one 32-bit step away from
Elasticsearch's, and documents with nearly equal scores could swap places.
(TF-IDF, and BM25 with `lucene_norms=False`, do not try to match Lucene: they
are computed in 64-bit floats and rounded to 32 bits at the end.)

**A repeated word counts once, with a boost.** "index index index" (or
"indexed indexing index": all three stem to `index`) is not three clauses in
Lucene. Its `BooleanQuery` merges equal clauses into one and sets the boost
to how many there were, so the weight is 3 * 2.2 * idf, with 3 * 2.2 rounded
to 32 bits first: `_explain` shows "boost 6.6000004". Adding up three copies
of the 2.2 score instead lands one 32-bit step away for most documents, so
our engine merges the clauses too (`Clause.boost`, and `boost` in
`explain()`). With 2 or 4 copies both ways agree: doubling a binary float is
exact, tripling is not.

**Parameters are read as text.** Elasticsearch gets k1 = 1.2 as the text
"1.2", and Java rounds the text to 32 bits in one step. Python's float32()
rounds the 64-bit float 1.2 instead, so the text is rounded twice. That gives
the same answer except for a 64-bit float exactly halfway between two 32-bit
floats, such as 1 + 2**-24: its text, 1.0000000596046448, is a hair above
halfway, so Java rounds it up, while the halfway float itself rounds to the
even neighbour, down. This is called double rounding. `_from_text32` in
`scoring.py` reads k1, b and the field weights the way Java reads their text.

**Tested against Elasticsearch's own scores.** `tests/test_es_parity.py`
replays 42 queries on 42 documents (from empty to 1,200 words long, five
field weightings, AND mode, phrases and repeated words) and compares every
score with the one Elasticsearch gave, recorded by
`scripts/make_parity_golden.py` (the file
names the version). All 1,168 scores are equal, bit for bit, and come in the
same order. A second test proves the check can fail: with exact lengths,
scores move by up to 7%, and the comparison catches it.

### 2.5 Query features

- **OR vs AND** (`SearchOptions(mode=...)`): OR returns documents with *any*
  term (better recall), AND requires *all* of them (better precision).
- **Phrases** (`"search engine"` in double quotes): a document matches when,
  in the same field, every term sits at the right distance from the first.
  For the query `"inverted the index"` the distances are 0 and 2, gap included.
  Phrases are scored like Lucene does: tf is the **number of times the whole
  phrase occurs**, and idf is the sum of the terms' idfs. On one field with
  weight 1 this is exactly Elasticsearch's `match_phrase` score (the golden
  test checks it). With other weights, or several fields, Elasticsearch
  scores phrases its own way, so the scores differ.
- **Typo tolerance** (`fuzzy=True`): for each query word the index does not
  know, find the known word with the smallest **Levenshtein distance** (the
  fewest letters inserted, deleted or substituted). `edit_distance` uses
  dynamic programming with one row of memory and stops early once the
  distance must exceed the limit. Like Elasticsearch's `"fuzziness": "AUTO"`,
  we allow 0 typos in words of 1 or 2 letters, 1 in words of 3 to 5, and 2 in
  longer words. We correct the **surface** words people type ("rankng" to
  "ranking"), not the stems, because that is where typos happen. A
  correction must be a word found in the fields being searched, so a search
  of the body never "corrects" a word into one that only titles contain. Ties
  go to the more frequent word, then alphabetical order, so results never
  depend on the order documents were added.
- **"Did you mean"** (`suggest`): the same correction, shown instead of applied.
- **`explain(query, doc_id)`**: lists each clause's idf, tf and contribution.
  Added up and rounded to a 32-bit float, the parts give exactly the score
  (there is a test for that too).

### 2.6 How a search runs

```
query --parse--> terms --postings--> candidate docs --BM25F--> scores --heap--> top k
```

We score **term at a time**: for each query term, walk its posting list and
add its contribution to a running total per document. Then
`heapq.nsmallest(k, ...)` picks the best k in O(n log k) without sorting
everything. Each score is a 32-bit float, computed the way Lucene computes it
(2.4 says how, 4.3 why ties need it), and ties are broken by document id, so
results are reproducible.

### Try it

```bash
searchengine "inverted index"
searchengine "elastisearch rankng"            # prints "Did you mean"
searchengine --fuzzy "elastisearch rankng"
searchengine '"search engine"'
searchengine '"inverted the index"'           # no results: the gap matters
searchengine --explain "bm25 ranking"
searchengine --ranker tfidf "ranking"
searchengine --data missing.jsonl "ranking"   # one-line error, exit status 1
```

### Interview questions you can now answer

- *Why is an inverted index fast?* A query only reads the posting lists of
  its terms, never every document.
- *BM25 vs TF-IDF?* Term-frequency saturation (k1) and length normalization (b).
- *How do you search several fields?* BM25F: weight the term frequencies and
  lengths, then score once, like Elasticsearch's `combined_fields`.
- *How does phrase search work?* Positional postings, and checking that the
  terms sit at the right distances.
- *Why must index-time and query-time analysis match?* Otherwise identical
  words become different terms and never match.
- *How would you handle typos?* Edit distance against the vocabulary, limited
  by word length, with the cheap length filter applied first.
- *Why could two correct BM25 implementations disagree?* The formula leaves
  room for choices: how df and N are counted across fields, how document
  lengths are stored (Lucene rounds them into one byte), and the precision of
  the arithmetic (Lucene uses 32-bit floats).
- *Why does Lucene write BM25's tf part as 1 - 1 / (1 + freq / norm)?* In
  32-bit floats, every step of that form keeps the order of its input, so
  after rounding a score still never drops when tf grows. Lucene relies on
  that to skip documents that cannot reach the top k. The textbook
  freq / (freq + norm) rounds twice and does not promise it.

### Exercises

1. In `scoring.py`, set `b` to 0 and search "search". Which documents move,
   and why?
2. Remove "the" from `ENGLISH_STOPWORDS` and search `"inverted the index"`.
   What changes, and why?
3. Add synonyms: expand the query term "es" to "elasticsearch" in `parse()`.
4. Elasticsearch counts swapping two neighbouring letters ("hte" for "the") as
   **one** edit (Damerau-Levenshtein). Change `edit_distance` to do the same,
   and add a test.
5. `SpellingIndex.correct` compares against every word of similar length.
   How would you make it fast for a million words? (Look up BK-trees and
   SymSpell.)
6. Change `lucene_length` to return `length` unchanged and run
   `pytest tests/test_es_parity.py`. Which documents fail? Why are they all
   longer than 40 words?
7. In `scoring._lucene_bm25`, compute the textbook form
   weight * freq / (freq + 1 / normInverse) instead, still rounding every
   step, and run `pytest tests/test_es_parity.py`. How many of the 1,168 scores
   change, and by how much?

---

## Chapter 3: Engineering like a professional team

Code that works on your laptop is the start, not the finish. This chapter
covers the safety net that catches mistakes before they reach `main`.

### 3.1 The quality gates

Every pull request runs all of these in GitHub Actions. `make check` runs
most of them on your machine (lint, format, types, the coding standard, the
tests and the hygiene hooks, on one Python version), and `make audit` runs
the dependency audit. The other Python versions, the packaging test, CodeQL
and GitHub's dependency review run only in CI, and Dependabot checks for new
versions once a week. The integration tests of chapter 4 run in CI too, and on
your machine with `make integration` while Elasticsearch is running.

| Gate | Tool | Example of what it catches |
|---|---|---|
| Lint | ruff, 20 rule sets | an unused variable, a mutable default argument, `assert` on a tuple |
| Format | ruff format | inconsistent quotes and line breaks (it fixes them) |
| Types | `mypy --strict` | calling `.lower()` on something that might be `None` |
| Coding standard | `scripts/check_jpl.py` | recursion, `while True`, a 70-line function, a module-level cache |
| Tests | pytest + coverage | a broken ranking; untested branches |
| Hygiene | pre-commit hooks | trailing spaces, a merge conflict marker, a 5 MB file, a private key |
| Properties | Hypothesis | a crash on some odd Unicode input nobody thought of |
| Dependencies | pip-audit, Dependabot | a library version with a known vulnerability |
| Security | CodeQL, ruff's bandit rules | unsafe calls, injection risks, risky workflow settings |

Real examples from this project: mypy caught a variable declared twice in
`_clauses`; ruff flagged a regex with unescaped
metacharacters in a test; Hypothesis checks `edit_distance` against a
textbook implementation on hundreds of random string pairs.

### 3.2 NASA/JPL's "Power of Ten"

NASA's Jet Propulsion Laboratory writes the software that flies spacecraft,
where a crash cannot be fixed by restarting. In 2006 Gerard Holzmann
condensed their experience into ten rules. They were written for C, so
[docs/CODING_STANDARD.md](docs/CODING_STANDARD.md) translates each one into
Python and names the tool that enforces it. The short version:

1. **No recursion.** Our Porter stemmer first decided whether a "y" is a
   vowel by calling itself on the previous letter. It now computes a
   consonant mask in one loop.
2. **Every loop has a bound.** No `while True` (nor a loop over
   `itertools.count()`), and every input that drives a loop has a size
   limit: text length, token length, query length, results.
3. **No unbounded memory growth.** Data files are read one line at a time,
   and a line may be at most 10 MB. A saved index is read whole, so its file
   may be at most 500 MB, and `save()` refuses to write a larger one. It is
   read 1 MiB at a time, so loading a small file takes little memory. Result
   lists are capped (1,000 hits, 50 spelling candidates).
4. **Short functions.** At most 60 lines and complexity 10.
5. **Check for the impossible.** Every public function validates its inputs
   with clear errors; `assert` only guards internal invariants.
6. **Smallest scope.** No global state: every module-level name is `Final`,
   and shared tables are frozen (`tuple`, `frozenset`, `MappingProxyType`).
7. **Check every result.** `mypy --strict` makes you handle `None`; saved
   index files are validated before they are trusted; the command line turns
   bad input into a one-line error instead of a traceback.
8. **No runtime code generation.** No `eval`, `exec` or dynamic imports, and
   no monkey-patching. Tests use pytest's `monkeypatch`, which undoes every
   change when the test ends.
9. **Simple indirection.** No `getattr` with computed names; a static call graph.
10. **Zero warnings, analyzed daily.** Any warning fails the tests, and CI
    runs every day even when nobody pushes.

**How `check_jpl.py` works.** Python can parse its own source into an
**abstract syntax tree** (the `ast` module). The checker walks that tree:
function length is `end_lineno - lineno + 1`; `while True` is a `While` node
whose test is a true constant; recursion is found by building a **call graph**
(which function calls which, looking names up the way Python does, so a
nested helper that calls itself is found) and searching it for cycles. One
file cannot show everything: a call through an object passed in as an
argument, or into another module, is left to code review. So are calls
through a decorator that wraps a function, or through a method's other name
in a class body, which the checker does not follow, and its docstring lists
all of these. Its tests show both sides for each rule: code it must catch,
and code it must leave alone, because a checker that cries wolf gets
switched off. One test runs it on this project's code.

### 3.3 CI/CD with GitHub Actions

A **workflow** (`.github/workflows/*.yml`) says *when* to run (`on:` push,
pull request, schedule, tag) and *what* to run (`jobs:`, each a list of
`steps:`). Things worth noticing in `ci.yml`:

- **Matrix**: the test job runs once per Python version (3.11 to 3.15).
- **Least privilege**: the token gets `contents: read` unless a job needs more.
- **Pinned actions**: `actions/checkout@3d3c42e5...  # v7.0.1`. A tag like
  `v7` can be moved by whoever controls it; a commit SHA cannot. Dependabot
  keeps the pins up to date.
- **Reproducible installs**: `requirements-dev.txt` pins every tool to an
  exact version, so CI behaves the same today and next month.
- **Daily schedule**: the tools are pinned, so a run on unchanged code
  installs exactly the same packages. What it catches is what changes
  outside the repository: newly published vulnerabilities, new Python patch
  releases and new runner images. New versions of the tools arrive as
  Dependabot pull requests, where CI tests them first.
- **Packaging test**: the wheel is built, installed in an empty environment
  and actually run.

**CD (continuous delivery)**: `release.yml` runs when a tag such as `v0.1.0`
is pushed. It checks the tag matches `__version__`, runs the tests, builds
the package, attaches a signed **build provenance attestation** (proof of
which workflow built which file) and publishes a GitHub Release with the
notes from `CHANGELOG.md`.

**Semantic Versioning**: `MAJOR.MINOR.PATCH`. Breaking change: bump major.
New feature: bump minor. Bug fix: bump patch.

### 3.4 Testing strategy

- **Unit tests**: one behavior each, named for the behavior
  (`test_phrase_respects_word_order`).
- **Hand calculations**: `test_bm25f_score_matches_hand_calculation` computes
  the expected score on paper, independently of `scoring.py`.
- **Golden (oracle) tests**: Elasticsearch's stems for 3,107 words, its terms
  for 19 tricky texts, and its scores for 42 queries.
- **Reference ports**: `test_scoring.py` ports Lucene's `SmallFloat` line by
  line, and checks our two-line `lucene_length` against it on every length
  up to 5,000 and on random ones up to 2^31.
- **Testing the test**: a golden test only helps if it can fail.
  `test_exact_lengths_do_not_match_elasticsearch` shows that a plausible
  mistake (exact lengths) is caught.
- **Property-based tests** with Hypothesis: instead of one example, state a
  rule ("search never crashes and every score is positive") and let the
  library generate hundreds of inputs to break it.
- **Error-path tests**: every `raise` has a test, which is how coverage reaches
  100% of lines *and* branches.

### 3.5 Your daily workflow

```bash
make install                     # once: tools and git hooks
git switch -c feat/my-change     # never work on main
# ... edit, then:
make check                       # most of the CI gates (see 3.1)
git commit -m "feat: add synonym expansion"   # Conventional Commits
git push -u origin feat/my-change             # then open a pull request
```

`pre-commit` runs the fast checks on every commit, so CI rarely fails. The
pull request template reminds you to update the CHANGELOG and this guide.
CODEOWNERS asks the maintainer to review every change.

### Interview questions you can now answer

- *What is the difference between CI and CD?* CI checks every change
  automatically; CD automates releasing a checked version.
- *Why pin GitHub Actions to a SHA?* Tags can be moved to malicious code;
  commit SHAs cannot.
- *What is property-based testing?* Testing a rule over many generated
  inputs rather than a few hand-picked examples.
- *What are NASA's Power of Ten rules and how do they apply outside C?*
  See 3.2: bounded loops and inputs, no recursion, short functions,
  validated inputs, static analysis with zero warnings.
- *Is 100% coverage enough?* No. Coverage shows which lines ran, not whether
  the assertions were right. That is why we also use oracles and properties.

### Exercises

1. Write a function with a `while True:` loop and run
   `python scripts/check_jpl.py yourfile.py`. Then rewrite the loop with a bound.
2. Add a rule to `check_jpl.py` that rejects bare `except:` clauses, with a test.
3. Break a test on purpose, push a branch and watch CI fail. Read the log,
   fix it, and watch it pass.
4. Read one Dependabot pull request when it arrives. What changed, and how do
   you know it is safe to merge?

---

## Chapter 4: The same engine on Elasticsearch

Chapter 2 built a search engine by hand. This chapter builds the same engine
on Elasticsearch, the search server most companies use, and makes the two
agree: same documents, same terms, same scores. Then chapter 5 can compare
them fairly on a real benchmark.

### What was built

- `searchengine/es_dsl.py`: every request we send, as plain Python dicts:
  the index settings, the field mappings and the queries. Elasticsearch
  speaks JSON over HTTP, and these functions only build that JSON.
- `searchengine/es_engine.py`: `ElasticsearchEngine`, which sends those
  requests with the official `elasticsearch` client. Its `search` takes the
  same arguments as `InvertedIndex.search`, and adds a category filter with
  facet counts and highlighted snippets. It also has `explain`, "did you
  mean" (`suggest`), `autocomplete` and `analyze`.
- `searchengine --engine es ...` on the command line.
- Tests in three layers (see 4.5), including a CI job that starts a real
  Elasticsearch and runs both engines side by side.
- `searchengine/elasticsearch.py`, a second and lighter way to reach
  Elasticsearch, which reached main first (with PR #10) and runs the demo
  video's commands: see 4.6.

The `elasticsearch` package is optional: `pip install -e ".[es]"`. The
from-scratch engine still needs nothing outside the standard library.

### 4.1 Elasticsearch in five minutes

| Term | Meaning | In our project |
|---|---|---|
| **Index** | a collection of documents, like a database table | `searchengine` |
| **Mapping** | the type of each field: how it is stored and searched | `index_mappings()` |
| **`text` field** | analyzed into terms, for full-text search | title, body |
| **`keyword` field** | stored as one exact value, for filters and counts | category |
| **Analyzer** | tokenizer plus token filters: text to terms | `analysis_settings()` |
| **Shard** | the index is split into shards, each a Lucene index | one shard |
| **Segment** | an immutable piece of a shard; new documents go into new segments | |
| **Refresh** | makes new segments searchable, every second by default | after each bulk load |
| **Query DSL** | queries written as JSON | `build_query()` |

Inside every shard is **Lucene**, a Java library with the same core you built
in chapter 2: an inverted index with positions, BM25 and an analyzer chain.

### 4.2 Making Elasticsearch behave like our engine

**The same analyzer, step by step.** Elasticsearch's built-in analyzers would
give different terms. Its `standard` tokenizer follows Unicode's word-break
rules, so "3.14", "it's" and "snake_case" stay single tokens, while ours
splits them; its `english` analyzer also removes a trailing "'s". So we build
a **custom analyzer** from the same steps, in the same order:

```
pattern tokenizer [^\p{L}\p{M}\p{N}]+   split on anything but letters, marks, digits
lowercase                               Java's per-character lowercase
length (max 255)                        drop overlong tokens
stop (Lucene's 33 English stopwords)    positions keep their gaps
porter_stem                             the same Porter algorithm
```

`tests/test_es_parity.py` checks the terms for 19 tricky texts, and the
integration tests ask the live server too.

**One shard.** Lucene computes N, df and avgdl *per shard*. With five shards,
the same document could score differently depending on where it landed.
One shard gives the same statistics as our single index. (A big index needs
several shards; then the `dfs_query_then_fetch` search type gathers the
statistics from all shards first, at the cost of an extra round trip.)

**The same BM25.** The index's default similarity is BM25 with our `k1` and
`b`. They are *static* index settings: changing them means closing the
index, updating its settings and opening it again (no reindexing is needed,
since BM25 only uses them at search time). So the engine treats them as part
of the index: it refuses a search that asks for other values, and refuses to
reuse an index that has other ones. It sends them as floats: JSON writes 1
and 1.0 differently, and `k1=1` must make the same index as `k1=1.0`.

**Only our own index is reused.** An index that scores differently would
quietly give other results. So the engine checks an existing index before it
reuses it:

- *Who made it.* The engine stores a fingerprint (a SHA-256 hash) of its
  settings and mappings in the index, in the mapping's `_meta`, a place for
  an application's own notes. An index made by hand has no fingerprint. One
  made with another analyzer, other fields or other k1 and b has another
  one, and so has one made by a version of this code that builds other
  settings or mappings.
- *What it is now.* The fingerprint only says how the index was made, and
  the `_meta` stays when the index changes. k1, b and the analyzers can be
  changed on a closed index, and a field's `search_analyzer` or `norms` on an
  open one. So the engine also reads the live settings and mapping. It wants
  one shard, our k1 and b, and exactly our analysis settings and mapping.
  Elasticsearch returns every setting as text (`"255"`, not `255`), and it
  fills some defaults into a mapping. So `flat_settings()` writes our
  settings as that text, and `index_mappings()` writes the mapping with
  those defaults. Then a plain equality test compares them.

**`combined_fields` for BM25F.** There are two families of multi-field
queries, and the difference is a classic interview topic:

- *Field-centric*, like `multi_match` with `best_fields`: score each field
  on its own, then keep the best (or add them up, with `most_fields`). Its
  `"operator": "and"` means "all words in the **same** field".
- *Term-centric*, like `combined_fields`: treat the fields as one big field,
  which is exactly BM25F. "and" means "all words, in any field".
  `multi_match` with `cross_fields` is term-centric too, but it still scores
  each field on its own, with blended statistics, instead of computing BM25F.

Our engine is term-centric, so the words go to `combined_fields`, with the
weights written as `title^3.0`. It runs Lucene's `CombinedFieldQuery`, whose
statistics and length rounding chapter 2.4 copied. Like it, both engines
require every weight to be at least 1.

### 4.3 What a real product adds

- **Bulk loading.** `index_documents` starts a new bulk request every 500
  documents, or sooner, once a request holds 10 MiB of documents. A document
  may be 10 MiB at most, so a request holds less than 20 MiB of documents,
  far below the 100 MB that Elasticsearch accepts. It uses the `create`
  action, so a duplicate id is an error instead of a silent overwrite. The
  index must exist first; otherwise Elasticsearch would create one by
  itself, with its default analyzer. It must also be our own index, checked
  as in 4.2: a load never fills an index made another way, and never marks
  one as ours.
- **A load that fails or stops.** A bulk load is not atomic: when one fails,
  Elasticsearch keeps the requests sent before, and every good document of
  the failing request, even those after the bad one (4.4 compares this with
  `InvertedIndex.add_many`). So just before a load sends its first request,
  the engine marks the index unfinished in its `_meta`. It does not reuse
  the index until a load has finished, even after a crash. A document that
  our own check refuses stops the load before its request is sent; if no
  request has gone out yet, the index is left as it was. A load that
  finishes records in `_meta` how many documents the index holds, and the
  engine reuses the index only while it holds that many. This also catches
  a copy: the `_reindex` API copies documents into an index made with our
  mapping, `_meta` included, and a copy that stopped part-way holds fewer.
  The command line also deletes a half-built index, on an error or on
  Ctrl-C.
- **Rebuilding with `--reindex`.** The command line reads and checks the
  whole data file (`check_documents`) before it deletes the old index. The
  check refuses what Elasticsearch would refuse, as far as we can know it
  beforehand: a field name that is blank, starts with `_` (Elasticsearch's
  own fields, like `_id`) or holds a `.` (a path into an object, which can
  clash with a mapped field like `title.complete`); a category of more than
  256 characters (Lucene refuses a keyword over 32,766 bytes); text with a
  lone surrogate, which JSON can hold but UTF-8 cannot encode; and a
  document of more than 10 MiB as JSON. Some refusals only the server
  knows: a full disk, a read-only index, a timeout, or a lower
  `http.max_content_length`. Those can still fail a `--reindex` after the
  old index is gone. A production system avoids that: it loads a new index,
  moves an alias from the old index to the new one, and only then deletes
  the old one. Searches go through the alias, so they never see a
  half-built index.
- **Facets.** A `terms` aggregation counts the matches per category. The
  category filter goes in `post_filter`, which runs *after* the counting, so
  the counts still show every category and the user can switch with one click.
  A filter inside the query would also shrink the counts.
- **Highlighting.** Elasticsearch returns snippets with the matches wrapped in
  `<mark>`. With `"encoder": "html"` it escapes the document text first, so a
  document containing `<script>` cannot inject code into a results page. It
  refuses to highlight past the first million characters of a field and fails
  the whole search, unless the request sets `max_analyzed_offset` to at most
  that limit (we send 999,999): then it only highlights the start of a longer
  field.
- **Autocomplete.** The title also has a `search_as_you_type` sub-field, which
  indexes word prefixes and two- and three-word shingles. A `bool_prefix`
  query matches every typed word exactly, except the last one, which may be
  a prefix: "inverted ind" finds "Inverted index". Its operator is "and", so
  every word must match; by default one of them would be enough.
- **"Did you mean".** A **term suggester** per word on a `spelling` field
  that holds every field's words, unstemmed. It allows the same number of
  typos as our `SpellingIndex` (fuzziness `AUTO`). Because that field is not
  stemmed, the same request also counts the documents each word matches in
  the searched fields: a word that matches is known and stays as it is, as in
  our engine ("analyzer" is fine when the index has "analyzers").
- **Unknown fields.** The mapping is `"dynamic": "false"`: a field we did not
  map (like `url`) is stored and returned, but not indexed. Otherwise every
  new field name in the data would add a mapping, until the index reaches
  `index.mapping.total_fields.limit` (1,000 fields) and refuses documents with
  new fields: a "mapping explosion".
- **Ties.** Lucene returns equal scores in index order, our engine by
  document id. The id is also indexed as a `keyword`, and the search sorts by
  score and then by id, so both engines keep the same documents when `k`
  cuts through a tie. That needs equal scores to *be* equal in both engines,
  to the last bit. Computed in 64-bit floats and rounded to 32 bits at the
  end, a third of our scores were one 32-bit step away from Elasticsearch's,
  and among thousands of nearly equal scores some documents swapped places.
  So our engine computes in Lucene's own 32-bit steps (2.4): its scores are
  Elasticsearch's, and so are its ties. A live test checks this on 1,500
  random documents built to be full of near ties. One gap is left: with three
  or more fields, Lucene adds the fields' weighted frequencies in an order set
  by its own heap, so a score can rarely differ in its last bit.

### 4.4 Where the two engines differ, on purpose

| | From scratch | Elasticsearch |
|---|---|---|
| Typos (`fuzzy`) | corrects each word to the one closest known word, then searches | expands each word to the indexed terms within the allowed edits and scores them all |
| Phrase on several fields, or with a weight other than 1 | BM25F with the phrase count | the best field's score, multiplied by its weight |
| TF-IDF | yes | no: Elasticsearch 9 has no built-in TF-IDF similarity (a `scripted` similarity could compute one) |
| Typos of two swapped letters ("rnak") | two edits | one edit (a transposition), so short words get more fixes |
| Fuzzy phrases | yes | not offered: phrase queries have no fuzziness, and intervals or span queries, which do, score differently |
| "Did you mean" with a wrong first letter and one more typo ("xlastisearch") | corrects it | no suggestion: Lucene's spell checker keeps the first letter when it looks two edits away |
| "Did you mean" between two words the same number of edits away | the one that occurs more often | the one with the higher score, 1 - edits / (length of the shorter word): for "balt", "bolt" (0.75) beats "bat" (0.67) even when "bat" is in more documents; between equal scores, the one in more documents |
| A failed load | `add_many` keeps the documents before the bad one, and none after it | the failing bulk request still indexes its good documents, even after the bad one; a document our own check refuses stops the load before its request is sent. Once a request has gone out, the index is marked unfinished and not reused |

Everything else gives the same results with the same scores, bit for bit:
words in OR and AND mode, any field weights, and phrases on one field with
weight 1 (with three or more fields, rarely one bit off: see Ties in 4.3).
Typos are a good example of a design choice rather than a right answer:
correcting first is what web search engines do ("Showing results for...");
expanding is what Lucene's `FuzzyQuery` does.

### 4.5 Testing code that talks to a server

The engine is split the way many professional systems are: a **functional
core** of pure functions (`es_dsl.py`) and a thin **imperative shell** that
does the input and output (`es_engine.py`). Each layer gets its own tests:

1. **Pure functions** (`tests/test_es_dsl.py`): build a request and look at
   the dict. Fast, and no server needed.
2. **A fake client** (`tests/fake_es.py`, used by `test_es_engine.py` and
   `test_cli_es.py`): a small class with the methods the engine calls. It
   records what was sent and returns canned answers, including errors such
   as a 404 or a refused connection. This checks the shell's logic: bulk
   chunking, reading responses, error messages. A fake is only as good as
   its answers, so the settings and mapping it returns for our index were
   recorded from a live server, and an integration test checks that the
   server still answers the same.
3. **The real thing** (`tests/test_es_integration.py`, marked `integration`):
   the 25 sample documents go into both engines, and 40 word queries (OR and
   AND, four weightings) must return the same documents in the same order,
   with the same 32-bit scores. So must 40 queries on 1,500 random documents
   built to be full of near ties.
   Without a server these tests are skipped; in CI, `REQUIRE_ES=1` turns a
   missing server into a failure, so they can never be skipped silently.

The **golden file** from chapter 2 now comes from these same settings and
queries: `scripts/make_parity_golden.py` builds its index with
`index_settings()` and `index_mappings()` and its queries with
`build_query()`. Recording it again gave identical scores.

In CI, the `integration` job starts Elasticsearch as a **service container**
next to the job. It is the same image as `docker-compose.yml`, pinned by
digest, and `tests/test_repo_config.py` fails if the two ever drift apart.
The release workflow starts the same container, so a tag whose integration
tests fail is never released.

### 4.6 A second, lighter backend

`searchengine/elasticsearch.py` talks to the same Elasticsearch in another
way. It came with PR #10, before `es_engine` was merged, and it is the
backend of the demo video. Putting the two side by side is a lesson in
trade-offs:

| | `ElasticsearchEngine` (`searchengine/es_engine.py`) | `ElasticsearchIndex` (`searchengine/elasticsearch.py`) |
|---|---|---|
| HTTP | the official `elasticsearch` client, an optional extra | `urllib`, from the standard library |
| The index | one that `--engine es` and the web page keep between runs, checked against a fingerprint before it is reused (`searchengine-bench` makes a new one and deletes it) | the one you name, or `temporary()`: a new index with a random name, deleted afterwards |
| Requests | built as plain data by `es_dsl`, and tested as data | built in the same module as the HTTP calls, and tested through the requests sent |
| Answers | hits with highlights, facets, the total, "did you mean" | hits, category counts and explanations |
| A category filter | a `post_filter`: the counts still cover every category | a `bool` filter in the query: the counts cover only the chosen one (exercise 4 below) |
| Used by | `--engine es`, the web page, `searchengine-bench` | `--es-url` alone, `scripts/benchmark_scifact.py` |

Both make the same analyzer, the same BM25 and one shard, so they score
alike. A unit test checks that the two indexes have the same analyzer
steps, map the title and the body alike, and use the same BM25
parameters, and a live test runs the golden cases of chapter 2 through
`ElasticsearchIndex` and gets the recorded scores back exactly, in the same
order. (Codex's own live test allows a relative difference of 1e-6.) PR #10
also pointed `scripts/make_parity_golden.py` at `index_definition()`, but
did not record the golden file again: the file it shipped had been
recorded with the script's own copy of the same analyzer. The file is now
recorded with `es_dsl`'s definitions (4.5), and the live test above shows
that an index made by `index_definition()` gives back exactly the recorded
scores.

**Why a temporary index?** Each run starts from nothing, so no index left by
an earlier run, with older data or other settings, can change the answer.
Two runs at once cannot get in each other's way either, because each index
has a random name (`searchengine-` and a UUID). The price is time: every
run loads the whole data file again. That is fine for the 25 sample
documents or for one benchmark run, and wrong for a search box, which is
what `es_engine`'s lasting index is for, and why it checks so carefully that
an index it finds is one it made.

**Cleaning up, whatever happens.** `temporary()` is a context manager: the
code after its `yield` sits in a `finally`, so the index is deleted when the
search fails, and on Ctrl-C too. The command line's `fill_index` follows the
same rule: it never leaves a half-built index behind.

**Bounded batches.** `add_many` streams the documents in bulk requests of at
most 500 documents or 16 MiB, whichever comes first, and refuses a single
document bigger than that. Given a stream, such as `load_jsonl`'s, its
memory stays bounded whatever the file's size, and no request is larger
than Elasticsearch accepts (100 MB by default). The command line gives it a
list instead: it checks every document before the first request, as
`--engine es --reindex` does, and reading the file a second time would not
work when `--data` is a pipe.

**A server that is not there, or is not Elasticsearch.** Because the
command line checks the documents and the query first, bad input gets its
own message and no index is made for it. What fails after that is the
server's doing, and gets one line that names the URL. Which line depends
on what Python raises, and that is worth knowing:

- While `urllib` connects and sends, it wraps every `OSError` in a
  `URLError`, whose `reason` says what happened. A refused connection means
  that nothing is listening, and gets the hint to start Elasticsearch, as
  with `--engine es`. Anything else (a host name that does not resolve, a
  certificate that does not verify, a reset in the middle of a large load,
  a timeout) is printed as it is, because starting a server would not help.
- What is raised while the answer is read is not wrapped: a reset or a
  timeout arrives as a plain `OSError`, and is printed the same way.
- An HTTP error status, from Elasticsearch or from another web server on
  the port, becomes the backend's own `OSError`, with up to 2,000 bytes of
  the answer. Most servers send an HTML page of many lines
  (`python -m http.server` answers a `PUT` with 501), and `repr()` keeps it
  on one.
- A program that does not speak HTTP makes `http.client` raise an
  `HTTPException`, which is not an `OSError`. An answer that is not JSON
  raises `json.JSONDecodeError`, or `UnicodeDecodeError` when it is not
  even UTF-8. JSON that is not Elasticsearch's fails where the backend
  reads it: a `KeyError` for a missing field, a `TypeError` for a list or
  `null` where it reads an object, an `AttributeError`, or a
  `StopIteration` for a bulk answer that reports errors but names none.
  The command line says that the server "did not answer as Elasticsearch
  does". Since the input was checked first, a `TypeError` here can only
  come from the answer.

The results are printed after all that, outside the `try`, so that a closed
pipe (`searchengine … | head -1`) is not blamed on the server either.

**Testing it without a server.** Its tests replace `urlopen` with a function
that records each request and hands back a canned answer (pytest's
`monkeypatch`). That is the fake-client layer of 4.5 one level lower: a
stand-in for HTTP itself rather than for a client library. The assertions
then read the requests: the method, the URL, the JSON body.

### Try it

```bash
docker compose up -d --wait                # Elasticsearch on localhost:9200
pip install -e ".[es]"
searchengine --engine es "inverted index"  # creates and fills the index once
searchengine --engine es --category ranking "bm25"
searchengine --engine es --explain "bm25 ranking"
searchengine --engine es "elastisearch"     # did you mean, from the term suggester
searchengine --es-url http://localhost:9200 --autocomplete "inverted ind"   # a temporary index (4.6)
make integration                            # both engines side by side, and both backends
```

### Interview questions you can now answer

- *Why can the same document get different scores on different shards?* Each
  shard computes N, df and avgdl from its own documents. Use one shard or
  `dfs_query_then_fetch` when exact scores matter.
- *`multi_match` or `combined_fields`?* `multi_match` with `best_fields` or
  `most_fields` is field-centric: each field scores on its own.
  `combined_fields` is term-centric and treats several fields as one (BM25F).
  `multi_match` with `cross_fields` is term-centric too: it blends each
  word's statistics across the fields, but still scores each field on its own
  and keeps the best field's score for each word.
- *`text` versus `keyword`?* `text` is analyzed into terms for full-text
  search; `keyword` is one exact value, for filters, sorting and aggregations.
- *Query, filter or `post_filter`?* A query scores; a filter only includes or
  excludes, and can be cached; `post_filter` runs after the aggregations.
- *When can a new document be found?* After a refresh makes its segment
  searchable: Elasticsearch is "near real-time".
- *How do you test code that calls a server?* Pure request builders, a fake
  client for the logic, and a few integration tests against the real server.
- *How do you rebuild an index without losing the old one?* Load the new
  data into a new index and check it. Then move an alias from the old index
  to the new one, in one request, and only then delete the old index.
  Searches use the alias, so they never see a half-built index.
- *When would you search a temporary index rather than a lasting one?* When
  each run must start clean and runs must not share state: tests, benchmarks,
  one-off jobs. It costs a full load every time, so not for live search.

### Exercises

1. Create the index with `"number_of_shards": 3` and run the integration
   tests. Which ones fail, and why? Then search with
   `search_type="dfs_query_then_fetch"`.
2. Change `build_query` to use `multi_match` with `best_fields` instead of
   `combined_fields`. Which integration tests fail, and how do the top results
   change for "inverted index"?
3. Add a `synonym` token filter (for example "es" and "elasticsearch") to
   the Elasticsearch analyzer, and the same expansion to our engine. What
   must change in both so the parity tests still pass?
4. Move the category filter from `post_filter` into the query as a `bool`
   `filter`. What happens to the facet counts?
5. Run `searchengine --engine es "elastisearch"` and then with `--fuzzy`.
   Compare the results with `--engine scratch`, and explain the differences
   using 4.4.
6. Make `spelling.edit_distance` count two swapped neighbouring letters as
   one edit (the "optimal string alignment" distance), as Lucene does. Then
   "rnak" gets the same suggestion from both engines: add an integration
   test that shows it.
7. Time `searchengine --es-url http://localhost:9200 "inverted index"` and
   `searchengine --engine es "inverted index"` (run the second one twice).
   Where does the temporary index spend its time? Then load the sample data
   into an `ElasticsearchIndex` once, from Python, and time a search alone.

---

## Chapter 5: Measuring search quality on SciFact

Chapters 2 and 4 built two engines that agree with each other. Agreeing is
not the same as being good. This chapter measures how good they are, on a
benchmark that research papers use, and how fast they are. It also shows how
to tell a real improvement from luck, and how CI stops the numbers from
slipping.

### What was built

- `searchengine/evaluation.py`: judged queries, the five standard metrics
  (nDCG, MRR, precision, recall, average precision), `evaluate()` for a
  whole run, and a paired randomization test that says whether two systems
  really differ.
- `searchengine/datasets.py`: loaders for judged queries and for SciFact, and
  `fetch_scifact()`, which downloads SciFact and checks it against a pinned
  SHA-256 checksum.
- `searchengine/benchmark.py`, the `searchengine-bench` command. It runs five
  *systems* (an engine and a way of searching), scores and times each one,
  and writes the report as Markdown and JSON. With `--check` it fails when a
  quality score has moved since a recorded report.
- `ElasticsearchEngine.rank()`: a lean request that returns only ids and
  scores, with a `best_fields` query to compare against.
- `searchengine/data/sample_queries.jsonl`: 12 judged queries for the sample
  documents, so the benchmark runs without a download.
- `benchmarks/scifact.json` and `benchmarks/scifact.md`: the recorded results.
- A CI job that runs both engines on SciFact on every push, and fails if any
  quality score moves.
- `scripts/make_trec_eval_golden.py`, which records trec_eval's own scores
  for 200 random rankings in `tests/data/trec_eval.json`. Our metrics must
  agree with every one of them.

`scripts/benchmark_scifact.py` reached main first, with PR #10: a smaller
benchmark of nDCG@10, Recall@10, and the median and 95th percentile of the
query times for both engines, on BEIR's copy of SciFact. Its first run, on a Windows laptop, is the one in
the demo video ([docs/scifact-benchmark.md](docs/scifact-benchmark.md)), and
it agrees with the recorded run of `searchengine-bench` on quality: nDCG@10
is 0.6860 for both engines in both.

### 5.1 How search quality is measured

You cannot measure "good" without saying what the right answers are. A
**test collection** does that, with three parts:

| Part | What it is | In SciFact |
|---|---|---|
| Documents | what the engine searches | 5,183 abstracts of scientific papers |
| Queries | what users ask | 300 claims, like "0-dimensional biomaterials show inductive properties." |
| Relevance judgments ("qrels") | for each query, the documents a person judged relevant, with a grade | the abstracts each claim cites |

A **run** is what an engine returns: a ranked list of document ids for every
query. A metric compares the run with the judgments and gives a number from 0
to 1. Scoring a fixed collection offline like this is called the **Cranfield
paradigm**, after the experiments at Cranfield in the 1960s. TREC and BEIR
work this way.

Our own format for judged queries is JSON Lines:

```json
{"id": "q2", "query": "default ranking function in Elasticsearch", "relevant": {"2": 2, "3": 1, "5": 1}}
```

Grade 2 means highly relevant (document 2, "BM25 ranking function"), grade 1
relevant ("TF-IDF", "Apache Lucene"). A document that is not listed counts as
not relevant. That rule is a weakness of every test collection: a good
document that nobody judged counts as a wrong answer.

### 5.2 The metrics, by hand

Our engine's top 5 for q2:

| Rank | Document | Grade |
|---|---|---|
| 1 | 2, BM25 ranking function | 2 |
| 2 | 4, Elasticsearch | 0 |
| 3 | 5, Apache Lucene | 1 |
| 4 | 14, Faceted search | 0 |
| 5 | 13, Autocomplete | 0 |

| Metric | The question it answers | q2, top 5 |
|---|---|---|
| **Precision@k** | how much of the top k is relevant? | 2 of 5 = 0.40 |
| **Recall@k** | how many of the relevant documents are in the top k? | 2 of 3 = 0.67 |
| **Reciprocal rank** | how far down is the first relevant one? 1 / its rank | 1 / 1 = 1.00 |
| **Average precision** | the precision at each relevant document found, summed, divided by the number of relevant documents | (1/1 + 2/3) / 3 = 0.56 |
| **nDCG@k** | are the best documents at the top? It uses the grades | 2.5 / 3.13 = 0.80 |

Averaged over all the queries, reciprocal rank becomes **MRR** (mean
reciprocal rank) and average precision **MAP** (mean average precision).

**nDCG**, normalized discounted cumulative gain, is the main metric of BEIR
and of most web search work, because it is the only one of the five that
uses the grades. Each document's gain is its grade, and its rank r divides
the gain by log2(r + 1), so lower ranks count less:

```
DCG@5  = 2/log2(2) + 0/log2(3) + 1/log2(4) + 0 + 0 = 2 + 0.5        = 2.5
IDCG@5 = 2/log2(2) + 1/log2(3) + 1/log2(4)          = 2 + 0.63 + 0.5 = 3.13  (the best order)
nDCG@5 = DCG@5 / IDCG@5                                              = 0.80
```

Dividing by the ideal DCG puts every query on the same scale, from 0 to 1,
whether it has one relevant document or fifty.

Details like these decide whether your numbers can be compared with
published ones, so we follow **trec_eval**, the program TREC and BEIR score
with:

- The gain is the grade itself. Some papers use 2^grade - 1, which rewards
  highly relevant documents more. With grades 0 and 1 only, as in SciFact,
  the two agree.
- Recall and average precision divide by *all* the query's relevant
  documents, so a missed one counts as 0.
- A judged query the run has no answer for scores 0 and still counts, as with
  `trec_eval -c`. Otherwise an engine could look better by failing on the
  hard queries.

The report uses two cutoffs. **k = 10** for nDCG, MRR and precision, because
people look at the first page. **depth = 100** for recall and MAP: whether a
slower re-ranker, given our top 100, would have the right documents to work
with.

`test_scores_match_trec_eval` checks all five metrics against trec_eval's own
scores for 200 random judged queries and rankings, recorded once with
`pytrec_eval` by `scripts/make_trec_eval_golden.py`. Hypothesis tests check
the rules every metric must follow: each score is between 0 and 1, putting
the relevant documents first and the best grades first is a perfect score,
and nothing after position k changes a score cut at k.

### 5.3 SciFact and BEIR

**SciFact** (Wadden et al., EMNLP 2020) was made for checking scientific
claims. Annotators rewrote sentences that cite papers into claims, and each
claim keeps the abstracts its sentence cited: those are the documents to
find. Claims are short (12.5 words on average) and abstracts long (about 200
words), and they often use different words for the same thing. A claim about
"phosphatidylinositide 3-kinase" inhibitors cites three abstracts that only
ever say "PI3K". That is the **vocabulary mismatch** problem, and an engine
that matches words, like ours, cannot solve it: in 25 of the 339 judged
(claim, abstract) pairs, the abstract is not in our top 100.

**BEIR** (Thakur et al., NeurIPS 2021) gathers retrieval benchmarks from many
fields, so that a model can be tested on data it was not trained on, with
nDCG@10 as its main metric. SciFact is one of them. BEIR's SciFact test set is
SciFact's 300 *dev* claims, because the test claims come without published
judgments, and every one of its 339 judged pairs has grade 1. Our loader
does the same: the title stays the title, the abstract's sentences are joined
into the body, and each cited abstract is a relevant document with grade 1.

The data is **downloaded, not copied** into this repository, because SciFact
is shared under CC BY-NC 2.0. `fetch_scifact` checks the archive's SHA-256
against a pinned value before it unpacks anything, so every run uses exactly
the same data and a changed file is refused. It unpacks only the three files
it needs, under names it chooses, so an archive cannot write outside its
folder.

### 5.4 Is the difference real?

On the 300 claims, BM25F with the title counted three times scores 0.6860,
and with equal weights 0.6798. Is the title weight better, or was it lucky on
a few claims? Each claim's nDCG can be anywhere from 0 to 1, so a difference
of 0.006 in the mean could be noise.

A **paired randomization test** answers that. *Paired*, because both systems
answer the same queries, so we compare them query by query. If the two
systems were equally good, which one got a query's higher score would be luck,
and swapping the two scores would change nothing. So:

1. Take each query's difference: first system minus second.
2. Many times (10,000 here), flip the sign of each difference at random, and
   add them up.
3. The **p-value** is the share of those totals that are at least as far from
   zero as the real one.

```python
observed = abs(sum(differences))
extreme = 0
for _ in range(trials):
    flipped = sum(d if random_bit() else -d for d in differences)
    if abs(flipped) >= observed:
        extreme += 1
p = (extreme + 1) / (trials + 1)  # the real order counts as one of the orders
```

A small p, below 0.05 say, means random swaps rarely do as well, so the
difference is unlikely to be luck. Smucker, Allan and Carterette (CIKM 2007)
compared the significance tests used in information retrieval and recommend
this one: it assumes nothing about how the scores are distributed. Our seed is
fixed, so the same scores always give the same p.

Three cautions:

- **p is not the size of the effect.** With enough queries, a tiny difference
  becomes "significant". Report the difference and p together.
- **Many comparisons.** At 0.05, one comparison in 20 looks significant by
  luck alone. Our report makes four comparisons with row 1, so treat a p near
  0.05 with care. A Bonferroni correction would ask for 0.05 / 4 = 0.0125.
- **Few queries prove little.** On the sample data's 12 queries, equal weights
  differ from title x3 on one query only, and TF-IDF on three, by amounts that
  almost cancel out. The test gives p = 1.0 for both. With one differing
  query, flipping its sign cannot bring the total closer to zero, so every
  random order is as extreme as the real one.

### 5.5 Measuring speed fairly

A perfect ranking that takes ten seconds is useless, so the benchmark times
every query too, with these precautions:

- **Warm up first.** The first queries pay for things the later ones do not:
  loading code, filling caches, opening the connection to Elasticsearch, and
  the Java virtual machine compiling the code it runs most. The first 20
  queries run once, untimed.
- **Report the tail, not just the average.** The mean and the median describe
  a typical query. p95 and p99 are the times that 5% and 1% of the queries
  exceed. Users notice the slow ones, and a page that waits for 100 servers
  waits for the slowest. "The Tail at Scale" (Dean and Barroso, 2013) is the
  classic read on why.
- **Time what you compare.** `rank()` sends a lean request: no document text
  (`"_source": false`), no snippets or facet counts, and
  `"track_total_hits": false`, because counting every match costs time and a
  ranking does not need the count. Our engine is timed the same way: one call
  of `search` per query.
- **Two clocks for Elasticsearch.** The time seen from Python includes the
  client, the HTTP round trip and the JSON. Elasticsearch's own `took` covers
  only the search, in whole milliseconds. The difference is the price of the
  network and the client.
- **Do not fail CI on speed.** Times depend on the machine and on whatever
  else runs on it. The report shows them, but `--check` compares quality only.

The percentiles come from `statistics.quantiles(times, n=100,
method="inclusive")`, which interpolates between the measured times.

### 5.6 The results

| System | What it is |
|---|---|
| BM25F, title x3 | our engine as it ships: title words count three times |
| BM25F, equal weights | our engine, with title and body counted alike |
| TF-IDF, title x3 | our engine, with chapter 2's classic formula |
| combined_fields, title x3 | Elasticsearch, with the same BM25F as row 1 |
| best_fields, tie_breaker 0.5 | Elasticsearch, with the query the BEIR toolkit sends: each field scored on its own, then the best field's score plus half of the other's |

The recorded run (`benchmarks/scifact.md`), on the 300 dev claims:

| System | Engine | nDCG@10 | MRR@10 | P@10 | Recall@100 | MAP@100 | p (nDCG vs row 1) |
|---|---|---|---|---|---|---|---|
| BM25F, title x3 | scratch | 0.6860 | 0.6505 | 0.0900 | 0.9276 | 0.6450 |  |
| BM25F, equal weights | scratch | 0.6798 | 0.6442 | 0.0893 | 0.9276 | 0.6393 | 0.1305 |
| TF-IDF, title x3 | scratch | 0.6524 | 0.6138 | 0.0873 | 0.9092 | 0.6071 | 0.0003 |
| combined_fields, title x3 | es | 0.6860 | 0.6505 | 0.0900 | 0.9276 | 0.6450 | 1.0000 |
| best_fields, tie_breaker 0.5 | es | 0.6904 | 0.6564 | 0.0907 | 0.9142 | 0.6501 | 0.5130 |

| System | Engine | Mean ms | Median ms | p95 ms | p99 ms | Inside Elasticsearch, median ms |
|---|---|---|---|---|---|---|
| BM25F, title x3 | scratch | 9.85 | 9.56 | 17.84 | 21.44 |  |
| BM25F, equal weights | scratch | 9.92 | 9.49 | 18.64 | 22.10 |  |
| TF-IDF, title x3 | scratch | 6.07 | 5.61 | 11.81 | 14.59 |  |
| combined_fields, title x3 | es | 6.00 | 5.56 | 7.94 | 13.95 | 4.00 |
| best_fields, tie_breaker 0.5 | es | 6.16 | 5.95 | 7.87 | 8.95 | 4.00 |

What they say:

- **The two engines agree on a real benchmark.** Our BM25F and Elasticsearch's
  `combined_fields` get the same quality to every digit shown, and p = 1.0
  because no claim's score differs. Compared directly, the two runs are
  identical: for all 300 claims, both engines return the same 100 documents
  in the same order. Chapter 4 showed this on 25 documents; this is 5,183.
- **The title weight does not clearly help.** Equal weights score 0.006 less,
  with p = 0.13: we cannot tell that from luck.
- **BM25 beats TF-IDF.** TF-IDF scores 0.034 less, with p = 0.0003. Abstracts
  are long, and this is what BM25's saturation and length normalization
  (section 2.4) are for.
- **`best_fields` is level with BM25F.** Its nDCG@10 is 0.004 higher, with
  p = 0.51, and its recall@100 is lower: 0.914 against 0.928.
- **Published numbers need their settings.** The BEIR paper reports an
  nDCG@10 of 0.665 for BM25 on SciFact. That comes from Anserini, a toolkit
  built on Lucene, with k1 = 0.9 and b = 0.4, and the title and text as
  separate fields. The BEIR toolkit's own Elasticsearch search sends the
  `best_fields` query above, with Elasticsearch's built-in `english`
  analyzer. Our systems use k1 = 1.2 and b = 0.75, Elasticsearch's defaults,
  and chapter 2's analyzer. "BM25" is a family, not one number: the analyzer,
  k1 and b, and the way fields are combined all move the score. That is why a
  paper must state them, and why we compare our systems on the same data, in
  the same run.
- **Speed.** Elasticsearch answers in 5.6 ms at the median, and our engine in
  9.6 ms. At p99 it is 14 ms against 21 ms. About 4 ms of Elasticsearch's
  time is the search itself; the rest is the client and the round trip.
  TF-IDF is our fastest system because it ignores document length, while
  BM25F works out the length part of every matching document, rounded the
  way Lucene stores it, in 32-bit steps (once per query, for all of them at
  once: section 2.4). Loading the 5,183 documents took 4.8 s into our index,
  and 3.1 s into Elasticsearch.

These times come from one run on one machine. Run the benchmark yourself and
yours will differ; the quality scores will not.

### 5.7 Keeping the numbers honest

A benchmark run once is a claim. A benchmark that CI runs on every push keeps
the claim true.

- `benchmarks/scifact.json` holds the recorded report. The `benchmark` job in
  CI downloads SciFact (its checksum pinned), runs both engines, and
  `--check benchmarks/scifact.json` fails if any quality score has moved by
  more than 0.0001, or if a system is not in the recording. The tables appear
  on the job's summary page, and the JSON is kept for 30 days.
- A change that is *meant* to move quality, a better analyzer for example,
  records the report again in the same pull request (CONTRIBUTING.md says
  how). The diff of `benchmarks/scifact.json` then shows the reviewer exactly
  what moved.
- The benchmark makes its own Elasticsearch index and deletes it afterwards,
  even when the run fails. It refuses an index that already exists, because
  that may hold someone's data.

### Try it

```bash
searchengine-bench                           # our engine, the sample data's 12 judged queries
docker compose up -d --wait                  # Elasticsearch, for the rest
searchengine-bench --engine both             # both engines on the sample data
searchengine-bench --scifact datasets/scifact --download --engine both   # SciFact, under a minute
make scifact                                 # the same, checked against benchmarks/scifact.json
searchengine-bench --scifact datasets/scifact --split train --queries 100
```

### Interview questions you can now answer

- *How do you measure search quality offline?* With a test collection
  (documents, queries and graded judgments), a run for each system, and
  metrics such as nDCG@10.
- *nDCG, MAP or MRR?* MRR when one good answer is enough, like a question
  with one right page. MAP when every relevant document matters and the
  judgments are yes or no. nDCG when the judgments are graded and the top
  positions matter most.
- *Why normalize DCG?* So that every query counts on the same scale, and the
  queries with many relevant documents do not dominate the mean.
- *Your change raised nDCG@10 from 0.686 to 0.690. Ship it?* Not on that
  alone. Test it with a paired test over the queries (here p = 0.51: it could
  be luck), look at the other metrics (recall@100 fell), and then test it
  online, with real users.
- *Why report p99 latency?* The mean hides the slow tail that users notice,
  and a request that fans out to many servers waits for the slowest one.
- *What are the limits of offline evaluation?* The judgments are incomplete
  (a good document nobody judged counts as wrong), the queries may not look
  like real traffic, and it says nothing about how users behave. Online A/B
  tests and click metrics measure that.
- *How do you stop quality from slipping?* Record the benchmark, fail CI when
  a score moves, and record it again on purpose, in review.

### Exercises

1. Add systems with the title weight at 2 and at 5. Which is best on the dev
   claims? Then run them on the train claims (`--split train`). Does the
   winner hold? Tuning on the data you report on is overfitting.
2. Try BEIR's k1 = 0.9 and b = 0.4 in our engine (`SearchOptions(k1=0.9,
   b=0.4)`). Does nDCG@10 move towards 0.665? Is the change significant?
3. Index SciFact in Elasticsearch with its built-in `english` analyzer, and
   run the `best_fields` query on it. How much does the analyzer alone change
   nDCG@10?
4. Write a paired t-test and compare its p-values with the randomization
   test's. When do they disagree?
5. Add a 95% bootstrap confidence interval for each system's nDCG@10:
   resample the 300 claims with replacement 10,000 times.
6. Score nDCG with the gain 2^grade - 1, and find the sample queries whose
   score changes. Why does no SciFact score change?
7. Write a test that both engines return the same top 100 for every SciFact
   claim, and run it in the CI job.

---

## Chapter 6: A web page and an API over both engines

The engines so far answer on the command line. This chapter puts them behind
a JSON API and a search page, the way a product would: type a query, see
ranked results with the matching words marked, narrow them by category,
complete titles as you type, see why each result got its score, and compare
the two engines side by side.

### What was built

- **Our engine gets what the page needs.** `InvertedIndex.search_page` adds
  the number of matches and facet counts to the hits, with a category
  filter that works like Elasticsearch's `post_filter`.
  `searchengine/highlight.py` marks the matching words and cuts snippets;
  `searchengine/autocomplete.py` completes titles. Both work as
  Elasticsearch does, and tests compare them with it.
- **`searchengine/web/`**: the API (`app.py`, with FastAPI), one interface
  over both engines (`backends.py`, `es_backend.py`), the command
  `searchengine-web` (`cli.py`), and the page itself (`static/`: one HTML
  file, one script, one stylesheet, no framework and no build step).
- **Tests in four layers** (6.6), up to a real browser.
- **A Docker image** and a Compose service that runs the page with
  Elasticsearch (6.7).

`pip install -e ".[web]"` adds FastAPI and uvicorn. The engines themselves
still need nothing outside the standard library.

### 6.1 The API

FastAPI turns typed Python functions into HTTP endpoints. Each route declares
its parameters as a Pydantic model, with their types and limits:

```python
class SearchParams(BaseModel, extra="forbid"):
    q: str = Field(max_length=MAX_QUERY_LENGTH)
    engine: Literal["scratch", "es"] = "scratch"
    page: int = Field(default=1, ge=1, le=MAX_RESULTS)
    size: int = Field(default=10, ge=1, le=MAX_PAGE_SIZE)
```

A request that breaks one of these limits gets a **422** answer listing the
problems, before our code runs. `extra="forbid"` refuses parameters the
route does not know, so a typo like `rankr=tfidf` is an error, not silently
ignored. The same types describe the API in OpenAPI form at
`/api/openapi.json`, and check what each route returns.

A limit can depend on two parameters. On Elasticsearch a fuzzy word can
cost far more than a plain one: for each fuzzy word, Elasticsearch builds an
automaton of the words within two edits of it, in each field, and 64 long
words take it seconds. So with `fuzzy=true` a query may hold at most 256
characters. A `model_validator` checks that, because it sees all the
parameters at once. On our engine the limit saves little: a plain query
makes the same spelling scan, for "did you mean", for each word the index
does not hold, so 64 such words (about 5 s on SciFact) cost it more than
any fuzzy query the limit lets through.

| Endpoint | Returns |
|---|---|
| `GET /api/search` | a page of hits (title and snippet as marked segments), the total, facets, "did you mean", the time taken |
| `GET /api/autocomplete` | titles that complete what was typed |
| `GET /api/explain` | why one document got its score |
| `GET /api/documents?id=...` | one whole document. The id goes in the query, because a path cannot carry every id: a browser reads `..` as the folder above |
| `GET /api/health` | each engine: up or down, and how many documents it holds |

Every endpoint but `/api/health` takes `engine=scratch` or `engine=es`;
`/api/health` takes no parameter and reports every engine the server runs.
Errors are mapped to status codes a client can act on: **400** for an
argument the engine refuses (too many words, say), **503** when
Elasticsearch cannot be reached, **502** when it answers with an error. The
details of a 502 or 503 go to the server's log, not to the client: an error
message can leak internals.

Paging asks the engine for the best `page * size` hits and returns the last
`size` of them. That is how Elasticsearch's `from` and `size` work too, and
why both cap how deep you can go (1,000 results here, 10,000 by default in
Elasticsearch): page 100 costs as much as one page of 1,000. Here a page
number over 1,000 breaks `page`'s own limit, a **422**; a smaller page that
still reaches past the first 1,000 results (`page * size` over 1,000) gets
a **400** from the route.

**One interface, two engines.** `backends.py` defines a `Protocol`, the
methods the API needs, and each engine gets a class with those methods that
turns its own results into the same plain dataclasses. The API never asks
which engine answered. The Elasticsearch backend lives in its own module, so
a server without Elasticsearch never imports the `elasticsearch` package.

### 6.2 Facets, snippets and autocomplete, from scratch

**Facets.** `search_page` scores every matching document once, counts the
categories of all of them, and only then applies the category filter. So the
counts still show what the other categories hold, and the user can switch
with one click, as with Elasticsearch's `post_filter` (4.3). Equal counts are
sorted by name in UTF-8 byte order, the order Lucene keeps its terms in, so
the two engines list facets identically. Both engines refuse a document whose
category is longer than the filter takes (256 characters): it would be a
facet that no one could choose.

**Snippets.** A results page shows each hit's title and a short piece of its
text with the query's words marked. `highlight.py` finds the matches with the
analyzer, the way the engine matches: the query "run" marks "Running", and a
stopword is never marked. `term_spans` is the analyzer with character
offsets and positions kept, so each term knows where its word is. The
snippet is the window of about 160 characters that holds the most different
query words (then the most matches), found in one pass with two pointers. It
starts a little before its first match, for context, and is cut between
words. Near the end of the text it starts earlier, so that it still holds
about 160 characters.

A **quoted phrase** marks only where the whole phrase occurs, as one piece
from its first word to its last, as Elasticsearch marks it: "search engine"
marks "Search-engines" in "Search-engines search", and not the last word.
The same positions that let the engine match phrases (2.5) say where a
phrase occurs: each term at the first one's position plus its offset in the
query. Occurrences that overlap ("search search" in "search search search")
merge into one mark; occurrences side by side stay two. A match longer than
the window, such as a long quoted sentence, is still marked whole: the
snippet grows to end with it, as Elasticsearch's passage always holds the
match it starts with. Up to a point: past 10,000 characters the match is
cut, maybe inside a word. And a run of overlapping occurrences is one
match here, marked whole, while Elasticsearch marks only the part of it
inside its passage, which can cut the run at either end. A later
occurrence that the window's end cuts is not marked at all here;
Elasticsearch marks it up to the end of its passage.

**Safe by construction.** A snippet is not HTML. It is a list of segments,
`[{"text": "An ", "match": false}, {"text": "inverted", "match": true}]`, and
the page builds a `<mark>` element for each match. Elasticsearch's snippets
arrive as HTML with `<mark>` tags; with `"encoder": "html"` it escapes the
document's own text first, so `from_marked_html` can split on our tags and
unescape the rest into the same segments.

**Autocomplete.** `TitleCompleter` keeps an inverted index of title words
and the same words in sorted order. Every word typed so far must be in the
title, and the last one may be a prefix: all words that start with "inv" sit
next to each other in the sorted list, so a binary search (`bisect`) finds
the first one. Like Elasticsearch's `search_as_you_type` field, it neither
stems nor drops stopwords: someone typing "the inv" means those words.

### 6.3 Where the two engines differ on the page

Through the API, the engines return the same hits with the same scores, the
same totals, facets and "did you mean", and mark the same words (but for the
phrases cut at a snippet's edge, in the table below). The same
titles complete a prefix when no more than `k` documents match it (`k` is
how many completions were asked for), though maybe in another order.
`tests/test_web_integration.py` checks all of it on a live Elasticsearch.
What differs, by design:

| | From scratch | Elasticsearch |
|---|---|---|
| Snippet | the ~160-character window where the query's words are thickest; a run of overlapping phrase occurrences is marked whole, up to 10,000 characters, and a phrase that the window's end cuts is not marked | the best-scoring sentence (its unified highlighter scores passages, which are sentences, with BM25); a phrase is marked only inside the passage, which can cut a run of them at either end and one phrase at its end |
| Completions | up to `k` titles: the shortest, then in alphabetical order | its first `k` hits by score, each title once, so maybe fewer than `k` titles; a one-word prefix scores every title alike, so they come in index order |
| Fuzzy search, phrases on several fields | as in 4.4 | as in 4.4 |
| Explanation | one part per word or phrase: idf, tf and the part's score | Elasticsearch's own explanation tree, as text |
| TF-IDF | yes | not offered: the page disables it |

In the sample's short texts both snippets hold the same matches. On long
abstracts they can show different passages of the same document, both with
the same words marked.

### 6.4 The page

The page is plain HTML, CSS and one JavaScript module: no framework and no
build step, so what you read in `static/` is what runs.

- **The URL holds the search** (`?q=...&category=...&page=2`).
  `history.pushState` adds an entry for each new search, so a search can be
  bookmarked or shared, and Back and Forward move between searches
  (`popstate`). The search already in the URL, run again, replaces its own
  entry (`history.replaceState`), and the skip link, which changes only the
  URL's fragment, does not search again.
- **Stale answers are dropped.** A new search aborts the one still running
  (`AbortController`), and so does going back to the start page, so a slow
  answer cannot overwrite a newer one. A click on a title aborts the
  document asked for before it in the same way, and so does a new search
  or a step Back or Forward.
- **Autocomplete follows the ARIA combobox pattern**: the input has
  `role="combobox"`, `aria-expanded` and `aria-activedescendant`, the list
  `role="listbox"`. Arrow keys move through the titles (from the box, Down
  goes to the first and Up to the last), Enter chooses one, Escape closes
  the list. `aria-activedescendant` names the title that a screen reader
  announces, so it goes when the list changes. Requests wait until typing
  pauses for 120 ms (debouncing). Escape, leaving the box, emptying it, and
  Back or Forward cancel both that wait and a request on its way, so a late
  answer cannot open the list again. A title is chosen on `mousedown`,
  before the input loses focus and closes the list.
- **Accessible**: real `<button>`s and `<label>`s, a skip link past the
  header, a status line that screen readers announce (`aria-live`), and the
  explanation as a table with column headers.
- **Comfortable anywhere**: one column on a phone. A word too long for its
  box, such as a chemical name, breaks rather than widening the page or
  hiding its end (`overflow-wrap: anywhere`). That holds in every place
  that shows words from the documents, the URL or the query: titles,
  snippets, categories, ids, the status line, "Did you mean", the
  suggestions, the comparison, the document's dialog and Elasticsearch's
  lines in "Why this score?". Our engine's table in "Why this score?"
  breaks its words only on a phone held upright (480 pixels wide or less),
  where it also gives its column of words all the room its numbers leave,
  so a word there breaks only when it cannot fit. On wider screens its
  words stay whole, and the rare word too long for the card scrolls inside
  the table's box, which never widens the page. A dark theme follows the
  system's (`prefers-color-scheme`), and there is no animation for people
  who ask for less motion (`prefers-reduced-motion`).
- **Compare the engines**: both rankings side by side, the places where they
  differ highlighted, and each score in the fewest digits that tell 32-bit
  floats apart, so equal means bit for bit. The digits are the ones
  Elasticsearch writes (Java's `Float.toString`): of the decimals that
  short, the closest to the score, and on an exact tie the one ending in an
  even digit, so 2.00390625 is written 2.0039062, not 2.0039063.

### 6.5 Security: a page that shows text nobody checked

A search page shows text from documents, and any document may hold
`<script>`. The defenses, from the inside out:

1. **No text ever becomes HTML.** The script puts text into the page with
   `textContent` and `createTextNode`, never `innerHTML`. A document's
   `<img src=x onerror=...>` is shown as those characters. A test reads the
   script and fails if it uses one of the usual ways to turn a string into
   markup: setting or adding to `innerHTML` or `outerHTML` (`=` or `+=`),
   `insertAdjacentHTML`, `document.write`, `createContextualFragment`,
   `setHTMLUnsafe`, `parseHTMLUnsafe`, `DOMParser`, or an iframe's `srcdoc`.
   Browser tests search for a document with markup in its title, text,
   category and id, and check that none of it became an element, wherever
   the page shows it: in the suggestions, the results (a phrase marked in a
   title holds markup too), the categories, the status line, the comparison
   and the document's dialog. They check the page itself, so they also catch
   a way the script check cannot see, such as `el["innerHTML"] = text`.
2. **A strict Content-Security-Policy**: `script-src 'self'` and no
   `'unsafe-inline'`, so even injected markup could not run a script; the
   browser refuses it. Scripts, styles and images come only from this server,
   and `frame-ancestors 'none'` stops other sites from framing the page
   (clickjacking).
3. **Allowed host names.** A server on `localhost` is not safe from the web:
   with **DNS rebinding**, a page on `evil.example` points its own name at
   127.0.0.1 and then reads your server as if it were its own origin. The
   server answers only requests whose `Host` header names it
   (`TrustedHostMiddleware`): by default `localhost`, `127.0.0.1` and the
   address given to `--host`, unless that address means every interface
   (`0.0.0.0` or `::`, as in the container); `--allowed-host` adds more.
   An IPv6 address is allowed as a browser writes it, in brackets: `[::1]`.
   A rebound request still says `evil.example`, and gets a 400.
4. **Listening on 127.0.0.1** by default, so other machines cannot reach it
   unless you choose `--host`.
5. **Other headers**: `X-Content-Type-Options: nosniff` (a file is only ever
   what its type says), `Referrer-Policy: no-referrer`, a
   `Permissions-Policy` that turns off camera, microphone and location, and
   `Cache-Control: no-store` on the API. Every answer carries them, even the
   500 of a crash. That needs care: Starlette always puts the middleware
   that turns an exception into a 500 outside any middleware you add, so
   `app.py` wraps the whole stack that Starlette builds instead.

There is no CORS header, so other sites' scripts cannot read the API's
answers. The interactive `/docs` page is turned off: it loads scripts from a
CDN and runs inline scripts, which the policy forbids.

### 6.6 Testing a web app, layer by layer

1. **Pure parts** (`test_highlight.py`, `test_autocomplete.py`,
   `test_facets.py`): snippets, marks, completions and facets, with
   Hypothesis checking that a snippet is always a piece of the text and marks
   only query words.
2. **The API in process** (`test_web.py`, `test_web_cli.py`): FastAPI's
   `TestClient` sends requests to the app without a server or a network;
   Elasticsearch is the fake from 4.5. `searchengine-web` is tested by
   replacing `uvicorn.run` with a stand-in that records the app.
3. **Both engines on a live Elasticsearch** (`test_web_integration.py`):
   every request goes to both engines, and the answers must agree. Texts
   built to be tricky (phrases across punctuation, side by side,
   overlapping, with a stopword inside, longer than a snippet, with
   characters HTML would read) must be marked by our engine exactly as
   Elasticsearch marks them, piece for piece. That is how the phrase marking of 6.2 was found and fixed: our
   engine used to mark every word of a phrase wherever it occurred.
4. **A real browser** (`test_web_e2e.py`, marked `e2e`): a real server runs
   in a thread, and Playwright drives Chromium through the page as a person
   would: typing, pressing keys, clicking, going back. The browser enforces
   the Content-Security-Policy, and any error the page logs fails the test.
   One test injects a script and checks that the policy stops it; another
   loads a document full of markup and checks that none of it becomes
   markup.

Browser tests have a reputation for flakiness. Playwright's `expect` waits,
up to a timeout, until what it checks is true, so a test never sleeps a
fixed time and never races the page. CI runs them with `REQUIRE_BROWSER=1`,
so a missing browser fails the job instead of skipping the tests.

**A warning we cannot fix.** Any warning fails the tests (JPL rule 10). But
FastAPI 0.165 imports a module that opentelemetry-api 1.46 deprecated, so
importing FastAPI warns, and no change of ours can stop it. Turning warnings
off would hide the next real one. Instead, `pyproject.toml` ignores exactly
that one message, says why, and says when to remove the line: once FastAPI
imports the new name. Every other warning still fails.

### 6.7 Shipping it: Docker

```bash
docker compose --profile web up -d --wait    # the page and Elasticsearch: http://localhost:8000
```

The `Dockerfile` follows the usual rules for a production image:

- **Two stages**: one builds the wheel, the other installs only the wheel
  and what the server needs. No compiler, sources or build tools end up in
  the image.
- **A pinned base image**: `python:3.13-slim@sha256:...`. A tag like
  `3.13-slim` moves; a digest names exactly one image. Dependabot proposes
  updates, and CI tests them like any other change.
- **No root**: the server runs as user `app`, so a hole in it is not root on
  the container.
- **A health check** that asks `/api/health`, so Docker, and Compose's
  `--wait`, know when the server is really up.
- **A small build context**: `.dockerignore` lets in only what the image
  needs, so datasets, virtual environments and secrets never reach it.

Inside a container, the server listens on every interface (`--host
0.0.0.0`): the port is only reachable where Docker publishes it, and Compose
publishes it on 127.0.0.1. The `web` service has a **profile**, so a plain
`docker compose up` still starts Elasticsearch alone, for the tests.

CI builds the image, starts it with Elasticsearch, and checks that the page
and both engines answer, and that the server does not run as root. It also
installs the built wheel in a clean environment and serves the page from it,
fetching each of its files, which proves the HTML, script, stylesheet and
icon are inside the package.

### Try it

```bash
pip install -e ".[web,es]"
searchengine-web                          # our engine: http://127.0.0.1:8000
docker compose up -d --wait
searchengine-web --es                     # both engines; try "Compare the engines"
curl "http://127.0.0.1:8000/api/search?q=inverted+index&engine=es"
curl -H "Host: evil.example" http://127.0.0.1:8000/api/health   # 400: not this server's name
python -m playwright install chromium     # once
make e2e                                  # the page in a real browser
```

### Interview questions you can now answer

- *How do you stop XSS on a page that shows user content?* Never build HTML
  from it: set text with `textContent`, or escape it on the server if you
  must send HTML. Then add a Content-Security-Policy without
  `'unsafe-inline'`, so a mistake cannot run a script.
- *What is DNS rebinding, and why does a server on localhost care?* A page
  makes its own domain resolve to 127.0.0.1, and the browser lets it read
  that address as its own origin. Checking the `Host` header stops it.
- *Why does deep paging get slow?* Page n of size s needs the best n * s
  results, ranked. Elasticsearch caps it at 10,000 by default; for deeper
  scrolling it offers `search_after`, which continues from the last hit's
  sort values.
- *Why a post_filter for facets?* So the counts show every category, not
  only the chosen one, and the user can switch without another search.
- *How do you test a web app?* In layers: pure functions, the API in process
  with a fake backend, the API against the real backend, and a few journeys
  in a real browser. Most tests at the bottom, few at the top: the test
  pyramid.
- *Why pin a Docker base image by digest?* A tag can move to a new image at
  any time; a digest names exactly one, so the same build gives the same
  image. A bot proposes updates, and CI tests them.

### Exercises

1. Add a "sort by" option (relevance, or title A to Z) to the API and the
   page. What does a sort by title do to the meaning of the score?
2. Make the from-scratch snippet pick the best sentence, as Elasticsearch
   does. Do the two engines now show the same snippets on SciFact?
3. Add `search_after` paging to the Elasticsearch backend, and a "more
   results" button that uses it.
4. Change `script-src 'self'` to `script-src 'self' 'unsafe-inline'`,
   inject a script as `test_the_policy_stops_an_injected_inline_script`
   does, and watch it run. (Removing `script-src` alone runs nothing:
   scripts then fall back to `default-src 'none'`, which also blocks the
   page's own script.) Put the policy back.
5. Add a test that the page has no accessibility violations, with axe-core
   injected through Playwright.
6. Measure the API's latency under load with 20 concurrent clients. Where
   does the time go: the engine, JSON, or the network?
