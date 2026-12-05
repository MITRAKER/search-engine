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
| 5 | Measuring search quality on SciFact | planned |
| 6 | Web UI and API | planned |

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
   may be at most 500 MB. Result lists are capped (1,000 hits, 50 spelling
   candidates).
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
argument, or into another module, is left to code review, and the checker's
docstring says so. Its tests show both sides for each rule: code it must
catch, and code it must leave alone, because a checker that cries wolf gets
switched off. One test runs it on this project's code.

### 3.3 CI/CD with GitHub Actions

A **workflow** (`.github/workflows/*.yml`) says *when* to run (`on:` push,
pull request, schedule, tag) and *what* to run (`jobs:`, each a list of
`steps:`). Things worth noticing in `ci.yml`:

- **Matrix**: the test job runs once per Python version (3.11 to 3.14).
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

### Try it

```bash
docker compose up -d --wait                # Elasticsearch on localhost:9200
pip install -e ".[es]"
searchengine --engine es "inverted index"  # creates and fills the index once
searchengine --engine es --category ranking "bm25"
searchengine --engine es --explain "bm25 ranking"
searchengine --engine es "elastisearch"     # did you mean, from the term suggester
pytest -m integration                       # both engines side by side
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
