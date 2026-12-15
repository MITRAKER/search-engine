# Search Engine: from scratch, and on Elasticsearch

[![CI](https://github.com/MITRAKER/search-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/MITRAKER/search-engine/actions/workflows/ci.yml)
[![CodeQL](https://github.com/MITRAKER/search-engine/actions/workflows/codeql.yml/badge.svg)](https://github.com/MITRAKER/search-engine/actions/workflows/codeql.yml)
[![Python 3.11 to 3.15](https://img.shields.io/badge/python-3.11%20to%203.15-blue)](pyproject.toml)
[![Coverage 100%](https://img.shields.io/badge/coverage-100%25-brightgreen)](.github/workflows/ci.yml)
[![Ruff](https://img.shields.io/badge/lint-ruff-261230)](https://docs.astral.sh/ruff/)
[![mypy strict](https://img.shields.io/badge/types-mypy%20strict-2a6db2)](https://mypy-lang.org/)
[![NASA/JPL Power of Ten](https://img.shields.io/badge/coding%20standard-NASA%2FJPL%20Power%20of%20Ten-0b3d91)](docs/CODING_STANDARD.md)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A search engine built twice: once from first principles in pure Python
(inverted index, BM25F ranking, phrase search, typo tolerance), and once on
Elasticsearch. Then the two are benchmarked against each other on a real
information-retrieval dataset, and served side by side on a search page.

**Highlight:** the from-scratch engine reproduces Elasticsearch's BM25
scores bit for bit: word queries over several weighted fields (BM25F,
Elasticsearch's `combined_fields`) and phrases on one field. Like Lucene, it
stores document lengths in one byte and computes in 32-bit floats, step by
step, so even near ties sort the same way. A golden-file test checks this on
every run. Its tokenizer gives Elasticsearch's terms down to Unicode casing,
combining marks and letters beyond U+FFFF, and its Porter stemmer matches
Elasticsearch's on all 36,007 words tested. On the SciFact benchmark, both
engines return the same top 100 documents, in the same order, for all 300
claims.

> 📘 **Learning as you go?** [LEARNING.md](LEARNING.md) explains every step:
> what was built, why, the concepts and math behind it, interview questions
> and exercises.

> **Why it's built this way:** [the story behind the build](#the-story-behind-the-build)
> covers the thinking, the tools I chose and the ones I passed on, and what I learned.

## Features

| | From scratch (`searchengine`) | Elasticsearch (`searchengine.es_engine`) |
|---|---|---|
| Text analysis | Unicode tokenizer, Lucene stopwords, Porter stemmer | the same steps, as a custom analyzer |
| Index | positional inverted index, per field | Lucene segments in one shard, an explicit mapping |
| Ranking | BM25F with query-time field weights, TF-IDF | the same BM25F, through `combined_fields` |
| Queries | OR, AND, exact phrases (with stopword gaps) | `combined_fields` with OR or AND, `multi_match` phrases |
| Typos | Levenshtein distance, `AUTO` fuzziness, "did you mean" | `fuzziness: AUTO`, a term suggester for "did you mean" |
| Product features | facets, snippets with the matches marked, title autocomplete | the same, from aggregations, the highlighter and `search_as_you_type` |
| Insight | `explain()` breaks every score down | the `_explain` API |
| Evaluation | nDCG, MRR, precision, recall and MAP as trec_eval defines them, a significance test, latency percentiles | the same benchmark, through a lean ranking request |
| Web | a search page and a JSON API over both engines (FastAPI), with a view that compares their rankings | |

A second, lighter Elasticsearch backend, `searchengine.elasticsearch`, needs
nothing outside the standard library. `searchengine --es-url URL` without
`--engine` uses it, as the [demo](#demo) shows: each run loads the data into a
temporary index. It has weighted `combined_fields`, phrases, fuzzy search,
title autocomplete, category counts and filters, and Lucene's score
explanations.

## Quick start

### From scratch

```bash
pip install -e .                                   # no runtime dependencies
searchengine "inverted index"                      # BM25F search on the sample data
searchengine --fuzzy "elastisearch rankng"         # typo tolerance
searchengine '"search engine"'                     # exact phrase
searchengine --explain "bm25 ranking"              # why each result scored
searchengine --ranker tfidf --mode and "ranking lucene"
```

```python
from searchengine import InvertedIndex, SearchOptions

index = InvertedIndex()
index.add({"id": "1", "title": "Inverted index", "body": "Maps every term to its documents."})
hits = index.search("inverted", options=SearchOptions(fuzzy=True))
```

### On Elasticsearch

```bash
pip install -e ".[es]"                             # adds the Elasticsearch client
docker compose up -d --wait                        # Elasticsearch 9.5.7 on localhost:9200
searchengine --engine es "inverted index"          # the first run creates and fills the index
searchengine --engine es --category ranking "search"   # only one category, with facet counts
searchengine --engine es --explain "bm25 ranking"  # Elasticsearch's own score breakdown
```

```python
from searchengine.datasets import load_jsonl
from searchengine.es_engine import ElasticsearchEngine

engine = ElasticsearchEngine()  # $ES_URL, default http://localhost:9200
if engine.create_index():  # False when it reuses the index that is there
    engine.index_documents(load_jsonl())  # the sample data
result = engine.search("inverted index", category="indexing")
print(result.total, result.facets)  # matches, and counts per category
print(engine.suggest("elastisearch rankng"))  # elasticsearch ranking
print(engine.autocomplete("inverted ind"))  # ['Inverted index']
```

### The search page

```bash
pip install -e ".[web,es]"
searchengine-web                                   # our engine: open http://127.0.0.1:8000
searchengine-web --es                              # both engines (docker compose up -d --wait first)
docker compose --profile web up -d --wait          # or all of it in containers: http://localhost:8000
```

![The search page: results for "inverted index" with the matching words marked, categories to narrow them, and why the first result got its score](docs/web-ui.png)

Results come with their matching words marked and a category filter with
counts; titles complete as you type; "Why this score?" breaks a score down;
and "Compare the engines" shows both rankings side by side, score for score:

![Compare the engines: our engine and Elasticsearch rank the same six documents in the same order, with exactly the same scores](docs/web-ui-compare.png)

The same search is a URL, so it can be shared. The page shows text from
documents nobody checked, so it never treats that text as HTML, and a strict
Content-Security-Policy stops any script it did not load itself. Its API is
described at `/api/openapi.json`:

```bash
curl "http://127.0.0.1:8000/api/search?q=inverted+index&engine=es&category=indexing"
```

[LEARNING.md chapter 6](LEARNING.md#chapter-6-a-web-page-and-an-api-over-both-engines)
explains how it works and how it is tested, up to a real browser.

### Demo

[Watch the 26-second screen recording](docs/search-engine-demo.mp4) to see the
same query on both engines, title autocomplete, category filtering, and the
SciFact benchmark results. These are its commands:

```bash
docker compose up -d --wait
searchengine --es-url http://127.0.0.1:9200 "inverted index" -k 3
searchengine --es-url http://127.0.0.1:9200 --autocomplete "inverted ind"
searchengine --es-url http://127.0.0.1:9200 --category indexing "index"
```

These commands use `searchengine.elasticsearch`: each run indexes the
selected JSON Lines file in a temporary index, and deletes it afterwards. For
repeated requests, use `ElasticsearchIndex` from `searchengine.elasticsearch`
and add the corpus once, or `--engine es`, whose index stays between runs.
The bundled Compose service is for development on your own machine: it
listens on localhost only.

The benchmark table in the video is a first run on a Windows laptop, made
with `scripts/benchmark_scifact.py` ([its report](docs/scifact-benchmark.md)).
There, both engines reached **0.6860 nDCG@10** and **0.8164 Recall@10** on
the 300 judged SciFact queries, and the median query took **42.88 ms** from
scratch and **27.88 ms** with Elasticsearch.
[Results on SciFact](#results-on-scifact) below has the full benchmark, which
both runs agree with on quality. Their times do not compare: the report says
why.

### Benchmark

```bash
searchengine-bench                                 # quality and speed on 12 judged sample queries
searchengine-bench --scifact datasets/scifact --download --engine both   # both engines on SciFact
make scifact                                       # the same, failing if a quality score moved
python -m scripts.benchmark_scifact datasets/beir/scifact --es-url http://127.0.0.1:9200   # the first script
```

The first script reads BEIR's copy of SciFact (its download is in
[its report](docs/scifact-benchmark.md)), and prints, for both engines,
nDCG@10, Recall@10, the median and 95th percentile of the query times, and
the time to build the index, as JSON.

## Results on SciFact

[SciFact](https://github.com/allenai/scifact) is one of the
[BEIR](https://github.com/beir-cellar/beir) benchmarks: 5,183 abstracts of
scientific papers, and 300 claims whose cited abstracts must be found. The
recorded run ([benchmarks/scifact.md](benchmarks/scifact.md)):

| System | Engine | nDCG@10 | Recall@100 | p (nDCG vs row 1) | Median ms | p99 ms |
|---|---|---|---|---|---|---|
| BM25F, title x3 | from scratch | 0.6860 | 0.9276 |  | 9.56 | 21.44 |
| BM25F, equal weights | from scratch | 0.6798 | 0.9276 | 0.1305 | 9.49 | 22.10 |
| TF-IDF, title x3 | from scratch | 0.6524 | 0.9092 | 0.0003 | 5.61 | 14.59 |
| combined_fields, title x3 | Elasticsearch | 0.6860 | 0.9276 | 1.0000 | 5.56 | 13.95 |
| best_fields, tie_breaker 0.5 | Elasticsearch | 0.6904 | 0.9142 | 0.5130 | 5.95 | 8.95 |

- Both engines give the same BM25F ranking: the same scores and, for every
  claim, the same 100 documents in the same order.
- BM25 is clearly better than TF-IDF (p = 0.0003, a paired randomization
  test). The other differences could be luck.
- Elasticsearch answers faster than our pure-Python engine: 5.6 ms against
  9.6 ms at the median, and 14 ms against 21 ms for the slowest 1% of
  queries. Times depend on the machine; the quality scores do not, and CI
  fails if one of them moves.

[LEARNING.md chapter 5](LEARNING.md#chapter-5-measuring-search-quality-on-scifact)
explains every column, and how these compare with published BM25 numbers.

## Project status

| Milestone | What | Status |
|---|---|---|
| 1 | Project setup, dataset loading | ✅ |
| 2 | From-scratch engine: analyzer, inverted index, BM25F, phrases, typos | ✅ |
| 2b | Professional engineering: CI/CD, quality gates, NASA/JPL rules | ✅ |
| 3 | Elasticsearch: analyzers, boosting, autocomplete, facets, parity tests | ✅ |
| 4 | Evaluation on SciFact: nDCG@10, recall, latency, from scratch vs Elasticsearch | ✅ |
| 5 | Web UI and API: a search page over both engines, in Docker too | ✅ |

## Engineering

Every pull request must pass:

- **Lint and format**: ruff (20 rule sets, including bugbear and bandit security rules)
- **Types**: `mypy --strict`
- **Coding standard**: [NASA/JPL "Power of Ten" rules adapted to Python](docs/CODING_STANDARD.md),
  checked by a custom static analyzer ([`scripts/check_jpl.py`](scripts/check_jpl.py))
- **Tests**: pytest and Hypothesis property tests on Python 3.11 to 3.15,
  golden-file tests against Elasticsearch's own output, coverage at least 95%
  (currently 100%), zero warnings allowed
- **Browser tests**: Playwright drives the search page in Chromium, as a
  person would, with its Content-Security-Policy enforced
- **Integration tests**: both engines side by side on a real Elasticsearch,
  run in CI as a service container (the same image as `docker compose`,
  pinned by digest). Word queries must find the same documents with the same
  scores at any field weights; the few differences by design are
  [listed in LEARNING.md](LEARNING.md#44-where-the-two-engines-differ-on-purpose).
  Through the web API too: the same hits, facets and marked words, and the
  same titles to complete a prefix when no more than `k` documents match it,
  `k` being how many completions were asked for.
- **Benchmark**: both engines on SciFact, compared with the recorded report
  ([benchmarks/scifact.json](benchmarks/scifact.json)). Any quality score
  that moves fails the job; our metrics are checked against trec_eval's.
- **Security**: CodeQL, `pip-audit`, Dependabot (Python packages, Actions,
  and the Elasticsearch and Python images), dependency review, Actions
  pinned by commit SHA and images by digest
- **Packaging**: the wheel is built, installed in a clean environment and
  run, the search page served from it; the Docker image is built, started
  with Elasticsearch and checked to run without root rights

CI also runs every day. Releases are cut by pushing a tag; see
[CONTRIBUTING.md](CONTRIBUTING.md) and the [CHANGELOG](CHANGELOG.md).

## Layout

```
searchengine/
  analyzer.py    tokenizer, stopwords, positions
  porter.py      Porter stemmer
  index.py       inverted index, BM25F and TF-IDF search, phrases, explain
  scoring.py     the ranking formulas
  spelling.py    edit distance and typo correction
  datasets.py    JSON Lines, judged queries and SciFact loaders
  evaluation.py  nDCG, MRR, precision, recall, MAP, randomization test
  benchmark.py   searchengine-bench: quality and speed of each system
  es_dsl.py      Elasticsearch settings and queries, built as plain data
  es_engine.py   the same engine on Elasticsearch
  elasticsearch.py  a lighter Elasticsearch backend: a temporary index, no dependency
  highlight.py   snippets, and the matching words marked
  autocomplete.py  title autocomplete
  cli.py         command line, for both engines
  web_entry.py   starts searchengine-web, or says that it needs the web extra
  web/           searchengine-web: the JSON API (FastAPI) and the search page (static/)
  data/          25-document sample dataset, and 12 judged queries for it
scripts/         first SciFact benchmark, JPL rule checker, golden-file recorders, release notes
benchmarks/      the recorded SciFact report, which CI compares against
tests/           unit, property-based, golden-file, integration and browser
                 tests (Elasticsearch as the oracle)
docs/            coding standard, first benchmark run, demo video, screenshots
Dockerfile       the search page in a container, without root rights
docker-compose.yml   Elasticsearch for development, pinned by digest; the page with --profile web
```

## The story behind the build

### Why I built it

Every search box I use is backed by something like Elasticsearch, and I
treated it as a black box: documents in, ranked results out. I wanted to know
what happens in between, and whether I really understood it. So I set myself
a test I couldn't fake: build the engine from first principles, build it again
on Elasticsearch, and check that the two agree, score for score.

### How I thought about it

**Pure Python first, Elasticsearch second.** Using no libraries forced me to
understand every piece (tokenizer, stemmer, inverted index, BM25), and gave
me something to compare Elasticsearch with. Then I made Elasticsearch behave
like my engine, so any difference would be a bug in my understanding or a
documented design choice, never a mystery.

The milestones were setup, the from-scratch engine, the engineering
standards, Elasticsearch, a benchmark on a real dataset, and a web page over
both engines. Each has a chapter in [LEARNING.md](LEARNING.md), and every
claim in it is backed by a test.

### The tools I chose, and the ones I didn't

| Need | I chose | I passed on | Why |
|---|---|---|---|
| The engine | Pure Python, standard library only | Starting with a search library | Building it myself is the point. The from-scratch engine still needs nothing outside the standard library |
| Ranking | BM25F (BM25 over weighted fields) | TF-IDF alone | BM25 saturates term frequency and normalizes for document length. On SciFact it beat TF-IDF clearly (nDCG@10 0.686 against 0.652, p = 0.0003), and I kept TF-IDF to show it |
| The real engine | Elasticsearch, one shard, a custom analyzer matching mine, `combined_fields` for BM25F | Elasticsearch's default analyzer and scoring | Only identical analysis and scoring make a bit-for-bit comparison possible |
| Data files | JSON Lines | One big JSON array | Read line by line, so a large file never has to fit in memory; Elasticsearch's bulk API uses the same idea |
| Benchmark | SciFact from BEIR (5,183 abstracts, 300 claims), nDCG@10, recall, MRR, MAP, latency percentiles | My own toy queries | A public benchmark with human judgments is a claim others can check. My metrics are checked against trec_eval's definitions |
| Is a difference real? | A paired randomization test | Eyeballing means | A 0.006 difference in nDCG could be luck. The test says which differences are |
| Web | FastAPI and one HTML page with no framework and no build step | A frontend framework | The page is small. No build step means nothing to keep up to date, and text is inserted as text, never as HTML |
| HTTP to Elasticsearch | Both the official client (optional extra) and a lighter `urllib` backend | Only one | Each has a place, and comparing them side by side is a lesson in trade-offs that LEARNING.md writes up |

### Trade-offs I accepted

- **A few differences are by design, and listed.** For typos, my engine
  corrects each word to the closest known word and then searches (what web
  search does); Elasticsearch expands each word to every nearby term and
  scores them all (what Lucene's `FuzzyQuery` does). Neither is wrong.
- **Pure Python is slower.** Elasticsearch answers in 5.6 ms at the median
  against 9.6 ms for mine. Speed depends on the machine; quality does not, so
  CI holds the quality numbers fixed and reports the times.
- **Matching Lucene exactly took real work.** It stores document lengths in
  one byte and computes in 32-bit floats, step by step. Copying that is what
  makes even near ties sort the same way.

### What I learned

- **A benchmark run once is a claim; one CI runs on every push keeps it true.**
  The SciFact job fails if any quality score moves by more than 0.0001, and a
  change that is meant to move quality records the report again in the same
  pull request, so the reviewer sees exactly what moved.
- **Golden files keep you honest.** A test compares my scores with
  Elasticsearch's own output on every run. My tokenizer and Porter stemmer
  match Elasticsearch's on all 36,007 words tested.
- **A search page shows text nobody checked.** Any document may contain
  `<script>`, so browser tests search for documents with markup and check that
  none of it ever becomes an element.

### Skills this project shows

**Hard skills:** information retrieval (tokenization, stemming, inverted
indexes, TF-IDF, BM25 and BM25F, phrase queries, fuzzy matching, facets,
highlighting, autocomplete), Elasticsearch (analyzers, mappings, the query
DSL, `_explain`), evaluation (nDCG, MRR, MAP, recall, significance testing),
Python with mypy `--strict` and Hypothesis property tests, FastAPI,
Playwright browser tests, web security (Content-Security-Policy, XSS), Docker
and CI/CD with GitHub Actions.

**Soft skills:** scientific honesty (stating which differences could be
luck), checking my understanding against an outside source instead of
trusting it, explaining math in plain words, and documenting a difference
instead of papering over it.

I built this with Claude Code as a pair programmer. I set the direction, made
the design calls, reviewed every change and held it to the checks above.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Please report security issues
privately, as described in [SECURITY.md](SECURITY.md).

## License

MIT. See [LICENSE](LICENSE).
