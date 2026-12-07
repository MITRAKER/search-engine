# Changelog

All notable changes to this project are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- The same engine on Elasticsearch, in `searchengine.es_engine`
  (`pip install -e ".[es]"`):
  - A custom analyzer with the same steps as ours, one shard and the same
    BM25 parameters, so word queries (OR and AND, any field weights, through
    `combined_fields`) get the same scores as the from-scratch engine, and
    equal scores are sorted by document id in both.
  - Bulk loading with `create` actions, so a duplicate id is an error rather
    than an overwrite, in requests of at most 500 documents, cut short once
    they hold 10 MiB; a document may be 10 MiB at most. An existing index is
    reused only if this engine made it with the same settings and fields (a
    fingerprint stored in the index says so), it still has one shard, the
    same k1 and b, and exactly the analysis settings and mapping this engine
    makes, and its last load finished and it still holds as many documents
    as that load left. It may be an alias of one index. Documents are only
    loaded into an index that this engine made and that is still as it made
    it, though its last load need not have finished.
  - Facet counts per category with a `post_filter`, HTML-escaped highlighted
    snippets (also for fields over a million characters), title autocomplete
    (`search_as_you_type`, every typed word must match), "did you mean" (a
    term suggester that leaves words matching a document alone), fuzzy
    search, and Elasticsearch's `_explain`.
  - Every request is built as plain data by `searchengine.es_dsl`, so it can
    be tested without a server.
- `searchengine --engine es`, with `--index`, `--reindex`, `--category` and
  `--autocomplete`. `--es-url URL` chooses Elasticsearch at that URL instead
  of `$ES_URL`, and TF-IDF is refused, as a usage error.
  It checks the query, and with `--reindex` every document of the data file,
  before it touches the index: also for field names and categories that
  Elasticsearch would refuse, text that UTF-8 cannot encode, and documents
  over 10 MiB. An error only the server can find, such as a full disk or a
  timeout, can still fail a `--reindex` after the old index is deleted. It
  deletes a half-built index on an error or on Ctrl-C. Errors, timeouts
  included, are one-line messages.
- From #10, `searchengine.elasticsearch`: a second, lighter Elasticsearch
  backend that needs only the standard library. `ElasticsearchIndex` makes an
  index with the same analyzer, loads documents in bulk requests of at most
  500 documents and 16 MiB (a duplicate id is an error), searches title and
  body with weighted `combined_fields` (`multi_match` for phrases and fuzzy
  queries), filters and counts categories, explains scores, and completes
  titles (`search_as_you_type`). `ElasticsearchIndex.temporary()` makes an
  index of its own and deletes it afterwards. Live tests run the golden
  cases through it and get the same scores, in the same order, and a unit
  test checks that its index has the same analyzer steps, title and body
  mappings, and BM25 parameters as `es_dsl`'s.
- From #10, `searchengine --es-url URL` without `--engine`: each run loads
  `--data` into a temporary index with `searchengine.elasticsearch`, then
  searches it, completes titles (`--autocomplete`) or filters a category
  (`--category`), as in the demo video (`docs/search-engine-demo.mp4`). The
  documents and the query are checked before the first request. A server
  that is not there, or does not answer as Elasticsearch does, then gets a
  one-line error that names the URL, as with `--engine es`; only a refused
  connection gets the hint to start Elasticsearch.
- Integration tests that run both engines side by side on a real
  Elasticsearch (`make integration`), and a CI job that runs them against an
  Elasticsearch service container. The release workflow runs them too.
- Dependabot updates for the Elasticsearch image.
- `LEARNING.md` chapter 4: the same engine on Elasticsearch.
- Search quality and speed, measured (`searchengine-bench`, from
  `searchengine.benchmark`):
  - `searchengine.evaluation`: judged queries, and nDCG@k, MRR@k,
    precision@k, recall and average precision with trec_eval's definitions.
    A judged query a run has no answer for scores 0. The metrics are checked
    against trec_eval's own scores for 200 random rankings
    (`tests/data/trec_eval.json`, recorded by
    `scripts/make_trec_eval_golden.py`).
  - A seeded, two-sided paired randomization test of each system's nDCG
    against the first system's.
  - The time of every query after 20 untimed warm-up queries (mean, median,
    p95 and p99), and Elasticsearch's own time for its systems.
  - Five systems: our BM25F with the title counted three times or alike, our
    TF-IDF, Elasticsearch's `combined_fields`, and the `best_fields` query
    that the BEIR toolkit sends to Elasticsearch.
  - Reports as Markdown and JSON, and `--check REPORT`, which fails when a
    quality score has moved by more than 0.0001 since a recorded report.
  - Elasticsearch systems run on a new index that is deleted afterwards, even
    when the run fails. An existing index is refused, not replaced.
- From #10, `scripts/benchmark_scifact.py`: both engines on BEIR's copy of
  SciFact (nDCG@10, Recall@10, and the median and 95th percentile of the
  query times), and its first run, `docs/scifact-benchmark.md` and
  `docs/scifact-results.json`.
- SciFact, the BEIR benchmark, as judged queries: `fetch_scifact` downloads
  it and checks the archive against a pinned SHA-256 before unpacking its
  three files, and `load_scifact_claims` reads the claims as queries and the
  abstracts they cite as relevant documents.
- 12 judged queries for the sample documents
  (`searchengine/data/sample_queries.jsonl`), so the benchmark runs without a
  download.
- `ElasticsearchEngine.rank()`, which asks only for ids and scores, and
  `query_type="best_fields"` for `build_query`.
- The recorded SciFact report, `benchmarks/scifact.json` and `.md`. Both
  engines give the same BM25F ranking on all 300 claims: nDCG@10 0.686.
- A CI job that runs both engines on SciFact on every push and fails if any
  quality score moves, and `make bench` and `make scifact`.
- `LEARNING.md` chapter 5: measuring search quality on SciFact.
- A search page and its JSON API, `searchengine-web`
  (`pip install -e ".[web]"`, with FastAPI and uvicorn):
  - The page shows ranked results with their matching words marked, a
    category filter with counts, "did you mean", titles completed as you
    type, why each result got its score (a repeated word once, with how many
    times it counts), each whole document, and both engines' rankings side
    by side, each score in the digits Elasticsearch writes. A search is a
    URL, so it can be shared, and Back and Forward go through earlier
    searches. It works with the keyboard alone, at phone width, where a
    word too long for the screen breaks rather than widening the page, and
    in a dark color scheme.
  - `GET /api/search`, `/api/autocomplete`, `/api/explain` and
    `/api/documents?id=`, each over our engine or, with `engine=es`,
    Elasticsearch, and `/api/health` over every engine, all described at
    `/api/openapi.json`. Every parameter has limits (a fuzzy query may be
    256 characters at most, a page number 1,000), and a request that breaks
    them gets a 422 answer that lists the problems; any other page past the
    first 1,000 results gets a 400.
  - `searchengine-web --es` serves Elasticsearch too, at `--es-url` or
    `$ES_URL`, and fills its index on the first run, as
    `searchengine --engine es` does.
    `--data` and `--scifact` choose the documents. `--host` and
    `--allowed-host` take IPv6 addresses too, and a malformed
    `--allowed-host` wildcard is a usage error. Without the web extra, the
    command says in one line what to install.
  - Safe with any document text: the page never inserts it as HTML, a strict
    Content-Security-Policy stops any script the page did not load itself,
    and the server answers only requests for its own host names
    (`--allowed-host` adds one), which stops DNS rebinding. Every answer
    carries the security headers, even the 500 of a crash. It listens on
    127.0.0.1 unless told otherwise.
- Facets, snippets and autocomplete in our engine, the way Elasticsearch
  gives them, so both engines answer the page alike:
  - `InvertedIndex.search_page()`: the best hits, how many documents match,
    and how many of them are in each category. Like a `post_filter`, a
    category filter narrows the hits and the total but not the counts.
  - `searchengine.highlight`: a title with its matching words marked, and a
    snippet of about 160 characters where they are thickest, as plain-text
    segments, never HTML. A phrase is marked only where it occurs, from its
    first word to its last, as Elasticsearch marks it, and a match longer
    than the snippet is shown whole, up to 10,000 characters (a run of
    overlapping phrases only on our engine). Like Elasticsearch's
    highlighter, it searches only the words that start in a text's first
    million UTF-16 code units. `analyzer.term_spans()` says where each
    searchable word of a text is.
  - `searchengine.autocomplete.TitleCompleter`: titles that hold every word
    typed so far, the last one perhaps only begun, as Elasticsearch's
    `search_as_you_type` field finds them.
- `ElasticsearchEngine.document()`, which returns one stored document, and
  the category of each `EsHit`.
- The search page in a container: a `Dockerfile` that builds the package's
  wheel and installs it in a second stage, from a Python image pinned by
  digest, to run as a user without root rights, with a health check.
  `docker compose --profile web up -d --wait` starts it next to
  Elasticsearch. Dependabot updates the Python image.
- Browser tests (`make e2e`) that use the page in Playwright's Chromium as a
  person would, by typing, clicking and pressing keys, with a hostile
  document in the index and the Content-Security-Policy enforced. A page
  that logs an error fails its test.
- Integration tests that send every API request to both engines on a real
  Elasticsearch and compare the answers: the same hits, scores, totals,
  facets, marked words, explained scores (for word queries) and documents,
  and the same titles to complete a prefix when no more than `k` documents
  match it (Elasticsearch keeps the first `k` it finds, our engine the `k`
  shortest).
- CI jobs for the browser tests and for the Docker image (both engines
  answer, from a user without root rights), and a step that serves the page,
  its script, stylesheet and icon from the built wheel. The release workflow
  runs the browser tests too.
- Python 3.15: CI runs the tests on it too, and the package lists it.
  Dependabot proposes it for the Docker image.
- `LEARNING.md` chapter 6: a web page and an API over both engines.

### Changed

- BM25 scores (with `lucene_norms`, the default) are computed the way Lucene
  computes them: in 32-bit floats, rounded after every step. They now equal
  Elasticsearch's bit for bit, so documents that Elasticsearch scores equally
  tie in our engine too, and both engines sort them by document id. Before,
  64-bit scores rounded once ended one 32-bit step away from Elasticsearch's
  for about a third of the hits, and near ties could sort differently. TF-IDF
  and `lucene_norms=False` are computed in 64-bit floats and rounded to 32
  bits at the end. `explain()` reports the same 32-bit parts.
- A word that a query repeats ("index index index", or "indexed indexing
  index": one stem three times) is one clause with a boost of 3, as Lucene
  merges it, instead of three clauses added up. In 32-bit floats the two
  differ by one step for most documents; now these scores equal
  Elasticsearch's too. `explain()` shows the word once, with its `boost`,
  and the command line shows "index x3".
- k1, b and field weights are rounded to 32 bits from their decimal text, as
  Elasticsearch reads them. Rounding the 64-bit float gave another 32-bit
  float when it lay exactly halfway between two, such as k1 = 1 + 2**-24.
- BM25 search works out each matching document's length part once per
  query, for all of them at once, so it is faster than before: about 9 ms a
  query on SciFact, where it took 16.
- `k1` may be at most 1e30 (`scoring.MAX_K1`): a larger one could overflow a
  32-bit score into NaN.
- `docker-compose.yml` pins Elasticsearch by digest. CI uses the same image,
  and a test fails if the two differ.
- `scripts/make_parity_golden.py` builds its index and queries with
  `searchengine.es_dsl`, the code the engine uses. The recorded scores did
  not change.
- With a page of results, Elasticsearch now returns only each hit's title
  and category, not the whole document, and highlights a title whole and
  any other field as one snippet of about 160 characters, as our engine
  makes them.
- Every warning still fails the tests, except one deprecation warning from
  outside this project: FastAPI 0.165 imports `opentelemetry._logs`, which
  opentelemetry-api 1.46 deprecated. `pyproject.toml` names it and says when
  to remove the exception.
- `InvertedIndex.add()` now also refuses two things the Elasticsearch loader
  refuses: a field whose name or text holds a lone surrogate (JSON can hold
  one, but UTF-8 cannot encode it, so no answer holding it could be sent),
  and a category longer than the 256 characters the category filter takes.
  So `searchengine`, `searchengine-web` and the Elasticsearch loader refuse
  such a data file alike.
- Elasticsearch 9.5.7 (was 9.5.5) for development, CI and releases, pinned
  by the same digest in `docker-compose.yml` and both workflows. The golden
  file and the SciFact report were recorded again on it: every score is the
  same, and only the times moved.

### Fixed

- `load()` reads an index file 1 MiB at a time, so loading a small file no
  longer reserves memory for the largest file allowed.
- `save()` refuses, before writing anything, an index that `load()` would
  refuse as too large.
- Every bad index file raises the same `ValueError`, which names the file.
  Field names, spelling entries and document ids get the limits an index
  gives them. A number too long for Python to read counts as bad JSON, in
  index files and in JSON Lines files alike.
- `parse()` takes only True or False for `fuzzy`, and
  `resolve_field_weights` checks its field names.
- A huge number given as a field weight, `k1` or a scoring statistic raises
  `ValueError`, not `OverflowError`. A statistic may be at most the largest
  value of the Java type Lucene keeps it in, and `bm25_tf` needs an average
  length of at least 1, so no score is infinite or NaN.
- The query length limit leaves room for the two quotes of a phrase of 64
  of the longest words: it is now 16,385 characters.
- Indexing and fuzzy search no longer check every token and every candidate
  word again, which had made them up to 10% slower.
- `--es-url`, in `searchengine` and `searchengine-web`, refuses a URL that
  is not ASCII or holds a space or a control character, as a usage error.
  `urlsplit` let such a URL through, and `http.client` refused it only when
  it sent the first request. (A host name outside ASCII has an ASCII form
  that starts with `xn--`.)

## [0.1.0] - 2026-11-17

### Added

- From-scratch search engine in pure Python, with no runtime dependencies:
  - Analyzer: a Unicode tokenizer that keeps combining marks inside words
    and lowercases and measures tokens the way Lucene does, Lucene's English
    stopwords with position gaps, and a Porter stemmer that matches
    Elasticsearch's `porter_stem` on every one of 36,007 test words.
  - Inverted index with per-field positional postings.
  - BM25F ranking (field weights from 1 to 1000, at query time) with the
    statistics of Lucene's `CombinedFieldQuery` and Lucene's one-byte
    document lengths, so scores match Elasticsearch's `combined_fields`;
    `SearchOptions(lucene_norms=False)` scores with exact lengths. Classic
    TF-IDF too.
  - OR and AND queries, exact phrase queries scored by phrase frequency,
    typo tolerance with Elasticsearch-style `AUTO` fuzziness that only
    corrects to words in the searched fields, and "did you mean" suggestions.
  - `explain()`, which breaks a score down term by term.
  - Save and load the index as JSON, with every loaded file validated.
  - Limits on every input: text and token length, query length and terms,
    results, fields, document ids, JSON Lines line size and index file size.
    Every public function checks its arguments.
- Command-line interface: `searchengine "query"` with `--fuzzy`, `--explain`,
  `--ranker`, `--mode` and `-k`. Bad input gives a one-line error.
- 25-document sample dataset, and a loader for the SciFact benchmark.
- Golden-file tests of Elasticsearch 9.5.5's own scores and terms
  (`tests/test_es_parity.py`), recorded by `scripts/make_parity_golden.py`.
- Engineering setup: GitHub Actions CI (lint, format, strict types, NASA/JPL
  rule checker, tests on Python 3.11 to 3.14 with coverage, dependency audit,
  package build), CodeQL, Dependabot, pre-commit hooks, release workflow with
  build provenance, issue and pull request templates.
- `LEARNING.md`, a step-by-step guide to how everything was built.

[Unreleased]: https://github.com/MITRAKER/search-engine/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/MITRAKER/search-engine/releases/tag/v0.1.0
