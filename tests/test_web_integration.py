"""The web API over both engines, with Elasticsearch running for real.

Every request goes to both engines, and the answers must agree: the same
hits in the same order with the same scores, the same totals, facets and
"did you mean", the same words marked, the same titles to complete a
prefix, the same explained scores and documents. test_web.py checks the
API itself against a fake Elasticsearch.

Where the engines differ by design (LEARNING.md, 4.4 and 6.3), only what
they share is compared: a phrase over weighted fields scores differently;
fuzzy search corrects each word to a real word on our engine but expands
its stem on Elasticsearch; a snippet is the best sentence on
Elasticsearch, the window where the query's words are thickest on ours;
and when more than k documents match a prefix, each engine keeps its own
titles of them (Elasticsearch maybe fewer than k), in its own order. In
the sample's short texts, both snippets hold the same matches.

Like test_es_integration.py, these tests need a running Elasticsearch at
$ES_URL; without one they are skipped, unless REQUIRE_ES=1 is set, as in CI.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from typing import Any

import pytest
import uvicorn
from fastapi.testclient import TestClient

from searchengine import InvertedIndex, SearchOptions, analyze
from searchengine.autocomplete import MAX_COMPLETIONS
from searchengine.datasets import load_jsonl
from searchengine.es_engine import ElasticsearchEngine
from searchengine.web import ScratchBackend, create_app
from searchengine.web.backends import PageHit
from searchengine.web.cli import main
from searchengine.web.es_backend import ElasticsearchBackend
from tests.live_es import live_client

pytestmark = pytest.mark.integration

QUERIES = [
    "inverted index",
    "search",
    "bm25 ranking function",
    "Elasticsearch",
    "lucene segments merge",
    "index index index",  # one word, counted three times
    "the of and",  # only stopwords: nothing to find
    "elastisearch rankng",  # typos: nothing found, but "did you mean"
]
OPTIONS = [
    {},
    {"mode": "and"},
    {"category": "indexing"},
    {"category": "ranking"},
    {"page": 2, "size": 3},
]
PHRASES = ['"inverted index"', '"search engine"', '"ranking function"']
TYPOS = ["elastisearch", "levenstein", "lucen", "serch"]
ODD_IDS = ["..", ".", "1\n", "x\ny"]  # ids that a URL path cannot carry
PREFIXES = ["inv", "inverted ind", "bm", "search eng", "Elastic", "zz"]  # one title at most
# Prefixes that several titles complete. Elasticsearch keeps its first k by
# score, and one word scores every title alike, so they come in index order;
# our engine keeps the k shortest. Only which titles match is the same.
SHARED_PREFIXES = ["s", "p", "r", "c", "search"]
# A phrase longer than a snippet (160 characters): both engines mark it whole.
LONG_PHRASE = (
    "Ranking functions such as BM25 weigh how often each term occurs in a document"
    " against how rare it is across the whole collection, and they dampen the weight"
    " of very long documents"
)
# Texts where marking can go wrong: phrases across punctuation, side by side,
# overlapping, with a removed word inside, longer than a snippet, and
# characters HTML would read. Each body is one sentence: Elasticsearch's
# snippet is the best sentence.
TRICKY = [
    {"id": "a", "title": "Search the engine", "body": "Search engines and the search the engine"},
    {"id": "b", "title": "search engine search engine", "body": "search engine search engine"},
    {"id": "c", "title": "search search engine", "body": "search search engine"},
    {
        "id": "d",
        "title": "searching, engines! Search-engine",
        "body": "searching, engines; search\nengine",
    },
    {
        "id": "e",
        "title": "inverted index inverted",
        "body": "inverted index inverted inverted index index",
    },
    {"id": "f", "title": "search search search", "body": "search search search search"},
    {
        "id": "g",
        "title": "The <b>search</b> & engine",
        "body": "a search engine, the search &amp; engine",
    },
    {"id": "h", "title": "A long quote", "body": LONG_PHRASE},
]
TRICKY_QUERIES = [
    '"search engine"',
    '"search the engine"',
    '"engine search"',
    '"search search"',
    '"inverted index"',
    '"index inverted"',
    '"search"',
    "search engine",
    "inverted index index",
    f'"{LONG_PHRASE}"',
]

Answer = dict[str, Any]


@pytest.fixture(scope="module")
def api() -> Iterator[TestClient]:
    """The app over both engines, each holding the sample data."""
    es = live_client()
    engine = ElasticsearchEngine(es, index=f"test-web-{os.getpid()}")
    try:
        engine.create_index(recreate=True)
        engine.index_documents(load_jsonl())
        index = InvertedIndex()
        index.add_many(load_jsonl())
        with TestClient(create_app(ScratchBackend(index), ElasticsearchBackend(engine))) as client:
            yield client
    finally:
        engine.delete_index()
        es.close()


def both(api: TestClient, path: str, **params: Any) -> tuple[Answer, Answer]:
    """The same request to our engine and to Elasticsearch. Both must answer it."""
    answers = []
    for engine in ("scratch", "es"):
        response = api.get(path, params={**params, "engine": engine})
        assert response.status_code == 200, response.text
        answers.append(response.json())
    return answers[0], answers[1]


def text(segments: list[Answer]) -> str:
    return "".join(segment["text"] for segment in segments)


def marked_terms(segments: list[Answer]) -> list[str]:
    """The terms of the marked words. Elasticsearch marks a matched phrase as
    one piece ("<mark>Inverted index</mark>"), our engine word by word."""
    return [term for segment in segments if segment["match"] for term in analyze(segment["text"])]


def found(answer: Answer) -> set[str]:
    return {hit["id"] for hit in answer["hits"]}


def test_both_engines_are_up_with_the_same_documents(api):
    engines = api.get("/api/health").json()["engines"]
    assert engines == [
        {"name": "scratch", "available": True, "documents": 25},
        {"name": "es", "available": True, "documents": 25},
    ]


@pytest.mark.parametrize("options", OPTIONS, ids=lambda options: str(options) or "default")
@pytest.mark.parametrize("query", QUERIES)
def test_the_same_page_of_results(api, query, options):
    ours, theirs = both(api, "/api/search", q=query, **options)
    for key in ("total", "facets", "suggestion", "page", "size"):
        assert ours[key] == theirs[key], key
    assert [(hit["id"], hit["score"], hit["category"]) for hit in ours["hits"]] == [
        (hit["id"], hit["score"], hit["category"]) for hit in theirs["hits"]
    ]
    for mine, other in zip(ours["hits"], theirs["hits"], strict=True):
        assert text(mine["title"]) == text(other["title"])
        assert marked_terms(mine["title"]) == marked_terms(other["title"])
        assert set(marked_terms(mine["snippet"])) == set(marked_terms(other["snippet"]))


@pytest.mark.parametrize("query", PHRASES)
def test_a_phrase_finds_and_marks_the_same_documents(api, query):
    """Its score over weighted fields differs by design; what it finds does not."""
    ours, theirs = both(api, "/api/search", q=query, size=50)
    assert (ours["total"], ours["facets"]) == (theirs["total"], theirs["facets"])
    assert found(ours) == found(theirs)
    mine = {hit["id"]: marked_terms(hit["title"] + hit["snippet"]) for hit in ours["hits"]}
    other = {hit["id"]: marked_terms(hit["title"] + hit["snippet"]) for hit in theirs["hits"]}
    assert mine == other


@pytest.mark.parametrize("typo", TYPOS)
def test_fuzzy_search_finds_the_misspelled_word_on_both(api, typo):
    """A typo whose stem is within the allowed edits of the right word's stem."""
    corrected = api.get("/api/search", params={"q": typo}).json()["suggestion"] or typo
    ours, theirs = both(api, "/api/search", q=typo, fuzzy="true", size=50)
    expected = found(api.get("/api/search", params={"q": corrected, "size": 50}).json())
    assert expected
    assert found(ours) == found(theirs) == expected


@pytest.mark.parametrize("prefix", PREFIXES)
def test_the_same_completions(api, prefix):
    ours, theirs = both(api, "/api/autocomplete", prefix=prefix, k=5)
    assert ours == theirs


@pytest.mark.parametrize("prefix", SHARED_PREFIXES)
def test_a_prefix_with_many_titles_completes_to_the_same_titles(api, prefix):
    """When k holds them all, though maybe in another order (LEARNING.md 6.3)."""
    ours, theirs = both(api, "/api/autocomplete", prefix=prefix, k=MAX_COMPLETIONS)
    assert 1 < len(ours["completions"]) < MAX_COMPLETIONS  # several, and k holds them all
    assert sorted(ours["completions"]) == sorted(theirs["completions"])


@pytest.mark.parametrize("query", [*QUERIES[:5], *PHRASES])
def test_the_best_hit_is_explained_with_its_score(api, query):
    [best] = api.get("/api/search", params={"q": query, "size": 1}).json()["hits"]
    ours, theirs = both(api, "/api/explain", q=query, id=best["id"])
    assert ours["matched"] is theirs["matched"] is True
    assert ours["score"] == best["score"]
    if not query.startswith('"'):  # a phrase scores differently by design
        assert theirs["score"] == best["score"]


def test_a_document_that_does_not_match_is_explained_as_such(api):
    ours, theirs = both(api, "/api/explain", q="inverted index", id="21")
    assert (ours["matched"], ours["score"]) == (theirs["matched"], theirs["score"]) == (False, None)


@pytest.mark.parametrize("doc_id", ["1", "13", "25"])
def test_the_same_documents(api, doc_id):
    ours, theirs = both(api, "/api/documents", id=doc_id)
    assert ours["fields"] == theirs["fields"]
    assert ours["fields"]["id"] == doc_id


@pytest.fixture(scope="module")
def tricky() -> Iterator[tuple[ScratchBackend, ElasticsearchBackend]]:
    es = live_client()
    engine = ElasticsearchEngine(es, index=f"test-web-marks-{os.getpid()}")
    try:
        engine.create_index(recreate=True)
        engine.index_documents(TRICKY)
        index = InvertedIndex()
        index.add_many(TRICKY)
        yield ScratchBackend(index), ElasticsearchBackend(engine)
    finally:
        engine.delete_index()
        es.close()


def _marks(hits: list[PageHit]) -> dict[str, tuple[object, object]]:
    return {hit.doc_id: (hit.title, hit.snippet) for hit in hits}


@pytest.mark.parametrize("query", TRICKY_QUERIES)
def test_the_same_marks_as_elasticsearch_piece_for_piece(tricky, query):
    ours, theirs = (
        backend.search(query, k=10, options=SearchOptions(), category=None) for backend in tricky
    )
    assert _marks(ours.hits) == _marks(theirs.hits)


def test_a_missing_document_is_404_on_both(api):
    for engine in ("scratch", "es"):
        response = api.get("/api/documents", params={"id": "404", "engine": engine})
        assert response.status_code == 404


@pytest.fixture(scope="module")
def odd_ids() -> Iterator[TestClient]:
    """The app over both engines, holding documents with ids that a URL path
    cannot carry, next to document "1"."""
    documents = [{"id": doc_id, "title": f"Document {doc_id!r}"} for doc_id in ["1", *ODD_IDS]]
    es = live_client()
    engine = ElasticsearchEngine(es, index=f"test-web-ids-{os.getpid()}")
    try:
        engine.create_index(recreate=True)
        engine.index_documents(documents)
        index = InvertedIndex()
        index.add_many(documents)
        with TestClient(create_app(ScratchBackend(index), ElasticsearchBackend(engine))) as client:
            yield client
    finally:
        engine.delete_index()
        es.close()


@pytest.mark.parametrize("doc_id", ODD_IDS)
def test_any_document_id_is_served_by_both_engines(odd_ids, doc_id):
    ours, theirs = both(odd_ids, "/api/documents", id=doc_id)
    assert ours["fields"] == theirs["fields"] == {"id": doc_id, "title": f"Document {doc_id!r}"}


def test_the_command_creates_the_index_once_and_then_reuses_it(monkeypatch):
    """searchengine-web --es, on a real Elasticsearch: no server is started."""
    served: list[Any] = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **_: served.append(app))
    es = live_client()
    name = f"test-web-cli-{os.getpid()}"
    try:
        for _ in range(2):  # the second run finds the index complete
            assert main(["--es", "--index", name]) == 0
        assert ElasticsearchEngine(es, index=name).count() == 25
        for app in served:
            # The server answers requests for its own host names only.
            served_app = TestClient(app, base_url="http://localhost")
            engines = served_app.get("/api/health").json()["engines"]
            assert engines[1] == {"name": "es", "available": True, "documents": 25}
    finally:
        ElasticsearchEngine(es, index=name).delete_index()
        es.close()
