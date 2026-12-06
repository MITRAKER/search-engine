"""The web API, through FastAPI's test client: no server and no browser needed.

Elasticsearch is the fake from fake_es.py here. test_web_integration.py runs
the same API on a real one, and test_web_e2e.py drives the page in a browser.
"""

import re
from typing import Any

import pytest
from elastic_transport import ConnectionError as TransportConnectionError
from fastapi.testclient import TestClient

from searchengine import InvertedIndex, SearchOptions
from searchengine.es_engine import ElasticsearchEngine
from searchengine.index import MAX_QUERY_TERMS, MAX_RESULTS
from searchengine.scoring import float32
from searchengine.spelling import SpellingIndex
from searchengine.web import ScratchBackend, create_app
from searchengine.web.app import MAX_FUZZY_QUERY_LENGTH, MAX_PAGE_SIZE, SECURITY_HEADERS
from searchengine.web.backends import EngineFailedError, EngineUnavailableError
from searchengine.web.es_backend import ElasticsearchBackend, engine_errors
from tests.fake_es import FakeElasticsearch, fake_client, not_found, search_response


@pytest.fixture(scope="module")
def scratch(sample_index: InvertedIndex) -> ScratchBackend:
    return ScratchBackend(sample_index)


@pytest.fixture
def client(scratch: ScratchBackend) -> TestClient:
    return TestClient(create_app(scratch))


@pytest.fixture
def es(scratch: ScratchBackend) -> tuple[TestClient, FakeElasticsearch]:
    """An app with both engines; Elasticsearch is the fake."""
    es_client, fake = fake_client(existing=True)
    backend = ElasticsearchBackend(ElasticsearchEngine(es_client))
    return TestClient(create_app(scratch, backend)), fake


def search(client: TestClient, **params: Any) -> dict[str, Any]:
    response = client.get("/api/search", params=params)
    assert response.status_code == 200, response.text
    body: dict[str, Any] = response.json()
    return body


def text(segments: list[dict[str, Any]]) -> str:
    return "".join(segment["text"] for segment in segments)


def marked(segments: list[dict[str, Any]]) -> list[str]:
    return [segment["text"] for segment in segments if segment["match"]]


# ---------- health ----------


def test_health_lists_the_engines(client):
    assert client.get("/api/health").json() == {
        "status": "ok",
        "version": "0.1.0",
        "engines": [{"name": "scratch", "available": True, "documents": 25}],
    }


def test_health_says_when_elasticsearch_is_down(es):
    client, fake = es
    assert client.get("/api/health").json()["engines"][1] == {
        "name": "es",
        "available": True,
        "documents": 25,
    }
    fake.fail_with = TransportConnectionError("refused")
    response = client.get("/api/health")
    assert response.status_code == 200  # the server is up; one engine is not
    assert response.json()["engines"][1] == {"name": "es", "available": False, "documents": None}


# ---------- search on our engine ----------


def test_search_returns_marked_titles_and_snippets(client, sample_index):
    body = search(client, q="inverted index")
    assert body["total"] == 6
    assert body["engine"] == "scratch"
    first = body["hits"][0]
    [best] = sample_index.search("inverted index", k=1)
    assert (first["id"], first["score"]) == (best.doc_id, best.score)
    assert marked(first["title"]) == ["Inverted", "index"]
    assert text(first["snippet"]) == sample_index.docs["1"]["body"]
    assert first["category"] == "indexing"


def test_search_counts_facets_and_filters_by_category(client):
    everything = search(client, q="search ranking")
    assert everything["facets"][0] == {"category": "ranking", "count": 6}
    ranking = search(client, q="search ranking", category="ranking")
    assert ranking["total"] == 6
    assert {hit["category"] for hit in ranking["hits"]} == {"ranking"}
    assert ranking["facets"] == everything["facets"]


def test_search_pages_through_the_results(client, sample_index):
    first = search(client, q="search", size=3)
    second = search(client, q="search", size=3, page=2)
    expected = [hit.doc_id for hit in sample_index.search("search", k=6)]
    assert [hit["id"] for hit in first["hits"] + second["hits"]] == expected
    assert (second["page"], second["size"], second["total"]) == (2, 3, first["total"])


def test_search_suggests_a_fix_for_typos_unless_it_fixes_them(client):
    assert search(client, q="invertd indx")["suggestion"] == "inverted index"
    fixed = search(client, q="invertd indx", fuzzy="true")
    assert fixed["suggestion"] is None
    assert fixed["hits"][0]["id"] == "1"
    assert marked(fixed["hits"][0]["title"]) == ["Inverted", "index"]  # the corrected words


def test_a_fuzzy_search_corrects_each_word_once(client, monkeypatch):
    """Correcting a word scans the spelling index, the costly part of a fuzzy search."""
    corrected = []
    candidates = SpellingIndex.candidates

    def counted(self, word):
        corrected.append(word)
        return candidates(self, word)

    monkeypatch.setattr(SpellingIndex, "candidates", counted)
    search(client, q="elastisearch", fuzzy="true")
    assert corrected == ["elastisearch"]


def test_search_options_reach_the_engine(client, sample_index):
    body = search(client, q="inverted index", ranker="tfidf", mode="and")
    options = SearchOptions(ranker="tfidf", mode="and")
    expected = sample_index.search("inverted index", options=options)
    assert [(hit["id"], hit["score"]) for hit in body["hits"]] == [
        (hit.doc_id, hit.score) for hit in expected
    ]


def test_a_phrase_search(client):
    body = search(client, q='"search engine"')
    assert body["total"] >= 1
    assert all("search" in text(hit["snippet"]).lower() for hit in body["hits"])


def test_a_query_without_words_finds_nothing(client):
    body = search(client, q="")
    assert (body["total"], body["hits"], body["facets"]) == (0, [], [])


@pytest.mark.parametrize(
    ("params", "status", "detail"),
    [
        ({"q": "x", "page": 101, "size": 10}, 400, f"only the first {MAX_RESULTS} results"),
        ({"q": " ".join(["word"] * (MAX_QUERY_TERMS + 1))}, 400, "queries are limited to"),
        ({"q": "x", "engine": "es"}, 400, "runs our engine only"),
        ({"q": "x", "size": MAX_PAGE_SIZE + 1}, 422, None),
        ({"q": "x", "page": 0}, 422, None),
        ({"q": "x", "engine": "solr"}, 422, None),
        ({"q": "x", "category": ""}, 422, None),
        ({"q": "x", "rankr": "tfidf"}, 422, None),  # a typo in a name is refused, not ignored
        ({}, 422, None),
    ],
)
def test_bad_search_requests_are_refused(client, params, status, detail):
    response = client.get("/api/search", params=params)
    assert response.status_code == status
    if detail is not None:
        assert detail in response.json()["detail"]


@pytest.mark.parametrize(("path", "params"), [("/api/search", {}), ("/api/explain", {"id": "1"})])
def test_a_fuzzy_query_is_limited_in_length(client, path, params):
    """A fuzzy word costs Elasticsearch an automaton: 64 long ones, seconds of its time."""
    longest = ("invertd indx " * 30)[:MAX_FUZZY_QUERY_LENGTH]
    assert client.get(path, params={**params, "q": longest, "fuzzy": "true"}).status_code == 200
    response = client.get(path, params={**params, "q": longest + "x", "fuzzy": "true"})
    assert response.status_code == 422
    [problem] = response.json()["detail"]
    assert problem["msg"] == f"fuzzy queries are limited to {MAX_FUZZY_QUERY_LENGTH} characters"
    assert client.get(path, params={**params, "q": longest + "x"}).status_code == 200  # not fuzzy


# ---------- search on Elasticsearch ----------

ES_HIT = {
    "_id": "7",
    "_score": 2.479618,  # how Elasticsearch writes the 32-bit float 2.4796180725097656
    "_source": {"title": "Fuzzy <search>", "category": "query features"},
    "highlight": {
        "title": ["Fuzzy &lt;<mark>search</mark>&gt;"],
        "body": ["a <mark>fuzzy</mark> query &amp; more"],
    },
}


def test_search_on_elasticsearch(es):
    client, fake = es
    fake.search_responses = [search_response([ES_HIT], {"query features": 3}, total=3), {}]
    body = search(client, q="fuzzy search", engine="es")
    [hit] = body["hits"]
    assert hit["score"] == float32(2.479618) == 2.4796180725097656  # exactly our engine's kind
    assert text(hit["title"]) == "Fuzzy <search>"
    assert marked(hit["title"]) == ["search"]
    assert text(hit["snippet"]) == "a fuzzy query & more"
    assert hit["category"] == "query features"
    assert body["facets"] == [{"category": "query features", "count": 3}]
    assert body["total"] == 3
    assert body["suggestion"] is None
    request = fake.called("search")[0]
    assert request["size"] == 10
    assert request["_source"] == {"includes": ["title", "category"]}


def test_an_elasticsearch_hit_without_highlights_shows_its_plain_title(es):
    client, fake = es
    hit = {"_id": "8", "_score": 1.0, "_source": {"title": "Plain"}}
    fake.search_responses = [search_response([hit]), {}]
    [shown] = search(client, q="plain", engine="es")["hits"]
    assert shown["title"] == [{"text": "Plain", "match": False}]
    assert shown["snippet"] == []
    assert shown["category"] is None


def test_elasticsearch_refuses_what_it_cannot_do(es):
    client, _ = es
    response = client.get("/api/search", params={"q": "x", "engine": "es", "ranker": "tfidf"})
    assert response.status_code == 400
    assert "BM25 only" in response.json()["detail"]


def test_an_unreachable_elasticsearch_is_503_without_details(es, caplog):
    client, fake = es
    fake.fail_with = TransportConnectionError("refused by 10.0.0.7:9200")
    response = client.get("/api/search", params={"q": "x", "engine": "es"})
    assert response.status_code == 503
    assert response.json() == {"detail": "the search engine cannot be reached right now"}
    assert "10.0.0.7" in caplog.text  # the details go to the server's log


def test_an_elasticsearch_error_is_502_without_details(es):
    client, fake = es
    fake.fail_with = not_found({"error": {"type": "index_not_found_exception"}})
    response = client.get("/api/search", params={"q": "x", "engine": "es"})
    assert response.status_code == 502
    assert response.json() == {"detail": "the search engine failed to answer"}


@pytest.mark.parametrize(
    ("error", "translated"),
    [
        (TransportConnectionError("refused"), EngineUnavailableError),
        (not_found({}), EngineFailedError),
        (KeyError("a bug stays a bug"), KeyError),  # not the client's: left alone
    ],
)
def test_engine_errors_translates_only_the_client_errors(error, translated):
    with pytest.raises(translated), engine_errors():
        raise error


# ---------- autocomplete ----------


def test_autocomplete_on_our_engine(client):
    assert client.get("/api/autocomplete", params={"prefix": "inv"}).json() == {
        "prefix": "inv",
        "completions": ["Inverted index"],
    }


def test_autocomplete_on_elasticsearch(es):
    client, fake = es
    hit = {"_id": "1", "_source": {"title": "Inverted index"}}
    fake.search_responses = [search_response([hit])]
    response = client.get("/api/autocomplete", params={"prefix": "inv", "engine": "es", "k": 3})
    assert response.json()["completions"] == ["Inverted index"]
    assert fake.called("search")[0]["size"] == 3


@pytest.mark.parametrize("params", [{"prefix": "x" * 257}, {"prefix": "x", "k": 0}, {}])
def test_bad_autocomplete_requests_are_refused(client, params):
    assert client.get("/api/autocomplete", params=params).status_code == 422


# ---------- explain ----------


def test_explain_on_our_engine_adds_up_to_the_score(client, sample_index):
    body = client.get("/api/explain", params={"q": "inverted index", "id": "1"}).json()
    [best] = sample_index.search("inverted index", k=1)
    assert body["matched"] is True
    assert body["score"] == best.score
    assert [part["terms"] for part in body["parts"]] == [["invert"], ["index"]]
    assert [part["boost"] for part in body["parts"]] == [1, 1]
    assert body["lines"][0].startswith("invert: idf ")


def test_explain_shows_a_repeated_word_once_with_its_count(client, sample_index):
    [best] = sample_index.search("index index index", k=1)
    params = {"q": "index index index", "id": best.doc_id}
    body = client.get("/api/explain", params=params).json()
    [part] = body["parts"]
    assert (part["terms"], part["boost"]) == (["index"], 3)
    assert body["score"] == best.score
    assert body["lines"][0].startswith("index x3: idf ")


def test_explain_a_document_that_does_not_match(client):
    body = client.get("/api/explain", params={"q": "inverted index", "id": "21"}).json()
    assert body == {
        "id": "21",
        "engine": "scratch",
        "matched": False,
        "score": None,
        "parts": [],
        "lines": [],
    }


def test_explain_on_elasticsearch(es):
    client, fake = es
    fake.explain_result = {
        "matched": True,
        "explanation": {"value": 2.479618, "description": "sum of:", "details": []},
    }
    body = client.get("/api/explain", params={"q": "x", "id": "1", "engine": "es"}).json()
    assert body["score"] == float32(2.479618)
    assert body["lines"] == ["2.480  sum of:"]
    assert body["parts"] == []
    fake.explain_result = {"matched": False}
    body = client.get("/api/explain", params={"q": "x", "id": "1", "engine": "es"}).json()
    assert (body["matched"], body["score"]) == (False, None)


def test_explain_needs_a_query_and_an_id(client):
    assert client.get("/api/explain", params={"q": "x"}).status_code == 422
    assert client.get("/api/explain", params={"id": "1"}).status_code == 422


# ---------- documents ----------


ODD_IDS = ["..", ".", "1\n", "x\ny"]  # ids that a URL path cannot carry


def test_a_whole_document(client, sample_index):
    body = client.get("/api/documents", params={"id": "1"}).json()
    assert body == {"id": "1", "engine": "scratch", "fields": sample_index.docs["1"]}


def test_a_missing_document_is_404(client):
    response = client.get("/api/documents", params={"id": "no/such"})
    assert response.status_code == 404
    assert response.json() == {"detail": "no document with this id"}


def test_a_document_from_elasticsearch(es):
    client, fake = es
    fake.stored["a/b"] = {"id": "a/b", "title": "Slash"}
    body = client.get("/api/documents", params={"id": "a/b", "engine": "es"}).json()
    assert body == {"id": "a/b", "engine": "es", "fields": {"id": "a/b", "title": "Slash"}}
    assert client.get("/api/documents", params={"id": "zz", "engine": "es"}).status_code == 404


@pytest.fixture(scope="module")
def odd_ids() -> TestClient:
    """Our engine, holding documents with the odd ids, and document "1"."""
    index = InvertedIndex()
    index.add_many([{"id": doc_id, "title": f"Document {doc_id!r}"} for doc_id in ["1", *ODD_IDS]])
    return TestClient(create_app(ScratchBackend(index)))


@pytest.mark.parametrize("doc_id", ODD_IDS)
def test_any_document_id_can_be_fetched(odd_ids, doc_id):
    """A query parameter carries any id. In the URL's path, a browser takes
    ".." and "." for folders, and the router stopped at a newline, so "1"
    and a newline fetched document "1"."""
    body = odd_ids.get("/api/documents", params={"id": doc_id}).json()
    assert body["fields"] == {"id": doc_id, "title": f"Document {doc_id!r}"}


@pytest.mark.parametrize("params", [{}, {"id": ""}])
def test_a_document_needs_an_id(client, params):
    assert client.get("/api/documents", params=params).status_code == 422


# ---------- the page, and the headers of every answer ----------


def test_the_page_and_its_files(client):
    page = client.get("/")
    assert page.status_code == 200
    assert '<script type="module" src="/static/app.js"></script>' in page.text
    assert client.head("/").status_code == 200
    script = client.get("/static/app.js")
    assert script.headers["content-type"].startswith("text/javascript")
    # The safety rule at the script's top: no text from the server ever becomes
    # HTML. These are the usual ways a script turns a string into markup.
    html_sinks = (
        r"\b(inner|outer)HTML\s*\+?=|insertAdjacentHTML|document\.write|createContextualFragment"
        r"|setHTMLUnsafe|parseHTMLUnsafe|DOMParser|srcdoc"
    )
    assert not re.search(html_sinks, script.text)
    assert client.get("/static/style.css").status_code == 200
    assert client.get("/static/favicon.svg").status_code == 200


@pytest.mark.parametrize("path", ["/", "/api/health", "/static/app.js", "/api/nothing"])
def test_every_answer_carries_the_security_headers(client, path):
    response = client.get(path)
    for name, value in SECURITY_HEADERS.items():
        assert response.headers[name] == value
    assert "script-src 'self'" in response.headers["content-security-policy"]


def test_a_server_error_carries_the_security_headers_too(scratch):
    class Broken(ScratchBackend):
        def search(self, *args, **kwargs):
            raise RuntimeError("a bug in the engine")

    client = TestClient(create_app(Broken(scratch.index)), raise_server_exceptions=False)
    response = client.get("/api/search", params={"q": "search"})
    assert response.status_code == 500
    for name, value in SECURITY_HEADERS.items():
        assert response.headers[name] == value
    assert response.headers["cache-control"] == "no-store"


def test_the_server_starts_and_stops(scratch):
    """Startup and shutdown are ASGI "lifespan" messages, not HTTP: no headers to add."""
    with TestClient(create_app(scratch)) as running:  # sends both
        assert running.get("/api/health").status_code == 200


def test_api_answers_are_not_cached(client):
    assert client.get("/api/health").headers["cache-control"] == "no-store"
    assert "cache-control" not in client.get("/").headers


def test_only_the_allowed_host_names_are_served(scratch):
    app = create_app(scratch, allowed_hosts=["localhost"])
    assert TestClient(app).get("/api/health").status_code == 400  # Host: testserver
    assert TestClient(app, base_url="http://localhost").get("/api/health").status_code == 200


def test_the_api_is_described_in_openapi_form(client):
    spec = client.get("/api/openapi.json").json()
    assert set(spec["paths"]) == {
        "/api/health",
        "/api/search",
        "/api/autocomplete",
        "/api/explain",
        "/api/documents",
    }
    assert client.get("/docs").status_code == 404  # its page would need scripts from a CDN


def test_a_backend_needs_an_index():
    with pytest.raises(TypeError, match="index must be an InvertedIndex"):
        ScratchBackend({})  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="engine must be an ElasticsearchEngine"):
        ElasticsearchBackend({})  # type: ignore[arg-type]
