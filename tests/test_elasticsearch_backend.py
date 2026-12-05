import json
import os
from email.message import Message
from http import HTTPStatus
from io import BytesIO
from typing import Any
from urllib.error import HTTPError

import pytest

from searchengine import Hit
from searchengine.cli import main
from searchengine.datasets import load_jsonl
from searchengine.elasticsearch import ElasticsearchIndex
from tests.test_es_parity import CASES, GOLDEN, TOLERANCE

ENDPOINT = "http://localhost:9200"
RESULT = {
    "hits": {
        "hits": [
            {
                "_id": "1",
                "_score": 3.0,
                "_source": {"title": "Inverted index"},
                "_explanation": {"description": "BM25 score"},
            }
        ]
    },
    "aggregations": {"categories": {"buckets": [{"key": "indexing", "doc_count": 2}]}},
}


@pytest.fixture
def transport(monkeypatch):
    requests = []
    responses: list[dict[str, Any] | Exception] = []

    def urlopen(request, *, timeout):
        requests.append(request)
        result = responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return BytesIO(json.dumps(result).encode())

    monkeypatch.setattr("searchengine.elasticsearch.urlopen", urlopen)
    return requests, responses


@pytest.mark.parametrize("url", ["file:///x", "http:///x", "http://user@localhost", "http://a/#b"])
def test_client_rejects_invalid_endpoints(url):
    with pytest.raises(ValueError, match="Elasticsearch URL"):
        ElasticsearchIndex(url, "sample")


def test_index_cannot_use_wildcards():
    with pytest.raises(ValueError, match="concrete lowercase name"):
        ElasticsearchIndex(ENDPOINT, "*")


def test_temporary_index_batches_and_cleans_up(transport, monkeypatch):
    requests, responses = transport
    responses.extend([{}, {"errors": False}, {"errors": False}, {}, {}])
    monkeypatch.setattr("searchengine.elasticsearch.BATCH_DOCUMENTS", 1)
    with ElasticsearchIndex.temporary(ENDPOINT) as backend:
        assert backend.add_many([]) == 0
        assert backend.add_many([{"id": 1}, {"id": "two", "title": "Café"}]) == 2

    assert [request.method for request in requests] == ["PUT", "POST", "POST", "POST", "DELETE"]
    assert requests[0].full_url == requests[-1].full_url
    assert json.loads(requests[0].data)["settings"]["number_of_shards"] == 1
    assert requests[2].get_header("Content-type") == "application/x-ndjson"
    assert [json.loads(line) for line in requests[2].data.splitlines()] == [
        {"create": {"_id": "two"}},
        {"id": "two", "title": "Café"},
    ]
    assert requests[3].full_url.endswith("/_refresh")


def test_bulk_errors_and_size_limit(transport, monkeypatch):
    _, responses = transport
    backend = ElasticsearchIndex(ENDPOINT, "sample")
    responses.append({"errors": True, "items": [{"create": {"error": "duplicate"}}]})
    with pytest.raises(ValueError, match="duplicate"):
        backend.add_many([{"id": "x"}, {"id": "x"}])
    monkeypatch.setattr("searchengine.elasticsearch.BATCH_BYTES", 100)
    with pytest.raises(ValueError, match="document x exceeds 100 bytes"):
        backend.add_many([{"id": "x", "title": "x" * 100}])


def test_http_status_and_server_version(transport):
    _, responses = transport
    backend = ElasticsearchIndex(ENDPOINT, "sample")
    responses.extend(
        [
            {"version": {"number": "9.5.5"}},
            HTTPError(
                ENDPOINT, HTTPStatus.CONFLICT, "exists", Message(), BytesIO(b"already exists")
            ),
        ]
    )
    assert backend.version() == "9.5.5"
    with pytest.raises(OSError, match="HTTP 409: already exists"):
        backend.create()


def test_search_fields_sort_filter_and_explanations(transport):
    requests, responses = transport
    responses.append(RESULT)
    backend = ElasticsearchIndex(ENDPOINT, "sample")
    result = backend.search("inverted index", mode="and", category="indexing", explain=True)
    assert result.hits == [Hit("1", 3.0, "Inverted index")]
    assert result.categories == {"indexing": 2}
    assert result.explanations == {"1": {"description": "BM25 score"}}
    sent = json.loads(requests[0].data)
    assert sent["sort"] == ["_score", "id"]
    assert sent["explain"] is True
    assert sent["aggs"]["categories"]["terms"]["field"] == "category"
    assert sent["query"]["bool"] == {
        "must": {
            "combined_fields": {
                "query": "inverted index",
                "fields": ["title^3.0", "body^1.0"],
                "operator": "and",
            }
        },
        "filter": {"term": {"category": "indexing"}},
    }


def test_fuzzy_phrase_and_completion_requests(transport):
    requests, responses = transport
    responses.extend([RESULT, RESULT, RESULT])
    backend = ElasticsearchIndex(ENDPOINT, "sample")
    backend.search("inveted", fuzzy=True, field_weights={"body": 1.0})
    backend.search('"inverted index"')
    assert backend.autocomplete("inverted ind")[0].doc_id == "1"
    fuzzy, phrase, completion = [
        json.loads(request.data)["query"]["multi_match"] for request in requests
    ]
    assert fuzzy["fuzziness"] == "AUTO"
    assert fuzzy["fields"] == ["body^1.0"]
    assert phrase["type"] == "phrase"
    assert phrase["query"] == "inverted index"
    assert completion["type"] == "bool_prefix"


def test_query_rejects_bad_mode_and_k():
    backend = ElasticsearchIndex(ENDPOINT, "sample")
    with pytest.raises(ValueError, match="unknown mode"):
        backend.search("index", mode="maybe")
    with pytest.raises(TypeError, match="k must be an int"):
        backend.search("index", k=True)
    with pytest.raises(ValueError, match="k must be between"):
        backend.search("index", k=0)


@pytest.mark.parametrize(
    "args",
    [
        ["--category", "ranking"],
        ["--autocomplete"],
        ["--es-url", ENDPOINT, "--ranker", "tfidf"],
        ["--es-url", ENDPOINT, "--autocomplete", "--explain"],
    ],
)
def test_cli_rejects_conflicting_backend_flags(args):
    with pytest.raises(SystemExit) as error:
        main([*args, "ranking"])
    assert error.value.code == 2


def test_cli_backend_output(transport, capsys):
    _, responses = transport
    responses.extend([{}, {"errors": False}, {}, RESULT, {}])
    assert main(["--es-url", ENDPOINT, "--explain", "inverted"]) == 0
    output = capsys.readouterr().out
    assert "Inverted index" in output
    assert "BM25 score" in output
    assert "indexing (2)" in output

    responses.extend([{}, {"errors": False}, {}, RESULT, {}])
    assert main(["--es-url", ENDPOINT, "--autocomplete", "inverted ind"]) == 0
    assert capsys.readouterr().out == "Inverted index  (id=1)\n"

    record = {"_id": "1", "_score": 3.0, "_source": {"title": "Inverted index"}}
    responses.extend([{}, {"errors": False}, {}, {"hits": {"hits": [record]}}, {}])
    assert main(["--es-url", ENDPOINT, "inverted"]) == 0
    assert "Inverted index" in capsys.readouterr().out

    responses.extend([{}, {"errors": False}, {}, {"hits": {"hits": []}}, {}])
    assert main(["--es-url", ENDPOINT, "xylophone"]) == 0
    assert capsys.readouterr().out == "No results.\n"


@pytest.fixture(scope="module")
def es_url():
    url = os.environ.get("ES_URL")
    if not url:
        pytest.skip("set ES_URL to run against Elasticsearch")
    return url


@pytest.mark.integration
def test_live_golden_cases_match_in_elasticsearch(es_url):
    with ElasticsearchIndex.temporary(es_url) as backend:
        assert backend.add_many(GOLDEN["corpus"]) == len(GOLDEN["corpus"])
        for case in CASES:
            result = backend.search(
                case["query"],
                mode=case["mode"],
                k=len(GOLDEN["corpus"]),
                field_weights=case["weights"],
            )
            scores = {hit.doc_id: hit.score for hit in result.hits}
            assert scores == pytest.approx(dict(case["hits"]), rel=TOLERANCE), case["query"]


@pytest.mark.integration
def test_live_facets_autocomplete_and_fuzzy_search(es_url):
    with ElasticsearchIndex.temporary(es_url) as backend:
        assert backend.add_many(load_jsonl()) == 25
        assert backend.autocomplete("inverted ind")[0].title == "Inverted index"
        assert backend.search("elastisearch", fuzzy=True).hits
        filtered = backend.search("index", category="indexing", explain=True)
        assert filtered.hits
        assert [hit.doc_id for hit in filtered.hits] == ["1"]
        assert filtered.categories == {"indexing": 1}
        assert filtered.hits[0].doc_id in filtered.explanations
