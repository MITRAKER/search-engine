"""A stand-in for the Elasticsearch client, for unit tests without a server.

It records every call and answers with canned responses, so a test can check
both what the engine sends and how it reads the answer. Its index answers as
Elasticsearch 9.5.5 does for an index this engine made: the settings and the
mapping in engine_settings() and engine_mappings() were recorded from a live
server, and test_es_integration.py checks that it still answers so.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Final, cast

from elastic_transport import ApiResponseMeta, HttpHeaders, NodeConfig
from elasticsearch import Elasticsearch, NotFoundError

from searchengine.es_dsl import flat_settings, index_fingerprint, index_mappings, index_settings

# Data files that --reindex must refuse before it deletes the index: a good
# document, then one that Elasticsearch 9.5.5 refuses (a metadata field, a
# keyword over Lucene's 32,766-byte limit, an empty name, an empty path
# segment, a path that collides with a mapped field), or one with a lone
# surrogate, which our own document check (normalize_document) refuses.
GOOD_LINE: Final = '{"id": "g1", "title": "fine title", "body": "fine body"}'
BAD_LINES: Final = (
    '{"id": "1", "title": "bad \\ud800 char", "body": "index"}',
    '{"id": "1", "title": "t", "body": "index", "_id": "zzz"}',
    '{"id": "1", "title": "t", "body": "index", "_routing": "r"}',
    '{"id": "1", "title": "t", "body": "index", "_doc_count": "many"}',
    '{"id": "1", "title": "t", "body": "index", "category": "' + "c" * 40_000 + '"}',
    '{"id": "1", "title": "t", "body": "index", "": "x"}',
    '{"id": "1", "title": "t", "body": "index", "a..b": "x"}',
    '{"id": "1", "title": "t", "body": "index", "title.complete": "x"}',
    '{"id": "1", "title": "t", "body": "index", "category.x": "x"}',
)


def engine_settings() -> dict[str, Any]:
    """What Elasticsearch 9.5.5 answers to GET <index>/_settings?flat_settings=true
    for an index that an engine with the default k1 and b made, without the
    entries that differ from index to index (its name, uuid, creation date,
    version and data tier).
    """
    stopwords = "a an and are as at be but by for if in into is it no not of on or such"
    stopwords += " that the their then there these they this to was will with"
    return {
        "index.analysis.analyzer.plain.filter": ["lowercase", "max_token_length"],
        "index.analysis.analyzer.plain.tokenizer": "words",
        "index.analysis.analyzer.plain.type": "custom",
        "index.analysis.analyzer.scratch_english.filter": [
            "lowercase",
            "max_token_length",
            "lucene_english_stop",
            "porter_stem",
        ],
        "index.analysis.analyzer.scratch_english.tokenizer": "words",
        "index.analysis.analyzer.scratch_english.type": "custom",
        "index.analysis.analyzer.scratch_words.filter": [
            "lowercase",
            "max_token_length",
            "lucene_english_stop",
        ],
        "index.analysis.analyzer.scratch_words.tokenizer": "words",
        "index.analysis.analyzer.scratch_words.type": "custom",
        "index.analysis.filter.lucene_english_stop.stopwords": stopwords.split(),
        "index.analysis.filter.lucene_english_stop.type": "stop",
        "index.analysis.filter.max_token_length.max": "255",
        "index.analysis.filter.max_token_length.type": "length",
        "index.analysis.tokenizer.words.pattern": "[^\\p{L}\\p{M}\\p{N}]+",
        "index.analysis.tokenizer.words.type": "pattern",
        "index.number_of_replicas": "0",
        "index.number_of_shards": "1",
        "index.similarity.default.b": "0.75",
        "index.similarity.default.k1": "1.2",
        "index.similarity.default.type": "BM25",
    }


def engine_mappings() -> dict[str, Any]:
    """What Elasticsearch 9.5.5 answers to GET <index>/_mapping for an index
    that an engine with the default fields made, without its _meta."""
    return {
        "dynamic": "false",
        "properties": {
            "body": {"analyzer": "scratch_english", "copy_to": ["spelling"], "type": "text"},
            "category": {"type": "keyword"},
            "id": {"type": "keyword"},
            "spelling": {"analyzer": "scratch_words", "type": "text"},
            "title": {
                "analyzer": "scratch_english",
                "copy_to": ["spelling"],
                "fields": {
                    "complete": {
                        "analyzer": "plain",
                        "doc_values": False,
                        "max_shingle_size": 3,
                        "type": "search_as_you_type",
                    }
                },
                "type": "text",
            },
        },
    }


@dataclass
class Response:
    """What the real client returns: the parsed JSON is in ``body``."""

    body: Any


def not_found(body: dict[str, Any]) -> NotFoundError:
    """The error the real client raises for an HTTP 404."""
    meta = ApiResponseMeta(
        status=404,
        http_version="1.1",
        headers=HttpHeaders(),
        duration=0.0,
        node=NodeConfig("http", "localhost", 9200),
    )
    return NotFoundError("not found", meta, body)


def search_response(
    hits: list[dict[str, Any]] | None = None,
    facets: dict[str, int] | None = None,
    total: int | None = None,
) -> dict[str, Any]:
    """A search response body in Elasticsearch's format."""
    hits = hits or []
    buckets = [{"key": key, "doc_count": count} for key, count in (facets or {}).items()]
    return {
        "took": 3,
        "hits": {"total": {"value": len(hits) if total is None else total}, "hits": hits},
        "aggregations": {"facets": {"buckets": buckets}},
    }


class FakeIndices:
    def __init__(self, es: FakeElasticsearch) -> None:
        self.es = es

    def exists(self, **kwargs: Any) -> bool:
        self.es.record("indices.exists", kwargs)
        return self.es.existing

    def create(self, **kwargs: Any) -> Response:
        self.es.record("indices.create", kwargs)
        self.es.existing = True
        self.es.settings = flat_settings(kwargs["settings"])  # as Elasticsearch keeps them
        self.es.mappings = kwargs["mappings"]
        self.es.documents = 0
        return Response({"acknowledged": True})

    def put_mapping(self, **kwargs: Any) -> Response:
        self.es.record("indices.put_mapping", kwargs)
        self.es.mappings = self.es.mappings | {"_meta": kwargs["meta"]}
        return Response({"acknowledged": True})

    def delete(self, **kwargs: Any) -> Response:
        self.es.record("indices.delete", kwargs)
        self.es.existing = False
        return Response({"acknowledged": True})

    def _per_index(self, name: str, value: dict[str, Any]) -> Response:
        """Elasticsearch answers per concrete index: an alias may name several."""
        names = self.es.concrete or [name]
        return Response(dict.fromkeys(names, value))

    def get_settings(self, **kwargs: Any) -> Response:
        self.es.record("indices.get_settings", kwargs)
        return self._per_index(kwargs["index"], {"settings": self.es.settings})

    def get_mapping(self, **kwargs: Any) -> Response:
        self.es.record("indices.get_mapping", kwargs)
        return self._per_index(kwargs["index"], {"mappings": self.es.mappings})

    def refresh(self, **kwargs: Any) -> Response:
        self.es.record("indices.refresh", kwargs)
        return Response({})

    def analyze(self, **kwargs: Any) -> Response:
        self.es.record("indices.analyze", kwargs)
        return Response({"tokens": self.es.tokens})


class FakeElasticsearch:
    """Answers like Elasticsearch would, from the attributes a test sets."""

    def __init__(self, *, existing: bool = False) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.indices = FakeIndices(self)
        self.existing = existing
        self.settings: dict[str, Any] = engine_settings()
        # As an engine with the default settings made it, and filled it.
        fingerprint = index_fingerprint(index_settings(), index_mappings())
        self.mappings: dict[str, Any] = engine_mappings() | {
            "_meta": {"fingerprint": fingerprint, "complete": True, "documents": 25}
        }
        self.documents = 25  # what count() answers; bulk() adds the documents it creates
        self.concrete: list[str] = []  # the indices an alias names; empty: not an alias
        self.bulk_errors: dict[str, str] = {}  # document id -> error reason
        self.search_responses: list[dict[str, Any]] = []
        self.explain_result: dict[str, Any] | Exception = {"matched": True, "explanation": {}}
        self.tokens: list[dict[str, Any]] = []
        self.stored: dict[str, dict[str, Any]] = {}  # what get() finds, by document id
        self.fail_with: Exception | None = None  # raised by the next call

    def record(self, name: str, kwargs: dict[str, Any]) -> None:
        if self.fail_with is not None:
            error, self.fail_with = self.fail_with, None
            raise error
        self.calls.append((name, kwargs))

    def called(self, name: str) -> list[dict[str, Any]]:
        """The arguments of every call to ``name``, in order."""
        return [kwargs for call, kwargs in self.calls if call == name]

    def options(self, **kwargs: Any) -> FakeElasticsearch:
        self.record("options", kwargs)
        return self

    def bulk(self, **kwargs: Any) -> Response:
        self.record("bulk", kwargs)
        actions = kwargs["operations"][::2]
        items = []
        for action in actions:
            doc_id = action["create"]["_id"]
            item: dict[str, Any] = {"_id": doc_id, "status": 201}
            if doc_id in self.bulk_errors:
                item = {"_id": doc_id, "status": 409, "error": {"reason": self.bulk_errors[doc_id]}}
            items.append({"create": item})
        self.documents += sum("error" not in item["create"] for item in items)
        return Response({"errors": bool(self.bulk_errors), "items": items})

    def info(self, **kwargs: Any) -> Response:
        self.record("info", kwargs)
        return Response({"version": {"number": "9.5.5"}})

    def count(self, **kwargs: Any) -> Response:
        self.record("count", kwargs)
        return Response({"count": self.documents})

    def search(self, **kwargs: Any) -> Response:
        self.record("search", kwargs)
        return Response(self.search_responses.pop(0))

    def get(self, **kwargs: Any) -> Response:
        self.record("get", kwargs)
        doc_id = kwargs["id"]
        if doc_id not in self.stored:
            raise not_found({"_index": kwargs["index"], "_id": doc_id, "found": False})
        return Response({"_id": doc_id, "found": True, "_source": self.stored[doc_id]})

    def explain(self, **kwargs: Any) -> Response:
        self.record("explain", kwargs)
        if isinstance(self.explain_result, Exception):
            raise self.explain_result
        return Response(self.explain_result)


def fake_client(**kwargs: Any) -> tuple[Elasticsearch, FakeElasticsearch]:
    """The fake, typed as a real client for the engine, and as itself for the test."""
    fake = FakeElasticsearch(**kwargs)
    return cast(Elasticsearch, fake), fake
