"""A local Elasticsearch backend with the same lexical analyzer as the Python index."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Final, cast
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from uuid import uuid4

from .analyzer import ENGLISH_STOPWORDS, MAX_TOKEN_LENGTH
from .index import (
    DEFAULT_FIELDS,
    MAX_RESULTS,
    Hit,
    normalize_document,
    resolve_field_weights,
    split_phrase,
)

DEFAULT_ES_URL: Final = "http://localhost:9200"
BATCH_DOCUMENTS: Final = 500
BATCH_BYTES: Final = 16 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class SearchResult:
    """Ranked hits, category counts, and optional Lucene score explanations."""

    hits: list[Hit]
    categories: dict[str, int]
    explanations: dict[str, dict[str, Any]]


def index_definition() -> dict[str, Any]:
    """The same tokenizer and filter chain as ``es_dsl.analysis_settings()``."""
    analysis = {
        "tokenizer": {"words": {"type": "pattern", "pattern": r"[^\p{L}\p{M}\p{N}]+"}},
        "filter": {
            "max_length": {"type": "length", "max": MAX_TOKEN_LENGTH},
            "english_stop": {"type": "stop", "stopwords": sorted(ENGLISH_STOPWORDS)},
        },
        "analyzer": {
            "scratch": {
                "type": "custom",
                "tokenizer": "words",
                "filter": ["lowercase", "max_length", "english_stop", "porter_stem"],
            }
        },
    }
    return {
        "settings": {"number_of_shards": 1, "number_of_replicas": 0, "analysis": analysis},
        "mappings": {
            "dynamic": False,
            "properties": {
                "id": {"type": "keyword"},
                "title": {
                    "type": "text",
                    "analyzer": "scratch",
                    "fields": {"autocomplete": {"type": "search_as_you_type"}},
                },
                "body": {"type": "text", "analyzer": "scratch"},
                "category": {"type": "keyword", "ignore_above": 1024},
            },
        },
    }


def _query_dsl(
    query: str, mode: str, fuzzy: bool, field_weights: Mapping[str, float] | None
) -> dict[str, Any]:
    if mode not in ("or", "and"):
        raise ValueError(f"unknown mode {mode!r}")
    text, phrase = split_phrase(query)
    weights = resolve_field_weights(DEFAULT_FIELDS, field_weights)
    fields = [f"{field}^{weight}" for field, weight in weights.items()]
    params = {"query": text, "fields": fields}
    if phrase:
        return {"multi_match": {**params, "type": "phrase"}}
    if fuzzy:
        return {"multi_match": {**params, "operator": mode, "fuzziness": "AUTO"}}
    return {"combined_fields": {**params, "operator": mode}}


def _result(payload: dict[str, Any]) -> SearchResult:
    records = payload["hits"]["hits"]
    buckets = payload.get("aggregations", {}).get("categories", {}).get("buckets", [])
    return SearchResult(
        hits=[
            Hit(record["_id"], record["_score"], record["_source"].get("title", ""))
            for record in records
        ],
        categories={bucket["key"]: bucket["doc_count"] for bucket in buckets},
        explanations={
            record["_id"]: record["_explanation"] for record in records if "_explanation" in record
        },
    )


def _search_body(query: dict[str, Any], k: int, *, explain: bool = False) -> dict[str, Any]:
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError("k must be an int")
    if not 1 <= k <= MAX_RESULTS:
        raise ValueError(f"k must be between 1 and {MAX_RESULTS}")
    return {
        "size": k,
        "_source": ["title"],
        "query": query,
        "sort": ["_score", "id"],
        "explain": explain,
    }


class ElasticsearchIndex:
    """Index or query a concrete Elasticsearch index over the local HTTP API."""

    def __init__(self, url: str, name: str) -> None:
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError("Elasticsearch URL must be an absolute HTTP(S) URL")
        if parts.username is not None or parts.query or parts.fragment:
            raise ValueError("Elasticsearch URL must omit credentials, queries and fragments")
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,254}", name):
            raise ValueError("Elasticsearch index name must be a concrete lowercase name")
        self.url = url.rstrip("/")
        self.path = f"/{name}"

    def _request(
        self, method: str, path: str, body: object = None, *, ndjson: bytes | None = None
    ) -> dict[str, Any]:
        data = ndjson if ndjson is not None else (json.dumps(body).encode() if body else None)
        content_type = "application/x-ndjson" if ndjson is not None else "application/json"
        request = Request(  # noqa: S310  (the constructor validates the scheme)
            f"{self.url}{path}", data=data, method=method, headers={"Content-Type": content_type}
        )
        try:
            with urlopen(request, timeout=60) as response:  # noqa: S310  (validated scheme)
                return cast("dict[str, Any]", json.load(response))
        except HTTPError as error:
            with error:
                detail = error.read(2000).decode(errors="replace")
            raise OSError(f"Elasticsearch returned HTTP {error.code}: {detail}") from error

    @staticmethod
    @contextmanager
    def temporary(url: str = DEFAULT_ES_URL) -> Iterator[ElasticsearchIndex]:
        """Create and delete a fresh index owned by this run."""
        backend = ElasticsearchIndex(url, f"searchengine-{uuid4().hex}")
        backend.create()
        try:
            yield backend
        finally:
            backend._request("DELETE", backend.path)

    def create(self) -> None:
        """Create a new index without replacing any existing data."""
        self._request("PUT", self.path, index_definition())

    def version(self) -> str:
        return str(self._request("GET", "/")["version"]["number"])

    def _bulk(self, batch: list[bytes]) -> None:
        payload = self._request("POST", f"{self.path}/_bulk", ndjson=b"".join(batch))
        if payload["errors"]:
            error = next(
                item["create"]["error"] for item in payload["items"] if "error" in item["create"]
            )
            raise ValueError(f"Elasticsearch bulk indexing failed: {error}")

    def add_many(self, docs: Iterable[Mapping[str, Any]]) -> int:
        """Stream bounded batches, fail on duplicate IDs, and refresh before returning."""
        batch: list[bytes] = []
        count = size = 0
        for source in docs:
            doc = normalize_document(source)
            operation = json.dumps({"create": {"_id": doc["id"]}})
            record = f"{operation}\n{json.dumps(doc, ensure_ascii=False)}\n".encode()
            if len(record) > BATCH_BYTES:
                raise ValueError(f"document {doc['id']} exceeds {BATCH_BYTES} bytes")
            if batch and (len(batch) == BATCH_DOCUMENTS or size + len(record) > BATCH_BYTES):
                self._bulk(batch)
                batch, size = [], 0
            batch.append(record)
            size += len(record)
            count += 1
        if batch:
            self._bulk(batch)
            self._request("POST", f"{self.path}/_refresh")
        return count

    def search(
        self,
        query: str,
        *,
        k: int = 10,
        mode: str = "or",
        fuzzy: bool = False,
        field_weights: Mapping[str, float] | None = None,
        category: str | None = None,
        explain: bool = False,
    ) -> SearchResult:
        """Search weighted title/body fields with an optional exact category filter."""
        dsl = _query_dsl(query, mode, fuzzy, field_weights)
        if category is not None:
            dsl = {"bool": {"must": dsl, "filter": {"term": {"category": category}}}}
        body = _search_body(dsl, k, explain=explain)
        body["aggs"] = {"categories": {"terms": {"field": "category", "size": 10}}}
        return _result(self._request("POST", f"{self.path}/_search", body))

    def autocomplete(self, prefix: str, *, k: int = 5) -> list[Hit]:
        """Suggest titles as users type, including an unfinished final word."""
        text, _ = split_phrase(prefix)
        fields = ["title.autocomplete", "title.autocomplete._2gram", "title.autocomplete._3gram"]
        query = {
            "multi_match": {
                "query": text,
                "type": "bool_prefix",
                "fields": fields,
                "operator": "and",
            }
        }
        payload = self._request("POST", f"{self.path}/_search", _search_body(query, k))
        return _result(payload).hits
