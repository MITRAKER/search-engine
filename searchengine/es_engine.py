"""The same search engine, on Elasticsearch.

Everything the from-scratch engine does by hand, Elasticsearch does inside
Lucene. ``ElasticsearchEngine`` creates an index that behaves like
``InvertedIndex`` (see ``es_dsl.py`` for how), fills it and searches it, with
the same arguments, so the two engines can be compared fairly.

On top of that it uses what a real product needs: a category filter with
facet counts, highlighted snippets, autocomplete and "did you mean".

It needs the optional ``elasticsearch`` package: ``pip install -e ".[es]"``.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Final

from elasticsearch import Elasticsearch, NotFoundError

from .analyzer import tokenize
from .es_dsl import (
    ANALYZER,
    MAX_AUTOCOMPLETE,
    SPELLING_FIELD,
    QueryType,
    apply_suggestions,
    autocomplete_query,
    build_query,
    build_rank_body,
    build_search_body,
    build_suggest_request,
    check_fields,
    flat_settings,
    index_fingerprint,
    index_mappings,
    index_settings,
)
from .index import (
    DEFAULT_FIELDS,
    FACET_FIELD,
    MAX_CATEGORY_LENGTH,
    SearchOptions,
    check_options,
    normalize_doc_id,
    normalize_document,
    resolve_field_weights,
    split_phrase,
)
from .scoring import DEFAULT_B, DEFAULT_K1

DEFAULT_INDEX: Final = "searchengine"
MAX_ANALYZE_LENGTH: Final = 10_000  # characters; Elasticsearch stops _analyze at 10,000 tokens
# The largest document, as JSON in UTF-8. A line of load_jsonl may be 10 MB
# (datasets.MAX_LINE_BYTES), a little less.
MAX_DOCUMENT_BYTES: Final = 10 * 2**20
BULK_CHUNK_SIZE: Final = 500  # documents per bulk request
# A bulk request is sent once its documents reach this many bytes. With one
# more document of at most MAX_DOCUMENT_BYTES, it holds less than 20 MiB of
# documents: far below http.max_content_length (100 MB), over which
# Elasticsearch refuses a request.
BULK_CHUNK_BYTES: Final = 10 * 2**20
_INDEX_NAME: Final = re.compile(r"[a-z0-9][a-z0-9_-]{0,99}")
# A lone surrogate: JSON can hold one ("\ud800"), but UTF-8 cannot encode it.
_LONE_SURROGATE: Final = re.compile(r"[\ud800-\udfff]")
# The live settings that must be ours, as flat_settings() writes them, except
# k1 and b, which are compared as numbers.
_COMPARED_SETTINGS: Final = ("index.analysis.", "index.similarity.")
_BM25_SETTINGS: Final = frozenset({"index.similarity.default.k1", "index.similarity.default.b"})


def default_url() -> str:
    """Where Elasticsearch runs: the ES_URL environment variable, or localhost."""
    return os.environ.get("ES_URL", "http://localhost:9200")


class IndexingError(RuntimeError):
    """Elasticsearch rejected documents in a bulk request."""


def _json_size(source: Mapping[str, str]) -> int:
    """The size of a document as it is sent: JSON, in UTF-8.

    Text that UTF-8 cannot encode (a lone surrogate) is refused here.
    """
    try:
        return len(json.dumps(source, ensure_ascii=False).encode("utf-8"))
    except UnicodeEncodeError:
        name = next((k for k, v in source.items() if _LONE_SURROGATE.search(k + v)), "")
        raise ValueError(
            f"document {source['id']}: field {name!r} holds a lone surrogate, "
            "which UTF-8 cannot encode"
        ) from None


def _compared(settings: Mapping[str, Any]) -> dict[str, Any]:
    """The analysis and similarity entries of flat settings, but k1 and b."""
    return {
        name: value
        for name, value in settings.items()
        if name.startswith(_COMPARED_SETTINGS) and name not in _BM25_SETTINGS
    }


def _category(source: Mapping[str, Any]) -> str | None:
    """A hit's category, if it has one."""
    category = source.get(FACET_FIELD)
    return None if category is None else str(category)


@dataclass(frozen=True, slots=True)
class EsHit:
    """One result. Snippets are HTML-escaped, with the matches in <mark> tags."""

    doc_id: str
    score: float
    title: str
    highlights: dict[str, list[str]]
    category: str | None = None


@dataclass(frozen=True, slots=True)
class EsResult:
    """One page of results, how many documents matched, and the facet counts."""

    hits: list[EsHit]
    total: int
    facets: dict[str, int]
    took_ms: int


@dataclass(frozen=True, slots=True)
class EsRanking:
    """Only the ranking: document ids and scores, best first (for benchmarks)."""

    doc_ids: list[str]
    scores: list[float]
    took_ms: int  # Elasticsearch's own time, without the trip over the network


class ElasticsearchEngine:
    """Create, fill and search one Elasticsearch index."""

    def __init__(
        self,
        client: Elasticsearch | None = None,
        *,
        index: str = DEFAULT_INDEX,
        fields: Iterable[str] = DEFAULT_FIELDS,
        k1: float = DEFAULT_K1,
        b: float = DEFAULT_B,
    ) -> None:
        if not isinstance(index, str) or not _INDEX_NAME.fullmatch(index):
            raise ValueError(f"invalid index name {index!r}: use a-z, 0-9, '-' and '_'")
        self.index = index
        self.fields = check_fields(fields)
        self.settings = index_settings(k1, b)
        self.mappings = index_mappings(self.fields)
        self.fingerprint = index_fingerprint(self.settings, self.mappings)
        self.k1, self.b = float(k1), float(b)  # as index_settings sends them
        self.client = client if client is not None else Elasticsearch(default_url())

    # ---------- managing the index ----------

    def create_index(self, *, recreate: bool = False) -> bool:
        """Create the index. Returns False if it already existed and was kept.

        An existing index is kept only if it is the one this engine makes:
        this engine made it, with the same settings and fields (its
        fingerprint says so), and it still has one shard, the same k1 and b,
        and exactly the analysis settings and mappings this engine sends. And
        it must be complete: the last load into it finished, and it holds as
        many documents as it did then. Otherwise it raises ValueError, and the
        index is left as it is.
        """
        if not isinstance(recreate, bool):
            raise TypeError("recreate must be True or False")
        exists = bool(self.client.indices.exists(index=self.index))
        if exists and not recreate:
            self._check_complete(self._check_identity())
            return False
        if exists:
            self.client.indices.delete(index=self.index)
        # Empty until a load finishes: if this run stops now, the next one
        # sees an unfinished index, and refuses it instead of searching it.
        mappings = self.mappings | {"_meta": self._meta(None)}
        self.client.indices.create(index=self.index, settings=self.settings, mappings=mappings)
        return True

    def _meta(self, documents: int | None) -> dict[str, Any]:
        """What the index records about itself, in its mapping's ``_meta``: who
        made it, and how many documents it held when a load last finished.
        None: no load has finished since the index was made or a load began.
        """
        if documents is None:
            return {"fingerprint": self.fingerprint, "complete": False}
        return {"fingerprint": self.fingerprint, "complete": True, "documents": documents}

    def _mark(self, documents: int | None) -> None:
        self.client.indices.put_mapping(index=self.index, meta=self._meta(documents))

    def _only(self, body: Mapping[str, Any]) -> Mapping[str, Any]:
        """The entry of a per-index answer. The name may be an alias of several indices."""
        entries = list(body.values())
        if len(entries) != 1:
            raise ValueError(f"{self.index!r} names {len(entries)} indices, not one")
        return dict(entries[0])

    def _check_identity(self) -> dict[str, Any]:
        """Refuse an index that would score differently from the one this engine makes.

        The fingerprint in the ``_meta`` says how the index was made. But k1,
        b and the analyzers can be changed on a closed index, and a field's
        search_analyzer or norms on an open one, and the ``_meta`` stays. So
        what the index is now is compared with what this engine sends.
        Returns the index's ``_meta``.
        """
        response = self.client.indices.get_settings(index=self.index, flat_settings=True)
        settings = self._only(response.body)["settings"]
        prefix = "index.similarity.default."
        found = (settings.get(prefix + "k1"), settings.get(prefix + "b"))
        if None in found or (float(found[0]), float(found[1])) != (self.k1, self.b):
            raise ValueError(
                f"index {self.index!r} has k1, b = {found}, not {(self.k1, self.b)}; recreate it"
            )
        shards = settings.get("index.number_of_shards")
        if shards != "1":  # a split or shrunk copy keeps the _meta, not the shard count
            raise ValueError(f"index {self.index!r} has {shards} shards, not 1; recreate it")
        response = self.client.indices.get_mapping(index=self.index)
        mappings = dict(self._only(response.body)["mappings"])
        meta = dict(mappings.pop("_meta", {}))
        if meta.get("fingerprint") != self.fingerprint:
            raise ValueError(
                f"index {self.index!r} was not made by this engine with these settings "
                "and fields; recreate it"
            )
        if _compared(settings) != _compared(flat_settings(self.settings)):
            raise ValueError(
                f"index {self.index!r} has other analysis or similarity settings than "
                "this engine makes; recreate it"
            )
        if mappings != self.mappings:
            raise ValueError(
                f"index {self.index!r} has other mappings than this engine makes; recreate it"
            )
        return meta

    def _check_complete(self, meta: Mapping[str, Any]) -> None:
        """Refuse an index that may miss documents.

        Its last load must have finished, and it must still hold as many
        documents as it did then. A copy made with ``_reindex`` from our
        mapping carries our ``_meta``, even when the copy stopped part-way.
        """
        documents = meta.get("documents")
        counted = isinstance(documents, int) and not isinstance(documents, bool)
        if meta.get("complete") is not True or not counted:
            raise ValueError(
                f"index {self.index!r} was not filled completely (a load failed or was "
                "stopped); recreate it"
            )
        count = self.count()
        if count != documents:
            raise ValueError(
                f"index {self.index!r} holds {count} documents, not the {documents} its last "
                "load left; recreate it"
            )

    def delete_index(self) -> None:
        """Delete the index, if it exists."""
        self.client.options(ignore_status=404).indices.delete(index=self.index)

    def index_documents(self, docs: Iterable[Mapping[str, Any]]) -> int:
        """Add documents with the bulk API, then refresh so they are searchable.

        The index must exist (``create_index``): otherwise Elasticsearch would
        make one with its default analyzer. It must also be the index this
        engine makes, as ``create_index`` checks before it reuses one, though
        its last load need not have finished: otherwise the load would fill
        an index that scores differently, and mark it as ours. Nothing is
        sent to an index that fails this check. Each document is checked as
        ``check_documents`` says, before its request is sent. A bulk request
        holds an action line and a source line per document. A new request
        starts every BULK_CHUNK_SIZE documents, or sooner, once one holds
        BULK_CHUNK_BYTES of documents. A document may be MAX_DOCUMENT_BYTES at
        most, so a request holds less than 20 MiB of documents, far below the
        100 MB Elasticsearch accepts (http.max_content_length). We use the
        ``create`` action, not ``index``, so a duplicate id is an error
        instead of a silent overwrite.

        A load is not atomic. When one fails, Elasticsearch keeps the requests
        sent before, and every good document of the failing request, even
        those after the bad one. So just before its first request, a load
        marks the index unfinished, and ``create_index`` will not reuse it
        until a load finishes. A document our own check refuses stops the
        load before its request is sent: if no request was sent yet, the
        index is left as it was. A load that finishes records how many
        documents the index then holds, which ``create_index`` checks.
        """
        if not self.client.indices.exists(index=self.index):
            raise ValueError(f"index {self.index!r} does not exist: create it first")
        self._check_identity()
        added, size = 0, 0
        operations: list[dict[str, Any]] = []
        for doc in docs:
            source, length = self._source(doc)
            operations += [{"create": {"_index": self.index, "_id": source["id"]}}, source]
            size += length
            if len(operations) == 2 * BULK_CHUNK_SIZE or size >= BULK_CHUNK_BYTES:
                added += self._bulk(operations, first=added == 0)
                operations, size = [], 0
        if operations:
            added += self._bulk(operations, first=added == 0)
        self.client.indices.refresh(index=self.index)
        self._mark(self.count())  # what create_index will expect it to hold
        return added

    def check_documents(self, docs: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
        """Check documents as ``index_documents`` would, and that no id repeats.

        Nothing is sent. Returns the documents as they would be indexed, so a
        caller can check a whole file before it deletes an index. Each one is
        checked like ``InvertedIndex.add``, and for what Elasticsearch would
        refuse. Each of these raises a ValueError that names the document and
        the field:

        * a field name that is blank, starts with "_" (Elasticsearch's own
          fields, like _id) or holds a "." (a path into an object, which can
          clash with a mapped field, as "title.complete" does);
        * a category longer than MAX_CATEGORY_LENGTH characters, the longest
          the category filter takes (Lucene refuses a keyword of more than
          32,766 bytes);
        * text that UTF-8 cannot encode: a lone surrogate, which JSON can hold.

        It also refuses a document of more than MAX_DOCUMENT_BYTES as JSON.
        What only the server knows can still fail a load: a full disk, a
        read-only index, a timeout, or a lower http.max_content_length.
        """
        checked: list[dict[str, Any]] = []
        ids: set[str] = set()
        for doc in docs:
            source, _ = self._source(doc)
            if source["id"] in ids:
                raise ValueError(f"duplicate document id: {source['id']}")
            ids.add(source["id"])
            checked.append(source)
        return checked

    def _source(self, doc: Mapping[str, Any]) -> tuple[dict[str, Any], int]:
        """A document as it is sent, and its size, checked as ``check_documents`` says."""
        source = normalize_document(doc)  # keeps "id": the index sorts ties by it
        doc_id = source["id"]
        if SPELLING_FIELD in source:
            raise ValueError(f"document {doc_id}: field {SPELLING_FIELD!r} is reserved")
        for name in source:
            if not name.strip() or name.startswith("_") or "." in name:
                raise ValueError(
                    f"document {doc_id}: field {name!r}: Elasticsearch needs a name that is "
                    "not blank, does not start with '_' and holds no '.'"
                )
        if len(source.get(FACET_FIELD, "")) > MAX_CATEGORY_LENGTH:
            raise ValueError(
                f"document {doc_id}: field {FACET_FIELD!r} is longer than "
                f"{MAX_CATEGORY_LENGTH} characters"
            )
        size = _json_size(source)  # the encoding is the costly part: done once
        if size > MAX_DOCUMENT_BYTES:
            raise ValueError(
                f"document {doc_id} is {size} bytes as JSON, more than {MAX_DOCUMENT_BYTES}"
            )
        return source, size

    def _bulk(self, operations: list[dict[str, Any]], *, first: bool) -> int:
        """Send one bulk request: the ``first`` of a load marks the index unfinished."""
        if first:  # from now on, a load that stops leaves the index half filled
            self._mark(None)
        response = self.client.bulk(operations=operations).body
        items = [item["create"] for item in response["items"]]
        failed = [item for item in items if "error" in item]
        if failed:
            failure = failed[0]
            raise IndexingError(
                f"{len(failed)} of {len(items)} documents failed; "
                f"first: id {failure['_id']}: {failure['error']['reason']}"
            )
        return len(items)

    def count(self) -> int:
        """How many documents the index holds."""
        return int(self.client.count(index=self.index).body["count"])

    # ---------- searching ----------

    def _query(
        self,
        query: str,
        options: SearchOptions | None,
        field_weights: Mapping[str, float] | None,
        query_type: QueryType = "combined_fields",
    ) -> tuple[dict[str, Any], list[str]]:
        options = SearchOptions(k1=self.k1, b=self.b) if options is None else options
        check_options(options)
        if (options.k1, options.b) != (self.k1, self.b):
            raise ValueError(
                "k1 and b are settings of the Elasticsearch index: "
                "use the index's values, or recreate it with new ones"
            )
        weights = resolve_field_weights(self.fields, field_weights)
        return build_query(query, options, weights, query_type), list(weights)

    def rank(
        self,
        query: str,
        *,
        k: int = 10,
        options: SearchOptions | None = None,
        field_weights: Mapping[str, float] | None = None,
        query_type: QueryType = "combined_fields",
    ) -> EsRanking:
        """Rank only: the ids and scores of the k best documents, for benchmarks.

        ``query_type="best_fields"`` scores each field on its own instead of
        as one (BM25F), like BEIR's Elasticsearch baseline.
        """
        es_query, _ = self._query(query, options, field_weights, query_type)
        response = self.client.search(index=self.index, **build_rank_body(es_query, k)).body
        hits = response["hits"]["hits"]
        return EsRanking(
            doc_ids=[str(hit["_id"]) for hit in hits],
            scores=[float(hit["_score"]) for hit in hits],
            took_ms=int(response["took"]),
        )

    def search_body(
        self,
        query: str,
        *,
        k: int = 10,
        options: SearchOptions | None = None,
        field_weights: Mapping[str, float] | None = None,
        category: str | None = None,
    ) -> dict[str, Any]:
        """The request ``search`` sends, after checking every argument."""
        es_query, fields = self._query(query, options, field_weights)
        return build_search_body(es_query, k, fields, category)

    def search(
        self,
        query: str,
        *,
        k: int = 10,
        options: SearchOptions | None = None,
        field_weights: Mapping[str, float] | None = None,
        category: str | None = None,
    ) -> EsResult:
        """Search, optionally in one category. Same arguments as ``InvertedIndex.search``."""
        body = self.search_body(
            query, k=k, options=options, field_weights=field_weights, category=category
        )
        response = self.client.search(index=self.index, **body).body
        hits = [
            EsHit(
                doc_id=str(hit["_id"]),
                score=float(hit["_score"]),
                title=str(hit["_source"].get("title", "")),
                highlights=dict(hit.get("highlight", {})),
                category=_category(hit["_source"]),
            )
            for hit in response["hits"]["hits"]
        ]
        buckets = response["aggregations"]["facets"]["buckets"]
        facets = {str(bucket["key"]): int(bucket["doc_count"]) for bucket in buckets}
        total = int(response["hits"]["total"]["value"])
        return EsResult(hits, total, facets, int(response["took"]))

    def explain(
        self,
        query: str,
        doc_id: str | int,
        *,
        options: SearchOptions | None = None,
        field_weights: Mapping[str, float] | None = None,
    ) -> dict[str, Any]:
        """Elasticsearch's own breakdown of one document's score.

        ``matched`` is False when the document does not match (or does not exist).
        """
        es_query, _ = self._query(query, options, field_weights)
        doc_id = normalize_doc_id(doc_id)
        try:
            response = self.client.explain(index=self.index, id=doc_id, query=es_query)
        except NotFoundError as error:
            if isinstance(error.body, dict) and error.body.get("matched") is False:
                return dict(error.body)  # no such document (a missing index still raises)
            raise
        return dict(response.body)

    def document(self, doc_id: str | int) -> dict[str, str] | None:
        """The stored document with this id, or None if the index has none."""
        doc_id = normalize_doc_id(doc_id)
        try:
            response = self.client.get(index=self.index, id=doc_id)
        except NotFoundError as error:
            if isinstance(error.body, dict) and error.body.get("found") is False:
                return None  # no such document (a missing index still raises)
            raise
        return {str(name): str(value) for name, value in response.body["_source"].items()}

    def suggest(self, query: str) -> str | None:
        """'Did you mean ...?' from Elasticsearch's term suggester.

        The query is checked like ``InvertedIndex.suggest`` checks it.
        """
        split_phrase(query)  # a str, within the length limit
        words = tokenize(query)
        request = build_suggest_request(words, self.fields)
        if not request:
            return None
        response = self.client.search(index=self.index, size=0, **request)
        return apply_suggestions(words, response.body)

    def autocomplete(self, prefix: str, *, k: int = 5) -> list[str]:
        """Titles that contain every word typed so far, the last one maybe in part."""
        query = autocomplete_query(prefix)  # checks the prefix
        if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= MAX_AUTOCOMPLETE:
            raise ValueError(f"k must be an int between 1 and {MAX_AUTOCOMPLETE}")
        if "title" not in self.fields or not prefix.strip():
            return []
        response = self.client.search(
            index=self.index, size=k, query=query, source_includes=["title"]
        )
        titles = [str(hit["_source"].get("title", "")) for hit in response.body["hits"]["hits"]]
        return list(dict.fromkeys(title for title in titles if title))

    def analyze(self, text: str) -> list[tuple[str, int]]:
        """Run Elasticsearch's copy of our analyzer: (term, position) pairs."""
        if not isinstance(text, str):
            raise TypeError("text must be a str")
        if len(text) > MAX_ANALYZE_LENGTH:
            raise ValueError(f"text is longer than {MAX_ANALYZE_LENGTH} characters")
        response = self.client.indices.analyze(index=self.index, analyzer=ANALYZER, text=text)
        return [(str(t["token"]), int(t["position"])) for t in response.body["tokens"]]
