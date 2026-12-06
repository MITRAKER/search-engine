"""One interface over both engines, in the shape the web API returns.

The API serves our engine and Elasticsearch through the same endpoints.
Each engine gets a backend class with the same methods (the ``Backend``
protocol), which turns the engine's own results into the same plain
dataclasses: a page of hits with snippets, the total, facets, a "did you
mean" and the time taken. The API code never needs to know which engine
answered.

This module needs nothing outside the standard library. The Elasticsearch
backend lives in ``es_backend.py``, so that a server without Elasticsearch
never imports the ``elasticsearch`` package.
"""

from __future__ import annotations

import time
from array import array
from collections.abc import Collection
from dataclasses import dataclass
from typing import Literal, Protocol, TypeAlias

from ..autocomplete import TitleCompleter
from ..highlight import Phrase, Segment, mark, snippet
from ..index import FACET_FIELD, ClauseScore, Hit, InvertedIndex, SearchOptions, normalize_doc_id

EngineName: TypeAlias = Literal["scratch", "es"]


class EngineUnavailableError(RuntimeError):
    """The engine cannot be reached right now (Elasticsearch is down)."""


class EngineFailedError(RuntimeError):
    """The engine was reached, but it failed to answer."""


@dataclass(frozen=True, slots=True)
class PageHit:
    """One result, as the page shows it."""

    doc_id: str
    score: float
    title: list[Segment]  # the whole title, with the query's words marked
    snippet: list[Segment]  # a short piece of the text, with the query's words marked
    category: str | None


@dataclass(frozen=True, slots=True)
class ResultPage:
    """The best hits of one search, and what a results page shows around them."""

    hits: list[PageHit]
    total: int  # how many documents match (in the category, if one is chosen)
    facets: dict[str, int]  # matching documents per category, before the category filter
    suggestion: str | None  # "did you mean"
    took_ms: float  # the search alone, as the server timed it


@dataclass(frozen=True, slots=True)
class Explanation:
    """Why a document got its score."""

    matched: bool
    score: float | None
    parts: list[ClauseScore]  # our engine: one part per query term or phrase
    lines: list[str]  # the same, as text (Elasticsearch: its own explanation)


class Backend(Protocol):
    """What the API needs from an engine."""

    @property
    def name(self) -> EngineName:
        """Which engine this is."""

    def documents(self) -> int:
        """How many documents the engine holds."""

    def search(
        self, query: str, *, k: int, options: SearchOptions, category: str | None
    ) -> ResultPage:
        """The best ``k`` hits, with what a results page shows around them."""

    def autocomplete(self, prefix: str, *, k: int) -> list[str]:
        """At most ``k`` titles that complete ``prefix``."""

    def explain(self, query: str, doc_id: str, *, options: SearchOptions) -> Explanation:
        """Why the document got its score for the query."""

    def document(self, doc_id: str) -> dict[str, str] | None:
        """The whole document, or None if there is no such document."""


def text_field(fields: Collection[str]) -> str | None:
    """The field that snippets come from: the first one that is not the title."""
    return next((field for field in fields if field != "title"), None)


def explanation_line(part: ClauseScore) -> str:
    """One part of our engine's explanation, as text.

    A word the query holds several times counts that many times: x3.
    """
    terms = " ".join(part.terms) + (f" x{part.boost}" if part.boost > 1 else "")
    return f"{terms}: idf {part.idf:.4f}, tf {part.tf:g} -> {part.score:.4f}"


class ScratchBackend:
    """Our engine: an ``InvertedIndex`` in this process."""

    def __init__(self, index: InvertedIndex) -> None:
        if not isinstance(index, InvertedIndex):
            raise TypeError("index must be an InvertedIndex")
        self.index = index
        self.completer = TitleCompleter(
            {doc_id: doc.get("title", "") for doc_id, doc in index.docs.items()}
        )
        self.text_field = text_field(index.fields)

    @property
    def name(self) -> EngineName:
        return "scratch"

    def documents(self) -> int:
        return len(self.index)

    def search(
        self, query: str, *, k: int, options: SearchOptions, category: str | None
    ) -> ResultPage:
        started = time.perf_counter()
        page = self.index.search_page(query, k=k, options=options, category=category)
        took_ms = (time.perf_counter() - started) * 1000
        # With fuzzy on, the query is already corrected: no need to suggest.
        suggestion = None if options.fuzzy else self.index.suggest(query)
        # The words to mark are the ones searched for, corrections included.
        # The page holds them: parsing again would correct every word twice.
        parsed = page.parsed
        # A phrase is marked only where it occurs, as Elasticsearch marks it.
        terms = (
            Phrase.of(parsed.tokens)
            if parsed.phrase
            else frozenset(token.term for token in parsed.tokens)
        )
        hits = [self._hit(hit, terms) for hit in page.hits]
        return ResultPage(hits, page.total, page.facets, suggestion, took_ms)

    def _hit(self, hit: Hit, terms: frozenset[str] | Phrase) -> PageHit:
        doc = self.index.docs[hit.doc_id]
        text = "" if self.text_field is None else doc.get(self.text_field, "")
        return PageHit(
            doc_id=hit.doc_id,
            score=hit.score,
            title=mark(hit.title, terms),
            snippet=snippet(text, terms),
            category=doc.get(FACET_FIELD),
        )

    def autocomplete(self, prefix: str, *, k: int) -> list[str]:
        return self.completer.complete(prefix, k=k)

    def explain(self, query: str, doc_id: str, *, options: SearchOptions) -> Explanation:
        parts = self.index.explain(query, doc_id, options=options)
        if not parts:
            return Explanation(matched=False, score=None, parts=[], lines=[])
        # Added up as search adds them: in a 64-bit float, rounded to 32 bits.
        score = array("f", [sum(part.score for part in parts)])[0]
        lines = [explanation_line(part) for part in parts]
        return Explanation(matched=True, score=score, parts=parts, lines=lines)

    def document(self, doc_id: str) -> dict[str, str] | None:
        doc = self.index.docs.get(normalize_doc_id(doc_id))
        return None if doc is None else dict(doc)
