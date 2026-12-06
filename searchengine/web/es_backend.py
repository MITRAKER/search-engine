"""The Elasticsearch engine behind the web API (see ``backends.py``).

Elasticsearch marks the matches itself: its snippets come back as HTML with
<mark> tags, and are turned into the same segments our engine makes. Its
errors are turned into the two the API knows: ``EngineUnavailableError`` when it
cannot be reached, and ``EngineFailedError`` when it answers with an error.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager

from elastic_transport import ConnectionError as TransportConnectionError
from elastic_transport import ConnectionTimeout, TransportError
from elasticsearch import ApiError

from ..es_dsl import explanation_lines
from ..es_engine import ElasticsearchEngine, EsHit
from ..highlight import Segment, from_marked_html
from ..index import SearchOptions
from ..scoring import float32
from .backends import (
    EngineFailedError,
    EngineName,
    EngineUnavailableError,
    Explanation,
    PageHit,
    ResultPage,
    text_field,
)


@contextmanager
def engine_errors() -> Iterator[None]:
    """Turn the client's errors into the API's two engine errors."""
    try:
        yield
    except (TransportConnectionError, ConnectionTimeout) as error:
        raise EngineUnavailableError(f"cannot reach Elasticsearch: {error}") from error
    except (ApiError, TransportError) as error:
        raise EngineFailedError(f"Elasticsearch: {error}") from error


def _marked(fragments: list[str] | None, fallback: str) -> list[Segment]:
    """Elasticsearch's first snippet of a field, or the plain fallback text."""
    if fragments:
        return from_marked_html(fragments[0])
    return [Segment(fallback, False)] if fallback else []


class ElasticsearchBackend:
    """The same engine, on Elasticsearch.

    Elasticsearch writes each 32-bit score in the fewest digits that tell it
    apart from its neighbors, such as 2.479618, and Python reads that as the
    nearest 64-bit float, which is not quite the 32-bit float itself. Rounded
    back to 32 bits, it is that score exactly, so the two engines report
    equal scores as equal numbers.
    """

    def __init__(self, engine: ElasticsearchEngine) -> None:
        if not isinstance(engine, ElasticsearchEngine):
            raise TypeError("engine must be an ElasticsearchEngine")
        self.engine = engine
        self.text_field = text_field(engine.fields)

    @property
    def name(self) -> EngineName:
        return "es"

    def documents(self) -> int:
        with engine_errors():
            return self.engine.count()

    def search(
        self, query: str, *, k: int, options: SearchOptions, category: str | None
    ) -> ResultPage:
        with engine_errors():
            started = time.perf_counter()
            result = self.engine.search(query, k=k, options=options, category=category)
            took_ms = (time.perf_counter() - started) * 1000
            suggestion = None if options.fuzzy else self.engine.suggest(query)
        hits = [self._hit(hit) for hit in result.hits]
        return ResultPage(hits, result.total, result.facets, suggestion, took_ms)

    def _hit(self, hit: EsHit) -> PageHit:
        text = [] if self.text_field is None else hit.highlights.get(self.text_field)
        return PageHit(
            doc_id=hit.doc_id,
            score=float32(hit.score),
            title=_marked(hit.highlights.get("title"), hit.title),
            snippet=_marked(text, ""),
            category=hit.category,
        )

    def autocomplete(self, prefix: str, *, k: int) -> list[str]:
        with engine_errors():
            return self.engine.autocomplete(prefix, k=k)

    def explain(self, query: str, doc_id: str, *, options: SearchOptions) -> Explanation:
        with engine_errors():
            result = self.engine.explain(query, doc_id, options=options)
        if not result.get("matched"):
            return Explanation(matched=False, score=None, parts=[], lines=[])
        explanation = result["explanation"]
        return Explanation(
            matched=True,
            score=float32(float(explanation["value"])),
            parts=[],
            lines=explanation_lines(explanation),
        )

    def document(self, doc_id: str) -> dict[str, str] | None:
        with engine_errors():
            return self.engine.document(doc_id)
