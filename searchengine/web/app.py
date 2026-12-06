"""The JSON API, and the search page that uses it.

FastAPI turns typed Python functions into an HTTP API. Each parameter of a
route is read from the URL and checked against its type and limits; a
request that breaks them gets a 422 answer that lists the problems, before
our code runs. (A page number within its limit can still reach past the
first MAX_RESULTS results, with a large size: the search route itself
refuses that, with a 400.)
What a route returns is checked against its declared type and sent as
JSON. The same types describe the API in OpenAPI form, at
/api/openapi.json.

    GET /                         the search page (static/index.html)
    GET /api/health               whether each engine is up, and its document count
    GET /api/search               a page of results, with snippets and facets
    GET /api/autocomplete         titles that complete what the user typed
    GET /api/explain              why one document got its score
    GET /api/documents            one whole document, by its id

Each API route but /api/health takes ``engine=scratch`` (our engine, the
default) or ``engine=es``; /api/health reports every engine.

The page shows text from documents that nobody checked, so it is built to
be safe whatever they hold:

* the page's script puts text into the page with ``textContent``, never as
  HTML, so a document's "<script>" is shown, not run;
* a strict Content-Security-Policy lets the page load scripts, styles and
  images from this server only, and run no inline script at all;
* requests must name one of the server's own host names (``allowed_hosts``),
  which stops a web page elsewhere from reaching a server on localhost
  through DNS rebinding.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Any, Final, Literal, Self

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator
from pydantic_core import PydanticCustomError
from starlette.datastructures import MutableHeaders
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .. import __version__
from ..autocomplete import MAX_COMPLETIONS, MAX_PREFIX_LENGTH
from ..highlight import Segment
from ..index import (
    MAX_CATEGORY_LENGTH,
    MAX_DOC_ID_LENGTH,
    MAX_QUERY_LENGTH,
    MAX_RESULTS,
    Mode,
    Ranker,
    SearchOptions,
)
from .backends import Backend, EngineFailedError, EngineName, EngineUnavailableError, PageHit

STATIC_DIR: Final = Path(__file__).resolve().parent / "static"
MAX_PAGE_SIZE: Final = 50
MAX_FUZZY_QUERY_LENGTH: Final = 256  # characters; fuzzy work is costly (see _short_if_fuzzy)
SECURITY_HEADERS: Final = MappingProxyType(
    {
        # Everything from this server only, no inline script or style, and
        # the page may not be framed by another site (clickjacking).
        "Content-Security-Policy": (
            "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; "
            "connect-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
        ),
        "X-Content-Type-Options": "nosniff",  # a file is only ever what its type says
        "Referrer-Policy": "no-referrer",
        "Cross-Origin-Opener-Policy": "same-origin",
        "Cross-Origin-Resource-Policy": "same-origin",
        "Permissions-Policy": "camera=(), geolocation=(), microphone=(), payment=()",
    }
)
_LOG: Final = logging.getLogger(__name__)


# ---------- what the API returns ----------


class SegmentOut(BaseModel):
    """A piece of text, and whether it matches the query."""

    text: str
    match: bool


class HitOut(BaseModel):
    id: str
    score: float
    title: list[SegmentOut]
    snippet: list[SegmentOut]
    category: str | None


class FacetOut(BaseModel):
    category: str
    count: int


class SearchOut(BaseModel):
    query: str
    engine: EngineName
    total: int
    page: int
    size: int
    took_ms: float
    suggestion: str | None
    facets: list[FacetOut]
    hits: list[HitOut]


class EngineOut(BaseModel):
    name: EngineName
    available: bool
    documents: int | None


class HealthOut(BaseModel):
    status: Literal["ok"]
    version: str
    engines: list[EngineOut]


class CompletionsOut(BaseModel):
    prefix: str
    completions: list[str]


class PartOut(BaseModel):
    terms: list[str]
    boost: int = Field(description="how many times the query holds the word; it counts as many")
    idf: float
    tf: float
    score: float


class ExplainOut(BaseModel):
    id: str
    engine: EngineName
    matched: bool
    score: float | None
    parts: list[PartOut]
    lines: list[str]


class DocumentOut(BaseModel):
    id: str
    engine: EngineName
    fields: dict[str, str]


def _segments(segments: Sequence[Segment]) -> list[SegmentOut]:
    return [SegmentOut(text=segment.text, match=segment.match) for segment in segments]


def _hit(hit: PageHit) -> HitOut:
    return HitOut(
        id=hit.doc_id,
        score=hit.score,
        title=_segments(hit.title),
        snippet=_segments(hit.snippet),
        category=hit.category,
    )


@contextmanager
def _http_errors() -> Iterator[None]:
    """Turn the engines' errors into HTTP errors.

    A bad argument the engine finds (too many words, say) is the client's
    error, 400. An engine that cannot be reached is 503 and one that fails is
    502; their details go to the server's log, not to the client.
    """
    try:
        yield
    except (ValueError, TypeError) as error:
        raise HTTPException(400, str(error)) from error
    except EngineUnavailableError as error:
        _LOG.warning("%s (%r)", error, error.__cause__)
        raise HTTPException(503, "the search engine cannot be reached right now") from error
    except EngineFailedError as error:
        _LOG.error("%s (%r)", error, error.__cause__)
        raise HTTPException(502, "the search engine failed to answer") from error


def _status(backend: Backend) -> EngineOut:
    try:
        documents = backend.documents()
    except (EngineUnavailableError, EngineFailedError):
        return EngineOut(name=backend.name, available=False, documents=None)
    return EngineOut(name=backend.name, available=True, documents=documents)


# ---------- what the API takes ----------
# Each model declares the query parameters of one route, with their limits.
# extra="forbid": a parameter the route does not know (a typo, such as
# "rankr=tfidf") is refused with 422 instead of being silently ignored.


def _short_if_fuzzy(q: str, fuzzy: bool) -> None:
    """Refuse a fuzzy query longer than MAX_FUZZY_QUERY_LENGTH, with a 422.

    Fuzzy work grows with every word. For each one, Elasticsearch builds an
    automaton of the words within two edits of it, in each field: 64 words
    of 40 letters take it a second, and 64 of 255 letters need more memory
    than its circuit breaker allows. 256 characters still hold dozens of
    words, and the costliest such queries take it about 2 s on SciFact's
    5,183 abstracts: the limit bounds that cost, it does not make it small.

    Our engine compares each word it does not know with every indexed word
    of about its length. It does that for a plain query too, to find "did
    you mean", so the limit saves it little: a plain query of 64 such words
    can take it about 5 s on SciFact, more than any fuzzy query let through.
    """
    if fuzzy and len(q) > MAX_FUZZY_QUERY_LENGTH:
        raise PydanticCustomError(
            "fuzzy_query_too_long",
            "fuzzy queries are limited to {max_length} characters",
            {"max_length": MAX_FUZZY_QUERY_LENGTH},
        )


class SearchParams(BaseModel, extra="forbid"):
    q: str = Field(max_length=MAX_QUERY_LENGTH, description='words, or a "quoted phrase"')
    engine: EngineName = "scratch"
    ranker: Ranker = "bm25"
    mode: Mode = "or"
    fuzzy: bool = False
    category: str | None = Field(default=None, min_length=1, max_length=MAX_CATEGORY_LENGTH)
    page: int = Field(default=1, ge=1, le=MAX_RESULTS)
    size: int = Field(default=10, ge=1, le=MAX_PAGE_SIZE)

    @model_validator(mode="after")
    def _fuzzy_limit(self) -> Self:
        _short_if_fuzzy(self.q, self.fuzzy)
        return self


class ExplainParams(BaseModel, extra="forbid"):
    q: str = Field(max_length=MAX_QUERY_LENGTH, description='words, or a "quoted phrase"')
    id: str = Field(min_length=1, max_length=MAX_DOC_ID_LENGTH, description="a document id")
    engine: EngineName = "scratch"
    ranker: Ranker = "bm25"
    mode: Mode = "or"
    fuzzy: bool = False

    @model_validator(mode="after")
    def _fuzzy_limit(self) -> Self:
        _short_if_fuzzy(self.q, self.fuzzy)
        return self


class CompleteParams(BaseModel, extra="forbid"):
    prefix: str = Field(max_length=MAX_PREFIX_LENGTH, description="what the user typed so far")
    engine: EngineName = "scratch"
    k: int = Field(default=5, ge=1, le=MAX_COMPLETIONS, description="at most this many titles")


class DocumentParams(BaseModel, extra="forbid"):
    # A query parameter, not a part of the path, so that any id gets through:
    # in a path, a browser takes ".." and "." for folders, and the router
    # stops at a newline.
    id: str = Field(min_length=1, max_length=MAX_DOC_ID_LENGTH, description="a document id")
    engine: EngineName = "scratch"


class _Api:
    """The routes, and the engines they serve."""

    def __init__(self, scratch: Backend, es: Backend | None) -> None:
        self.scratch = scratch
        self.es = es

    def _backend(self, engine: EngineName) -> Backend:
        if engine == "scratch":
            return self.scratch
        if self.es is None:
            raise HTTPException(400, "this server runs our engine only: start it with --es")
        return self.es

    def health(self) -> HealthOut:
        """Whether each engine answers, and how many documents it holds."""
        engines = [_status(self.scratch)]
        if self.es is not None:
            engines.append(_status(self.es))
        return HealthOut(status="ok", version=__version__, engines=engines)

    def search(self, params: Annotated[SearchParams, Query()]) -> SearchOut:
        """One page of results, with snippets, facets and "did you mean"."""
        page, size = params.page, params.size
        if page * size > MAX_RESULTS:
            raise HTTPException(400, f"only the first {MAX_RESULTS} results can be shown")
        backend = self._backend(params.engine)
        options = SearchOptions(ranker=params.ranker, mode=params.mode, fuzzy=params.fuzzy)
        with _http_errors():
            result = backend.search(
                params.q, k=page * size, options=options, category=params.category
            )
        return SearchOut(
            query=params.q,
            engine=params.engine,
            total=result.total,
            page=page,
            size=size,
            took_ms=round(result.took_ms, 3),
            suggestion=result.suggestion,
            facets=[FacetOut(category=name, count=count) for name, count in result.facets.items()],
            hits=[_hit(hit) for hit in result.hits[(page - 1) * size :]],
        )

    def autocomplete(self, params: Annotated[CompleteParams, Query()]) -> CompletionsOut:
        """Titles that hold every word typed so far, the last one maybe in part."""
        backend = self._backend(params.engine)
        with _http_errors():
            completions = backend.autocomplete(params.prefix, k=params.k)
        return CompletionsOut(prefix=params.prefix, completions=completions)

    def explain(self, params: Annotated[ExplainParams, Query()]) -> ExplainOut:
        """Why one document got its score for a query."""
        backend = self._backend(params.engine)
        options = SearchOptions(ranker=params.ranker, mode=params.mode, fuzzy=params.fuzzy)
        with _http_errors():
            explanation = backend.explain(params.q, params.id, options=options)
        parts = [
            PartOut(
                terms=list(part.terms),
                boost=part.boost,
                idf=part.idf,
                tf=part.tf,
                score=part.score,
            )
            for part in explanation.parts
        ]
        return ExplainOut(
            id=params.id,
            engine=params.engine,
            matched=explanation.matched,
            score=explanation.score,
            parts=parts,
            lines=explanation.lines,
        )

    def document(self, params: Annotated[DocumentParams, Query()]) -> DocumentOut:
        """One whole document, as it was indexed."""
        backend = self._backend(params.engine)
        with _http_errors():
            fields = backend.document(params.id)
        if fields is None:
            raise HTTPException(404, "no document with this id")
        return DocumentOut(id=params.id, engine=params.engine, fields=fields)


def _page() -> FileResponse:
    """The search page. Its script and styles come from /static."""
    return FileResponse(STATIC_DIR / "index.html")


class SecurityHeaders:
    """Add SECURITY_HEADERS to every response, and keep API answers out of caches.

    A plain ASGI middleware: it changes the headers as the response starts,
    and leaves the body alone.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        api = str(scope["path"]).startswith("/api/")

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers.update(SECURITY_HEADERS)
                if api:
                    headers["Cache-Control"] = "no-store"
            await send(message)

        await self.app(scope, receive, send_with_headers)


class _App(FastAPI):
    """FastAPI, with SecurityHeaders around everything it runs.

    Starlette always puts its ServerErrorMiddleware, which turns an
    unexpected exception into a 500, outside every middleware added with
    ``add_middleware``. Added that way, SecurityHeaders would never see that
    500. So this app wraps the whole stack Starlette builds instead.
    """

    def build_middleware_stack(self) -> ASGIApp:
        return SecurityHeaders(super().build_middleware_stack())


def create_app(
    scratch: Backend,
    es: Backend | None = None,
    *,
    allowed_hosts: Sequence[str] | None = None,
) -> FastAPI:
    """The web app: the page, its API over one or both engines, and its headers.

    ``allowed_hosts`` are the host names requests may be sent to (the Host
    header, without the port); None allows any.
    """
    api = _Api(scratch, es)
    app = _App(  # every answer gets SECURITY_HEADERS, a 500 too
        title="Search engine",
        version=__version__,
        summary="One API over a search engine built from scratch and over Elasticsearch.",
        # The interactive docs pages load their scripts from a CDN and run
        # inline scripts, which this server's Content-Security-Policy forbids.
        docs_url=None,
        redoc_url=None,
        openapi_url="/api/openapi.json",
    )
    bad_request: dict[int | str, dict[str, Any]] = {
        400: {"description": "an argument the engine refuses"}
    }
    engine_errors: dict[int | str, dict[str, Any]] = {
        502: {"description": "the engine failed to answer"},
        503: {"description": "the engine cannot be reached"},
    }
    app.add_api_route("/api/health", api.health, methods=["GET"])
    app.add_api_route(
        "/api/search", api.search, methods=["GET"], responses=bad_request | engine_errors
    )
    app.add_api_route(
        "/api/autocomplete",
        api.autocomplete,
        methods=["GET"],
        responses=bad_request | engine_errors,
    )
    app.add_api_route(
        "/api/explain", api.explain, methods=["GET"], responses=bad_request | engine_errors
    )
    app.add_api_route(
        "/api/documents",
        api.document,
        methods=["GET"],
        responses=bad_request | engine_errors | {404: {"description": "no such document"}},
    )
    app.add_api_route("/", _page, methods=["GET", "HEAD"], include_in_schema=False)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    if allowed_hosts is not None:
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(allowed_hosts))
    return app
