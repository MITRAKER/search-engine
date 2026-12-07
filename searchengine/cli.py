"""Try the engines from the terminal.

searchengine "inverted index"
searchengine --fuzzy "elastisearch rankng"
searchengine --ranker tfidf '"search engine"'
searchengine --explain "bm25 ranking"
searchengine --engine es "inverted index"          # Elasticsearch: docker compose up -d --wait
searchengine --engine es --category indexing "index"
searchengine --es-url http://127.0.0.1:9200 --autocomplete "inverted ind"   # a temporary index

Elasticsearch is reached in one of two ways. ``--engine es`` uses
``es_engine``, whose index stays from one run to the next. ``--es-url``
without ``--engine`` uses ``searchengine.elasticsearch``, the backend of the
demo video: each run loads ``--data`` into a new index, searches it and
deletes it.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from http.client import HTTPException
from typing import TYPE_CHECKING, Any, Final
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit

from .datasets import SAMPLE, load_jsonl
from .elasticsearch import ElasticsearchIndex, SearchResult
from .es_dsl import MAX_AUTOCOMPLETE, autocomplete_query, explanation_lines
from .index import MAX_RESULTS, InvertedIndex, SearchOptions, normalize_document, split_phrase

if TYPE_CHECKING:
    from elasticsearch import Elasticsearch

    from .es_engine import ElasticsearchEngine

# The engine chosen by --es-url without --engine: a temporary index, through
# searchengine.elasticsearch. It is not one of --engine's choices.
TEMPORARY_INDEX: Final = "temporary"

# What searchengine.elasticsearch raises, once the input is checked, for an
# answer that is not Elasticsearch's: not HTTP; not JSON, not even UTF-8, or
# nested deeper than json reads; or JSON without what the backend reads in
# it (a key that is missing, a list or null where it reads an object, or a
# bulk answer that reports errors but names none).
_NOT_ELASTICSEARCH: Final = (
    HTTPException,
    json.JSONDecodeError,
    UnicodeDecodeError,
    RecursionError,
    KeyError,
    TypeError,
    AttributeError,
    StopIteration,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="searchengine",
        description="Search a JSON Lines file with the from-scratch engine or Elasticsearch.",
    )
    parser.add_argument("query", help='words to search for; wrap in "double quotes" for a phrase')
    parser.add_argument(
        "--engine",
        choices=["scratch", "es"],
        help="scratch (the default without --es-url), or es: Elasticsearch, in an index "
        "kept between runs",
    )
    parser.add_argument(
        "--data",
        default=str(SAMPLE),
        help="JSON Lines file to index (with --engine es: when the index is created)",
    )
    parser.add_argument("--ranker", choices=["bm25", "tfidf"], default="bm25")
    parser.add_argument("--mode", choices=["or", "and"], default="or")
    parser.add_argument("--fuzzy", action="store_true", help="fix typos in the query")
    parser.add_argument("--explain", action="store_true", help="show why each result scored")
    parser.add_argument("-k", type=int, default=5, help="number of results (default 5)")
    es = parser.add_argument_group("Elasticsearch only")
    es.add_argument(
        "--es-url",
        help="where Elasticsearch runs. With --engine es, it replaces $ES_URL "
        "(default: http://localhost:9200). Without --engine, each run loads "
        "--data into a temporary index, searches it and deletes it",
    )
    es.add_argument("--index", help="index name, with --engine es (default: searchengine)")
    es.add_argument(
        "--reindex", action="store_true", help="rebuild the index from --data, with --engine es"
    )
    es.add_argument("--category", help="only show results in this category")
    es.add_argument(
        "--autocomplete", action="store_true", help="suggest titles for what is typed so far"
    )
    return parser


def check_es_url(parser: argparse.ArgumentParser, url: str) -> None:
    """Refuse a URL that is not plain http(s)://host[:port][/path].

    Credentials in a URL would show in the process list and the shell history.
    A URL is written in ASCII, without spaces or control characters (a host
    name outside ASCII has an ASCII form that starts with xn--). urlsplit
    lets such characters through, but http.client refuses them when it
    sends the first request, too late to say that the URL is at fault.
    """
    not_a_url = f"--es-url must be an http:// or https:// URL, not {url!r}"
    try:
        parts = urlsplit(url)
        port_ok = parts.port is None or parts.port > 0  # parts.port checks the range
    except ValueError:  # from urlsplit (a malformed "[address]") or from parts.port
        parser.error(not_a_url)
    if parts.scheme not in ("http", "https") or not parts.hostname or not port_ok:
        parser.error(not_a_url)
    if parts.username is not None or parts.query or parts.fragment:
        parser.error("--es-url must not hold a user name, a password, a query or a fragment")
    if not re.fullmatch(r"[!-~]+", url):  # printable ASCII: no space, no control character
        parser.error(f"--es-url must be ASCII, without spaces or control characters, not {url!r}")


def _check_es_arguments(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Choose the engine, and refuse what it cannot do.

    ``--es-url`` without ``--engine`` chooses a temporary index (see the
    module's docstring).
    """
    if args.engine is None:
        args.engine = "scratch" if args.es_url is None else TEMPORARY_INDEX
    es_only = (args.es_url, args.index, args.category)
    used = args.reindex or args.autocomplete or any(arg is not None for arg in es_only)
    if args.engine == "scratch" and used:
        parser.error(
            "--es-url, --index, --reindex, --category and --autocomplete need --engine es "
            "(--category and --autocomplete also work with --es-url alone, on a temporary index)"
        )
    if args.engine == TEMPORARY_INDEX and (args.index is not None or args.reindex):
        parser.error(
            "--index and --reindex need --engine es (--es-url alone uses a temporary index)"
        )
    if args.ranker != "bm25" and args.engine != "scratch":
        parser.error("Elasticsearch ranks with BM25 only")
    if args.es_url is not None:
        check_es_url(parser, args.es_url)
    if args.autocomplete and (args.category is not None or args.explain or args.fuzzy):
        parser.error("--autocomplete cannot be used with --category, --explain or --fuzzy")
    # es_engine completes at most MAX_AUTOCOMPLETE titles. A temporary index,
    # as in PR #10, takes any -k up to MAX_RESULTS.
    if args.engine == "es" and args.autocomplete and args.k > MAX_AUTOCOMPLETE:
        parser.error(f"-k must be between 1 and {MAX_AUTOCOMPLETE} with --autocomplete")


def main(argv: Sequence[str] | None = None, *, es_client: Elasticsearch | None = None) -> int:
    """Run the command line. Returns the exit status: 0 for success.

    ``es_client`` lets tests pass a stand-in for the Elasticsearch client.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    if not 1 <= args.k <= MAX_RESULTS:
        parser.error(f"-k must be between 1 and {MAX_RESULTS}")
    _check_es_arguments(parser, args)
    options = SearchOptions(ranker=args.ranker, mode=args.mode, fuzzy=args.fuzzy)
    try:
        if args.engine == "es":
            return _run_elasticsearch(args, options, es_client)
        if args.engine == TEMPORARY_INDEX:
            return _run_temporary_index(args)
        _run_scratch(args, options)
    except (OSError, ValueError, TypeError) as error:
        # Bad input (a missing file, a malformed line, an overlong query) gets
        # a one-line message, not a traceback.
        print(f"searchengine: error: {error}", file=sys.stderr)
        return 1
    return 0


def _print_suggestion(suggestion: str | None, fuzzy: bool) -> None:
    if suggestion and not fuzzy:
        print(f"Did you mean: {suggestion}?  (add --fuzzy to search for it)\n")


def _run_scratch(args: argparse.Namespace, options: SearchOptions) -> None:
    index = InvertedIndex()
    index.add_many(load_jsonl(args.data))
    # Search first: it checks the query, so a bad one fails before any other work.
    hits = index.search(args.query, k=args.k, options=options)
    _print_suggestion(index.suggest(args.query), args.fuzzy)
    if not hits:
        print("No results.")
    for rank, hit in enumerate(hits, start=1):
        print(f"{rank}. [{hit.score:6.3f}] {hit.title}  (id={hit.doc_id})")
        if args.explain:
            for part in index.explain(args.query, hit.doc_id, options=options):
                terms = " ".join(part.terms) + (f" x{part.boost}" if part.boost > 1 else "")
                print(f"      {terms:<24} idf={part.idf:.3f}  tf={part.tf:g}  -> {part.score:.3f}")


def _cannot_reach(url: str) -> int:
    print(
        f"searchengine: error: cannot reach Elasticsearch at {url}. "
        "Start it with: docker compose up -d --wait",
        file=sys.stderr,
    )
    return 1


def _connection_failed(url: str, reason: object) -> int:
    """Nothing listening at the URL gets the hint to start Elasticsearch, as
    with --engine es. Any other failure of the connection is named: a host
    name that does not resolve, a TLS handshake that fails, a reset, a
    timeout. repr() keeps it on one line."""
    if isinstance(reason, ConnectionRefusedError):
        return _cannot_reach(url)
    print(f"searchengine: error: the connection to {url} failed: {reason!r}", file=sys.stderr)
    return 1


def _run_temporary_index(args: argparse.Namespace) -> int:
    """--es-url alone. The documents and the query are checked before the
    first request, and main() reports what is wrong with them. What goes
    wrong after that is the server's doing, and gets one line that names
    the URL, as with --engine es."""
    documents = [normalize_document(doc) for doc in load_jsonl(args.data)]
    split_phrase(args.query)  # the check that search and autocomplete start with
    try:
        lines = _search_temporary_index(args, documents)
    except URLError as error:
        # urllib wraps what is raised while it connects and sends.
        return _connection_failed(args.es_url, error.reason)
    except OSError as error:
        if isinstance(error.__cause__, HTTPError):
            # The backend's own error for an HTTP error status, with up to
            # 2,000 bytes of the answer: one line of JSON from Elasticsearch,
            # an HTML page of many lines from most other servers.
            print(f"searchengine: error: {args.es_url}: {str(error)!r}", file=sys.stderr)
            return 1
        # Raised while an answer is read, which urllib does not wrap.
        return _connection_failed(args.es_url, error)
    except _NOT_ELASTICSEARCH as error:
        # Something answered, but not as Elasticsearch does. repr() keeps
        # what the server sent on one line, control characters and all.
        print(
            f"searchengine: error: {args.es_url} did not answer as Elasticsearch does: {error!r}",
            file=sys.stderr,
        )
        return 1
    for line in lines:  # outside the try: a closed stdout is not the server's doing
        print(line)
    return 0


def _search_temporary_index(args: argparse.Namespace, documents: list[dict[str, str]]) -> list[str]:
    """Load the documents into a new index, search it, delete it, and
    return the lines to print."""
    with ElasticsearchIndex.temporary(args.es_url) as index:
        index.add_many(documents)
        if args.autocomplete:
            return [
                f"{hit.title}  (id={hit.doc_id})"
                for hit in index.autocomplete(args.query, k=args.k)
            ]
        result = index.search(
            args.query,
            k=args.k,
            mode=args.mode,
            fuzzy=args.fuzzy,
            category=args.category,
            explain=args.explain,
        )
    return _result_lines(result)


def _result_lines(result: SearchResult) -> list[str]:
    lines = [] if result.hits else ["No results."]
    for rank, hit in enumerate(result.hits, start=1):
        lines.append(f"{rank}. [{hit.score:6.3f}] {hit.title}  (id={hit.doc_id})")
        if explanation := result.explanations.get(hit.doc_id):
            lines.append(f"      {explanation['description']}")
    if result.categories:
        counts = ", ".join(f"{key} ({count})" for key, count in result.categories.items())
        lines.append(f"Categories: {counts}")
    return lines


def _run_elasticsearch(
    args: argparse.Namespace, options: SearchOptions, client: Elasticsearch | None
) -> int:
    # Imported here because the elasticsearch package is optional: the
    # from-scratch engine must work without it.
    try:
        from elastic_transport import ConnectionError as TransportConnectionError  # noqa: PLC0415
        from elastic_transport import TransportError  # noqa: PLC0415
        from elasticsearch import ApiError  # noqa: PLC0415
        from elasticsearch import Elasticsearch as Client  # noqa: PLC0415

        from . import es_engine  # noqa: PLC0415
    except ImportError:
        print(
            "searchengine: error: --engine es needs the elasticsearch package: "
            "pip install 'searchengine-from-scratch[es]'",
            file=sys.stderr,
        )
        return 1
    url = es_engine.default_url() if args.es_url is None else args.es_url
    if client is None:
        client = Client(url)
    index = es_engine.DEFAULT_INDEX if args.index is None else args.index
    engine = es_engine.ElasticsearchEngine(client, index=index)
    try:
        _use_elasticsearch(engine, args, options)
    except TransportConnectionError:
        return _cannot_reach(url)
    except (ApiError, TransportError, es_engine.IndexingError) as error:
        # TransportError: a timeout, or an answer that is not JSON.
        print(f"searchengine: error: Elasticsearch: {error}", file=sys.stderr)
        return 1
    return 0


def _use_elasticsearch(
    engine: ElasticsearchEngine, args: argparse.Namespace, options: SearchOptions
) -> None:
    """Check the query, create and fill the index if needed, then search or complete."""
    # Check the query, and with --reindex every document, before the index
    # is touched: a typo must not cost the index that is there. The check
    # covers what Elasticsearch would refuse, as far as we can know it
    # beforehand (see check_documents). What only the server knows, such
    # as a full disk, a read-only block, a timeout or a lower
    # http.max_content_length, can still fail the load after the old index
    # is deleted. A production system would load a new index, move an
    # alias to it, and only then delete the old index.
    if args.autocomplete:
        autocomplete_query(args.query)  # checks the prefix
    else:
        engine.search_body(args.query, k=args.k, options=options, category=args.category)
    documents = engine.check_documents(load_jsonl(args.data)) if args.reindex else None
    if engine.create_index(recreate=args.reindex):
        fill_index(engine, load_jsonl(args.data) if documents is None else documents)
    if args.autocomplete:
        for title in engine.autocomplete(args.query, k=args.k):
            print(title)
    else:
        _print_es_results(engine, args, options)


def fill_index(engine: ElasticsearchEngine, documents: Iterable[Mapping[str, Any]]) -> None:
    """Load the documents into a new index, or delete it if the load fails."""
    try:
        engine.index_documents(documents)
    except BaseException:
        # Never leave a half-built index behind: not on an error, not on Ctrl-C.
        engine.delete_index()
        raise


def _plain(fragment: str) -> str:
    """A highlighted snippet for the terminal: [match] instead of <mark>match</mark>."""
    return html.unescape(fragment.replace("<mark>", "[").replace("</mark>", "]"))


def _print_es_results(
    engine: ElasticsearchEngine, args: argparse.Namespace, options: SearchOptions
) -> None:
    # Search first, as for the from-scratch engine: a bad query fails right away.
    result = engine.search(args.query, k=args.k, options=options, category=args.category)
    _print_suggestion(engine.suggest(args.query), args.fuzzy)
    if not result.hits:
        print("No results.")
    for rank, hit in enumerate(result.hits, start=1):
        print(f"{rank}. [{hit.score:6.3f}] {hit.title}  (id={hit.doc_id})")
        for field, fragments in hit.highlights.items():
            print(f"      {field}: {_plain(fragments[0])}")
        if args.explain:
            explanation = engine.explain(args.query, hit.doc_id, options=options)
            for line in explanation_lines(explanation["explanation"]):
                print(f"      {line}")
    facets = ", ".join(f"{name} ({count})" for name, count in result.facets.items())
    matches = "1 match" if result.total == 1 else f"{result.total} matches"
    print(f"\n{matches} in {result.took_ms} ms. Categories: {facets or 'none'}")


if __name__ == "__main__":
    sys.exit(main())
