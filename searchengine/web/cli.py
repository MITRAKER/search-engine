"""searchengine-web: serve the search page and its API.

searchengine-web                         # the sample data, our engine: http://127.0.0.1:8000
searchengine-web --es                    # Elasticsearch too: docker compose up -d --wait
searchengine-web --es-url http://127.0.0.1:9200
searchengine-web --scifact datasets/scifact --es --index scifact
"""

from __future__ import annotations

import argparse
import ipaddress
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import uvicorn

from ..cli import check_es_url, fill_index
from ..datasets import SAMPLE, load_jsonl, load_scifact_corpus
from ..index import InvertedIndex
from .app import create_app
from .backends import Backend, EngineFailedError, EngineUnavailableError, ScratchBackend

if TYPE_CHECKING:
    from elasticsearch import Elasticsearch
    from fastapi import FastAPI

DEFAULT_PORT: Final = 8000


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="searchengine-web",
        description="Serve the search page and its JSON API, over our engine and Elasticsearch.",
    )
    data = parser.add_mutually_exclusive_group()
    data.add_argument("--data", type=Path, default=SAMPLE, help="JSON Lines file to search")
    data.add_argument("--scifact", type=Path, help="search SciFact's abstracts, in this directory")
    parser.add_argument("--es", action="store_true", help="serve Elasticsearch too, at --es-url")
    parser.add_argument(
        "--es-url",
        help="where Elasticsearch runs, implies --es (default: $ES_URL, else http://localhost:9200)",
    )
    parser.add_argument("--index", help="Elasticsearch index name (default: searchengine)")
    parser.add_argument("--reindex", action="store_true", help="rebuild the index from the data")
    parser.add_argument("--host", default="127.0.0.1", help="address to listen on")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="port to listen on")
    parser.add_argument(
        "--allowed-host",
        action="append",
        default=[],
        metavar="NAME",
        help="also accept requests for this host name (repeat for more)",
    )
    return parser


def _every_interface(host: str) -> bool:
    """Whether ``host`` is an address that means "every interface": 0.0.0.0 or ::."""
    try:
        return ipaddress.ip_address(host).is_unspecified
    except ValueError:  # a host name, not an address
        return False


def _as_in_a_url(host: str) -> str:
    """``host`` as a URL and its Host header write it: an IPv6 address in brackets.

    The server compares the Host header with its allowed names as text, so
    an IPv6 address is also written the way browsers write it, in lower case
    and shortest: 2001:DB8:0::5 becomes [2001:db8::5]. Browsers write an IPv4
    address in IPv6 form in hex too, ::ffff:127.0.0.1 as [::ffff:7f00:1].
    Recent versions of Python write that one dotted, so we build it ourselves.
    """
    try:
        address = ipaddress.ip_address(host)
    except ValueError:  # a host name, or an address already in brackets
        return host
    if address.version == 4:
        return host
    mapped = address.ipv4_mapped
    if mapped is None:
        return f"[{address.compressed}]"
    bits = int(mapped)  # 32 bits, written as two groups of 16
    return f"[::ffff:{bits >> 16:x}:{bits & 0xFFFF:x}]"


def allowed_hosts(host: str, extra: Sequence[str]) -> list[str]:
    """The host names requests may name: this machine's, the address served, and ``extra``.

    An address that means "every interface" (0.0.0.0, ::), as in a
    container, is no name a browser would use, so it is not added.
    """
    names = ["localhost", "127.0.0.1"]
    if not _every_interface(host):
        names.append(host)
    return list(dict.fromkeys(_as_in_a_url(name) for name in [*names, *extra]))


def page_url(host: str, port: int) -> str:
    """Where a browser on this machine finds the page: a URL the server answers."""
    name = "localhost" if _every_interface(host) else _as_in_a_url(host)
    return f"http://{name}:{port}"


def _check_allowed_host(parser: argparse.ArgumentParser, name: str) -> None:
    """Refuse a wildcard that Starlette's TrustedHostMiddleware would refuse.

    Its rule: a "*" may only come first, followed by a dot (*.example.com),
    or stand alone, for any name. Starlette checks it only when the first
    request builds the app, so a bad pattern would start the server and
    then fail every request with a 500. Under ``python -O``, which drops
    that check, "*example.com" would even accept evilexample.com.
    """
    wildcard = name.startswith("*") and name != "*"
    if "*" in name[1:] or (wildcard and not name.startswith("*.")):
        parser.error(f"--allowed-host wildcards must be like '*.example.com', not {name!r}")


def _documents(args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.scifact is not None:
        return list(load_scifact_corpus(args.scifact / "corpus.jsonl"))
    return list(load_jsonl(args.data))


def _elasticsearch(
    args: argparse.Namespace, documents: list[dict[str, Any]], client: Elasticsearch | None
) -> Backend:
    """The Elasticsearch backend, its index created and filled if need be."""
    # Imported here: the elasticsearch package is optional.
    from elasticsearch import Elasticsearch as Client  # noqa: PLC0415

    from ..es_engine import (  # noqa: PLC0415
        DEFAULT_INDEX,
        ElasticsearchEngine,
        IndexingError,
        default_url,
    )
    from .es_backend import ElasticsearchBackend, engine_errors  # noqa: PLC0415

    url = default_url() if args.es_url is None else args.es_url
    if client is None:
        client = Client(url)
    engine = ElasticsearchEngine(client, index=DEFAULT_INDEX if args.index is None else args.index)
    try:
        with engine_errors():
            if args.reindex:
                engine.check_documents(documents)  # before the old index is deleted
            if engine.create_index(recreate=args.reindex):
                fill_index(engine, documents)
            held = engine.count()
    except EngineUnavailableError as error:
        raise EngineUnavailableError(f"cannot reach Elasticsearch at {url}") from error
    except IndexingError as error:  # documents refused: fill_index deleted the index
        raise EngineFailedError(f"Elasticsearch: {error}") from error
    if held != len(documents):
        raise ValueError(
            f"index {engine.index!r} holds {held} documents, but the data has "
            f"{len(documents)}: add --reindex, or choose another --index"
        )
    return ElasticsearchBackend(engine)


def build_app(args: argparse.Namespace, es_client: Elasticsearch | None = None) -> FastAPI:
    """Load the data, set up the engines, and make the app."""
    documents = _documents(args)
    index = InvertedIndex()
    index.add_many(documents)
    es = _elasticsearch(args, documents, es_client) if args.es else None
    return create_app(
        ScratchBackend(index), es, allowed_hosts=allowed_hosts(args.host, args.allowed_host)
    )


def main(argv: Sequence[str] | None = None, *, es_client: Elasticsearch | None = None) -> int:
    """Serve until Ctrl-C. Returns the exit status: 0 for success.

    ``es_client`` lets tests pass a stand-in for the Elasticsearch client.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if args.es_url is not None:
        check_es_url(parser, args.es_url)
        args.es = True
    if not args.es and (args.index is not None or args.reindex):
        parser.error("--index and --reindex need --es")
    for name in args.allowed_host:
        _check_allowed_host(parser, name)
    try:
        app = build_app(args, es_client)
    except ImportError:
        print(
            "searchengine-web: error: --es needs the elasticsearch package: "
            "pip install 'searchengine-from-scratch[es,web]'",
            file=sys.stderr,
        )
        return 1
    except EngineUnavailableError as error:
        print(
            f"searchengine-web: error: {error}. Start it with: docker compose up -d --wait",
            file=sys.stderr,
        )
        return 1
    except (OSError, ValueError, TypeError, EngineFailedError) as error:
        print(f"searchengine-web: error: {error}", file=sys.stderr)
        return 1
    engines = "our engine and Elasticsearch" if args.es else "our engine"
    print(f"Serving {engines} on {page_url(args.host, args.port)}  (Ctrl-C stops)")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    sys.exit(main())
