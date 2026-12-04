"""Try the engine from the terminal.

searchengine "inverted index"
searchengine --fuzzy "elastisearch rankng"
searchengine --ranker tfidf '"search engine"'
searchengine --explain "bm25 ranking"
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from .datasets import SAMPLE, load_jsonl
from .elasticsearch import ElasticsearchIndex
from .index import MAX_RESULTS, InvertedIndex, SearchOptions


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="searchengine", description="Search a JSON Lines file.")
    parser.add_argument("query", help='words to search for; wrap in "double quotes" for a phrase')
    parser.add_argument("--data", default=str(SAMPLE), help="JSON Lines file to index")
    parser.add_argument("--ranker", choices=["bm25", "tfidf"], default="bm25")
    parser.add_argument("--mode", choices=["or", "and"], default="or")
    parser.add_argument("--fuzzy", action="store_true", help="fix typos in the query")
    parser.add_argument("--explain", action="store_true", help="show why each result scored")
    parser.add_argument("--es-url", help="Elasticsearch URL (uses an isolated temporary index)")
    parser.add_argument(
        "--autocomplete", action="store_true", help="suggest titles (Elasticsearch)"
    )
    parser.add_argument("--category", help="filter on an exact category (Elasticsearch)")
    parser.add_argument("-k", type=int, default=5, help="number of results (default 5)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line. Returns the exit status: 0 for success."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if not 1 <= args.k <= MAX_RESULTS:
        parser.error(f"-k must be between 1 and {MAX_RESULTS}")
    if args.es_url and args.ranker != "bm25":
        parser.error("Elasticsearch uses BM25")
    if not args.es_url and (args.autocomplete or args.category is not None):
        parser.error("--autocomplete and --category require --es-url")
    if args.autocomplete and (args.category is not None or args.explain or args.fuzzy):
        parser.error("--autocomplete cannot be combined with --category, --explain or --fuzzy")
    options = SearchOptions(ranker=args.ranker, mode=args.mode, fuzzy=args.fuzzy)
    try:
        if args.es_url:
            _run_elasticsearch(args)
        else:
            _run(args, options)
    except (OSError, ValueError, TypeError) as error:
        # Bad input (a missing file, a malformed line, an overlong query) gets
        # a one-line message, not a traceback.
        print(f"searchengine: error: {error}", file=sys.stderr)
        return 1
    return 0


def _run(args: argparse.Namespace, options: SearchOptions) -> None:
    index = InvertedIndex()
    index.add_many(load_jsonl(args.data))
    # Search first: it checks the query, so a bad one fails before any other work.
    hits = index.search(args.query, k=args.k, options=options)
    suggestion = index.suggest(args.query)
    if suggestion and not args.fuzzy:
        print(f"Did you mean: {suggestion}?  (add --fuzzy to search for it)\n")
    if not hits:
        print("No results.")
    for rank, hit in enumerate(hits, start=1):
        print(f"{rank}. [{hit.score:6.3f}] {hit.title}  (id={hit.doc_id})")
        if args.explain:
            for part in index.explain(args.query, hit.doc_id, options=options):
                terms = " ".join(part.terms)
                print(f"      {terms:<24} idf={part.idf:.3f}  tf={part.tf:g}  -> {part.score:.3f}")


def _run_elasticsearch(args: argparse.Namespace) -> None:
    with ElasticsearchIndex.temporary(args.es_url) as index:
        index.add_many(load_jsonl(args.data))
        if args.autocomplete:
            for hit in index.autocomplete(args.query, k=args.k):
                print(f"{hit.title}  (id={hit.doc_id})")
            return
        result = index.search(
            args.query,
            k=args.k,
            mode=args.mode,
            fuzzy=args.fuzzy,
            category=args.category,
            explain=args.explain,
        )
    if not result.hits:
        print("No results.")
    for rank, hit in enumerate(result.hits, start=1):
        print(f"{rank}. [{hit.score:6.3f}] {hit.title}  (id={hit.doc_id})")
        if explanation := result.explanations.get(hit.doc_id):
            print(f"      {explanation['description']}")
    if result.categories:
        print(
            "Categories: "
            + ", ".join(f"{key} ({count})" for key, count in result.categories.items())
        )


if __name__ == "__main__":
    sys.exit(main())
