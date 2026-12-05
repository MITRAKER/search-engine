"""Compare scratch BM25F and Elasticsearch on the BEIR SciFact test split."""

from __future__ import annotations

import argparse
import csv
import json
import platform
from collections.abc import Callable, Mapping, Sequence
from math import ceil, log2
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from typing import Any, Final, Protocol
from uuid import uuid4

from elasticsearch import Elasticsearch

from searchengine import InvertedIndex
from searchengine.datasets import load_jsonl
from searchengine.es_engine import ElasticsearchEngine, default_url

K: Final = 10
WARMUP: Final = 20


class Ranked(Protocol):
    """One result, from either engine: only its document id counts here."""

    @property
    def doc_id(self) -> str: ...


def load_test_cases(root: Path) -> list[tuple[str, dict[str, int]]]:
    queries = {str(row["_id"]): str(row["text"]) for row in load_jsonl(root / "queries.jsonl")}
    qrels: dict[str, dict[str, int]] = {}
    with (root / "qrels" / "test.tsv").open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source, delimiter="\t"):
            qrels.setdefault(row["query-id"], {})[row["corpus-id"]] = int(row["score"])
    if not qrels:
        raise ValueError("SciFact requires at least one judged query")
    return [(queries[query_id], labels) for query_id, labels in sorted(qrels.items())]


def retrieval_metrics(hits: Sequence[Ranked], labels: Mapping[str, int]) -> tuple[float, float]:
    """Return nDCG@10 and Recall@10 for one query with positive judgments."""
    ideal = sorted((grade for grade in labels.values() if grade > 0), reverse=True)
    if not ideal:
        return 0.0, 0.0
    retrieved = [max(0, labels.get(hit.doc_id, 0)) for hit in hits[:K]]
    dcg = sum((2**grade - 1) / log2(rank + 2) for rank, grade in enumerate(retrieved))
    idcg = sum((2**grade - 1) / log2(rank + 2) for rank, grade in enumerate(ideal[:K]))
    return dcg / idcg, sum(grade > 0 for grade in retrieved) / len(ideal)


def measure(
    search: Callable[[str], Sequence[Ranked]], cases: Sequence[tuple[str, dict[str, int]]]
) -> dict[str, float]:
    for query, _ in cases[:WARMUP]:
        search(query)
    latencies: list[float] = []
    ndcg_scores: list[float] = []
    recall_scores: list[float] = []
    for query, labels in cases:
        start = perf_counter()
        hits = search(query)
        latencies.append((perf_counter() - start) * 1000)
        ndcg, recall = retrieval_metrics(hits, labels)
        ndcg_scores.append(ndcg)
        recall_scores.append(recall)
    ordered = sorted(latencies)
    return {
        "ndcg@10": mean(ndcg_scores),
        "recall@10": mean(recall_scores),
        "median_ms": median(ordered),
        "p95_ms": ordered[ceil(len(ordered) * 0.95) - 1],
    }


def run(root: Path, url: str, *, client: Elasticsearch | None = None) -> dict[str, Any]:
    """Index SciFact in both engines, then time and score every judged query.

    Elasticsearch gets a new index of its own, deleted at the end, so the
    benchmark never touches an index that is already there.
    """
    docs = [
        {"id": str(doc["_id"]), "title": doc["title"], "body": doc["text"]}
        for doc in load_jsonl(root / "corpus.jsonl")
    ]
    cases = load_test_cases(root)
    if not docs:
        raise ValueError("SciFact corpus is empty")
    client = Elasticsearch(url) if client is None else client
    elasticsearch = ElasticsearchEngine(client, index=f"scifact-benchmark-{uuid4().hex}")
    elasticsearch.create_index()
    try:
        version = str(client.info().body["version"]["number"])
        start = perf_counter()
        elasticsearch.index_documents(docs)
        es_index_time = perf_counter() - start
        start = perf_counter()
        scratch = InvertedIndex()
        scratch.add_many(docs)
        scratch_index_time = perf_counter() - start
        es_scores = measure(lambda query: elasticsearch.search(query, k=K).hits, cases)
        scratch_scores = measure(lambda query: scratch.search(query, k=K), cases)
    finally:
        elasticsearch.delete_index()
    return {
        "dataset": "BEIR SciFact test",
        "documents": len(docs),
        "queries": len(cases),
        "k": K,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "elasticsearch_version": version,
        "scratch": {**scratch_scores, "index_seconds": scratch_index_time},
        "elasticsearch": {**es_scores, "index_seconds": es_index_time},
    }


def main(argv: Sequence[str] | None = None, *, es_client: Elasticsearch | None = None) -> int:
    """``es_client`` lets tests pass a stand-in for the Elasticsearch client."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="extracted BEIR SciFact directory")
    parser.add_argument("--es-url", default=default_url(), help="default: $ES_URL or localhost")
    args = parser.parse_args(argv)
    print(json.dumps(run(args.dataset, args.es_url, client=es_client), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
