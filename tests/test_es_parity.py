"""Our scores against Elasticsearch's own, recorded in a golden file.

tests/data/es_parity.json holds 42 documents with short, long and empty
fields, 42 queries (single words, several words, repeated words, AND mode,
phrases, five field weightings) and the scores Elasticsearch gave them. It also holds
the terms Elasticsearch's copy of our analyzer made from 19 tricky texts.
scripts/make_parity_golden.py recorded it from a real Elasticsearch, so these
tests need no server. The file names the version that recorded it, and
tests/test_repo_config.py checks that it is the one in docker-compose.yml.

Long fields are the hard part: Lucene stores each length in one byte, so a
document of 41 or more terms only scores the same when we round its length
the same way (``SearchOptions.lucene_norms``).

Every case is one where our engine matches Elasticsearch by design: words
in OR and AND mode at any field weights, and phrases on one field with
weight 1. Both engines compute in 32-bit floats, step by step, so the
scores must be equal, not just close, and equal scores must come in the
same order.
"""

import json
from pathlib import Path
from typing import Any

import pytest

from searchengine import Hit, InvertedIndex, SearchOptions, analyze_tokens
from searchengine.index import MAX_RESULTS
from searchengine.scoring import float32

GOLDEN = json.loads((Path(__file__).parent / "data" / "es_parity.json").read_text("utf-8"))
CASES = GOLDEN["cases"]
# tests/test_elasticsearch_backend.py runs these cases on a live server through
# searchengine.elasticsearch, and compares within this relative tolerance. Its
# index uses the same analyzer and BM25, so the scores are in fact equal.
TOLERANCE = 1e-6


@pytest.fixture(scope="module")
def golden_index() -> InvertedIndex:
    index = InvertedIndex()
    index.add_many(GOLDEN["corpus"])
    return index


def case_id(case: dict[str, object]) -> str:
    return f"{case['query']}|{case['weights']}|{case['mode']}"


def our_hits(index: InvertedIndex, case: dict[str, Any], *, lucene_norms: bool = True) -> list[Hit]:
    options = SearchOptions(mode=case["mode"], lucene_norms=lucene_norms)
    weights = case["weights"]
    return index.search(case["query"], k=MAX_RESULTS, options=options, field_weights=weights)


def test_golden_file_covers_long_fields_and_every_kind_of_query():
    longest = max(len(doc["body"].split()) for doc in GOLDEN["corpus"])
    assert longest > 1000  # far beyond the 40 terms Lucene stores exactly
    assert {case["mode"] for case in CASES} == {"or", "and"}
    assert any(case["query"].startswith('"') for case in CASES)
    assert sum(len(case["hits"]) for case in CASES) > 800
    assert len(GOLDEN["analyzer"]) >= 15


@pytest.mark.parametrize(
    ("text", "terms"), GOLDEN["analyzer"], ids=[f"text{n}" for n in range(len(GOLDEN["analyzer"]))]
)
def test_terms_match_elasticsearch(text, terms):
    """Casing, combining marks, emoji and the length limit: same terms, same positions."""
    assert [[token.term, token.position] for token in analyze_tokens(text)] == terms


@pytest.mark.parametrize("case", CASES, ids=case_id)
def test_scores_match_elasticsearch_bit_for_bit(golden_index, case):
    """Elasticsearch writes each 32-bit score as the shortest decimal that
    reads back as the same 32-bit float, so float32() of the recorded number
    is its score, bit for bit."""
    ours = [(hit.doc_id, hit.score) for hit in our_hits(golden_index, case)]
    assert ours == [(doc_id, float32(score)) for doc_id, score in case["hits"]]


def test_exact_lengths_do_not_match_elasticsearch(golden_index):
    """The golden file can tell: without Lucene's rounding, long documents
    score differently. (This keeps the test above honest.)"""
    differences = []
    for case in CASES:
        ours = {hit.doc_id: hit.score for hit in our_hits(golden_index, case, lucene_norms=False)}
        differences += [abs(ours[doc_id] - score) / score for doc_id, score in case["hits"]]
    assert max(differences) > 0.01
