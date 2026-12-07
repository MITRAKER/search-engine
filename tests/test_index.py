import itertools
import json
import math
import re
import struct
import tracemalloc
from collections import Counter
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from searchengine import InvertedIndex, SearchOptions, analyze_tokens, bm25_idf
from searchengine.analyzer import MAX_TOKEN_LENGTH
from searchengine.index import (
    MAX_FIELDS,
    MAX_INDEX_BYTES,
    MAX_QUERY_LENGTH,
    MAX_QUERY_TERMS,
    MAX_RESULTS,
    check_field_names,
    resolve_field_weights,
    split_phrase,
)
from searchengine.scoring import (
    JAVA_INT_MAX,
    MAX_FIELD_WEIGHT,
    MAX_K1,
    MIN_FIELD_WEIGHT,
    float32,
    lucene_weighted_length,
    lucene_weighted_total,
)
from searchengine.spelling import MAX_WORD_LENGTH
from tests.helpers import make_index

# ---------- indexing ----------


def test_postings_store_positions_per_field():
    index = make_index("inverted index of terms", titles=("Inverted",))
    assert index.postings["invert"] == {"1": {"title": [0], "body": [0]}}
    assert index.postings["term"] == {"1": {"body": [3]}}
    assert index.field_lengths["1"] == {"title": 1, "body": 3}


def test_extra_fields_are_stored_not_indexed():
    index = InvertedIndex()
    index.add({"id": 7, "title": "T", "body": "B", "url": "https://example.org"})
    assert index.docs["7"]["url"] == "https://example.org"
    assert "exampl" not in index.postings


@pytest.mark.parametrize(
    ("doc", "error"),
    [
        ({"title": "no id"}, TypeError),
        ({"id": True, "title": "bool id"}, TypeError),
        ({"id": "", "title": "empty id"}, ValueError),
        ({"id": "x" * 513}, ValueError),
        ({"id": "1", "title": 5}, TypeError),
        (["not", "a", "mapping"], TypeError),
    ],
)
def test_invalid_documents_are_rejected(doc, error):
    with pytest.raises(error):
        InvertedIndex().add(doc)


@pytest.mark.parametrize(
    ("line", "field"),
    [
        ('{"id": "1", "title": "Caf\\ud800 search", "body": "search"}', "title"),
        ('{"id": "1", "body": "search", "\\udc00": "x"}', "\udc00"),
    ],
    ids=["in a value", "in a name"],
)
def test_text_that_utf8_cannot_encode_is_refused(line, field):
    """JSON can hold a lone surrogate, as the escape \\ud800, but UTF-8 cannot
    encode it: no answer that holds the document's text could be sent."""
    names_it = re.escape(f"document 1: field {field!r} holds a lone surrogate")
    with pytest.raises(ValueError, match=names_it):
        InvertedIndex().add(json.loads(line))


def test_indexing_does_not_check_each_token_again(monkeypatch):
    """The analyzer only makes strings short enough for the spelling index,
    so indexing skips the word checks of the public analyzer and spelling
    functions. Run once per token, they slowed indexing down."""

    def checked_again(word: object) -> None:
        raise AssertionError(f"{word!r} was checked again")

    monkeypatch.setattr("searchengine.analyzer._check_word", checked_again)
    monkeypatch.setattr("searchengine.spelling._check_word", checked_again)
    index = make_index("Cats and dogs", "a dog")
    assert index.spelling.counts == {"cats": 1, "dogs": 1, "dog": 1}


def test_duplicate_id_rejected():
    index = make_index("first")
    with pytest.raises(ValueError, match="duplicate"):
        index.add({"id": "1", "body": "second"})


def test_failed_add_leaves_index_unchanged():
    index = make_index("hello world")
    before = (json.dumps(index.postings), dict(index.field_lengths))
    with pytest.raises(TypeError):
        index.add({"id": "2", "title": "fine", "body": 123})
    assert (json.dumps(index.postings), dict(index.field_lengths)) == before
    assert len(index) == 1


def test_fields_must_be_distinct_and_non_empty():
    with pytest.raises(ValueError, match="fields"):
        InvertedIndex(fields=())
    with pytest.raises(ValueError, match="fields"):
        InvertedIndex(fields=("a", "a"))
    with pytest.raises(ValueError, match="fields"):
        InvertedIndex(fields=[f"f{i}" for i in range(MAX_FIELDS + 1)])


@pytest.mark.parametrize("fields", ["body", ["title", 3], ["title", ""]])
def test_fields_must_be_a_list_of_names(fields):
    """A bare string would otherwise become one field per letter."""
    with pytest.raises(TypeError):
        InvertedIndex(fields=fields)


# ---------- BM25F, checked against the formula by hand ----------


def test_bm25f_score_matches_hand_calculation():
    index = make_index("cat cat dog", "dog bird", "fish", titles=("cat",))
    # Document 1: tf = 3 (title weight) * 1 + 1 * 2 = 5, length = 3 * 1 + 3 = 6
    n, df = 3, 1
    lengths = [6, 2, 1]  # weighted lengths of the three documents
    avgdl = sum(lengths) / n
    idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
    tf_part = 5 * 2.2 / (5 + 1.2 * (1 - 0.75 + 0.75 * 6 / avgdl))
    [hit] = index.search("cat")
    assert hit.doc_id == "1"
    assert hit.score == pytest.approx(idf * tf_part)


def test_field_weights_change_the_ranking():
    index = make_index("python python python", "snakes", titles=("snakes", "python"))
    assert index.search("python")[0].doc_id == "2"  # title match wins at weight 3
    body_only = index.search("python", field_weights={"body": 1.0})
    assert [hit.doc_id for hit in body_only] == ["1"]


def test_bm25_saturates_term_frequency():
    index = make_index("cat dog bird fish", "cat cat cat cat", "tree")
    once = index.search("cat", field_weights={"body": 1.0})
    scores = {hit.doc_id: hit.score for hit in once}
    assert scores["2"] > scores["1"]
    assert scores["2"] < 4 * scores["1"]  # 4x the occurrences, far less than 4x the score


def test_shorter_documents_win_ties_on_frequency():
    index = make_index("search", "search and many other words in a long text")
    assert [hit.doc_id for hit in index.search("search")] == ["1", "2"]


@pytest.mark.parametrize(
    "weights",
    [
        {"unknown": 1.0},
        {},
        {"title": 0.0},
        {"title": -1.0},
        {"title": 0.5},  # Elasticsearch's combined_fields refuses weights under 1
        {"title": MAX_FIELD_WEIGHT * 2},
        {"title": math.inf},
        {"title": math.nan},
        {"title": 10**400},  # compared before it becomes a float: no OverflowError
        {"title": -(10**400)},
    ],
)
def test_invalid_field_weights(weights):
    with pytest.raises(ValueError, match="field"):
        make_index("x").search("x", field_weights=weights)


def test_field_weights_at_the_limits_work():
    index = make_index("x", titles=("x",))
    weights = {"title": MIN_FIELD_WEIGHT, "body": MAX_FIELD_WEIGHT}
    assert [hit.doc_id for hit in index.search("x", field_weights=weights)] == ["1"]


@pytest.mark.parametrize("weights", [{"title": True}, {"title": "3"}, [("title", 3.0)]])
def test_field_weights_must_be_numbers_in_a_mapping(weights):
    with pytest.raises(TypeError):
        make_index("x").search("x", field_weights=weights)


@pytest.mark.parametrize(
    ("fields", "error"),
    [
        ("title", TypeError),  # would become one field per letter
        (b"body", TypeError),  # would become one field per byte value
        ([1, 2], TypeError),
        ([], ValueError),  # would give no weights at all
        (["title", "title"], ValueError),
        ([f"f{number}" for number in range(MAX_FIELDS + 1)], ValueError),
    ],
)
def test_resolve_field_weights_checks_the_field_names(fields, error):
    for weights in (None, {"title": 2.0}):
        with pytest.raises(error, match="field"):
            resolve_field_weights(fields, weights)


# ---------- the statistics Lucene's combined_fields uses ----------


def test_document_frequency_is_the_largest_per_field_one():
    """The word "apache" is in one title and in another document's body.
    Counting documents with it anywhere would give df = 2; Lucene takes the
    larger per-field count, 1, so the term is rarer and scores higher."""
    index = make_index("apache", "web", "cats", titles=("server", "apache", "dogs"))
    weights = {"title": 1.0, "body": 1.0}
    [part] = index.explain("apache", "1", field_weights=weights)
    assert part.idf == pytest.approx(math.log(1 + (3 - 1 + 0.5) / (1 + 0.5)))


def test_n_is_the_largest_per_field_document_count():
    """Two of three titles are empty: N is max(1, 3) = 3, not 1 or 4."""
    index = make_index("cat", "dog", "bird", titles=("cat",))
    [part] = index.explain("bird", "3")
    assert part.idf == pytest.approx(math.log(1 + (3 - 1 + 0.5) / (1 + 0.5)))


def test_long_documents_are_scored_with_lucene_lengths():
    """A 41-term body is stored by Lucene as 40 terms long."""
    long_body = " ".join(["cat"] + ["dog"] * 40)
    index = make_index(long_body, "cat dog", titles=("", ""))
    avgdl = (41 + 2) / 2  # the average uses the exact total length

    def expected(dl: float) -> float:
        idf = math.log(1 + (2 - 2 + 0.5) / (2 + 0.5))
        return idf * 2.2 / (1 + 1.2 * (0.25 + 0.75 * dl / avgdl))

    lucene = {hit.doc_id: hit.score for hit in index.search("cat")}
    exact = {
        hit.doc_id: hit.score
        for hit in index.search("cat", options=SearchOptions(lucene_norms=False))
    }
    assert lucene["1"] == pytest.approx(expected(40))
    assert exact["1"] == pytest.approx(expected(41))
    # A short length is stored exactly, so both give the short document the
    # same score, up to the last bit: lucene_norms also rounds every step.
    assert lucene["2"] == pytest.approx(expected(2))
    assert exact["2"] == pytest.approx(expected(2))


# ---------- 32-bit floats, step by step, as Lucene computes them ----------


def lucene_reference(
    docs: list[dict[str, str]], query: str, weights: dict[str, float], options: SearchOptions
) -> dict[str, float]:
    """The scores Elasticsearch's combined_fields gives a word query: Lucene's
    BM25F worked out one value at a time, with float32() after every step.
    A repeated word is one clause, boosted by its count (BooleanQuery merges
    equal clauses). It shares no code with the index, only the public helpers."""
    words = {
        doc["id"]: {f: [t.term for t in analyze_tokens(doc[f])] for f in weights} for doc in docs
    }
    n = max(sum(1 for doc in words.values() if doc[field]) for field in weights)
    totals = {field: sum(len(doc[field]) for doc in words.values()) for field in weights}
    avgdl = float32(lucene_weighted_total(totals, weights) / n) if n else 0.0
    terms = Counter(token.term for token in analyze_tokens(query))
    parts: dict[str, list[float]] = {}
    for term, count in terms.items():
        df = max(sum(1 for doc in words.values() if term in doc[field]) for field in weights)
        idf = float32(math.log(1 + (n - df + 0.5) / (df + 0.5))) if df else 0.0
        weight = float32(float32(count * float32(1 + java_float(options.k1))) * idf)
        for doc_id, doc in words.items():
            freq = 0.0
            for field in sorted(weights):
                freq = float32(freq + float32(java_float(weights[field]) * doc[field].count(term)))
            if freq:
                length = lucene_weighted_length({f: len(doc[f]) for f in weights}, weights)
                scaled = float32(freq * norm_inverse(length, avgdl, options))
                share = float32(weight / float32(1 + scaled))
                parts.setdefault(doc_id, []).append(float32(weight - share))
    if options.mode == "and":
        parts = {doc_id: found for doc_id, found in parts.items() if len(found) == len(terms)}
    return {doc_id: float32(sum(found)) for doc_id, found in parts.items()}


def java_float(value: float) -> float:
    """What Java's Float.parseFloat reads from repr(value), the text that
    Elasticsearch gets: the 32-bit float nearest to the text, the even one
    on a tie. One of float32(value) and its two neighbours."""
    text = Fraction(repr(float(value)))
    bits = struct.unpack("<I", struct.pack("<f", value))[0]
    near: list[float] = [
        struct.unpack("<f", struct.pack("<I", b))[0] for b in (bits - 1, bits, bits + 1) if b >= 0
    ]
    return min(near, key=lambda c: (abs(Fraction(c) - text), struct.pack("<f", c)[0] % 2))


def norm_inverse(length: int, avgdl: float, options: SearchOptions) -> float:
    """1 / (k1 * (1 - b + b * length / avgdl)), each step in 32-bit floats."""
    k1, b = java_float(options.k1), java_float(options.b)
    norm = float32(k1 * float32(float32(1 - b) + float32(float32(b * float32(length)) / avgdl)))
    return math.inf if norm == 0 else float32(1 / norm)  # Java: x / 0f is infinity


LUCENE_FIELDS = ("title", "body", "tags")
VOCABULARY = ["cat", "dog", "fish", "the"]  # "the" is a stopword: it leaves gaps
texts = st.lists(st.sampled_from(VOCABULARY), max_size=8).map(" ".join)
corpora = st.lists(st.fixed_dictionaries(dict.fromkeys(LUCENE_FIELDS, texts)), max_size=8)
field_weights = st.dictionaries(st.sampled_from(LUCENE_FIELDS), st.floats(1, 20), min_size=1)


def lucene_index(docs: list[dict[str, str]]) -> tuple[InvertedIndex, list[dict[str, str]]]:
    """The documents numbered from 0, indexed with three fields."""
    numbered = [{"id": str(number), **doc} for number, doc in enumerate(docs)]
    index = InvertedIndex(fields=LUCENE_FIELDS)
    index.add_many(numbered)
    return index, numbered


@settings(max_examples=150, deadline=None)
@given(
    corpora,
    st.lists(st.sampled_from([*VOCABULARY, "bird"]), min_size=1, max_size=5).map(" ".join),
    field_weights,
    st.builds(
        SearchOptions,
        mode=st.sampled_from(["or", "and"]),
        k1=st.sampled_from([0.0, 0.5, 1.2, 2.0, 1 + 2**-24]),
        b=st.sampled_from([0.0, 0.75, 1.0, 0.5 + 2**-25]),
    ),
)
@example(  # one word three times: 3 * (1 + k1) is rounded to 32 bits first
    [{"title": "cat", "body": "", "tags": ""}],
    "cat cat cat",
    {"title": 1.0},
    SearchOptions(k1=0.5, b=0.0),
)
@example(  # weights halfway between two 32-bit floats, read from their text
    [{"title": "cat dog", "body": "cat cat fish", "tags": ""}, {"title": "", "body": "cat"}],
    "cat",
    {"title": 1 + 2**-24, "body": 1 + 3 * 2**-24},
    SearchOptions(),
)
def test_scores_are_lucenes_32_bit_steps(docs, query, weights, options):
    """Over one, two or three weighted fields, OR and AND, any k1 and b, and
    words that the query repeats."""
    index, numbered = lucene_index(docs)
    hits = index.search(query, k=MAX_RESULTS, options=options, field_weights=weights)
    expected = lucene_reference(numbered, query, weights, options)
    assert {hit.doc_id: hit.score for hit in hits} == expected
    assert [hit.doc_id for hit in hits] == sorted(expected, key=lambda d: (-expected[d], d))


@settings(max_examples=100, deadline=None)
@given(
    corpora,
    st.lists(st.sampled_from(VOCABULARY), min_size=1, max_size=3).map(" ".join),
    st.booleans(),
    field_weights,
    st.sampled_from(
        [
            SearchOptions(),
            SearchOptions(mode="and"),
            SearchOptions(ranker="tfidf"),
            SearchOptions(lucene_norms=False),
        ]
    ),
)
def test_explain_parts_add_up_to_the_search_score_exactly(docs, words, phrase, weights, options):
    index, _ = lucene_index(docs)
    query = f'"{words}"' if phrase else words
    for hit in index.search(query, k=MAX_RESULTS, options=options, field_weights=weights):
        parts = index.explain(query, hit.doc_id, options=options, field_weights=weights)
        assert float32(sum(part.score for part in parts)) == hit.score


def test_a_near_tie_is_ordered_as_in_elasticsearch():
    """Both documents score 2.2 * idf * 10/13 in exact arithmetic: 3 / 3.9
    for the first, 2.5 / 3.25 for the second. Rounded once from 64-bit
    floats, they tied and "1" came first. Lucene's 32-bit steps give "2" the
    next 32-bit float up, and Elasticsearch ranks it first: these are its
    scores."""
    index = make_index("b b b y", "", titles=("", "b"))
    weights = {"title": 2.5, "body": 1.0}
    hits = index.search("b", k=2, field_weights=weights)
    assert [(hit.doc_id, hit.score) for hit in hits] == [
        ("2", float32(0.48684663)),
        ("1", float32(0.4868466)),
    ]
    assert [hit.doc_id for hit in index.search("b", k=1, field_weights=weights)] == ["2"]


def test_k1_zero_scores_each_clause_its_idf():
    """With k1 = 0, Lucene divides by a 32-bit zero, which gives infinity in
    Java, and each clause scores its whole weight, (1 + 0) * idf."""
    index = make_index("cat dog", "cat cat", "bird")
    options = SearchOptions(k1=0.0)
    hits = index.search("cat dog", options=options)
    assert [hit.doc_id for hit in hits] == ["1", "2"]
    for hit in hits:
        parts = index.explain("cat dog", hit.doc_id, options=options)
        assert all(part.score == part.idf > 0 for part in parts)
        assert float32(sum(part.score for part in parts)) == hit.score


def test_b_one_with_empty_fields_gives_finite_scores():
    """With b = 1, Lucene's divisor is k1 * length / avgdl, which is 0 only
    for a length of 0. Empty fields must not break it."""
    index, numbered = lucene_index(
        [
            {"title": "", "body": "cat dog", "tags": ""},
            {"title": "cat", "body": "", "tags": ""},
            {"title": "", "body": "", "tags": ""},
        ]
    )
    options = SearchOptions(b=1.0)
    for weights in ({"title": 3.0, "body": 1.0}, {"tags": 1.0, "body": 1.5}):
        hits = index.search("cat", options=options, field_weights=weights)
        assert hits
        assert all(math.isfinite(hit.score) and hit.score > 0 for hit in hits)
        expected = lucene_reference(numbered, "cat", weights, options)
        assert {hit.doc_id: hit.score for hit in hits} == expected


def test_three_fields_are_scored_like_lucene():
    """Lucene adds the three weighted counts in an order its heap sets; we add
    them in field name order, which is what the reference does too."""
    docs = [
        {"title": "cat", "body": "cat dog the cat", "tags": "fish cat"},
        {"title": "dog", "body": "cat", "tags": "cat cat cat"},
        {"title": "cat cat", "body": "", "tags": "dog"},
    ]
    index, numbered = lucene_index(docs)
    weights = {"title": 1.7, "body": 1.3, "tags": 2.3}
    for query in ("cat", "cat dog", "fish dog"):
        hits = index.search(query, field_weights=weights)
        assert hits
        assert {hit.doc_id: hit.score for hit in hits} == lucene_reference(
            numbered, query, weights, SearchOptions()
        )


def test_the_average_length_is_a_32_bit_float_too():
    """avgdl is 5 / 3 here. Lucene rounds it to a 32-bit float before it
    divides by it; with the 64-bit value the first two scores would end one
    32-bit float higher, at 0.15965709. These are Elasticsearch's scores."""
    index = make_index("dog", "dog", "cat x dog")
    assert [hit.score for hit in index.search("dog")] == [
        float32(0.15965708),
        float32(0.15965708),
        float32(0.10060583),
    ]


def test_a_phrase_idf_is_the_sum_of_its_terms_32_bit_idfs():
    """Rounded once, the sum would be 1.1143607 instead."""
    index = make_index("cat dog", "dog", "dog")
    [part] = index.explain('"cat dog"', "1", field_weights={"body": 1.0})
    expected = float32(float32(bm25_idf(3, 1)) + float32(bm25_idf(3, 3)))
    assert part.idf == expected == float32(1.1143606)
    assert part.idf != float32(bm25_idf(3, 1) + bm25_idf(3, 3))


@pytest.mark.parametrize("ranker", ["bm25", "tfidf"])
def test_weighted_frequencies_may_pass_the_largest_java_int(ranker):
    """bm25_tf and tfidf_tf take at most JAVA_INT_MAX, like Lucene's counts,
    but a field-weighted frequency is not a count: 2.2 million matches at
    weight 1000 are 2.2 billion, and the index must still score them."""
    index = make_index("cat", "dog")
    index.postings["cat"]["1"]["body"] = list(range(2_200_000))
    options = SearchOptions(ranker=ranker)
    [part] = index.explain("cat", "1", options=options, field_weights={"body": 1000.0})
    assert part.tf == 2_200_000_000 > JAVA_INT_MAX
    assert part.idf == pytest.approx(math.log(2))
    tf_part = math.log1p(part.tf) if ranker == "tfidf" else 2.2  # BM25 saturates at k1 + 1
    assert part.score == pytest.approx(part.idf * tf_part)


# ---------- ranking on the sample dataset ----------


@pytest.mark.parametrize("ranker", ["bm25", "tfidf"])
def test_best_match_ranks_first(sample_index, ranker):
    hits = sample_index.search("inverted index", options=SearchOptions(ranker=ranker))
    assert hits[0].title == "Inverted index"


def test_title_boost(sample_index):
    assert sample_index.search("elasticsearch")[0].title == "Elasticsearch"


def test_results_are_sorted_and_limited(sample_index):
    hits = sample_index.search("search", k=3)
    assert len(hits) == 3
    assert [hit.score for hit in hits] == sorted((hit.score for hit in hits), reverse=True)


def test_ties_are_broken_by_id():
    index = make_index("same words", "same words", "same words")
    assert [hit.doc_id for hit in index.search("same")] == ["1", "2", "3"]


def test_and_mode_requires_all_terms(sample_index):
    hits = sample_index.search("ranking lucene", options=SearchOptions(mode="and"))
    assert hits
    for hit in hits:
        assert {"rank", "lucen"} <= {
            term for term, docs in sample_index.postings.items() if hit.doc_id in docs
        }


def test_and_mode_with_an_unknown_term_finds_nothing(sample_index):
    assert sample_index.search("ranking xylophone", options=SearchOptions(mode="and")) == []


def test_no_results(sample_index):
    assert sample_index.search("xylophone") == []
    assert sample_index.search("the and of") == []
    assert sample_index.search("") == []


def test_empty_index_returns_nothing():
    assert InvertedIndex().search("anything") == []


@pytest.mark.parametrize("k", [0, -1, MAX_RESULTS + 1])
def test_k_is_bounded(sample_index, k):
    with pytest.raises(ValueError, match="k must be"):
        sample_index.search("search", k=k)


@pytest.mark.parametrize("k", [True, "5", 2.5])
def test_k_must_be_an_int(sample_index, k):
    with pytest.raises(TypeError, match="k must be"):
        sample_index.search("search", k=k)


@pytest.mark.parametrize(
    "options",
    [
        SearchOptions(k1=math.inf),
        SearchOptions(k1=-1),
        SearchOptions(k1=10**400),  # no OverflowError either
        SearchOptions(b=1.5),
        SearchOptions(b=-0.1),
    ],
)
def test_bm25_parameters_are_checked_before_scoring(options):
    """Checked up front, even when nothing matches (k1 = inf would give NaN)."""
    with pytest.raises(ValueError, match="k1"):
        make_index("cat").search("dog", options=options)


def test_a_k1_too_large_for_32_bit_scores_is_refused():
    """With k1 = 3e38, (1 + k1) * idf overflows a 32-bit float, and the score
    would be NaN. The largest k1 allowed gives 0, as in Elasticsearch: 1 plus
    the tiny freq / k1 rounds to 1."""
    index = make_index("cat", "dog", "bird", "fish", "cat dog")
    with pytest.raises(ValueError, match="k1"):
        index.search("bird", options=SearchOptions(k1=3e38))
    hits = index.search("bird", options=SearchOptions(k1=MAX_K1))
    assert [(hit.doc_id, hit.score) for hit in hits] == [("3", 0.0)]


def test_options_must_be_search_options(sample_index):
    with pytest.raises(TypeError, match="SearchOptions"):
        sample_index.search("search", options={"mode": "and"})


def test_query_length_is_bounded(sample_index):
    with pytest.raises(ValueError, match="limited"):
        sample_index.search(" ".join(["word"] * (MAX_QUERY_TERMS + 1)))


@pytest.mark.parametrize(
    "options",
    [SearchOptions(ranker="nope"), SearchOptions(mode="xor")],  # type: ignore[arg-type]
)
def test_unknown_options_are_rejected(sample_index, options):
    with pytest.raises(ValueError, match="unknown"):
        sample_index.search("search", options=options)


def test_query_must_be_text(sample_index):
    with pytest.raises(TypeError):
        sample_index.search(42)


@pytest.mark.parametrize("query", [42, None, b"cat", ["cat"]])
def test_every_way_in_checks_the_query_is_text(sample_index, query):
    calls: list[Callable[[], object]] = [
        lambda: sample_index.search(query),
        lambda: sample_index.parse(query),
        lambda: sample_index.suggest(query),
        lambda: sample_index.explain(query, "1"),
        lambda: split_phrase(query),
    ]
    for call in calls:
        with pytest.raises(TypeError, match="query must be a str"):
            call()


def test_query_text_is_bounded_before_any_analysis(sample_index):
    too_long = "a" * (MAX_QUERY_LENGTH + 1)
    for call in (sample_index.search, sample_index.parse, sample_index.suggest):
        with pytest.raises(ValueError, match=f"limited to {MAX_QUERY_LENGTH} characters"):
            call(too_long)
    assert sample_index.search("a" * MAX_QUERY_LENGTH) == []  # one token, too long to index


def test_a_quoted_phrase_of_the_longest_words_fits_the_query_limit():
    """MAX_QUERY_TERMS words of the longest kind, a space between each two
    and the two quotes of a phrase make the longest query allowed. One
    character more is refused."""
    pairs = [chr(ord("a") + n % 26) + chr(ord("a") + n // 26) for n in range(MAX_QUERY_TERMS)]
    words = [(pair * MAX_TOKEN_LENGTH)[:MAX_TOKEN_LENGTH] for pair in pairs]
    phrase = '"' + " ".join(words) + '"'
    assert len(phrase) == MAX_QUERY_LENGTH
    index = make_index(" ".join(words), " ".join(reversed(words)))
    assert len(index.parse(phrase).tokens) == MAX_QUERY_TERMS
    assert [hit.doc_id for hit in index.search(phrase)] == ["1"]
    with pytest.raises(ValueError, match=f"limited to {MAX_QUERY_LENGTH} characters"):
        index.search(phrase + " ")


@pytest.mark.parametrize(
    "options",
    [SearchOptions(fuzzy="yes"), SearchOptions(lucene_norms=1)],  # type: ignore[arg-type]
)
def test_switches_must_be_true_or_false(sample_index, options):
    with pytest.raises(TypeError, match="True or False"):
        sample_index.search("search", options=options)


@pytest.mark.parametrize("fuzzy", ["no", "", 1, 0, [0], None])
def test_parse_takes_only_true_or_false_for_fuzzy(sample_index, fuzzy):
    """parse() has a fuzzy switch of its own: "no" must not turn it on."""
    with pytest.raises(TypeError, match="True or False"):
        sample_index.parse("serch", fuzzy=fuzzy)


def test_parse_checks_the_fields_it_is_given(sample_index):
    with pytest.raises(ValueError, match="unknown fields"):
        sample_index.parse("search", fields=["summary"])
    with pytest.raises(TypeError, match="not one string"):
        sample_index.parse("search", fields="body")
    assert [token.term for token in sample_index.parse("search", fields=["body"]).tokens] == [
        "search"
    ]


def test_field_names_are_read_lazily():
    """At most MAX_FIELDS + 1 names are taken, so a huge or endless
    iterable is turned away at once."""
    with pytest.raises(ValueError, match="fields"):
        check_field_names(itertools.repeat("body"))
    with pytest.raises(ValueError, match="fields"):
        check_field_names(f"f{number}" for number in range(10**12))
    assert check_field_names(iter(["title", "body"])) == ("title", "body")


# ---------- phrases ----------


def test_phrase_is_stricter_than_loose_search(sample_index):
    loose = {hit.doc_id for hit in sample_index.search("search engine", k=100)}
    exact = {hit.doc_id for hit in sample_index.search('"search engine"', k=100)}
    assert exact
    assert exact < loose


def test_phrase_respects_word_order():
    index = make_index("new york city", "york new city")
    assert [hit.doc_id for hit in index.search('"new york"')] == ["1"]


def test_phrase_does_not_cross_fields():
    index = make_index("beta gamma", titles=("alpha",))
    assert index.search('"alpha beta"') == []


def test_phrase_respects_stopword_gaps():
    index = make_index("inverted the index", "inverted index")
    assert [hit.doc_id for hit in index.search('"inverted index"')] == ["2"]
    assert [hit.doc_id for hit in index.search('"inverted a index"')] == ["1"]


def test_phrase_frequency_counts_every_occurrence():
    index = make_index("new york and new york", "new york")
    assert index.explain('"new york"', "1")[0].tf == 2
    assert index.explain('"new york"', "2")[0].tf == 1


def test_single_word_phrase_is_a_plain_term(sample_index):
    assert sample_index.search('"lucene"') == sample_index.search("lucene")


# ---------- typo tolerance ----------


def test_fuzzy_search_fixes_typos(sample_index):
    hits = sample_index.search("elastisearch", options=SearchOptions(fuzzy=True))
    assert hits[0].title == "Elasticsearch"
    assert sample_index.search("elastisearch") == []


def test_suggest(sample_index):
    assert sample_index.suggest("the elastisearch rankng") == "the elasticsearch ranking"
    assert sample_index.suggest("lucene ranking") is None
    assert sample_index.suggest("") is None


def test_fuzzy_keeps_known_and_hopeless_words(sample_index):
    parsed = sample_index.parse("lucene zzzzzzzzzz", fuzzy=True)
    assert [token.term for token in parsed.tokens] == ["lucen", "zzzzzzzzzz"]


def test_fuzzy_corrects_to_words_in_the_searched_fields():
    """The word "lucene" is only in a title. Searching the body alone, the
    closest body word, "lucent", is the useful correction."""
    index = make_index("apples", "lucent", titles=("lucene", ""))
    options = SearchOptions(fuzzy=True)
    assert [hit.doc_id for hit in index.search("lucene", options=options)] == ["1"]
    body_only = index.search("lucene", options=options, field_weights={"body": 1.0})
    assert [hit.doc_id for hit in body_only] == ["2"]


def test_suggest_is_bounded_like_search(sample_index):
    with pytest.raises(ValueError, match="limited"):
        sample_index.suggest(" ".join(["elastisearch"] * (MAX_QUERY_TERMS + 1)))
    assert sample_index.suggest(" ".join(["the"] * (MAX_QUERY_TERMS + 1))) is None


def test_a_repeated_word_is_one_clause_boosted_by_its_count(sample_index):
    """Lucene merges "indexed indexing index" (one stem, three times) into one
    clause with boost 3, and Elasticsearch 9.5.7 gives document 1 this score.
    Adding up three copies of the word's score gives the 32-bit float below."""
    [hit] = sample_index.search("indexed indexing index", k=1)
    assert (hit.doc_id, hit.score) == ("1", 7.264875411987305)
    [part] = sample_index.explain("indexed indexing index", "1")
    assert (part.terms, part.boost, part.score) == (("index",), 3, hit.score)
    [single] = sample_index.explain("index", "1")
    assert (single.boost, single.idf, single.tf) == (1, part.idf, part.tf)
    assert float32(3 * single.score) == 7.264874458312988  # three copies: one step lower


def test_a_repeated_word_counts_as_often_with_tfidf(sample_index):
    options = SearchOptions(ranker="tfidf")
    [part] = sample_index.explain("index index", "1", options=options)
    [single] = sample_index.explain("index", "1", options=options)
    assert (part.boost, part.score) == (2, 2 * single.score)


def test_and_mode_needs_a_repeated_word_once(sample_index):
    options = SearchOptions(mode="and")
    once = sample_index.search("inverted index", options=options)
    assert [hit.doc_id for hit in sample_index.search("inverted index index", options=options)] == [
        hit.doc_id for hit in once
    ]


# ---------- explain ----------


@pytest.mark.parametrize(
    "options",
    [SearchOptions(), SearchOptions(ranker="tfidf"), SearchOptions(lucene_norms=False)],
)
def test_explain_adds_up_to_the_score(sample_index, options):
    for hit in sample_index.search("bm25 ranking lucene", options=options):
        parts = sample_index.explain("bm25 ranking lucene", hit.doc_id, options=options)
        assert float32(sum(part.score for part in parts)) == hit.score


def test_explain_unknown_document_is_empty(sample_index):
    assert sample_index.explain("ranking", "no-such-doc") == []


def test_explain_follows_and_mode():
    index = make_index("cat dog", "cat")
    options = SearchOptions(mode="and")
    [hit] = index.search("cat dog", options=options)
    parts = index.explain("cat dog", hit.doc_id, options=options)
    assert float32(sum(part.score for part in parts)) == hit.score
    assert index.explain("cat dog", "2", options=options) == []  # search skips it too


def test_explain_accepts_int_ids_like_add():
    index = InvertedIndex()
    index.add({"id": 7, "body": "cat"})
    assert index.explain("cat", 7) == index.explain("cat", "7") != []


# ---------- persistence ----------


def test_save_and_load_round_trip(sample_index, tmp_path):
    path = tmp_path / "index.json"
    sample_index.save(path)
    loaded = InvertedIndex.load(path)
    for query in ["ranking", '"search engine"', "elastisearch"]:
        options = SearchOptions(fuzzy=True)
        assert loaded.search(query, options=options) == sample_index.search(query, options=options)
    assert loaded.stats() == sample_index.stats()
    assert loaded.explain("ranking", "6") == sample_index.explain("ranking", "6")


EMPTY_INDEX_FILE = {
    "format": 2,
    "fields": ["body"],
    "docs": {},
    "field_lengths": {},
    "postings": {},
    "spelling": {},
}


ONE_DOC = {"1": {"id": "1", "body": "cat"}}
ONE_LENGTH = {"1": {"body": 1}}
ONE_POSTING = {"cat": {"1": {"body": [0]}}}


def index_file(**changes: object) -> str:
    good = {
        **EMPTY_INDEX_FILE,
        "docs": ONE_DOC,
        "field_lengths": ONE_LENGTH,
        "postings": ONE_POSTING,
    }
    return json.dumps({**good, **changes})


def index_file_with_id(doc_id: str) -> str:
    """A file with one document, stored under ``doc_id``."""
    return index_file(
        docs={doc_id: {"id": doc_id, "body": "cat"}},
        field_lengths={doc_id: {"body": 1}},
        postings={"cat": {doc_id: {"body": [0]}}},
    )


def test_index_file_helper_makes_a_valid_file(tmp_path):
    path = tmp_path / "good.json"
    path.write_text(index_file())
    assert [hit.doc_id for hit in InvertedIndex.load(path).search("cat")] == ["1"]


def test_load_accepts_the_longest_document_id(tmp_path):
    longest = "\N{LATIN SMALL LETTER E WITH ACUTE}" * 256  # 512 bytes in UTF-8
    path = tmp_path / "index.json"
    path.write_text(index_file_with_id(longest))
    index = InvertedIndex.load(path)
    assert [hit.doc_id for hit in index.search("cat")] == [longest]
    assert index.explain("cat", longest) != []


@pytest.mark.parametrize(
    "content",
    [
        "[]",
        '{"format": 1}',
        json.dumps({**EMPTY_INDEX_FILE, "docs": []}),
        json.dumps({**EMPTY_INDEX_FILE, "docs": {"1": {}}}),
        index_file(fields=["body", "body"]),
        index_file(fields=[]),
        index_file(docs={"1": "cat"}),
        index_file(docs={"1": {"id": "2", "body": "cat"}}),
        index_file(docs={"1": {"id": "1", "body": 5}}),
        index_file(field_lengths={"1": {}}),
        index_file(field_lengths={"1": {"body": -1}}),
        index_file(field_lengths={"1": {"body": "1"}}),
        index_file(postings={"cat": {}}),
        index_file(postings={"cat": {"2": {"body": [0]}}}),
        index_file(postings={"cat": {"1": {"title": [0]}}}),
        index_file(postings={"cat": {"1": {"body": 0}}}),
        index_file(postings={"cat": {"1": {"body": [-1]}}}),
        index_file(postings={"cat": {"1": {"body": [True]}}}),
        # Numbers no text of MAX_TEXT_LENGTH characters can have would
        # overflow later, in scoring.
        index_file(field_lengths={"1": {"body": 10**39}}),
        index_file(postings={"cat": {"1": {"body": [10**12]}}}),
        # A file must agree with itself: a field's length is its number of
        # positions, and positions only go up.
        index_file(field_lengths={"1": {"body": 0}}),
        index_file(field_lengths={"1": {"body": 2}}),
        index_file(field_lengths={"1": {"body": 2}}, postings={"cat": {"1": {"body": [3, 1]}}}),
        # Document ids have the limits add() gives them: 1 to 512 bytes.
        index_file_with_id(""),
        index_file_with_id("x" * 513),
        index_file_with_id("\N{LATIN SMALL LETTER E WITH ACUTE}" * 257),  # 514 bytes
        # Too deep for json, or, where the stack is large enough to parse it
        # (Python 3.14 measures it), not an index: an error either way.
        "[" * 100_000 + "]" * 100_000,
        # Fields have the limits an index gives them. These files are
        # otherwise consistent, so only that check can catch them.
        json.dumps({**EMPTY_INDEX_FILE, "fields": [""]}),
        json.dumps({**EMPTY_INDEX_FILE, "fields": [["body"]]}),  # a list cannot be hashed
        json.dumps({**EMPTY_INDEX_FILE, "fields": [f"f{n}" for n in range(MAX_FIELDS + 1)]}),
        # Spelling entries are checked as they are loaded.
        index_file(spelling={"cat": 1.0}),
        index_file(spelling={"cat": 0}),
        index_file(spelling={"w" * (MAX_WORD_LENGTH + 1): 1}),
        # Python refuses to read an int of more than 4300 digits, with a
        # ValueError that is not a JSONDecodeError.
        '{"format": 2, "fields": ' + "1" * 5000 + "}",
    ],
)
def test_load_rejects_bad_files(tmp_path, content):
    """Every bad file raises the same ValueError, which names the file."""
    path = tmp_path / "bad.json"
    path.write_text(content)
    with pytest.raises(ValueError, match=f"^{re.escape(str(path))} is (corrupt|not a version 2)"):
        InvertedIndex.load(path)


def test_load_reports_json_too_deep_for_the_stack(tmp_path, monkeypatch):
    def too_deep(text: str) -> object:
        raise RecursionError("maximum recursion depth exceeded")

    path = tmp_path / "index.json"
    path.write_text("{}")
    monkeypatch.setattr(json, "loads", too_deep)
    with pytest.raises(ValueError, match="the JSON is nested too deeply"):
        InvertedIndex.load(path)


@pytest.mark.parametrize(
    ("content", "problem"), [(b"\xff\xfe{}", "not valid UTF-8"), (b'{"format": 2,', "invalid JSON")]
)
def test_load_reports_files_that_are_not_json(tmp_path, content, problem):
    path = tmp_path / "index.json"
    path.write_bytes(content)
    with pytest.raises(ValueError, match=f"is corrupt: {problem}"):
        InvertedIndex.load(path)


def test_load_refuses_a_file_over_the_size_limit(tmp_path, monkeypatch):
    path = tmp_path / "index.json"
    path.write_text(index_file())
    size = path.stat().st_size
    monkeypatch.setattr("searchengine.index.MAX_INDEX_BYTES", size - 1)
    with pytest.raises(ValueError, match=f"larger than {size - 1} bytes"):
        InvertedIndex.load(path)
    monkeypatch.setattr("searchengine.index.MAX_INDEX_BYTES", size)
    assert [hit.doc_id for hit in InvertedIndex.load(path).search("cat")] == ["1"]


def test_save_refuses_an_index_that_load_would_refuse(sample_index, tmp_path, monkeypatch):
    """save() checks the size before it writes, so it never leaves a file
    that load() refuses, and a file it would have replaced stays as it was."""
    path = tmp_path / "index.json"
    sample_index.save(path)
    size = path.stat().st_size
    monkeypatch.setattr("searchengine.index.MAX_INDEX_BYTES", size)
    sample_index.save(path)  # exactly at the limit: saved, and loaded back
    assert InvertedIndex.load(path).stats() == sample_index.stats()
    small = make_index("cat")
    small.save(path)
    monkeypatch.setattr("searchengine.index.MAX_INDEX_BYTES", size - 1)
    for target in (path, tmp_path / "new.json"):
        with pytest.raises(ValueError, match=f"larger than the {size - 1} that load"):
            sample_index.save(target)
    assert InvertedIndex.load(path).stats() == small.stats()
    assert not (tmp_path / "new.json").exists()


@pytest.mark.parametrize("chunk", [1, 7, 4096])
def test_load_reads_the_file_in_chunks_up_to_the_limit(tmp_path, monkeypatch, chunk):
    """However the file falls into chunks, a file at the limit loads and a
    file one byte over it is refused."""
    path = tmp_path / "index.json"
    path.write_text(index_file())
    size = path.stat().st_size
    monkeypatch.setattr("searchengine.index._READ_CHUNK_BYTES", chunk)
    monkeypatch.setattr("searchengine.index.MAX_INDEX_BYTES", size)
    assert [hit.doc_id for hit in InvertedIndex.load(path).search("cat")] == ["1"]
    monkeypatch.setattr("searchengine.index.MAX_INDEX_BYTES", size - 1)
    with pytest.raises(ValueError, match=f"larger than {size - 1} bytes"):
        InvertedIndex.load(path)


@pytest.mark.skipif(not Path("/dev/zero").exists(), reason="needs /dev/zero")
def test_load_stops_reading_an_endless_file(monkeypatch):
    monkeypatch.setattr("searchengine.index.MAX_INDEX_BYTES", 10_000)
    with pytest.raises(ValueError, match="larger than 10000 bytes"):
        InvertedIndex.load("/dev/zero")


def test_loading_a_small_file_takes_little_memory(tmp_path):
    """Reading the file must not reserve room for the largest file allowed:
    that alone fails with MemoryError where memory is limited."""
    path = tmp_path / "index.json"
    path.write_text(index_file())
    started_here = not tracemalloc.is_tracing()
    if started_here:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        InvertedIndex.load(path)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        if started_here:
            tracemalloc.stop()
    assert peak < MAX_INDEX_BYTES // 100


def test_stats(sample_index):
    stats = sample_index.stats()
    assert stats["documents"] == 25
    assert stats["most_common_terms"][0] == ("search", 12)


# ---------- properties that must hold for any input ----------


@settings(max_examples=50, deadline=None)
@given(st.text(max_size=60))
def test_search_never_crashes(sample_index, query):
    for options in (SearchOptions(), SearchOptions(fuzzy=True, mode="and")):
        hits = sample_index.search(query, options=options)
        assert all(hit.score > 0 for hit in hits)


def test_empty_documents_do_not_count_towards_statistics():
    with_empty = make_index("cat dog", "", "dog")
    without = make_index("cat dog", "dog")
    assert with_empty.search("cat")[0].score == pytest.approx(without.search("cat")[0].score)


def test_scores_equal_in_exact_arithmetic_tie_like_lucenes_32_bit_scores():
    # Both documents add up the same three 32-bit clause scores, in another
    # order. Like Lucene, we add them in a 64-bit float, where these sums are
    # exact, so they tie. (Summed from 64-bit parts they differed in the last
    # bit, 0.88155478010263770 against 0.88155478010263750, and unrounded,
    # "2" would come first.)
    index = InvertedIndex(fields=("body",))
    index.add({"id": "1", "body": "x x x y y y z z z z"})
    index.add({"id": "2", "body": "x x x y y y y z z z"})
    first, second = index.search("x y z", k=2)
    assert (first.doc_id, second.doc_id) == ("1", "2")  # a tie, broken by id
    assert first.score == second.score == float32(first.score)
