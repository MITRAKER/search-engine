"""Both engines side by side, on a real Elasticsearch.

These tests need a running Elasticsearch (``docker compose up -d --wait``) at
$ES_URL, default http://localhost:9200. Without one they are skipped, unless
REQUIRE_ES=1 is set, as in CI, where a missing server is a failure.

Run only these:  pytest -m integration
"""

from __future__ import annotations

import json
import os
import random
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import pytest
from elasticsearch import Elasticsearch

from searchengine import Hit, InvertedIndex, SearchOptions, analyze_tokens
from searchengine.benchmark import ES_SYSTEMS, SCRATCH_SYSTEMS, load_collection, run_benchmark
from searchengine.cli import main
from searchengine.datasets import load_jsonl
from searchengine.elasticsearch import ElasticsearchIndex
from searchengine.es_dsl import ANALYZER, flat_settings
from searchengine.es_engine import ElasticsearchEngine, EsHit, IndexingError, default_url
from searchengine.index import MAX_RESULTS
from searchengine.scoring import float32
from tests.fake_es import BAD_LINES, GOOD_LINE, engine_mappings, engine_settings
from tests.live_es import live_client

pytestmark = pytest.mark.integration

GOLDEN = json.loads((Path(__file__).parent / "data" / "es_parity.json").read_text("utf-8"))
QUERIES = [
    "inverted index",
    "bm25 ranking function",
    "search engine relevance",
    "elasticsearch lucene shard",
    "the of and",
    "index index index",  # Lucene scores a repeated word once, boosted by 3
    "indexed indexing index engine",  # three words, one stem
]
WEIGHTINGS = [None, {"body": 1.0}, {"title": 1.0}, {"title": 1.7, "body": 1.3}]
PHRASES = ['"inverted index"', '"search engine"', '"ranking function"']
WORDS = ["ranking", "search", "index", "query", "score", "document", "elasticsearch", "lucene"]
# Correctly spelled words whose stems are in the index, a typo, and a fine query.
SUGGEST = ["analyzer", "ranked", "indexed", "tokenizes", "lucen", "elastisearch rankng", "bm25"]
# Where the engines differ by design (a weighted phrase), Elasticsearch's own
# scores are compared with each other, to within its 32-bit rounding.
TOLERANCE = 1e-6


@pytest.fixture(scope="module")
def client() -> Iterator[Elasticsearch]:
    es = live_client()
    yield es
    es.close()


def _engine(client: Elasticsearch, name: str) -> ElasticsearchEngine:
    engine = ElasticsearchEngine(client, index=f"test-{name}-{os.getpid()}")
    engine.create_index(recreate=True)
    return engine


@pytest.fixture(scope="module")
def engines(client: Elasticsearch) -> Iterator[tuple[InvertedIndex, ElasticsearchEngine]]:
    scratch = InvertedIndex()
    scratch.add_many(load_jsonl())
    es = _engine(client, "sample")
    try:
        es.index_documents(load_jsonl())
        yield scratch, es
    finally:
        es.delete_index()


@pytest.fixture
def scratch_index(client: Elasticsearch) -> Iterator[ElasticsearchEngine]:
    """An empty index for one test, deleted afterwards."""
    engine = _engine(client, "scratch")
    try:
        yield engine
    finally:
        engine.delete_index()


@pytest.fixture
def filled_index(client: Elasticsearch) -> Iterator[ElasticsearchEngine]:
    """The sample data in an index of its own, for one test that changes it."""
    engine = _engine(client, "filled")
    try:
        engine.index_documents(load_jsonl())
        yield engine
    finally:
        engine.delete_index()


def compare(scratch_hits: Sequence[Hit], es_hits: Sequence[EsHit]) -> None:
    """The same documents in the same order, with the same 32-bit scores.

    Elasticsearch writes each score as the shortest decimal that reads back
    as the same 32-bit float, so float32() of it is the score, bit for bit.
    """
    ours = [(hit.doc_id, hit.score) for hit in scratch_hits]
    assert ours == [(hit.doc_id, float32(hit.score)) for hit in es_hits]


@pytest.mark.parametrize("query", QUERIES)
@pytest.mark.parametrize("weights", WEIGHTINGS)
@pytest.mark.parametrize("mode", ["or", "and"])
def test_same_scores_for_words(engines, query, weights, mode):
    scratch, es = engines
    options = SearchOptions(mode=mode)
    ours = scratch.search(query, k=25, options=options, field_weights=weights)
    theirs = es.search(query, k=25, options=options, field_weights=weights).hits
    compare(ours, theirs)


@pytest.mark.parametrize("query", PHRASES)
@pytest.mark.parametrize("field", ["title", "body"])
def test_same_scores_for_phrases_in_one_field(engines, query, field):
    scratch, es = engines
    weights = {field: 1.0}
    compare(
        scratch.search(query, k=25, field_weights=weights),
        es.search(query, k=25, field_weights=weights).hits,
    )


@pytest.mark.parametrize("query", PHRASES)
@pytest.mark.parametrize("weights", [None, {"body": 2.0}])
def test_weighted_phrases_find_the_same_documents(engines, query, weights):
    """Scores differ here, by design: Elasticsearch has no BM25F for phrases."""
    scratch, es = engines
    ours = {hit.doc_id for hit in scratch.search(query, k=25, field_weights=weights)}
    theirs = {hit.doc_id for hit in es.search(query, k=25, field_weights=weights).hits}
    assert ours == theirs


def test_elasticsearch_multiplies_a_phrase_score_by_the_weight(engines):
    """Our engine treats a weight as "each occurrence counts w times" (BM25F),
    for phrases too. Elasticsearch's phrase query multiplies the score instead,
    and over several fields it keeps the best field's score."""
    _, es = engines
    [once] = es.search('"ranking function"', k=1, field_weights={"body": 1.0}).hits
    [twice] = es.search('"ranking function"', k=1, field_weights={"body": 2.0}).hits
    assert twice.score == pytest.approx(2 * once.score, rel=TOLERANCE)


@pytest.mark.parametrize(("text", "terms"), GOLDEN["analyzer"])
def test_same_terms(engines, text, terms):
    _, es = engines
    expected = [(token.term, token.position) for token in analyze_tokens(text)]
    assert es.analyze(text) == expected == [tuple(term) for term in terms]


def test_explain_adds_up_to_the_score(engines):
    _, es = engines
    [hit] = es.search("inverted index", k=1).hits
    explanation = es.explain("inverted index", hit.doc_id)
    assert explanation["matched"] is True
    assert explanation["explanation"]["value"] == pytest.approx(hit.score)
    assert es.explain("inverted index", "no-such-id")["matched"] is False


def test_facets_count_every_category_and_the_filter_applies_after(engines):
    _, es = engines
    everything = es.search("search", k=25)
    ranking = es.search("search", k=25, category="ranking")
    assert ranking.facets == everything.facets  # post_filter: counted before filtering
    assert ranking.total == everything.facets["ranking"]
    assert {hit.doc_id for hit in ranking.hits} < {hit.doc_id for hit in everything.hits}


@pytest.mark.parametrize("query", WORDS)
def test_ties_are_broken_by_id_in_both_engines(engines, query):
    """Where k cuts through equal scores, both engines keep the same documents."""
    scratch, es = engines
    for k in range(1, 11):
        ours = [hit.doc_id for hit in scratch.search(query, k=k)]
        assert [hit.doc_id for hit in es.search(query, k=k).hits] == ours, k


def test_did_you_mean_and_autocomplete(engines):
    _, es = engines
    assert es.suggest("elastisearch rankng") == "elasticsearch ranking"
    assert es.suggest("inverted index") is None
    assert "Inverted index" in es.autocomplete("inverted ind")


@pytest.mark.parametrize("query", SUGGEST)
def test_did_you_mean_agrees_with_our_engine(engines, query):
    scratch, es = engines
    assert es.suggest(query) == scratch.suggest(query)


def test_autocomplete_needs_every_typed_word(engines):
    _, es = engines
    assert es.autocomplete("inverted xyz") == []
    assert es.autocomplete("zebra ind") == []


def test_fuzzy_search_finds_the_misspelled_words(engines):
    _, es = engines
    hits = es.search("elastisearch", k=3, options=SearchOptions(fuzzy=True)).hits
    assert hits
    assert any("Elasticsearch" in hit.title for hit in hits)


def test_count_and_existing_index(engines, client):
    _, es = engines
    assert es.count() == 25
    assert ElasticsearchEngine(client, index=es.index).create_index() is False
    with pytest.raises(ValueError, match="recreate"):
        ElasticsearchEngine(client, index=es.index, k1=2.0).create_index()


def test_an_int_k1_reuses_an_index_made_with_the_same_float(client):
    made = ElasticsearchEngine(client, index=f"test-k1-{os.getpid()}", k1=1.0)
    made.create_index(recreate=True)
    try:
        made.index_documents(load_jsonl())
        assert ElasticsearchEngine(client, index=made.index, k1=1).create_index() is False
    finally:
        made.delete_index()


# 64-bit floats exactly halfway between two 32-bit floats. Elasticsearch reads
# their decimal text, which is a little above halfway (the first two), below
# it (the third) or exactly on it (the last), and rounds it to 32 bits.
HALFWAY = [1 + 2**-24, 0.5 + 2**-25, 1 + 3 * 2**-24, 16777217.0]


@pytest.mark.parametrize(
    ("k1", "b", "weights"),
    [
        (HALFWAY[0], 0.75, None),
        (1.2, HALFWAY[1], None),
        (HALFWAY[2], 0.75, {"title": HALFWAY[2], "body": HALFWAY[0]}),
        (HALFWAY[3], 0.75, None),
    ],
)
def test_parameters_halfway_between_32_bit_floats_round_as_in_elasticsearch(client, k1, b, weights):
    engine = ElasticsearchEngine(client, index=f"test-halfway-{os.getpid()}", k1=k1, b=b)
    engine.create_index(recreate=True)
    try:
        engine.index_documents(load_jsonl())
        scratch = InvertedIndex()
        scratch.add_many(load_jsonl())
        options = SearchOptions(k1=k1, b=b)
        for query in ["search engine ranking", "inverted index"]:
            ours = scratch.search(query, k=25, options=options, field_weights=weights)
            compare(ours, engine.search(query, k=25, field_weights=weights).hits)
    finally:
        engine.delete_index()


def test_the_server_keeps_the_mapping_exactly_as_the_engine_sends_it(scratch_index, client):
    """So the engine can compare an index's live mapping with its own, and the
    fake client, which answers with engine_mappings(), answers like the server."""
    name = scratch_index.index
    live = client.indices.get_mapping(index=name).body[name]["mappings"]
    meta = live.pop("_meta")
    assert live == scratch_index.mappings == engine_mappings()
    assert meta == {"fingerprint": scratch_index.fingerprint, "complete": False}


def test_the_server_keeps_the_settings_as_flat_settings_writes_them(scratch_index, client):
    """So the engine can compare an index's live settings with its own, and the
    fake client, which answers with engine_settings(), answers like the server."""
    name = scratch_index.index
    live = client.indices.get_settings(index=name, flat_settings=True).body[name]["settings"]
    ours = flat_settings(scratch_index.settings)
    assert {key: value for key, value in live.items() if key in ours} == ours == engine_settings()
    compared = ("index.analysis.", "index.similarity.")
    assert {key for key in live if key.startswith(compared)} <= set(ours)


def test_an_index_whose_analyzer_was_changed_while_closed_is_refused(filled_index, client):
    name = filled_index.index
    client.indices.close(index=name)
    analyzer = {"type": "custom", "tokenizer": "words", "filter": ["lowercase"]}
    client.indices.put_settings(
        index=name, settings={"analysis": {"analyzer": {ANALYZER: analyzer}}}
    )
    client.indices.open(index=name, wait_for_active_shards="1")
    with pytest.raises(ValueError, match="other analysis or similarity settings"):
        ElasticsearchEngine(client, index=name).create_index()


@pytest.mark.parametrize(
    ("fields", "change"),
    [(["title", "body"], {"search_analyzer": "standard"}), (["body"], {"norms": False})],
)
def test_an_index_whose_mapping_was_changed_while_open_is_refused(
    filled_index, client, fields, change
):
    mapped = filled_index.mappings["properties"]
    properties = {field: mapped[field] | change for field in fields}
    client.indices.put_mapping(index=filled_index.index, properties=properties)
    with pytest.raises(ValueError, match="other mappings than this engine makes"):
        ElasticsearchEngine(client, index=filled_index.index).create_index()


def test_an_index_made_for_other_fields_is_refused(engines, client):
    _, es = engines
    other = ElasticsearchEngine(client, index=es.index, fields=["title", "body", "abstract"])
    with pytest.raises(ValueError, match="not made by this engine with these settings and fields"):
        other.create_index()


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"number_of_shards": 3}, "has 3 shards, not 1"),  # other statistics on each shard
        ({}, "not made by this engine"),  # our settings and mappings, made by hand: no _meta
    ],
)
def test_an_index_made_by_hand_is_refused(client, changes, message):
    engine = ElasticsearchEngine(client, index=f"test-by-hand-{os.getpid()}")
    engine.delete_index()
    settings = engine.settings | changes
    client.indices.create(index=engine.index, settings=settings, mappings=engine.mappings)
    try:
        with pytest.raises(ValueError, match=message):
            engine.create_index()
    finally:
        engine.delete_index()


def test_documents_are_not_loaded_into_an_index_made_by_hand(client):
    """With our BM25 and one shard, but Elasticsearch's standard analyzer."""
    engine = ElasticsearchEngine(client, index=f"test-by-hand-load-{os.getpid()}")
    engine.delete_index()
    bm25 = {"default": {"type": "BM25", "k1": engine.k1, "b": engine.b}}
    standard = {"properties": {"title": {"type": "text"}, "body": {"type": "text"}}}
    settings = {"number_of_shards": 1, "similarity": bm25}
    client.indices.create(index=engine.index, settings=settings, mappings=standard)
    try:
        with pytest.raises(ValueError, match="not made by this engine"):
            engine.index_documents(load_jsonl())
        assert engine.count() == 0
        mapping = client.indices.get_mapping(index=engine.index).body[engine.index]["mappings"]
        assert "_meta" not in mapping  # not marked as ours
        with pytest.raises(ValueError, match="not made by this engine"):
            engine.create_index()
    finally:
        engine.delete_index()


def test_an_index_whose_load_stopped_is_refused_until_recreated(filled_index, monkeypatch):
    monkeypatch.setattr("searchengine.es_engine.BULK_CHUNK_SIZE", 1)  # send each document

    def stopped() -> Iterator[dict[str, str]]:
        yield {"id": "new", "body": "loaded before the stop"}
        raise KeyboardInterrupt  # as if someone pressed Ctrl-C while loading

    with pytest.raises(KeyboardInterrupt):
        filled_index.index_documents(stopped())
    again = ElasticsearchEngine(filled_index.client, index=filled_index.index)
    with pytest.raises(ValueError, match="was not filled completely"):
        again.create_index()
    assert again.create_index(recreate=True) is True
    again.index_documents([{"id": "1", "body": "loaded again"}])
    reused = ElasticsearchEngine(filled_index.client, index=filled_index.index)
    assert reused.create_index() is False


@pytest.mark.parametrize("bad", BAD_LINES)
def test_reindex_with_a_document_elasticsearch_refuses_keeps_the_old_index(
    filled_index, client, tmp_path, capsys, bad
):
    data = tmp_path / "data.jsonl"
    data.write_text(f"{GOOD_LINE}\n{bad}\n", encoding="utf-8")
    name = filled_index.index
    argv = ["--engine", "es", "--index", name, "-k", "1", "--reindex", "--data", str(data), "x"]
    assert main(argv, es_client=client) == 1
    assert capsys.readouterr().err.startswith("searchengine: error: document 1: field ")
    assert filled_index.count() == 25  # the old index, with its documents
    assert ElasticsearchEngine(client, index=name).create_index() is False  # still reused


def test_a_partial_copy_is_refused_until_it_holds_every_document(filled_index, client):
    """A copy made with _reindex from our mapping carries our _meta, even when
    the copy stopped part-way."""
    name = filled_index.index
    copy = ElasticsearchEngine(client, index=f"{name}-copy")
    mappings = client.indices.get_mapping(index=name).body[name]["mappings"]
    client.indices.create(index=copy.index, settings=filled_index.settings, mappings=mappings)
    try:
        source, dest = {"index": name}, {"index": copy.index}
        client.reindex(source=source, dest=dest, max_docs=5, refresh=True)
        with pytest.raises(ValueError, match="holds 5 documents, not the 25 its last load left"):
            copy.create_index()
        client.reindex(source=source, dest=dest, refresh=True)  # the whole index, this time
        assert copy.create_index() is False
    finally:
        copy.delete_index()


def test_a_document_refused_before_anything_is_sent_leaves_the_index_as_it_was(filled_index):
    with pytest.raises(TypeError, match="must be a string"):
        filled_index.index_documents([{"id": "new", "body": "fine"}, {"id": "bad", "title": 42}])
    again = ElasticsearchEngine(filled_index.client, index=filled_index.index)
    assert again.create_index() is False  # still complete, so still reused
    assert again.count() == 25


def test_scores_equal_in_exact_arithmetic_tie_in_both_engines(scratch_index):
    # Our 64-bit sums differ in the last bit; Lucene's 32-bit scores are equal.
    docs = [{"id": "1", "body": "x x x y y y z z z z"}, {"id": "2", "body": "x x x y y y y z z z"}]
    scratch = InvertedIndex()
    scratch.add_many(docs)
    scratch_index.index_documents(docs)
    for k in (1, 2):
        ours = [hit.doc_id for hit in scratch.search("x y z", k=k)]
        theirs = [hit.doc_id for hit in scratch_index.search("x y z", k=k).hits]
        assert theirs == ours == ["1", "2"][:k]


def _near_tie_corpus(seed: int, size: int) -> list[dict[str, str]]:
    """Documents made of four query words and filler words, at random.

    So few distinct words give thousands of scores within a few 32-bit
    steps of each other: the near ties that only Lucene's own 32-bit steps
    sort as Elasticsearch does.
    """
    rng = random.Random(seed)
    words = ["alpha", "beta", "gamma", "delta"]
    filler = [f"fill{n}" for n in range(30)]
    docs = []
    for n in range(size):
        title = rng.choices(words, k=rng.randint(0, 3)) + rng.choices(filler, k=rng.randint(0, 4))
        body = rng.choices(words, k=rng.randint(0, 6)) + rng.choices(filler, k=rng.randint(0, 25))
        rng.shuffle(title)
        rng.shuffle(body)
        docs.append(
            {
                "id": f"d{n:04d}",
                "title": " ".join(title) or "fill0",
                "body": " ".join(body) or "fill1",
            }
        )
    return docs


def test_near_ties_come_in_the_same_order_with_the_same_scores(scratch_index):
    """Rounding 64-bit scores to 32 bits only at the end gave these 40
    queries the same scores to 7 digits, yet put the documents of 3 of them
    in another order than Elasticsearch: neighbouring 32-bit floats, or
    equal ones, came out the other way round."""
    docs = _near_tie_corpus(seed=6, size=1500)
    scratch = InvertedIndex()
    scratch.add_many(docs)
    scratch_index.index_documents(docs)
    queries = [
        "alpha beta",
        "gamma delta",
        "alpha beta gamma",
        "alpha beta gamma delta",
        "beta delta",
    ]
    for query in queries:
        for weights in [
            None,
            {"title": 1.7, "body": 1.3},
            {"title": 1.1, "body": 2.3},
            {"body": 1.0},
        ]:
            for mode in ("or", "and"):
                options = SearchOptions(mode=mode)
                ours = scratch.search(query, k=MAX_RESULTS, options=options, field_weights=weights)
                theirs = scratch_index.search(
                    query, k=MAX_RESULTS, options=options, field_weights=weights
                )
                compare(ours, theirs.hits)


def test_an_alias_of_the_index_can_be_used(engines, client):
    _, es = engines
    alias = f"{es.index}-alias"
    client.indices.put_alias(index=es.index, name=alias)
    try:
        engine = ElasticsearchEngine(client, index=alias)
        assert engine.create_index() is False
        assert engine.search("inverted index", k=3).hits
    finally:
        client.indices.delete_alias(index=es.index, name=alias)


def test_documents_need_an_existing_index(client):
    engine = ElasticsearchEngine(client, index=f"test-missing-{os.getpid()}")
    engine.delete_index()
    with pytest.raises(ValueError, match="does not exist"):
        engine.index_documents([{"id": "1", "body": "x"}])
    assert not client.indices.exists(index=engine.index)


def test_a_field_longer_than_the_highlight_limit_is_still_searched(scratch_index):
    """Elasticsearch highlights at most 1,000,000 characters of a field."""
    docs = [
        {"id": "1", "title": "long", "body": "search " + "lorem ipsum " * 90_000},
        {"id": "2", "title": "short", "body": "search me"},
    ]
    scratch_index.index_documents(docs)
    ours = InvertedIndex()
    ours.add_many(docs)
    result = scratch_index.search("search")
    compare(ours.search("search"), result.hits)
    assert all(hit.highlights for hit in result.hits)


def test_snippets_are_escaped_html(scratch_index):
    scratch_index.index_documents(
        [{"id": "1", "title": "XSS", "body": "a <script>alert(1)</script> search"}]
    )
    [hit] = scratch_index.search("search").hits
    [snippet] = hit.highlights["body"]
    assert "<script>" not in snippet
    assert "&lt;script&gt;" in snippet
    assert "<mark>search</mark>" in snippet


def test_duplicate_ids_are_errors_not_overwrites(scratch_index):
    scratch_index.index_documents([{"id": "1", "title": "first", "body": "x"}])
    with pytest.raises(IndexingError, match="1 of 1 documents failed"):
        scratch_index.index_documents([{"id": "1", "title": "second", "body": "x"}])
    assert scratch_index.search("first").total == 1


# ---------- ranking only, for the benchmark ----------


@pytest.mark.parametrize("query", WORDS + QUERIES)
def test_rank_returns_what_search_and_our_engine_return(engines, query):
    scratch, es = engines
    ranking = es.rank(query, k=10)
    hits = es.search(query, k=10).hits
    assert (ranking.doc_ids, ranking.scores) == ([h.doc_id for h in hits], [h.score for h in hits])
    ours = scratch.search(query, k=10)
    assert ranking.doc_ids == [hit.doc_id for hit in ours]  # the same order, ties included
    assert ranking.scores == pytest.approx([hit.score for hit in ours], rel=TOLERANCE)


def test_best_fields_scores_each_field_on_its_own(engines):
    _, es = engines
    combined = es.rank("inverted index", k=5)
    best = es.rank("inverted index", k=5, query_type="best_fields")
    assert best.doc_ids
    assert best.scores != combined.scores  # not BM25F: another formula


def test_the_benchmark_gives_both_engines_the_same_quality(client):
    systems = (SCRATCH_SYSTEMS[0], ES_SYSTEMS[0])  # BM25F with the title weighted 3, twice
    es = ElasticsearchEngine(client, index=f"test-bench-{os.getpid()}")
    report = run_benchmark(load_collection(None), systems, es=es, trials=100)
    scratch_result, es_result = report.results
    assert es_result.evaluation == scratch_result.evaluation  # query by query
    assert es_result.p_value == 1.0  # no difference at all
    assert report.environment["elasticsearch"] == GOLDEN["elasticsearch"]
    assert not client.indices.exists(index=es.index)  # deleted afterwards


def test_the_benchmark_refuses_an_index_that_already_exists(engines):
    _, es = engines
    taken = ElasticsearchEngine(es.client, index=es.index)
    with pytest.raises(ValueError, match="already exists"):
        run_benchmark(load_collection(None), ES_SYSTEMS, es=taken)
    assert es.count() == 25  # untouched


# ---------- the lighter backend: searchengine.elasticsearch ----------


def test_the_lighter_backend_gives_the_golden_scores_exactly(client):
    """tests/test_elasticsearch_backend.py runs the golden cases through
    ElasticsearchIndex too, to within a relative 1e-6 and in any order. In
    fact it gets the recorded numbers themselves, in the recorded order, and
    deletes its temporary index afterwards."""
    with ElasticsearchIndex.temporary(default_url()) as lighter:
        lighter.add_many(GOLDEN["corpus"])
        for case in GOLDEN["cases"]:
            weights, mode = case["weights"], case["mode"]
            hits = lighter.search(case["query"], mode=mode, k=MAX_RESULTS, field_weights=weights)
            assert [[hit.doc_id, hit.score] for hit in hits.hits] == case["hits"], case["query"]
    assert not client.indices.exists(index=lighter.path.removeprefix("/"))


def test_the_demo_commands_search_a_temporary_index_each_time(client, capsys, monkeypatch):
    """The README's three demo commands, as written: --es-url alone loads
    the sample data into a new index, answers from it, and deletes it. Each
    run's index is named here, so that another run on the same server, with
    temporary indices of its own, cannot change the result."""
    made: list[str] = []
    temporary = ElasticsearchIndex.temporary

    @contextmanager
    def named(url: str) -> Iterator[ElasticsearchIndex]:
        with temporary(url) as index:
            made.append(index.path.removeprefix("/"))
            yield index

    monkeypatch.setattr(ElasticsearchIndex, "temporary", staticmethod(named))
    url = default_url()
    assert main(["--es-url", url, "inverted index", "-k", "3"]) == 0
    *hits, categories = capsys.readouterr().out.splitlines()
    assert [hit[:4] for hit in hits] == ["1. [", "2. [", "3. ["]
    assert hits[0].endswith("] Inverted index  (id=1)")
    assert categories.startswith("Categories: ")
    assert main(["--es-url", url, "--autocomplete", "inverted ind"]) == 0
    assert capsys.readouterr().out == "Inverted index  (id=1)\n"
    assert main(["--es-url", url, "--category", "indexing", "index"]) == 0
    assert capsys.readouterr().out.endswith("] Inverted index  (id=1)\nCategories: indexing (1)\n")
    assert len(set(made)) == 3
    assert not any(client.indices.exists(index=name) for name in made)
