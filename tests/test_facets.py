"""search_page: the hits, how many matched, and the facet counts.

Elasticsearch gives all three in one answer (see es_dsl.build_search_body);
test_es_integration.py checks that both engines give the same ones.
"""

from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from searchengine import InvertedIndex, SearchOptions
from searchengine.index import (
    MAX_CATEGORY_LENGTH,
    MAX_FACETS,
    MAX_RESULTS,
    SearchPage,
    check_category,
)

DOCS: tuple[dict[str, str], ...] = (
    {"id": "1", "title": "Inverted index", "body": "an inverted index", "category": "indexing"},
    {"id": "2", "title": "Index sizes", "body": "an index grows", "category": "indexing"},
    {"id": "3", "title": "Ranking", "body": "ranking with an index", "category": "ranking"},
    {"id": "4", "title": "No category", "body": "an index without a category"},
    {"id": "5", "title": "Empty category", "body": "index", "category": ""},
    {"id": "6", "title": "Pasta", "body": "boil water", "category": "cooking"},
)


def index_of(docs: tuple[dict[str, Any], ...] = DOCS) -> InvertedIndex:
    index = InvertedIndex()
    index.add_many(docs)
    return index


def test_the_hits_are_those_of_search(sample_index):
    for query in ["inverted index", "search ranking", '"search engine"']:
        assert sample_index.search_page(query, k=5).hits == sample_index.search(query, k=5)


def test_total_counts_every_match_not_only_the_hits_shown():
    page = index_of().search_page("index", k=1)
    assert len(page.hits) == 1
    assert page.total == 5


def test_facets_count_the_matches_in_each_category():
    page = index_of().search_page("index")
    # The largest count first, then by name. A document without a category
    # is not counted; an empty one is, as Elasticsearch counts it.
    assert list(page.facets.items()) == [("indexing", 2), ("", 1), ("ranking", 1)]


def test_a_category_filters_the_hits_and_the_total_but_not_the_facets():
    index = index_of()
    page = index.search_page("index", category="indexing")
    assert sorted(hit.doc_id for hit in page.hits) == ["1", "2"]
    assert page.total == 2
    assert page.facets == index.search_page("index").facets  # so the user can switch


def test_a_category_that_holds_no_match():
    page = index_of().search_page("index", category="cooking")
    assert (page.hits, page.total) == ([], 0)
    assert page.facets["indexing"] == 2


def test_at_most_max_facets_categories_and_equal_counts_by_name():
    docs = tuple(
        {"id": str(i), "body": "word", "category": f"c{i:03d}"} for i in range(MAX_FACETS + 5)
    )
    facets = index_of(docs).search_page("word").facets
    assert list(facets) == [f"c{i:03d}" for i in range(MAX_FACETS)]


def test_and_mode_counts_only_documents_with_every_word():
    page = index_of().search_page("inverted index", options=SearchOptions(mode="and"))
    assert (page.total, page.facets) == (1, {"indexing": 1})


def test_nothing_matches():
    assert index_of().search_page("nothing") == SearchPage([], 0, {})
    assert InvertedIndex().search_page("index") == SearchPage([], 0, {})


@pytest.mark.parametrize("category", ["", "x" * (MAX_CATEGORY_LENGTH + 1), 3])
def test_the_category_is_checked(category):
    with pytest.raises(ValueError, match="category must be a str of 1 to"):
        index_of().search_page("index", category=category)


def test_no_category_means_no_filter():
    check_category(None)
    check_category("x" * MAX_CATEGORY_LENGTH)


def test_a_category_longer_than_the_filter_takes_is_refused_when_loaded():
    """As the Elasticsearch loader refuses it: it would be a facet no one could choose."""
    index = InvertedIndex()
    longest = "c" * MAX_CATEGORY_LENGTH
    index.add({"id": "1", "body": "index", "category": longest})
    too_long = {"id": "2", "body": "index", "category": longest + "c"}
    with pytest.raises(ValueError, match="document 2: field 'category' is longer than 256"):
        index.add(too_long)
    assert index.search_page("index", category=longest).total == 1


@pytest.mark.parametrize(
    ("k", "error"),
    [(0, ValueError), (MAX_RESULTS + 1, ValueError), (True, TypeError), (1.0, TypeError)],
)
def test_k_is_checked(k, error):
    with pytest.raises(error, match="k must be"):
        index_of().search_page("index", k=k)


DOC = st.tuples(st.sampled_from(["a b", "a", "b c", "c a", "d"]), st.sampled_from(["x", "y", None]))


@settings(max_examples=60, deadline=None)
@given(
    st.lists(DOC, min_size=1, max_size=12),
    st.sampled_from(["x", "y"]),
    st.sampled_from(["a", "b", "c", "a c", "zzz"]),
)
def test_a_category_ranks_as_if_only_its_documents_were_there_to_show(docs, category, query):
    index = InvertedIndex()
    for number, (body, doc_category) in enumerate(docs):
        doc = {"id": f"{number:02d}", "body": body}
        if doc_category is not None:
            doc["category"] = doc_category
        index.add(doc)
    everything = index.search(query, k=MAX_RESULTS)
    wanted = [hit for hit in everything if index.docs[hit.doc_id].get("category") == category]
    page = index.search_page(query, k=3, category=category)
    assert page.hits == wanted[:3]
    assert page.total == len(wanted)
    assert sum(page.facets.values()) == sum(
        "category" in index.docs[hit.doc_id] for hit in everything
    )
