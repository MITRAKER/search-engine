"""Snippets and marked matches, for the results page."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from searchengine.analyzer import analyze, analyze_tokens, term_spans
from searchengine.es_dsl import HIGHLIGHT_MAX_OFFSET, build_search_body
from searchengine.highlight import (
    ELLIPSIS,
    MAX_ANALYZED_LENGTH,
    MAX_SNIPPET_LENGTH,
    SNIPPET_LENGTH,
    Phrase,
    Segment,
    from_marked_html,
    mark,
    plain,
    snippet,
)


def terms(query: str) -> frozenset[str]:
    return frozenset(analyze(query))


def phrase(query: str) -> Phrase:
    return Phrase.of(analyze_tokens(query))


def matches(segments: list[Segment]) -> list[str]:
    return [segment.text for segment in segments if segment.match]


# ---------- term_spans, the analyzer step snippets build on ----------


@given(st.text(max_size=200))
def test_spans_hold_the_same_terms_and_positions_as_analyze(text):
    spans = [(span.term, span.position) for span in term_spans(text)]
    assert spans == [(token.term, token.position) for token in analyze_tokens(text)]


@given(st.text(max_size=200))
def test_each_span_points_at_its_word(text):
    for span in term_spans(text):
        assert analyze(text[span.start : span.end]) == [span.term]


def test_spans_skip_stopwords_and_keep_offsets():
    spans = term_spans("The Running dogs")
    assert [(span.term, span.start, span.end, span.position) for span in spans] == [
        ("run", 4, 11, 1),  # "The" is position 0, removed
        ("dog", 12, 16, 2),
    ]


def test_spans_check_their_text():
    with pytest.raises(TypeError, match="text must be a str"):
        term_spans(b"bytes")  # type: ignore[arg-type]


# ---------- mark: a whole text ----------


def test_mark_marks_words_the_engine_matched():
    segments = mark("Running an Inverted Index", terms("run index"))
    assert segments == [
        Segment("Running", True),
        Segment(" an Inverted ", False),
        Segment("Index", True),
    ]


def test_mark_never_marks_a_stopword():
    assert matches(mark("the index of the web", terms("the index of"))) == ["index"]


def test_mark_without_terms_or_text():
    assert mark("plain text", frozenset()) == [Segment("plain text", False)]
    assert mark("", terms("index")) == []


@given(st.text(max_size=200), st.text(max_size=30))
def test_mark_keeps_every_character(text, query):
    assert plain(mark(text, terms(query))) == text


def test_mark_checks_its_arguments():
    with pytest.raises(TypeError, match="text must be a str"):
        mark(None, set())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="collection of terms"):
        mark("text", "index")  # a str is a collection of letters, not of terms


# ---------- a quoted phrase: marked where it occurs, as one piece ----------
# Each expectation is what Elasticsearch's highlighter marks in the same
# text (test_web_integration.py checks them against a live one).


def marked(segments: list[Segment]) -> list[str]:
    return [segment.text for segment in segments if segment.match]


def test_a_phrase_is_marked_only_where_it_occurs():
    text = "Search engines and the search the engine pattern. Engine search."
    assert mark(text, phrase("search engine")) == [
        Segment("Search engines", True),
        Segment(" and the search the engine pattern. Engine search.", False),
    ]


def test_a_phrase_is_one_mark_across_punctuation():
    text = "searching, engines! Search-engine. search\nengine"
    assert marked(mark(text, phrase("search engine"))) == [
        "searching, engines",
        "Search-engine",
        "search\nengine",
    ]


def test_a_removed_word_inside_a_phrase_is_part_of_its_mark():
    """ "search the engine" is search, then engin two words on: "the" can be any word."""
    assert marked(mark("search search engine", phrase("search the engine"))) == [
        "search search engine"
    ]
    assert marked(mark("Search the engine", phrase("search engine"))) == []


def test_phrases_side_by_side_stay_apart_and_overlapping_ones_merge():
    assert marked(mark("search engine search engine", phrase("search engine"))) == [
        "search engine",
        "search engine",
    ]
    assert marked(mark("search search search", phrase("search search"))) == ["search search search"]


def test_a_one_word_phrase_marks_each_occurrence():
    assert marked(mark("Index the index", phrase("index"))) == ["Index", "index"]


def test_a_phrase_of_stopwords_marks_nothing():
    assert mark("The end of it", phrase("the of")) == [Segment("The end of it", False)]


def test_a_phrase_needs_an_offset_for_each_term():
    with pytest.raises(ValueError, match="one offset per term"):
        mark("text", Phrase(("a", "b"), (0,)))


# ---------- snippet: a short piece of a long text ----------

FILLER = "Lorem ipsum dolor sit amet, consectetur adipiscing elit. "
LONG = (
    FILLER * 4
    + "An inverted index maps each term to the documents that contain it. "
    + FILLER * 4
    + "The word index alone, far from the others. "
    + FILLER * 2
)


def test_a_short_text_is_shown_whole():
    text = "An inverted index."
    assert snippet(text, terms("index")) == mark(text, terms("index"))


def test_snippet_shows_where_the_query_words_are_thickest():
    segments = snippet(LONG, terms("inverted index"))
    assert matches(segments) == ["inverted", "index"]
    assert segments[0] == Segment(ELLIPSIS, False)  # it starts after the text's start
    assert segments[-1] == Segment(ELLIPSIS, False)  # and ends before its end
    assert len(plain(segments)) <= SNIPPET_LENGTH + 2


def test_a_snippet_shows_where_the_phrase_is():
    text = FILLER * 4 + "Inverted, then index. An inverted index here. " + FILLER * 4
    segments = snippet(text, phrase("inverted index"))
    assert marked(segments) == ["inverted index"]


def test_snippet_prefers_more_different_words_to_more_matches():
    text = "index " * 40 + FILLER * 3 + "inverted index" + " " + FILLER * 3
    assert set(matches(snippet(text, terms("inverted index"), 60))) == {"inverted", "index"}


def test_snippet_gives_some_context_before_the_first_match():
    segments = snippet(LONG, terms("inverted index"))
    text = plain(segments[1:])
    assert not text.startswith("inverted")  # a few words come before it
    assert text.index("inverted") <= SNIPPET_LENGTH // 4


def test_snippet_cuts_between_words():
    segments = snippet(LONG, terms("inverted"))
    inner = plain(segments[1:-1])
    position = LONG.index(inner)
    assert LONG[position - 1].isspace()
    assert LONG[position + len(inner)].isspace()


def test_a_match_near_the_end_ends_the_snippet_with_the_text():
    text = FILLER * 8 + "The inverted index ends here."
    segments = snippet(text, terms("inverted index"))
    assert segments[0] == Segment(ELLIPSIS, False)
    assert segments[-1] != Segment(ELLIPSIS, False)  # nothing after it is left out
    assert text.endswith(plain(segments[1:]))
    assert matches(segments) == ["inverted", "index"]


def test_a_match_near_the_end_still_gets_a_full_snippet():
    """There the window starts earlier, so that it still fills the snippet."""
    text = FILLER * 8 + "The inverted index ends here."
    segments = snippet(text, terms("inverted index"))
    assert matches(segments) == ["inverted", "index"]
    assert SNIPPET_LENGTH - 20 <= len(plain(segments[1:])) <= SNIPPET_LENGTH


def test_without_a_match_the_snippet_is_the_opening():
    segments = snippet(LONG, terms("nothing here"))
    assert segments[0].text.startswith("Lorem ipsum")
    assert segments[-1] == Segment(ELLIPSIS, False)
    assert not matches(segments)


def test_a_word_longer_than_the_snippet_is_cut():
    segments = snippet("x" * 400, terms("y"), 50)
    assert segments == [Segment("x" * 50, False), Segment(ELLIPSIS, False)]


def test_a_match_far_into_a_text_without_spaces_starts_the_snippet():
    text = "a" * 300 + ",index," + "b" * 300
    segments = snippet(text, terms("index"), 40)
    assert segments[:2] == [Segment(ELLIPSIS, False), Segment("index", True)]


LONG_SENTENCE = (
    "Inverted indexes map every term to the documents that contain it, and ranking"
    " functions such as BM25 combine term frequency with inverse document frequency"
)


@pytest.mark.parametrize(
    ("text", "query", "match"),
    [
        (
            "An introduction to search engines. " + LONG_SENTENCE + ". It ends here.",
            phrase(LONG_SENTENCE),
            LONG_SENTENCE,
        ),
        ("Before the word " + "x" * 200 + " come a few more words", terms("x" * 200), "x" * 200),
    ],
    ids=["a long phrase", "a long word"],
)
def test_a_match_longer_than_the_snippet_is_marked_whole(text, query, match):
    """As Elasticsearch marks it: Lucene's passage holds the match it starts with."""
    segments = snippet(text, query)
    assert marked(segments) == [match]
    assert segments[-2:] == [Segment(match, True), Segment(ELLIPSIS, False)]  # it ends the snippet


def test_a_run_of_overlapping_phrases_longer_than_the_snippet_is_marked_whole():
    """Here the run is one match. Elasticsearch's passage holds only the first
    phrase of it, and its mark stops where the passage ends."""
    segments = snippet("search " * 40 + "end", phrase("search search"))
    assert segments[-2:] == [Segment("search " * 39 + "search", True), Segment(ELLIPSIS, False)]


def test_a_match_longer_than_the_longest_snippet_is_cut():
    """A run of overlapping phrases can be as long as the text."""
    text = "search " * 2_000
    segments = snippet(text, phrase("search search"))
    assert segments == [Segment(text[:MAX_SNIPPET_LENGTH], True), Segment(ELLIPSIS, False)]


def test_only_the_start_of_a_very_long_text_is_searched():
    """Like Elasticsearch's highlighter: analysis is the costly part."""
    text = "a " * (MAX_ANALYZED_LENGTH // 2 + 1) + "index"  # it starts at offset 1,000,000
    assert not matches(snippet(text, terms("index")))
    assert MAX_ANALYZED_LENGTH == HIGHLIGHT_MAX_OFFSET


def test_a_word_that_starts_by_the_limit_is_marked_whole():
    """As Elasticsearch marks it: it keeps each word that starts at offset
    MAX_ANALYZED_LENGTH or before, though the word ends after it."""
    text = "a " * (MAX_ANALYZED_LENGTH // 2) + "index"  # it starts at offset 999,998
    assert matches(snippet(text, terms("index"))) == ["index"]
    text = "a " * (MAX_ANALYZED_LENGTH // 2) + " index"  # 999,999: the last offset searched
    assert matches(snippet(text, terms("index"))) == ["index"]


def test_the_limit_counts_utf16_code_units():
    """Like Java's offsets: an emoji counts twice, and a lone surrogate once."""
    assert not matches(snippet("\U0001f600 " * 400_000 + "index tail", terms("index")))
    emoji = "\U0001f600" * (MAX_ANALYZED_LENGTH // 2)  # 999,998 code units
    assert matches(snippet(emoji + " index", terms("index"))) == ["index"]  # at 999,999
    assert not matches(snippet(emoji + "  index", terms("index")))  # at 1,000,000
    surrogates = "\ud800" * (MAX_ANALYZED_LENGTH - 1)
    assert matches(snippet(surrogates + " index", terms("index"))) == ["index"]  # at 999,999


@given(st.text(max_size=300), st.text(max_size=20), st.integers(1, 120))
def test_snippet_is_a_piece_of_the_text(text, query, length):
    segments = snippet(text, terms(query), length)
    inner = [segment for segment in segments if segment.text != ELLIPSIS or segment.match]
    assert plain(inner) in text
    # A snippet is longer only to end with a match longer than the window.
    assert len(plain(inner)) <= length or inner[-1].match
    for word in matches(segments):
        assert set(analyze(word)) <= terms(query)


@pytest.mark.parametrize("length", [0, MAX_SNIPPET_LENGTH + 1])
def test_snippet_length_is_bounded(length):
    with pytest.raises(ValueError, match="length must be between 1 and"):
        snippet("text", set(), length)


@pytest.mark.parametrize("length", [True, 1.5, "10"])
def test_snippet_length_must_be_an_int(length):
    with pytest.raises(TypeError, match="length must be an int"):
        snippet("text", set(), length)


def test_elasticsearch_snippets_are_as_long_as_ours():
    body = build_search_body({"match_all": {}}, 10, ["title", "body"], None)
    fields = body["highlight"]["fields"]
    assert fields["title"] == {"number_of_fragments": 0}  # the whole title
    assert fields["body"]["fragment_size"] == SNIPPET_LENGTH
    assert fields["body"]["no_match_size"] == SNIPPET_LENGTH  # the opening, without a match
    assert fields["body"]["number_of_fragments"] == 1
    assert fields["body"]["order"] == "score"  # the best passage, not the first


# ---------- Elasticsearch's snippets ----------


def test_marked_html_becomes_segments():
    segments = from_marked_html("An <mark>inverted</mark> &lt;index&gt; <mark>x</mark>")
    assert segments == [
        Segment("An ", False),
        Segment("inverted", True),
        Segment(" <index> ", False),
        Segment("x", True),
    ]


def test_an_escaped_mark_tag_in_a_document_stays_text():
    segments = from_marked_html("&lt;mark&gt;not a match&lt;/mark&gt;")
    assert segments == [Segment("<mark>not a match</mark>", False)]


def test_marked_html_checks_its_argument():
    with pytest.raises(TypeError, match="fragment must be a str"):
        from_marked_html(["<mark>x</mark>"])  # type: ignore[arg-type]
