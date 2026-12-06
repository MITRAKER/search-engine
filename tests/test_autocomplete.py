"""Autocomplete for our engine: titles that match what is typed so far."""

import pytest

from searchengine.analyzer import MAX_TOKEN_LENGTH
from searchengine.autocomplete import MAX_COMPLETIONS, MAX_PREFIX_LENGTH, TitleCompleter
from searchengine.es_dsl import MAX_AUTOCOMPLETE
from searchengine.es_dsl import MAX_PREFIX_LENGTH as ES_MAX_PREFIX_LENGTH

TITLES = {
    "1": "Inverted index",
    "2": "Inverted indexes and posting lists",
    "3": "The index of everything",
    "4": "Phrase queries",
    "5": "Inverted index",  # the same title twice
    "6": "",
}


@pytest.fixture
def completer() -> TitleCompleter:
    return TitleCompleter(TITLES)


def test_the_last_word_may_be_unfinished(completer):
    assert completer.complete("inv") == ["Inverted index", "Inverted indexes and posting lists"]


def test_every_earlier_word_must_be_whole(completer):
    assert completer.complete("inverted ind") == [
        "Inverted index",
        "Inverted indexes and posting lists",
    ]
    assert completer.complete("invert ind") == []  # "invert" is not a word of any title


def test_words_are_not_stemmed_and_stopwords_count(completer):
    assert completer.complete("the ind") == ["The index of everything"]
    assert completer.complete("indexes") == ["Inverted indexes and posting lists"]


def test_a_prefix_of_the_last_word_in_order(completer):
    """The words are kept sorted; "the" is the last of them."""
    assert completer.complete("th") == ["The index of everything"]
    assert completer.complete("zz") == []  # after the last word


def test_case_does_not_matter(completer):
    assert completer.complete("PHRASE QU") == ["Phrase queries"]


def test_shorter_titles_come_first_and_each_title_once(completer):
    assert completer.complete("index") == [
        "Inverted index",
        "The index of everything",
        "Inverted indexes and posting lists",
    ]


def test_at_most_k_titles(completer):
    assert completer.complete("i", k=1) == ["Inverted index"]


def test_nothing_typed_completes_to_nothing(completer):
    assert completer.complete("") == []
    assert completer.complete("  ,; ") == []


def test_words_longer_than_the_analyzer_keeps_are_left_out():
    word = "x" * (MAX_TOKEN_LENGTH + 1)
    completer = TitleCompleter({"1": f"short {word}"})
    assert len(completer) == 1  # only "short"
    assert completer.complete(word) == []


def test_the_limits_are_the_same_as_on_elasticsearch():
    assert MAX_PREFIX_LENGTH == ES_MAX_PREFIX_LENGTH
    assert MAX_COMPLETIONS == MAX_AUTOCOMPLETE


def test_the_prefix_is_checked(completer):
    with pytest.raises(TypeError, match="prefix must be a str"):
        completer.complete(None)
    with pytest.raises(ValueError, match="prefix is longer than"):
        completer.complete("x" * (MAX_PREFIX_LENGTH + 1))


@pytest.mark.parametrize("k", [0, MAX_COMPLETIONS + 1, True, 2.0])
def test_k_is_checked(completer, k):
    with pytest.raises(ValueError, match="k must be an int between 1 and"):
        completer.complete("inv", k=k)


def test_titles_are_checked():
    with pytest.raises(TypeError, match="titles must map"):
        TitleCompleter([("1", "title")])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="ids and titles must be strings"):
        TitleCompleter({"1": None})  # type: ignore[dict-item]
