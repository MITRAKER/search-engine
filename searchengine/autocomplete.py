"""Autocomplete: titles that match what the user has typed so far.

Elasticsearch completes titles with a ``search_as_you_type`` field (see
``es_dsl.autocomplete_query``): every word typed so far must be in the title,
and the last one may be only the start of a word, because the user is still
typing it. ``TitleCompleter`` does the same for our engine with two
structures, built once:

* a small inverted index of title words: word -> the documents whose title
  holds it, and
* the same words in sorted order. All the words that start with "inv" sit
  next to each other there, so a binary search finds the first one, and the
  others follow it.

Words are lowercased, as the analyzer lowercases them, but neither stemmed
nor dropped as stopwords, like the "plain" analyzer of Elasticsearch's
autocomplete field: someone typing "the inv" means those words as written.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Mapping
from typing import Final

from .analyzer import MAX_TOKEN_LENGTH, java_length, tokenize

MAX_PREFIX_LENGTH: Final = 256  # characters, as for Elasticsearch (es_dsl)
MAX_COMPLETIONS: Final = 20  # as for Elasticsearch (es_dsl.MAX_AUTOCOMPLETE)


def _words(text: str) -> list[str]:
    """Lowercase words, without the ones Elasticsearch's length filter drops."""
    return [word for word in tokenize(text) if java_length(word) <= MAX_TOKEN_LENGTH]


class TitleCompleter:
    """Complete what a user types into the titles of the documents."""

    def __init__(self, titles: Mapping[str, str]) -> None:
        """``titles`` maps each document id to its title."""
        if not isinstance(titles, Mapping):
            raise TypeError("titles must map document ids to titles")
        self._titles: dict[str, str] = {}
        self._docs: dict[str, set[str]] = {}  # word -> ids of the titles that hold it
        for doc_id, title in titles.items():
            if not isinstance(doc_id, str) or not isinstance(title, str):
                raise TypeError("document ids and titles must be strings")
            self._titles[doc_id] = title
            for word in _words(title):
                self._docs.setdefault(word, set()).add(doc_id)
        self._words = sorted(self._docs)

    def __len__(self) -> int:
        """How many distinct words the titles hold."""
        return len(self._words)

    def _starting_with(self, prefix: str) -> set[str]:
        """The documents whose title has a word that starts with ``prefix``."""
        found: set[str] = set()
        for position in range(bisect_left(self._words, prefix), len(self._words)):
            word = self._words[position]
            if not word.startswith(prefix):
                break
            found |= self._docs[word]
        return found

    def complete(self, prefix: str, *, k: int = 5) -> list[str]:
        """Up to ``k`` titles that hold every word typed, the last maybe in part.

        Shorter titles come first, then in alphabetical order, so the result
        does not depend on the order the documents came in. A title that
        several documents share is given once. Elasticsearch finds the same
        titles but keeps its first ``k`` hits by score, and a one-word prefix
        scores every title alike, so they come in index order; it also gives
        a shared title once, after that cut. So the two engines give the
        same titles only when no more than ``k`` documents match, and maybe
        in another order (LEARNING.md, 6.3).
        """
        if not isinstance(prefix, str):
            raise TypeError("prefix must be a str")
        if len(prefix) > MAX_PREFIX_LENGTH:
            raise ValueError(f"prefix is longer than {MAX_PREFIX_LENGTH} characters")
        if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= MAX_COMPLETIONS:
            raise ValueError(f"k must be an int between 1 and {MAX_COMPLETIONS}")
        words = _words(prefix)
        if not words:
            return []
        found = self._starting_with(words[-1])
        for word in words[:-1]:
            found &= self._docs.get(word, set())
        titles = {self._titles[doc_id] for doc_id in found}
        return sorted(titles, key=lambda title: (len(title), title))[:k]
