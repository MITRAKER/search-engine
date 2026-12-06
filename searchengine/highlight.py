"""Snippets: the part of a document that shows why it matched, matches marked.

A results page shows each hit's title and a short piece of its text with the
query's words marked, so a reader sees at a glance why the document matched.
For the Elasticsearch engine, Elasticsearch's highlighter does that (see
``es_dsl.build_search_body``). This module does it for our engine, and turns
Elasticsearch's snippets into the same shape.

That shape is a list of ``Segment``: pieces of plain text, each one a match
or not. The web page shows each piece as text (``textContent``), never as
HTML, so no document can put markup or a script into the page, whatever it
holds.

Matches are found with the analyzer, the way the engine matches: the query
"run" marks "Running", and a stopword is never marked. A quoted phrase marks
only where the whole phrase occurs, each time as one piece, from its first
word to its last, as Elasticsearch marks it: "search engine" marks
"Search-engines" in "Search-engines search", and not the last "search".
"""

from __future__ import annotations

import html
import re
from collections import Counter
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Final

from .analyzer import MAX_TOKEN_LENGTH, Span, Token, term_spans

SNIPPET_LENGTH: Final = 160  # characters: about two lines of a results page
MAX_SNIPPET_LENGTH: Final = 10_000
# Like Elasticsearch (es_dsl.HIGHLIGHT_MAX_OFFSET), only the start of a very
# long text is searched for matches, the words that start at this offset or
# before (see _searched_spans): analyzing is the costly part.
MAX_ANALYZED_LENGTH: Final = 999_999
ELLIPSIS: Final = "…"
# Elasticsearch's snippets are HTML: escaped text, with each match in <mark> tags.
_MARK_TAG: Final = re.compile(r"(</?mark>)")


@dataclass(frozen=True, slots=True)
class Segment:
    """A piece of text, and whether it matches the query."""

    text: str
    match: bool


@dataclass(frozen=True, slots=True)
class Phrase:
    """A quoted query: its terms, and how far each one sits from the first.

    The distances count the words the analyzer removed, as the engine's
    positions do: "search the engine" is search at 0 and engin at 2.
    """

    terms: tuple[str, ...]
    offsets: tuple[int, ...]

    @classmethod
    def of(cls, tokens: Sequence[Token]) -> Phrase:
        """The phrase of a query's tokens (``InvertedIndex.parse``)."""
        first = tokens[0].position if tokens else 0
        return cls(
            tuple(token.term for token in tokens), tuple(token.position - first for token in tokens)
        )


def _check(text: object, terms: object) -> None:
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, not {type(text).__name__}")
    if isinstance(terms, Phrase):
        if len(terms.terms) != len(terms.offsets):
            raise ValueError("a phrase needs one offset per term")
        return
    if isinstance(terms, str) or not isinstance(terms, Collection):
        raise TypeError("terms must be a collection of terms, like a set, or a Phrase")


def _phrase_matches(spans: Sequence[Span], phrase: Phrase) -> list[Span]:
    """Each place the whole phrase occurs, as one span from its first word to its last.

    The phrase occurs at position p when each of its terms sits at p plus
    its offset, as the engine matches it. Overlapping occurrences, such as
    "search search" twice in "search search search", become one span, as
    Elasticsearch marks them.
    """
    at = {(span.position, span.term): span for span in spans}
    found: list[Span] = []
    for span in spans:
        if span.term != phrase.terms[0]:
            continue
        try:
            end = max(
                at[span.position + offset, term].end
                for term, offset in zip(phrase.terms, phrase.offsets, strict=True)
            )
        except KeyError:  # a word of the phrase is not where it should be
            continue
        if found and span.start < found[-1].end:  # overlaps the one before: merge them
            last = found.pop()
            found.append(Span(last.term, last.start, max(last.end, end), last.position))
        else:
            found.append(Span(" ".join(phrase.terms), span.start, end, span.position))
    return found


def _utf16_length(text: str) -> int:
    """How many UTF-16 code units Java counts in the text: two for an emoji.

    "surrogatepass" counts a lone surrogate as one unit, as Java does,
    where UTF-16 would refuse it.
    """
    if text.isascii():
        return len(text)
    return len(text.encode("utf-16-le", "surrogatepass")) // 2


def _searched_spans(text: str) -> list[Span]:
    """The searchable words of the text, as far as Elasticsearch's highlighter reads it.

    Lucene keeps each word that starts at offset MAX_ANALYZED_LENGTH or
    before, whole, and drops the rest. Its offsets count UTF-16 code units,
    as Java does, so an emoji counts twice.
    """
    # A word that is kept has at most MAX_TOKEN_LENGTH characters, so this
    # much of the text holds it whole, and the character after it.
    spans = term_spans(text[: MAX_ANALYZED_LENGTH + MAX_TOKEN_LENGTH + 1])
    kept: list[Span] = []
    offset, position = 0, 0  # text[position] starts at UTF-16 offset ``offset``
    for span in spans:
        offset += _utf16_length(text[position : span.start])
        position = span.start
        if offset > MAX_ANALYZED_LENGTH:
            break
        kept.append(span)
    return kept


def _matches(text: str, terms: Collection[str] | Phrase) -> list[Span]:
    """Where the text (its start, if it is very long) matches the query's terms or phrase."""
    if isinstance(terms, Phrase):
        if not terms.terms:
            return []
        return _phrase_matches(_searched_spans(text), terms)
    if not terms:
        return []
    return [span for span in _searched_spans(text) if span.term in terms]


def _segments(text: str, start: int, end: int, matches: Sequence[Span]) -> list[Segment]:
    """``text[start:end]`` cut into segments. Every match must lie inside it."""
    segments: list[Segment] = []
    position = start
    for span in matches:
        if span.start > position:
            segments.append(Segment(text[position : span.start], False))
        segments.append(Segment(text[span.start : span.end], True))
        position = span.end
    if end > position:
        segments.append(Segment(text[position:end], False))
    return segments


def mark(text: str, terms: Collection[str] | Phrase) -> list[Segment]:
    """The whole text, with each word whose term is in ``terms`` marked (for titles).

    With a ``Phrase``, each place the whole phrase occurs is marked instead.
    """
    _check(text, terms)
    return _segments(text, 0, len(text), _matches(text, terms))


def _best_window(matches: Sequence[Span], length: int) -> int:
    """Which match starts the window of ``length`` characters with the most matches.

    The window that holds the most different terms wins, then the one that
    holds the most matches, then the first. Two indexes slide over the
    matches once, so this takes time in proportion to their number.
    """
    best, best_score = 0, (0, 0)
    inside: Counter[str] = Counter()  # the terms of matches[first:after]
    after = 0
    for first, span in enumerate(matches):
        after = max(after, first)
        limit = span.start + length
        while after < len(matches) and (after == first or matches[after].end <= limit):
            inside[matches[after].term] += 1
            after += 1
        score = (len(inside), after - first)
        if score > best_score:
            best, best_score = first, score
        inside[span.term] -= 1
        if not inside[span.term]:
            del inside[span.term]
    return best


def _space_before(text: str, low: int, high: int) -> int:
    """The last whitespace in ``text[low:high]``, or -1."""
    for position in range(high - 1, low - 1, -1):
        if text[position].isspace():
            return position
    return -1


def _space_after(text: str, low: int, high: int) -> int:
    """The first whitespace in ``text[low:high]``, or -1."""
    for position in range(low, high):
        if text[position].isspace():
            return position
    return -1


def _window(text: str, first: int, length: int) -> tuple[int, int]:
    """Where a snippet of about ``length`` characters around ``first`` starts and ends.

    It starts up to a quarter of its length before ``first``, for context.
    Near the end of the text it starts earlier, so that it still holds about
    ``length`` characters, but never after ``first``. Both ends fall between
    words when they can.
    """
    low = min(first - length // 4, len(text) - length)
    start = 0
    if low > 0:
        space = _space_after(text, low, first)
        start = space + 1 if space >= 0 else first
    end = start + length
    if end >= len(text):
        return start, len(text)
    space = _space_before(text, start + length // 2, end + 1)
    return start, (space if space >= 0 else end)


def snippet(
    text: str, terms: Collection[str] | Phrase, length: int = SNIPPET_LENGTH
) -> list[Segment]:
    """About ``length`` characters of the text, where the query's words are thickest.

    The snippet starts a little before its first match, for context, or
    earlier near the end of the text, so that it is not cut short there.
    It is cut between words where it can be, and an ellipsis shows where
    text was left out. A text without a match gives its opening, like
    Elasticsearch's ``no_match_size``.

    The first match is shown whole, as Elasticsearch shows a long phrase
    or word: a match longer than the snippet ends it, and makes it longer
    than ``length``, up to MAX_SNIPPET_LENGTH characters, where the match
    is cut, maybe inside a word. A run of overlapping phrases is one match
    here; Elasticsearch shows only the part inside its passage, which can
    cut it at either end. Any other match is marked only if the snippet
    holds all of it: a phrase that the snippet's end cuts is not marked,
    where Elasticsearch marks it up to the end of its passage.
    """
    _check(text, terms)
    if isinstance(length, bool) or not isinstance(length, int):
        raise TypeError("length must be an int")
    if not 1 <= length <= MAX_SNIPPET_LENGTH:
        raise ValueError(f"length must be between 1 and {MAX_SNIPPET_LENGTH}")
    if len(text) <= length:
        return mark(text, terms)
    matches = _matches(text, terms)
    best = _best_window(matches, length - length // 4) if matches else 0
    start, end = _window(text, matches[best].start if matches else 0, length)
    if matches and matches[best].end > end:
        # Lucene's passage holds the match it starts with, however long, so
        # the snippet does too, though a run of overlapping phrases is one
        # match here and only its first phrase in Lucene. Such a run can be
        # as long as the text, so the match is cut MAX_SNIPPET_LENGTH
        # characters after the snippet's start.
        held = matches[best]
        end = min(held.end, start + MAX_SNIPPET_LENGTH)
        matches = [*matches[:best], Span(held.term, held.start, end, held.position)]
    inside = [span for span in matches if start <= span.start and span.end <= end]
    segments = _segments(text, start, end, inside)
    if start > 0:
        segments.insert(0, Segment(ELLIPSIS, False))
    if end < len(text):
        segments.append(Segment(ELLIPSIS, False))
    return segments


def from_marked_html(fragment: str) -> list[Segment]:
    """One of Elasticsearch's snippets, as segments of plain text.

    Elasticsearch escapes the document's text (the "html" encoder), so a "<"
    in the text arrives as "&lt;", and the only tags are our <mark> tags.
    """
    if not isinstance(fragment, str):
        raise TypeError(f"fragment must be a str, not {type(fragment).__name__}")
    segments: list[Segment] = []
    inside = False
    for part in _MARK_TAG.split(fragment):
        if part in ("<mark>", "</mark>"):
            inside = part == "<mark>"
        elif part:
            segments.append(Segment(html.unescape(part), inside))
    return segments


def plain(segments: Sequence[Segment]) -> str:
    """The text of the segments, without the marks."""
    return "".join(segment.text for segment in segments)
