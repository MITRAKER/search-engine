"""An inverted index with BM25F and TF-IDF ranking, built from scratch.

An inverted index maps each term to the documents that contain it, and where
(this is the sample data's):

    postings["invert"] = {"1": {"title": [0], "body": [1, 18]},
                          "15": {"body": [18]}}
              term        doc id   field     positions in that field

Searching means: look up each query term, collect its documents and score
them. We never scan every document, which is what keeps search fast.

Fields are weighted at query time (title counts 3x by default). Scoring
treats the weighted fields as one "virtual" field. This is BM25F, computed
with the same statistics as Lucene's ``CombinedFieldQuery``, which is what
Elasticsearch's ``combined_fields`` query runs, so both give the same scores.
"""

from __future__ import annotations

import dataclasses
import heapq
import itertools
import json
import re
from array import array
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Literal, TypeAlias

from .analyzer import (
    MAX_TEXT_LENGTH,
    MAX_TOKEN_LENGTH,
    Token,
    analyze_tokens,
    is_searchable,
    tokenize,
)
from .porter import porter_stem
from .scoring import (
    DEFAULT_B,
    DEFAULT_K1,
    MAX_FIELD_WEIGHT,
    MIN_FIELD_WEIGHT,
    _bm25_tf,
    _float32,
    _lucene_bm25,
    _lucene_freqs,
    _lucene_idf,
    _lucene_norm_inverses,
    _lucene_weight,
    _lucene_weighted_lengths,
    _tfidf_tf,
    bm25_idf,
    check_bm25_params,
    lucene_weighted_total,
    tfidf_idf,
)
from .spelling import SpellingIndex

Ranker: TypeAlias = Literal["bm25", "tfidf"]
Mode: TypeAlias = Literal["or", "and"]

DEFAULT_FIELDS: Final = ("title", "body")
DEFAULT_FIELD_WEIGHTS: Final[Mapping[str, float]] = MappingProxyType({"title": 3.0, "body": 1.0})
MAX_FIELDS: Final = 32
MAX_RESULTS: Final = 1000
MAX_QUERY_TERMS: Final = 64
# Room for a quoted phrase of MAX_QUERY_TERMS words of the longest kind: the
# words, a space between each two, and the two quotes. Checked before any
# analysis, so a huge query costs nothing before it is rejected.
MAX_QUERY_LENGTH: Final = MAX_QUERY_TERMS * MAX_TOKEN_LENGTH + (MAX_QUERY_TERMS - 1) + 2
# An index file is read whole, so its size is capped. Parsed, it takes about
# twelve times this much memory.
MAX_INDEX_BYTES: Final = 500_000_000
# An index file is read this many bytes at a time, so reading a file takes
# memory for its real size and one chunk, never for the largest file allowed.
_READ_CHUNK_BYTES: Final = 2**20
MAX_DOC_ID_LENGTH: Final = 512  # Elasticsearch's limit for _id, in bytes
# A lone surrogate: JSON can hold one ("\ud800"), but UTF-8 cannot encode it.
_LONE_SURROGATE: Final = re.compile(r"[\ud800-\udfff]")
FORMAT_VERSION: Final = 2
# Facets: matching documents counted by the value of one stored field, as
# Elasticsearch's "terms" aggregation counts them (see ``search_page``).
FACET_FIELD: Final = "category"
MAX_FACETS: Final = 50
MAX_CATEGORY_LENGTH: Final = 256  # characters

# term -> doc id -> field -> positions
Postings: TypeAlias = dict[str, dict[str, dict[str, list[int]]]]


@dataclass(frozen=True, slots=True)
class Hit:
    """One search result."""

    doc_id: str
    score: float
    title: str


@dataclass(frozen=True, slots=True)
class ParsedQuery:
    """A query after analysis. ``phrase`` is True for "quoted" queries."""

    tokens: tuple[Token, ...]
    phrase: bool


@dataclass(frozen=True, slots=True)
class SearchPage:
    """What a search page shows: the best hits, how many matched, and facets.

    ``facets`` maps each category to its number of matching documents.
    ``parsed`` is the query as it was searched, fuzzy corrections included,
    so the caller can mark its words without parsing it again: the fuzzy
    corrections are the costly part of a search. Pages are compared by what
    they show, so ``parsed`` is left out of the comparison.
    """

    hits: list[Hit]
    total: int
    facets: dict[str, int]
    parsed: ParsedQuery = dataclasses.field(default=ParsedQuery((), phrase=False), compare=False)


@dataclass(frozen=True, slots=True)
class Clause:
    """One scoring unit: a single term, or a whole phrase.

    ``tfs`` maps each matching document to its field-weighted frequency, and
    ``dfs`` holds the document frequency of each term. When the scores
    follow Lucene's steps (see ``SearchOptions``), each frequency is a 32-bit
    float, summed the way Lucene sums it (``scoring._lucene_freqs``).
    ``boost`` is how many times the query holds the term: like Lucene, we
    score a repeated term once, boosted ("index index index" is index^3).
    """

    terms: tuple[str, ...]
    tfs: dict[str, float]
    dfs: tuple[int, ...]
    boost: int = 1


@dataclass(frozen=True, slots=True)
class ClauseScore:
    """How one clause contributed to a document's score (see ``explain``).

    ``boost`` is how many times the query holds the clause's term: the score
    counts it that many times (see ``Clause``).
    """

    terms: tuple[str, ...]
    idf: float
    tf: float
    score: float
    boost: int = 1


@dataclass(frozen=True, slots=True)
class SearchOptions:
    """Knobs for one search. The defaults match Elasticsearch's.

    With ranker "bm25" and ``lucene_norms`` (the defaults), a score is
    computed the way Lucene computes it: with document lengths rounded the
    way Lucene stores them (see ``scoring.lucene_length``), and in 32-bit
    floats, rounded after every step. So it equals Elasticsearch's, bit for
    bit. Turn ``lucene_norms`` off to use the exact lengths. Then, as with
    TF-IDF, scores are computed in 64-bit floats and only rounded to 32 bits
    at the end: they do not try to match Lucene's.
    """

    ranker: Ranker = "bm25"
    mode: Mode = "or"
    fuzzy: bool = False
    k1: float = DEFAULT_K1
    b: float = DEFAULT_B
    lucene_norms: bool = True


# ---------- checks shared with the Elasticsearch engine ----------


def normalize_doc_id(value: object) -> str:
    """Check a document id and return it as a str (an int is allowed too)."""
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise TypeError(f"document id must be a str or int, not {type(value).__name__}")
    doc_id = str(value)
    if not doc_id or len(doc_id.encode()) > MAX_DOC_ID_LENGTH:
        raise ValueError(f"document id must be 1 to {MAX_DOC_ID_LENGTH} bytes")
    return doc_id


def normalize_document(doc: Mapping[str, Any]) -> dict[str, str]:
    """Check a document and return the copy of it that gets stored.

    The id may be a str or an int and is stored as a str. Every other value
    must be a string. No name or value may hold a lone surrogate: JSON can
    hold one, as the escape "\\ud800", but UTF-8 cannot encode it, so no
    answer that holds it could be sent, and Elasticsearch could not take it.
    A category may be MAX_CATEGORY_LENGTH characters at most, the longest
    the category filter takes: a longer one would be a facet that no one
    could choose.
    """
    if not isinstance(doc, Mapping):
        raise TypeError(f"a document must be a mapping, not {type(doc).__name__}")
    doc_id = normalize_doc_id(doc.get("id"))
    stored = {"id": doc_id}
    for name, value in doc.items():
        if name == "id":
            continue
        if not isinstance(name, str) or not isinstance(value, str):
            raise TypeError(f"document {doc_id}: field {name!r} must be a string")
        if _LONE_SURROGATE.search(name) or _LONE_SURROGATE.search(value):
            raise ValueError(
                f"document {doc_id}: field {name!r} holds a lone surrogate, "
                "which UTF-8 cannot encode"
            )
        stored[name] = value
    if len(stored.get(FACET_FIELD, "")) > MAX_CATEGORY_LENGTH:
        raise ValueError(
            f"document {doc_id}: field {FACET_FIELD!r} is longer than "
            f"{MAX_CATEGORY_LENGTH} characters"
        )
    return stored


_FIELD_WEIGHTS_RULE: Final = (
    f"field weights must be numbers from {MIN_FIELD_WEIGHT:g} to {MAX_FIELD_WEIGHT:g},"
    " for at least one field"
)


def resolve_field_weights(
    fields: Sequence[str], field_weights: Mapping[str, float] | None
) -> dict[str, float]:
    """Check field names and weights, and return the weights in field order.

    ``fields`` must be 1 to ``MAX_FIELDS`` distinct names, as for an index.
    Only fields that get a weight are searched. ``None`` means the defaults:
    ``DEFAULT_FIELD_WEIGHTS``, and 1.0 for any other field. A weight must be
    between ``MIN_FIELD_WEIGHT`` and ``MAX_FIELD_WEIGHT``.
    """
    names = check_field_names(fields)
    if field_weights is None:
        return {field: DEFAULT_FIELD_WEIGHTS.get(field, 1.0) for field in names}
    if not isinstance(field_weights, Mapping):
        raise TypeError("field_weights must be a mapping of field name to weight")
    unknown = set(field_weights) - set(names)
    if unknown:
        raise ValueError(f"unknown fields {sorted(unknown, key=str)}; fields are {list(names)}")
    weights = {
        field: _field_weight(field, field_weights[field])
        for field in names
        if field in field_weights
    }
    if not weights:
        raise ValueError(_FIELD_WEIGHTS_RULE)
    return weights


def _field_weight(field: str, weight: object) -> float:
    """Check one weight. It is compared with the limits before it becomes a
    float, so even a huge int gets the ValueError, not an OverflowError."""
    if isinstance(weight, bool) or not isinstance(weight, (int, float)):
        raise TypeError(f"the weight of {field!r} must be a number")
    if not MIN_FIELD_WEIGHT <= weight <= MAX_FIELD_WEIGHT:
        raise ValueError(_FIELD_WEIGHTS_RULE)
    return float(weight)


def _check_query(query: object) -> None:
    if not isinstance(query, str):
        raise TypeError("query must be a str")
    if len(query) > MAX_QUERY_LENGTH:
        raise ValueError(f"queries are limited to {MAX_QUERY_LENGTH} characters")


def split_phrase(query: str) -> tuple[str, bool]:
    """Strip the quotes off a "quoted phrase": (text, whether it was quoted)."""
    _check_query(query)
    text = query.strip()
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        return text[1:-1], True
    return text, False


def check_options(options: SearchOptions) -> None:
    """Check a SearchOptions: a known ranker and mode, switches that are True or
    False, and sane BM25 parameters."""
    if not isinstance(options, SearchOptions):
        raise TypeError("options must be a SearchOptions")
    if options.ranker not in ("bm25", "tfidf"):
        raise ValueError(f"unknown ranker {options.ranker!r}")
    if options.mode not in ("or", "and"):
        raise ValueError(f"unknown mode {options.mode!r}")
    if not isinstance(options.fuzzy, bool) or not isinstance(options.lucene_norms, bool):
        raise TypeError("fuzzy and lucene_norms must be True or False")
    check_bm25_params(options.k1, options.b)


def check_category(category: object) -> None:
    """A category filter: None (no filter), or 1 to MAX_CATEGORY_LENGTH characters."""
    if category is not None and (
        not isinstance(category, str) or not 0 < len(category) <= MAX_CATEGORY_LENGTH
    ):
        raise ValueError(f"category must be a str of 1 to {MAX_CATEGORY_LENGTH} characters")


def _check_k(k: object) -> None:
    """How many results: an int from 1 to MAX_RESULTS."""
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError("k must be an int")
    if not 1 <= k <= MAX_RESULTS:
        raise ValueError(f"k must be between 1 and {MAX_RESULTS}")


def _follows_lucene(options: SearchOptions) -> bool:
    """Whether scores are computed in Lucene's steps, in 32-bit floats."""
    return options.ranker == "bm25" and options.lucene_norms


def check_field_names(fields: Iterable[str]) -> tuple[str, ...]:
    """Check a collection of field names and return it as a tuple.

    At most MAX_FIELDS + 1 names are read, so even an endless iterable is
    rejected quickly.
    """
    if isinstance(fields, str):
        raise TypeError("fields must be a list of field names, not one string")
    names = tuple(itertools.islice(fields, MAX_FIELDS + 1))
    if not all(isinstance(field, str) and field for field in names):
        raise TypeError("every field name must be a non-empty str")
    if not 0 < len(set(names)) == len(names) <= MAX_FIELDS:
        raise ValueError(f"fields must be 1 to {MAX_FIELDS} distinct names")
    return names


# ---------- checking a saved index before trusting it ----------


def _read_index_file(path: str | Path) -> bytearray:
    """The bytes of an index file, read one chunk at a time.

    At most MAX_INDEX_BYTES + 1 bytes are read, so a larger file, or an
    endless one, is refused without reading all of it.
    """
    content = bytearray()
    with Path(path).open("rb") as file:
        # A read returns every byte it asks for until the file ends, so these
        # reads get the whole file, or MAX_INDEX_BYTES + 1 bytes of it.
        for _ in range(MAX_INDEX_BYTES // _READ_CHUNK_BYTES + 1):
            chunk = file.read(min(_READ_CHUNK_BYTES, MAX_INDEX_BYTES + 1 - len(content)))
            if not chunk:
                break  # the end of the file
            content += chunk
    if len(content) > MAX_INDEX_BYTES:
        raise ValueError(f"{path} is larger than {MAX_INDEX_BYTES} bytes")
    return content


def _corrupt(path: str | Path, what: str) -> ValueError:
    return ValueError(f"{path} is corrupt: {what}")


def _is_count(value: object) -> bool:
    """A whole number that a text of at most MAX_TEXT_LENGTH characters can have."""
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= MAX_TEXT_LENGTH


def _check_index_data(data: object, path: str | Path) -> tuple[dict[str, Any], SpellingIndex]:
    """Check a loaded index file completely, so a bad file fails here and
    not later, deep inside a search (JPL rule 7). Every problem raises the
    same ValueError, naming the file. The spelling counts are checked as
    the spelling index is rebuilt from them, so that is returned too."""
    expected = {
        "fields": list,
        "docs": dict,
        "field_lengths": dict,
        "postings": dict,
        "spelling": dict,
    }
    if not isinstance(data, dict) or data.get("format") != FORMAT_VERSION:
        raise ValueError(f"{path} is not a version {FORMAT_VERSION} index file")
    for key, kind in expected.items():
        if not isinstance(data.get(key), kind):
            raise _corrupt(path, f"{key!r} should be a {kind.__name__}")
    try:
        fields = check_field_names(data["fields"])  # the limits an index puts on them
    except (TypeError, ValueError) as error:
        raise _corrupt(path, str(error)) from error
    _check_documents(data["docs"], data["field_lengths"], fields, path)
    _check_postings(data["postings"], data["field_lengths"], set(fields), path)
    try:
        spelling = SpellingIndex.from_counts(data["spelling"])
    except ValueError as error:
        raise _corrupt(path, str(error)) from error
    return data, spelling


def _check_documents(
    docs: dict[str, Any], lengths: dict[str, Any], fields: tuple[str, ...], path: str | Path
) -> None:
    if set(docs) != set(lengths):
        raise _corrupt(path, "documents and lengths disagree")
    for doc_id, doc in docs.items():
        try:
            normalize_doc_id(doc_id)  # the limits add() applies
        except ValueError as error:
            raise _corrupt(path, f"{error}: {doc_id[:50]!r}") from error
        if not isinstance(doc, dict) or doc.get("id") != doc_id:
            raise _corrupt(path, f"document {doc_id!r} is not stored under its id")
        if not all(isinstance(value, str) for value in doc.values()):
            raise _corrupt(path, f"document {doc_id!r} has a value that is not a string")
        doc_lengths = lengths[doc_id]
        if not isinstance(doc_lengths, dict) or set(doc_lengths) != set(fields):
            raise _corrupt(path, f"document {doc_id!r} should have a length for every field")
        if not all(_is_count(length) for length in doc_lengths.values()):
            raise _corrupt(path, f"document {doc_id!r} has a length that is not a count")


def _good_positions(positions: object) -> bool:
    """A non-empty list of positions, each a count, in increasing order."""
    return (
        isinstance(positions, list)
        and bool(positions)
        and all(_is_count(position) for position in positions)
        and all(a < b for a, b in itertools.pairwise(positions))
    )


def _check_postings(
    postings: dict[str, Any], lengths: dict[str, Any], fields: set[str], path: str | Path
) -> None:
    """Check every posting, and that each field's length is the number of its
    positions: a file that disagrees with itself would fail later, in scoring."""
    counted: dict[tuple[str, str], int] = {}
    for term, docs in postings.items():
        if not isinstance(docs, dict) or not docs:
            raise _corrupt(path, f"term {term!r} has no documents")
        for doc_id, by_field in docs.items():
            if doc_id not in lengths or not isinstance(by_field, dict) or not by_field:
                raise _corrupt(path, f"term {term!r} points to unknown document {doc_id!r}")
            for field, positions in by_field.items():
                if field not in fields or not _good_positions(positions):
                    raise _corrupt(path, f"term {term!r} has bad positions in {doc_id!r}")
                counted[doc_id, field] = counted.get((doc_id, field), 0) + len(positions)
    for doc_id, doc_lengths in lengths.items():
        for field, length in doc_lengths.items():
            if counted.get((doc_id, field), 0) != length:
                raise _corrupt(path, f"document {doc_id!r}: {field!r} length does not match")


class InvertedIndex:
    """Index documents, then search them."""

    def __init__(self, fields: Iterable[str] = DEFAULT_FIELDS) -> None:
        self.fields: tuple[str, ...] = check_field_names(fields)
        self.postings: Postings = {}
        self.field_lengths: dict[str, dict[str, int]] = {}  # doc -> field -> terms
        self.docs: dict[str, dict[str, str]] = {}
        self.spelling = SpellingIndex()
        # Per field: documents with at least one term in it, and its total length.
        # add() keeps them up to date, so statistics never need a full scan.
        self._doc_counts = dict.fromkeys(self.fields, 0)
        self._total_lengths = dict.fromkeys(self.fields, 0)

    def __len__(self) -> int:
        return len(self.docs)

    # ---------- indexing ----------

    def add(self, doc: Mapping[str, Any]) -> None:
        """Index one document, e.g. {"id": "1", "title": "...", "body": "..."}.

        Every value must be a string (the id may be an int). Fields that are
        not indexed, like "url", are stored and returned with results. The
        document is analyzed completely before anything changes, so a bad
        document never leaves the index half-updated.
        """
        stored = normalize_document(doc)
        doc_id = stored["id"]
        if doc_id in self.docs:
            raise ValueError(f"duplicate document id: {doc_id}")
        analyzed = {field: analyze_tokens(stored.get(field, "")) for field in self.fields}

        for field, tokens in analyzed.items():
            self._index_tokens(doc_id, field, tokens)
        self.docs[doc_id] = stored
        self.field_lengths[doc_id] = {field: len(tokens) for field, tokens in analyzed.items()}
        self._count_lengths(self.field_lengths[doc_id])

    def add_many(self, docs: Iterable[Mapping[str, Any]]) -> int:
        """Index several documents. Returns how many were added."""
        count = 0
        for doc in docs:
            self.add(doc)
            count += 1
        return count

    def _index_tokens(self, doc_id: str, field: str, tokens: list[Token]) -> None:
        for token in tokens:
            fields = self.postings.setdefault(token.term, {}).setdefault(doc_id, {})
            fields.setdefault(field, []).append(token.position)
            self.spelling._add(token.surface)  # the analyzer's tokens need no checks

    def _count_lengths(self, lengths: Mapping[str, int]) -> None:
        for field, length in lengths.items():
            self._doc_counts[field] += 1 if length else 0
            self._total_lengths[field] += length

    # ---------- statistics ----------

    def _collection_stats(
        self, weights: Mapping[str, float], lucene_norms: bool
    ) -> tuple[int, float]:
        """N and avgdl, the way Lucene's combined_fields computes them.

        N is the largest per-field document count (documents with at least
        one term in that field). avgdl is the weighted total length of the
        searched fields, divided by N. For one field, this is plain BM25.
        """
        n = max(self._doc_counts[field] for field in weights)
        if lucene_norms:
            total = float(lucene_weighted_total(self._total_lengths, weights))
        else:
            total = sum(self._total_lengths[field] * weight for field, weight in weights.items())
        return n, (total / n if n else 0.0)

    def _exact_length(self, doc_id: str, weights: Mapping[str, float]) -> float:
        """The document's exact weighted length (Lucene's is in ``_norm_inverses``)."""
        lengths = self.field_lengths[doc_id]
        return sum(lengths[field] * weight for field, weight in weights.items())

    def _term_stats(
        self, term: str, weights: Mapping[str, float], lucene: bool
    ) -> tuple[dict[str, float], int]:
        """Field-weighted term frequency per document, and the document frequency.

        Like Lucene's combined_fields, the document frequency is the largest
        per-field one, not the number of documents with the term in any field.
        With ``lucene``, each frequency is a 32-bit float, summed as Lucene
        sums it.
        """
        if lucene:
            return self._lucene_term_stats(term, weights)
        tfs: dict[str, float] = {}
        dfs = dict.fromkeys(weights, 0)
        for doc_id, fields in self.postings.get(term, {}).items():
            tf = 0.0
            for field, weight in weights.items():
                count = len(fields.get(field, ()))
                if count:
                    dfs[field] += 1
                    tf += count * weight
            if tf > 0:
                tfs[doc_id] = tf
        return tfs, max(dfs.values())

    def _lucene_term_stats(
        self, term: str, weights: Mapping[str, float]
    ) -> tuple[dict[str, float], int]:
        """``_term_stats`` with Lucene's 32-bit frequencies, for all documents at once."""
        by_doc = self.postings.get(term, {})
        fields = sorted(weights)
        counts = [
            [len(by_field.get(field, ())) for by_field in by_doc.values()] for field in fields
        ]
        df = max(len(column) - column.count(0) for column in counts)
        freqs = _lucene_freqs(counts, [weights[field] for field in fields])
        return {doc_id: freq for doc_id, freq in zip(by_doc, freqs, strict=True) if freq > 0}, df

    def _in_fields(self, term: str, fields: Iterable[str]) -> bool:
        """Whether the term occurs in at least one of these fields."""
        wanted = set(fields)
        return any(
            not wanted.isdisjoint(by_field) for by_field in self.postings.get(term, {}).values()
        )

    # ---------- query parsing ----------

    def parse(
        self, query: str, *, fuzzy: bool = False, fields: Iterable[str] | None = None
    ) -> ParsedQuery:
        """Analyze a query. Wrap it in double quotes for an exact phrase.

        With ``fuzzy`` (True or False), a word that is not in ``fields``
        (default: all fields) is replaced by the closest word that is.
        """
        if not isinstance(fuzzy, bool):
            raise TypeError("fuzzy must be True or False")
        text, phrase = split_phrase(query)
        searched = self.fields if fields is None else check_field_names(fields)
        unknown = set(searched) - set(self.fields)
        if unknown:
            raise ValueError(f"unknown fields {sorted(unknown)}; fields are {list(self.fields)}")
        tokens = analyze_tokens(text)
        if len(tokens) > MAX_QUERY_TERMS:
            raise ValueError(f"queries are limited to {MAX_QUERY_TERMS} terms")
        if fuzzy:
            tokens = [self._correct_token(token, searched) for token in tokens]
        return ParsedQuery(tuple(tokens), phrase)

    def _correct_token(self, token: Token, fields: tuple[str, ...]) -> Token:
        if self._in_fields(token.term, fields):
            return token
        for candidate in self.spelling.candidates(token.surface):
            term = porter_stem(candidate)
            if self._in_fields(term, fields):
                return Token(term, candidate, token.position)
        return token

    def suggest(self, query: str) -> str | None:
        """'Did you mean ...?' The corrected query, or None if nothing changed."""
        _check_query(query)
        words = tokenize(query)
        if sum(1 for word in words if is_searchable(word)) > MAX_QUERY_TERMS:
            raise ValueError(f"queries are limited to {MAX_QUERY_TERMS} terms")
        fixed = [self._suggest_word(word) for word in words]
        return " ".join(fixed) if fixed != words else None

    def _suggest_word(self, word: str) -> str:
        if not is_searchable(word) or porter_stem(word) in self.postings:
            return word
        return self.spelling.correct(word)

    # ---------- matching ----------

    def _clauses(
        self, parsed: ParsedQuery, weights: Mapping[str, float], lucene: bool
    ) -> list[Clause]:
        """Turn a query into scoring clauses: one per term, or one phrase.

        With ``lucene``, frequencies are 32-bit floats, summed as Lucene sums them.
        A term the query holds several times is one clause, boosted by its
        count, as Lucene's BooleanQuery merges equal clauses. In 32-bit
        floats, that is not quite the same as adding up the copies.
        """
        if not parsed.phrase or len(parsed.tokens) < 2:
            clauses = []
            for term, count in Counter(token.term for token in parsed.tokens).items():
                term_tfs, df = self._term_stats(term, weights, lucene)
                clauses.append(Clause((term,), term_tfs, (df,), count))
            return clauses
        first = parsed.tokens[0].position
        offsets = [(t.term, t.position - first) for t in parsed.tokens]
        stats = [self._term_stats(term, weights, lucene) for term, _ in offsets]
        candidates = sorted(set.intersection(*(set(term_tfs) for term_tfs, _ in stats)))
        if lucene:
            fields = sorted(weights)
            counts = [[self._phrase_count(d, f, offsets) for d in candidates] for f in fields]
            tfs = _lucene_freqs(counts, [weights[field] for field in fields])
        else:
            tfs = [
                sum(self._phrase_count(doc_id, field, offsets) * w for field, w in weights.items())
                for doc_id in candidates
            ]
        found = {doc_id: tf for doc_id, tf in zip(candidates, tfs, strict=True) if tf > 0}
        terms = tuple(term for term, _ in offsets)
        return [Clause(terms, found, tuple(df for _, df in stats))]

    def _phrase_count(self, doc_id: str, field: str, offsets: list[tuple[str, int]]) -> int:
        """How many times the phrase occurs in one field of one document.

        ``offsets`` pairs each term with its distance from the first term.
        The phrase occurs at position p when every term sits at p + distance.
        """
        positions = [set(self.postings[term][doc_id].get(field, ())) for term, _ in offsets]
        return sum(
            all(start + offset in positions[i] for i, (_, offset) in enumerate(offsets))
            for start in positions[0]
        )

    @staticmethod
    def _allowed(clauses: list[Clause], mode: Mode) -> set[str] | None:
        """In AND mode, only documents that match every clause may score."""
        if mode == "or" or not clauses:
            return None
        return set.intersection(*(set(clause.tfs) for clause in clauses))

    # ---------- scoring ----------

    @staticmethod
    def _clause_idf(clause: Clause, n: int, ranker: Ranker) -> float:
        """A phrase's idf is the sum of its terms' idfs, as in Lucene."""
        if ranker == "bm25":
            return sum(bm25_idf(n, df) for df in clause.dfs)
        return sum(tfidf_idf(n, df) for df in clause.dfs)

    def _score_docs(
        self, clauses: list[Clause], weights: Mapping[str, float], options: SearchOptions
    ) -> dict[str, float]:
        """Each matching document's clause scores, added up in a 64-bit float."""
        stats = self._collection_stats(weights, options.lucene_norms)
        if stats[0] == 0:
            return {}
        allowed = self._allowed(clauses, options.mode)
        scores: dict[str, float] = {}
        inverses: dict[str, float] = {}  # Lucene's norm of each document, for every clause
        for clause in clauses:
            docs = [doc_id for doc_id in clause.tfs if allowed is None or doc_id in allowed]
            if docs:
                _, parts = self._clause_scores(clause, docs, stats, weights, options, inverses)
                for doc_id, part in zip(docs, parts, strict=True):
                    scores[doc_id] = scores.get(doc_id, 0.0) + part
        return scores

    def _clause_scores(
        self,
        clause: Clause,
        docs: list[str],
        stats: tuple[int, float],
        weights: Mapping[str, float],
        options: SearchOptions,
        known: dict[str, float],
    ) -> tuple[float, list[float]]:
        """The clause's idf, and its score in each of ``docs``.

        ``stats`` holds N and avgdl. Following Lucene, every step is a 32-bit
        float (see ``scoring._lucene_bm25``); otherwise a 64-bit float.
        ``known`` holds the norms of the query's documents worked out so far.
        """
        n, avgdl = stats
        if _follows_lucene(options):
            idf = _lucene_idf(n, clause.dfs)
            inverses = self._norm_inverses(docs, weights, _float32(avgdl), options, known)
            freqs = [clause.tfs[doc_id] for doc_id in docs]
            weight = _lucene_weight(idf, options.k1, clause.boost)
            return idf, _lucene_bm25(weight, freqs, inverses)
        idf = self._clause_idf(clause, n, options.ranker)
        weight = clause.boost * idf
        tfs = [(doc_id, clause.tfs[doc_id]) for doc_id in docs]
        return idf, [weight * self._tf_part(d, tf, weights, avgdl, options) for d, tf in tfs]

    def _norm_inverses(
        self,
        docs: list[str],
        weights: Mapping[str, float],
        avgdl: float,
        options: SearchOptions,
        known: dict[str, float],
    ) -> list[float]:
        """Lucene's norm inverse (``scoring._lucene_norm_inverses``) of each document.

        A document matched by several clauses needs it once: ``known``
        keeps each one for the rest of the query. The missing ones are
        computed together, a 32-bit step at a time for all of them.
        """
        missing = [doc_id for doc_id in docs if doc_id not in known]
        if missing:
            fields = sorted(weights)
            lengths = [self.field_lengths[doc_id] for doc_id in missing]
            columns = [[of_doc[field] for of_doc in lengths] for field in fields]
            stored = _lucene_weighted_lengths(columns, [weights[field] for field in fields])
            computed = _lucene_norm_inverses(stored, avgdl, options.k1, options.b)
            known.update(zip(missing, computed, strict=True))
        return [known[doc_id] for doc_id in docs]

    def _tf_part(
        self,
        doc_id: str,
        tf: float,
        weights: Mapping[str, float],
        avgdl: float,
        options: SearchOptions,
    ) -> float:
        """The tf part of TF-IDF, or of BM25 with exact lengths, in 64-bit floats."""
        if options.ranker == "tfidf":
            return _tfidf_tf(tf)
        return _bm25_tf(tf, self._exact_length(doc_id, weights), avgdl, options.k1, options.b)

    def _prepare(
        self, query: str, options: SearchOptions | None, field_weights: Mapping[str, float] | None
    ) -> tuple[list[Clause], dict[str, float], SearchOptions]:
        """Check the arguments and match the query: what search and explain share."""
        options = SearchOptions() if options is None else options
        check_options(options)
        weights = resolve_field_weights(self.fields, field_weights)
        parsed = self.parse(query, fuzzy=options.fuzzy, fields=weights)
        return self._clauses(parsed, weights, _follows_lucene(options)), weights, options

    # ---------- public search API ----------

    def search(
        self,
        query: str,
        *,
        k: int = 10,
        options: SearchOptions | None = None,
        field_weights: Mapping[str, float] | None = None,
    ) -> list[Hit]:
        """Return the k best documents for ``query``, best first.

        Scores are 32-bit floats, as in Lucene. With BM25 and ``lucene_norms``
        (the defaults), each one is computed in Lucene's steps, so it equals
        Elasticsearch's score bit for bit, and the two engines see the same
        ties (see ``SearchOptions``). Ties are broken by document id, so
        results are always reproducible.
        """
        _check_k(k)
        clauses, weights, options = self._prepare(query, options, field_weights)
        return self._best(self._score_docs(clauses, weights, options), k)

    def search_page(
        self,
        query: str,
        *,
        k: int = 10,
        options: SearchOptions | None = None,
        field_weights: Mapping[str, float] | None = None,
        category: str | None = None,
    ) -> SearchPage:
        """``search``, with what a search page shows around the hits.

        ``total`` is how many documents match, and ``facets`` how many of
        them are in each category (the ``category`` field): the
        MAX_FACETS largest, largest first, then by name. With a
        ``category``, only the matches in it are ranked and counted in
        ``total``, while ``facets`` still counts every category. So a user
        sees what the other categories hold, and can switch to one. That is
        what Elasticsearch's ``post_filter`` does, and both engines give the
        same answer, worked out in one pass over the matches. The page also
        keeps the parsed query, for the caller to mark its words.
        """
        _check_k(k)
        check_category(category)
        # _prepare's steps, but keeping the parsed query (see SearchPage).
        options = SearchOptions() if options is None else options
        check_options(options)
        weights = resolve_field_weights(self.fields, field_weights)
        parsed = self.parse(query, fuzzy=options.fuzzy, fields=weights)
        clauses = self._clauses(parsed, weights, _follows_lucene(options))
        scores = self._score_docs(clauses, weights, options)
        facets = self._facets(scores)
        if category is not None:
            scores = {
                doc_id: score
                for doc_id, score in scores.items()
                if self.docs[doc_id].get(FACET_FIELD) == category
            }
        return SearchPage(self._best(scores, k), len(scores), facets, parsed)

    def _facets(self, doc_ids: Iterable[str]) -> dict[str, int]:
        """The documents per category, as Elasticsearch's terms aggregation counts them.

        A document without a category is not counted. Equal counts are in
        name order, which for Python strings is the order of their UTF-8
        bytes, the order Lucene keeps its terms in.
        """
        counts = Counter(
            self.docs[doc_id][FACET_FIELD] for doc_id in doc_ids if FACET_FIELD in self.docs[doc_id]
        )
        top = heapq.nsmallest(MAX_FACETS, counts.items(), key=lambda item: (-item[1], item[0]))
        return dict(top)

    def _best(self, scores: Mapping[str, float], k: int) -> list[Hit]:
        """The k best of the scored documents, best first, ties by id."""
        # Like Lucene's boolean queries, we add a document's clause scores in a
        # 64-bit float and round the sum to a 32-bit float (array("f") rounds
        # them all at once). Following Lucene, each clause score is already
        # Lucene's 32-bit one, so the sums are Lucene's too: documents that
        # Elasticsearch gives equal scores tie here as well, and both engines
        # sort them by id. Scores from 64-bit clause scores (TF-IDF, or
        # lucene_norms=False) are only rounded here.
        rounded = zip(scores, array("f", scores.values()).tolist(), strict=True)
        best = heapq.nsmallest(k, rounded, key=lambda item: (-item[1], item[0]))
        return [Hit(doc_id, score, self.docs[doc_id].get("title", "")) for doc_id, score in best]

    def explain(
        self,
        query: str,
        doc_id: str | int,
        *,
        options: SearchOptions | None = None,
        field_weights: Mapping[str, float] | None = None,
    ) -> list[ClauseScore]:
        """Break one document's score down by query clause. Great for learning.

        Each part holds the clause's idf, its field-weighted frequency (tf)
        and its score. Added up in a 64-bit float and rounded to a 32-bit
        float, the parts give exactly the document's score in ``search``,
        whether or not the document makes the top k. With BM25 and
        ``lucene_norms`` (the defaults), the idf, tf and score are the 32-bit
        floats Lucene computes. A document that does not match the query (in
        AND mode: not every word of it) gets an empty list.
        """
        doc_id = normalize_doc_id(doc_id)
        clauses, weights, options = self._prepare(query, options, field_weights)
        stats = self._collection_stats(weights, options.lucene_norms)
        allowed = self._allowed(clauses, options.mode)
        if stats[0] == 0 or (allowed is not None and doc_id not in allowed):
            return []
        breakdown: list[ClauseScore] = []
        known: dict[str, float] = {}
        for clause in clauses:
            tf = clause.tfs.get(doc_id, 0.0)
            if tf > 0:
                idf, scores = self._clause_scores(clause, [doc_id], stats, weights, options, known)
                breakdown.append(ClauseScore(clause.terms, idf, tf, scores[0], clause.boost))
        return breakdown

    # ---------- persistence ----------

    def save(self, path: str | Path) -> None:
        """Write the whole index to a JSON file.

        The JSON is built first. If it is longer than ``MAX_INDEX_BYTES``,
        which ``load`` refuses, a ValueError is raised and nothing is written.
        """
        data = {
            "format": FORMAT_VERSION,
            "fields": list(self.fields),
            "docs": self.docs,
            "field_lengths": self.field_lengths,
            "postings": self.postings,
            "spelling": self.spelling.counts,
        }
        content = json.dumps(data).encode("utf-8")
        if len(content) > MAX_INDEX_BYTES:
            raise ValueError(
                f"{path} would be {len(content)} bytes, larger than the {MAX_INDEX_BYTES}"
                " that load() reads; nothing was written"
            )
        Path(path).write_bytes(content)

    @classmethod
    def load(cls, path: str | Path) -> InvertedIndex:
        """Read an index written by ``save``, checking all of it first.

        The file is read whole, one chunk at a time: it may be at most
        ``MAX_INDEX_BYTES`` long, and reading it takes memory for its real
        size plus one chunk.
        """
        try:
            text = _read_index_file(path).decode("utf-8")
        except UnicodeDecodeError as error:
            raise _corrupt(path, "not valid UTF-8") from error
        try:
            raw = json.loads(text)
        except ValueError as error:  # bad JSON, or a number too long for Python to read
            raise _corrupt(path, f"invalid JSON: {error}") from error
        except RecursionError as error:  # json gives up on very deep nesting this way
            raise _corrupt(path, "the JSON is nested too deeply") from error
        data, spelling = _check_index_data(raw, path)
        index = cls(data["fields"])
        index.docs = data["docs"]
        index.field_lengths = data["field_lengths"]
        index.postings = data["postings"]
        index.spelling = spelling
        for lengths in index.field_lengths.values():
            index._count_lengths(lengths)
        return index

    def stats(self) -> dict[str, Any]:
        """A few numbers that describe the index."""
        top = heapq.nlargest(5, self.postings, key=lambda term: (len(self.postings[term]), term))
        docs = max(len(self.docs), 1)
        return {
            "documents": len(self.docs),
            "unique_terms": len(self.postings),
            "avg_length": {
                field: round(self._total_lengths[field] / docs, 1) for field in self.fields
            },
            "most_common_terms": [(term, len(self.postings[term])) for term in top],
        }
