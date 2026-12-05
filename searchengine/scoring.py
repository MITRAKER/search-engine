"""Ranking formulas as small, pure functions.

Keeping the math separate from the index makes it easy to read, test and
compare with Elasticsearch (see ``tests/test_es_parity.py``).

Notation used below:
    N      number of documents
    df     document frequency: documents that contain the term
    tf     term frequency: how often the term occurs in one document
    dl     document length, in terms
    avgdl  average document length
"""

from __future__ import annotations

import math
import struct
from array import array
from collections.abc import Iterable, Mapping, Sequence
from fractions import Fraction
from typing import Final

# Elasticsearch's defaults for BM25.
DEFAULT_K1: Final = 1.2
DEFAULT_B: Final = 0.75

# The largest k1 we accept. Lucene computes scores in 32-bit floats, which
# end at about 3.4e38, and a clause can score up to (1 + k1) * idf: a larger
# k1 could overflow that into infinity and the score into NaN (Elasticsearch
# then leaves the document out of its hits). At k1 = 1e30 every 32-bit score
# already rounds to 0, so no useful k1 is refused.
MAX_K1: Final = 1e30

# Field weights must be at least 1, as in Elasticsearch's combined_fields: a
# weight multiplies how often a word counts, and a word counts at least once.
# The upper bound keeps every weighted length finite in a 32-bit float.
MIN_FIELD_WEIGHT: Final = 1.0
MAX_FIELD_WEIGHT: Final = 1000.0

# Lucene's one-byte length encoding (SmallFloat.intToByte4) keeps 0 to 23 as
# they are, then stores (length - 24) with 4 significant bits.
_EXACT_NORMS: Final = 24
# The largest Java int and long. Lucene counts documents, term frequencies
# and document lengths in ints, and total lengths in longs, so the checks
# below refuse larger values. They compare before converting to float, so
# even a huge int gets a ValueError, not an OverflowError.
JAVA_INT_MAX: Final = 2**31 - 1
JAVA_LONG_MAX: Final = 2**63 - 1


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _shown(value: object) -> str:
    """A value as an error message shows it.

    Python refuses to write out an int of more than 4300 digits, and the
    error it raises would hide the message of the check that failed. So an
    int of more than 64 bits is shown by its size instead.
    """
    if isinstance(value, int) and value.bit_length() > 64:
        return f"an int of {value.bit_length()} bits"
    return repr(value)


def _is_length(value: object, maximum: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= maximum


def _check_counts(n: float, df: float) -> None:
    if not (_is_number(n) and _is_number(df)):
        raise TypeError("N and df must be numbers")
    if not 0 < df <= n <= JAVA_INT_MAX:
        raise ValueError(f"need 0 < df <= N <= {JAVA_INT_MAX}, got df={_shown(df)}, N={_shown(n)}")


def bm25_idf(n: float, df: float) -> float:
    """log(1 + (N - df + 0.5) / (df + 0.5)).

    Rare terms get a high weight, common terms a low one. The "1 +" keeps the
    value positive even for a term that is in every document. This is the
    exact formula Lucene and Elasticsearch use. N may be at most
    ``JAVA_INT_MAX``, since Lucene counts documents in a Java int.
    """
    _check_counts(n, df)
    return math.log(1 + (n - df + 0.5) / (df + 0.5))


def check_bm25_params(k1: float, b: float) -> None:
    """k1 must be a number from 0 to ``MAX_K1``, and b one from 0 to 1."""
    if not (_is_number(k1) and _is_number(b)):
        raise TypeError("k1 and b must be numbers")
    if not (0 <= k1 <= MAX_K1 and 0 <= b <= 1):
        raise ValueError(
            f"need 0 <= k1 <= {MAX_K1:g} and 0 <= b <= 1, got k1={_shown(k1)}, b={_shown(b)}"
        )


def bm25_tf(
    tf: float, dl: float, avgdl: float, k1: float = DEFAULT_K1, b: float = DEFAULT_B
) -> float:
    """The term-frequency part of BM25:

                tf * (k1 + 1)
        ----------------------------------
        tf + k1 * (1 - b + b * dl / avgdl)

    * k1 controls saturation: the 10th occurrence of a word adds far less
      than the 1st, and the value can never exceed k1 + 1.
    * b controls length normalization: a match in a short document counts
      more than the same match in a long one.

    tf and dl may be at most ``JAVA_INT_MAX``, as Lucene keeps them in Java
    ints. avgdl must be from 1 to ``JAVA_LONG_MAX``: Lucene's statistics
    never give less, since every document it counts has at least one term.
    With these limits the value is always finite.
    """
    if not (_is_number(tf) and _is_number(dl) and _is_number(avgdl)):
        raise TypeError("tf, dl and avgdl must be numbers")
    if not (0 <= tf <= JAVA_INT_MAX and 0 <= dl <= JAVA_INT_MAX and 1 <= avgdl <= JAVA_LONG_MAX):
        raise ValueError(
            f"invalid statistics tf={_shown(tf)}, dl={_shown(dl)}, avgdl={_shown(avgdl)}:"
            f" tf and dl must be from 0 to {JAVA_INT_MAX}, and avgdl from 1 to {JAVA_LONG_MAX}"
        )
    check_bm25_params(k1, b)
    return _bm25_tf(tf, dl, avgdl, k1, b)


# The functions below skip the checks of their public versions. The index
# runs them for every matching document, after checking the query's options
# and weights once, so checking again would only slow search down. Its
# field-weighted term frequencies can also pass JAVA_INT_MAX.


def _bm25_tf(tf: float, dl: float, avgdl: float, k1: float, b: float) -> float:
    """``bm25_tf`` without its checks."""
    if tf == 0:
        return 0.0
    return tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))


def _tfidf_tf(tf: float) -> float:
    """``tfidf_tf`` without its checks."""
    return math.log1p(tf)


def _lucene_weighted_length(lengths: Mapping[str, int], weights: Mapping[str, float]) -> int:
    """``lucene_weighted_length`` without its checks."""
    total = 0.0
    for field in sorted(weights):
        weighted = _float32(_from_text32(weights[field]) * _lucene_length(lengths[field]))
        total = _float32(total + weighted)
    return _lucene_round(total)


def _lucene_round(total: float) -> int:
    """A weighted length rounded the way Lucene stores it: with Java's
    Math.round, whose int result stops at 2**31 - 1, then in one byte."""
    rounded = JAVA_INT_MAX if total >= JAVA_INT_MAX else math.floor(total + 0.5)
    return _lucene_length(rounded)


def tfidf_idf(n: float, df: float) -> float:
    """Classic inverse document frequency: log(N / df).

    It is zero for a term found in every document: such a term cannot help
    tell documents apart. N may be at most ``JAVA_INT_MAX``, as for BM25.
    """
    _check_counts(n, df)
    return math.log(n / df)


def tfidf_tf(tf: float) -> float:
    """Log-scaled term frequency: log(1 + tf).

    Without the log, a document that repeats a word 100 times would score
    100 times higher than one that uses it once. log(1 + tf) grows slowly and
    is never negative, even for fractional field-weighted frequencies. tf may
    be at most ``JAVA_INT_MAX``, as Lucene keeps it in a Java int.
    """
    if not _is_number(tf):
        raise TypeError("tf must be a number")
    if not 0 <= tf <= JAVA_INT_MAX:
        raise ValueError(f"tf must be from 0 to {JAVA_INT_MAX}, got {_shown(tf)}")
    return _tfidf_tf(tf)


def lucene_length(length: int) -> int:
    """The field length Lucene remembers for a document, in one byte.

    Lucene stores every document's field length (its "norm") in a single
    byte. Lengths 0 to 23 are stored as they are. Above that, Lucene keeps
    4 significant bits of (length - 24): so 24 to 40 also survive exactly,
    41 becomes 40, and 375 becomes 24 + 320 = 344. BM25 then scores with the
    stored value. This is SmallFloat.byte4ToInt(SmallFloat.intToByte4(length)).
    A length is a Java int in Lucene, so it may be at most ``JAVA_INT_MAX``.
    """
    if not _is_length(length, JAVA_INT_MAX):
        raise ValueError(f"length must be an int from 0 to {JAVA_INT_MAX}, got {_shown(length)}")
    return _lucene_length(length)


def _lucene_length(length: int) -> int:
    """``lucene_length`` without its check."""
    if length < _EXACT_NORMS:
        return length
    rest = length - _EXACT_NORMS
    shift = max(rest.bit_length() - 4, 0)
    return _EXACT_NORMS + (rest >> shift << shift)


def float32(value: float) -> float:
    """Round to the nearest 32-bit float, as Java's ``(float)`` cast does.

    Lucene combines document lengths in 32-bit floats. As in Java, a value
    too large for one becomes infinity.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"float32 needs an int or a float, not {type(value).__name__}")
    return _float32(value)


def _float32(value: float) -> float:
    try:
        result: float = struct.unpack("<f", struct.pack("<f", value))[0]
    except (OverflowError, struct.error):  # struct.error: an int too large for it
        return -math.inf if value < 0 else math.inf
    return result


# ---------- BM25 in 32-bit floats, step by step, as Lucene computes it ----------
#
# Lucene keeps scores in 32-bit floats and rounds after every +, -, * and /.
# The functions below do the same, so their scores are Elasticsearch's, bit
# for bit. One such step on 32-bit floats, done in a 64-bit Python float and
# then rounded to 32 bits, gives exactly Java's 32-bit result: a 64-bit float
# has more than twice as many digits, so rounding twice never differs from
# rounding once. array("f") rounds a whole list at once, which is much
# faster than calling ``_float32`` for every value.


def _float32_all(values: Iterable[float]) -> list[float]:
    """Round every value to the nearest 32-bit float, as ``float32`` does."""
    return array("f", values).tolist()


def _from_text32(value: float) -> float:
    """The 32-bit float that Java's ``Float.parseFloat`` reads from ``repr(value)``.

    Elasticsearch gets k1, b and the field weights as decimal text (the
    shortest one that reads back as the 64-bit float), and rounds that text
    to 32 bits in one step. ``_float32`` rounds the 64-bit float instead.
    Both agree unless the 64-bit float lies exactly halfway between two
    32-bit floats: the text is then a little above or below halfway, or
    exactly on it, and decides. For values >= 0, such as k1, b and weights.
    """
    value = float(value)
    single = _float32(value)
    if single == value:
        return single
    bits = struct.unpack("<I", struct.pack("<f", single))[0]
    neighbour = bits + 1 if value > single else bits - 1
    other: float = struct.unpack("<f", struct.pack("<I", neighbour))[0]
    if 2 * value != single + other:  # exact in 64 bits: not halfway
        return single
    text, halfway = Fraction(repr(value)), Fraction(value)
    if text == halfway:
        return single  # halfway in the text too: ties to even, as Java does
    return max(single, other) if text > halfway else min(single, other)


def _lucene_idf(n: int, dfs: Sequence[int]) -> float:
    """A term's idf, or a phrase's, as Lucene computes it.

    Each term's idf is computed in 64 bits and rounded to 32. A phrase's idf
    is the sum of its terms' 32-bit idfs, added in 64 bits and rounded again.
    """
    return _float32(sum(_float32(bm25_idf(n, df)) for df in dfs))


def _lucene_weight(idf: float, k1: float, boost: int = 1) -> float:
    """The most a clause can score: boost * (1 + k1) * idf, in 32-bit floats.

    Elasticsearch's BM25 (its LegacyBM25Similarity) multiplies the clause's
    boost by 1 + k1, and Lucene multiplies the idf by the product: its
    ``_explain`` shows "boost 2.2". The boost is 1 unless the query repeats a
    term: Lucene merges "index index index" into one clause with boost 3,
    and shows "boost 6.6000004", the 32-bit float of 3 * 2.2.
    """
    return _float32(_float32(boost * _float32(1 + _from_text32(k1))) * idf)


def _lucene_weighted_lengths(
    columns: Sequence[Sequence[int]], weights: Sequence[float]
) -> list[int]:
    """``_lucene_weighted_length`` for many documents at once.

    ``columns`` holds one list per searched field, in field name order: that
    field's length in each document. ``weights`` holds the fields' weights,
    in the same order.
    """
    totals = [0.0] * len(columns[0])
    for column, weight in zip(columns, weights, strict=True):
        weight32 = _from_text32(weight)
        weighted = array("f", [weight32 * _lucene_length(length) for length in column])
        totals = _float32_all([total + part for total, part in zip(totals, weighted, strict=True)])
    return [_lucene_round(total) for total in totals]


def _lucene_norm_inverses(lengths: Sequence[int], avgdl: float, k1: float, b: float) -> list[float]:
    """1 / (k1 * (1 - b + b * length / avgdl)) for each length, each step in
    32-bit floats.

    ``lengths`` are document lengths as Lucene stores them (one byte), and
    ``avgdl`` the average length, already a 32-bit float. When the divisor
    is 0 (k1 = 0, or b = 1 and a length of 0), Java's division gives
    infinity, and the clause then scores its whole weight.
    """
    k1, b = _from_text32(k1), _from_text32(b)
    keep = _float32(1 - b)
    scaled = array("f", [b * length for length in array("f", lengths)])
    shares = array("f", [value / avgdl for value in scaled])
    sums = array("f", [keep + share for share in shares])
    divisors = array("f", [k1 * value for value in sums])
    return _float32_all([1 / divisor if divisor else math.inf for divisor in divisors])


def _lucene_freqs(counts: Sequence[Sequence[int]], weights: Sequence[float]) -> list[float]:
    """How often a term (or phrase) counts in each document, as Lucene's
    ``CombinedFieldQuery`` computes it.

    ``counts`` holds one list per searched field, in field name order: how
    many times the term occurs in that field of each document. ``weights``
    holds the fields' weights, in the same order. Each count times its
    field's weight is rounded to a 32-bit float, and these are added up in
    32-bit floats. (With three fields or more, Lucene adds them in an order
    set by its own heap, which can rarely change the last bit.)
    """
    freqs = [0.0] * len(counts[0])
    for column, weight in zip(counts, weights, strict=True):
        weight32 = _from_text32(weight)
        weighted = array("f", [weight32 * count for count in column])
        freqs = _float32_all([freq + part for freq, part in zip(freqs, weighted, strict=True)])
    return freqs


def _lucene_bm25(weight: float, freqs: Sequence[float], inverses: Sequence[float]) -> list[float]:
    """One clause's score in each document: Lucene's BM25 in 32-bit floats.

    weight - weight / (1 + freq * normInverse), which is BM25's
    weight * freq / (freq + k1 * (1 - b + b * dl / avgdl)), rounded after
    every step. ``freqs`` and ``inverses`` (from ``_lucene_norm_inverses``)
    hold one value per document.
    """
    scaled = array("f", [freq * inverse for freq, inverse in zip(freqs, inverses, strict=True)])
    divisors = array("f", [1 + value for value in scaled])
    shares = array("f", [weight / divisor for divisor in divisors])
    return _float32_all([weight - share for share in shares])


def _check_weights(lengths: Mapping[str, int], weights: Mapping[str, float]) -> None:
    """Every weighted field needs a length, and a weight in the allowed range."""
    if not isinstance(lengths, Mapping) or not isinstance(weights, Mapping) or not weights:
        raise TypeError("lengths and weights must be mappings, with at least one weight")
    for field, weight in weights.items():
        if field not in lengths:
            raise ValueError(f"no length for the weighted field {field!r}")
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            raise TypeError(f"the weight of {field!r} must be a number")
        if not MIN_FIELD_WEIGHT <= weight <= MAX_FIELD_WEIGHT:
            raise ValueError(
                f"field weights must be from {MIN_FIELD_WEIGHT:g} to {MAX_FIELD_WEIGHT:g}"
            )


def lucene_weighted_length(lengths: Mapping[str, int], weights: Mapping[str, float]) -> int:
    """The document length Elasticsearch's ``combined_fields`` scores with.

    Each field's stored length is multiplied by the field's weight and summed,
    in 32-bit floats and in field-name order as Lucene does, then rounded and
    stored in one byte again. With one field of weight 1 it is just
    ``lucene_length``.
    """
    _check_weights(lengths, weights)
    if not all(_is_length(lengths[field], JAVA_INT_MAX) for field in weights):
        raise ValueError(f"lengths must be ints from 0 to {JAVA_INT_MAX}")
    return _lucene_weighted_length(lengths, weights)


def lucene_weighted_total(totals: Mapping[str, int], weights: Mapping[str, float]) -> int:
    """The total length combined_fields divides by N to get avgdl.

    Lucene adds each field's total length times its weight into a whole
    number (a Java long), so the fraction is dropped after every field: with
    weights 1.3 and 1.7 and totals 29452 and 357, that is 38893, not 38894.5.
    Each total is a Java long too, so it may be at most ``JAVA_LONG_MAX``.
    """
    _check_weights(totals, weights)
    if not all(_is_length(totals[field], JAVA_LONG_MAX) for field in weights):
        raise ValueError(f"total lengths must be ints from 0 to {JAVA_LONG_MAX}")
    total = 0
    for field in sorted(weights):
        # Java's cast to a long stops at the largest long, so the sum does too.
        total = min(math.floor(total + _from_text32(weights[field]) * totals[field]), JAVA_LONG_MAX)
    return total
