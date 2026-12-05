import math
from collections.abc import Callable

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from searchengine import bm25_idf, bm25_tf, tfidf_idf, tfidf_tf
from searchengine.scoring import (
    DEFAULT_K1,
    JAVA_INT_MAX,
    JAVA_LONG_MAX,
    MAX_FIELD_WEIGHT,
    MAX_K1,
    MIN_FIELD_WEIGHT,
    _from_text32,
    _lucene_bm25,
    _lucene_freqs,
    _lucene_idf,
    _lucene_norm_inverses,
    _lucene_weight,
    _lucene_weighted_lengths,
    check_bm25_params,
    float32,
    lucene_length,
    lucene_weighted_length,
    lucene_weighted_total,
)


def test_bm25_idf_formula():
    assert bm25_idf(10, 1) == pytest.approx(math.log(1 + 9.5 / 1.5))


def test_bm25_idf_is_positive_even_for_a_term_in_every_document():
    assert bm25_idf(10, 10) > 0


def test_rare_terms_weigh_more():
    assert bm25_idf(1000, 1) > bm25_idf(1000, 100) > bm25_idf(1000, 900)


def test_bm25_tf_saturates_at_k1_plus_1():
    assert bm25_tf(1, 10, 10) == pytest.approx(1.0)  # tf=1 at average length
    assert bm25_tf(1000, 10, 10, k1=1.2) < 2.2
    assert bm25_tf(1000, 10, 10, k1=1.2) == pytest.approx(2.2, rel=1e-2)


def test_bm25_tf_prefers_shorter_documents():
    assert bm25_tf(2, 5, 10) > bm25_tf(2, 10, 10) > bm25_tf(2, 50, 10)


def test_b_zero_turns_off_length_normalization():
    assert bm25_tf(2, 5, 10, b=0) == bm25_tf(2, 500, 10, b=0)


def test_zero_tf_scores_zero():
    assert bm25_tf(0, 10, 10) == 0.0
    assert tfidf_tf(0) == 0.0


def test_tfidf_formulas():
    assert tfidf_idf(100, 10) == pytest.approx(math.log(10))
    assert tfidf_idf(100, 100) == 0.0
    assert tfidf_tf(1) == pytest.approx(math.log(2))
    assert tfidf_tf(100) < 10 * tfidf_tf(1)


@pytest.mark.parametrize(("n", "df"), [(0, 0), (10, 0), (10, 11), (-1, 1)])
def test_idf_rejects_impossible_counts(n, df):
    with pytest.raises(ValueError, match="df"):
        bm25_idf(n, df)
    with pytest.raises(ValueError, match="df"):
        tfidf_idf(n, df)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"tf": -1, "dl": 1, "avgdl": 1},
        {"tf": 1, "dl": -1, "avgdl": 1},
        {"tf": 1, "dl": 1, "avgdl": 0},
        {"tf": 1, "dl": 1, "avgdl": 0.99},
        {"tf": 1, "dl": 1, "avgdl": 1, "k1": -0.1},
        {"tf": 1, "dl": 1, "avgdl": 1, "b": 1.5},
    ],
)
def test_bm25_tf_rejects_bad_input(kwargs):
    with pytest.raises(ValueError, match=r"need|invalid"):
        bm25_tf(**kwargs)


@pytest.mark.parametrize("bad", [math.nan, math.inf])
@pytest.mark.parametrize("statistic", ["tf", "dl", "avgdl"])
def test_bm25_tf_rejects_statistics_that_are_not_finite(statistic, bad):
    kwargs = {"tf": 1.0, "dl": 1.0, "avgdl": 1.0, statistic: bad}
    with pytest.raises(ValueError, match="invalid"):
        bm25_tf(**kwargs)


@pytest.mark.parametrize(("n", "df"), [(math.nan, 1), (math.inf, 1), (10, math.nan)])
def test_idf_rejects_counts_that_are_not_finite(n, df):
    """Without the check, bm25_idf(inf, 1) would quietly return inf."""
    for idf in (bm25_idf, tfidf_idf):
        with pytest.raises(ValueError, match="df"):
            idf(n, df)


@pytest.mark.parametrize("bad", [-1, math.nan, math.inf])
def test_tfidf_tf_rejects_bad_counts(bad):
    with pytest.raises(ValueError, match="tf"):
        tfidf_tf(bad)


@pytest.mark.parametrize("bad", ["1", None, True])
def test_statistics_and_parameters_must_be_numbers(bad):
    """A bool is not a number here, as everywhere else in the package."""
    calls: list[Callable[[], object]] = [
        lambda: bm25_idf(bad, 1),
        lambda: bm25_idf(10, bad),
        lambda: tfidf_idf(bad, 1),
        lambda: tfidf_tf(bad),
        lambda: bm25_tf(bad, 1, 1),
        lambda: bm25_tf(1, bad, 1),
        lambda: bm25_tf(1, 1, bad),
        lambda: bm25_tf(1, 1, 1, k1=bad),
        lambda: check_bm25_params(1.2, bad),
    ]
    for call in calls:
        with pytest.raises(TypeError, match="must be"):
            call()


# ---------- the limits Lucene's Java types set ----------

HUGE = 10**400  # far beyond the largest float


@pytest.mark.parametrize(
    ("call", "problem"),
    [
        pytest.param(lambda: bm25_idf(HUGE, 1), "df", id="bm25_idf-N"),
        pytest.param(lambda: bm25_idf(10, HUGE), "df", id="bm25_idf-df"),
        pytest.param(lambda: tfidf_idf(HUGE, 1), "df", id="tfidf_idf-N"),
        pytest.param(lambda: tfidf_idf(10, HUGE), "df", id="tfidf_idf-df"),
        pytest.param(lambda: tfidf_tf(HUGE), "tf", id="tfidf_tf"),
        pytest.param(lambda: bm25_tf(HUGE, 1, 1), "statistics", id="bm25_tf-tf"),
        pytest.param(lambda: bm25_tf(1, HUGE, 1), "statistics", id="bm25_tf-dl"),
        pytest.param(lambda: bm25_tf(1, 1, HUGE), "statistics", id="bm25_tf-avgdl"),
        pytest.param(lambda: bm25_tf(1, 1, 1, k1=HUGE), "k1", id="bm25_tf-k1"),
        pytest.param(lambda: check_bm25_params(HUGE, 0.75), "k1", id="check_bm25_params-k1"),
        pytest.param(lambda: check_bm25_params(1.2, HUGE), "b", id="check_bm25_params-b"),
        pytest.param(lambda: lucene_length(HUGE), "length", id="lucene_length"),
        pytest.param(
            lambda: lucene_weighted_length({"body": HUGE}, {"body": 1.0}),
            "length",
            id="lucene_weighted_length-length",
        ),
        pytest.param(
            lambda: lucene_weighted_length({"body": 3}, {"body": HUGE}),
            "weight",
            id="lucene_weighted_length-weight",
        ),
        pytest.param(
            lambda: lucene_weighted_total({"body": HUGE}, {"body": 1.0}),
            "total lengths",
            id="lucene_weighted_total-total",
        ),
        pytest.param(
            # Times the weight, this total used to overflow into infinity.
            lambda: lucene_weighted_total({"body": 10**306}, {"body": 1000.0}),
            "total lengths",
            id="lucene_weighted_total-product",
        ),
        pytest.param(
            lambda: lucene_weighted_total({"body": 3}, {"body": HUGE}),
            "weight",
            id="lucene_weighted_total-weight",
        ),
    ],
)
def test_huge_numbers_get_a_value_error_not_an_overflow_error(call, problem):
    """Limits are compared before any conversion to float, which raises
    OverflowError for an int this large."""
    with pytest.raises(ValueError, match=problem):
        call()


TOO_LONG_TO_PRINT = 10**5000  # Python refuses to write out an int of over 4300 digits


@pytest.mark.parametrize(
    ("call", "message"),
    [
        pytest.param(lambda: bm25_idf(TOO_LONG_TO_PRINT, 1), "need 0 < df", id="bm25_idf"),
        pytest.param(lambda: tfidf_idf(10, TOO_LONG_TO_PRINT), "need 0 < df", id="tfidf_idf"),
        pytest.param(lambda: tfidf_tf(TOO_LONG_TO_PRINT), "tf must be", id="tfidf_tf"),
        pytest.param(lambda: bm25_tf(1, TOO_LONG_TO_PRINT, 1), "invalid statistics", id="bm25_tf"),
        pytest.param(
            lambda: check_bm25_params(TOO_LONG_TO_PRINT, 0.75),
            "need 0 <= k1",
            id="check_bm25_params",
        ),
        pytest.param(
            lambda: lucene_length(TOO_LONG_TO_PRINT), "length must be", id="lucene_length"
        ),
    ],
)
def test_ints_too_long_to_print_still_get_the_checks_own_message(call, message):
    """The message shows such an int by its size: writing it out would raise
    Python's own ValueError instead, which hides what was wrong."""
    with pytest.raises(ValueError, match=message) as error:
        call()
    assert "an int of 16610 bits" in str(error.value)


def test_counts_and_frequencies_stop_at_the_largest_java_int():
    assert bm25_idf(JAVA_INT_MAX, 1) > bm25_idf(JAVA_INT_MAX, JAVA_INT_MAX) > 0
    assert tfidf_idf(JAVA_INT_MAX, 1) == pytest.approx(math.log(JAVA_INT_MAX))
    assert tfidf_tf(JAVA_INT_MAX) == pytest.approx(math.log1p(JAVA_INT_MAX))
    assert 0 < bm25_tf(JAVA_INT_MAX, JAVA_INT_MAX, 1) < DEFAULT_K1 + 1
    calls: list[Callable[[], object]] = [
        lambda: bm25_idf(JAVA_INT_MAX + 1, 1),
        lambda: tfidf_idf(JAVA_INT_MAX + 1, 1),
        lambda: tfidf_tf(JAVA_INT_MAX + 1),
        lambda: bm25_tf(JAVA_INT_MAX + 1, 1, 1),
        lambda: bm25_tf(1, JAVA_INT_MAX + 1, 1),
        lambda: lucene_length(JAVA_INT_MAX + 1),
    ]
    for call in calls:
        with pytest.raises(ValueError, match=str(JAVA_INT_MAX)):
            call()


def test_total_lengths_stop_at_the_largest_java_long():
    """Lucene adds weighted totals into a Java long, and casting a double to
    a long in Java stops at the largest long."""
    assert bm25_tf(1, 1, JAVA_LONG_MAX) > 0
    assert lucene_weighted_total({"body": JAVA_LONG_MAX}, {"body": 1000.0}) == JAVA_LONG_MAX
    with pytest.raises(ValueError, match="avgdl"):
        bm25_tf(1, 1, JAVA_LONG_MAX + 1)
    with pytest.raises(ValueError, match="total lengths"):
        lucene_weighted_total({"body": JAVA_LONG_MAX + 1}, {"body": 1.0})


# ---------- Lucene's one-byte document lengths ----------


def _long_to_int4(value: int) -> int:
    """Lucene's SmallFloat.longToInt4, line by line: 4 significant bits."""
    bits = value.bit_length()
    if bits < 4:
        return value
    shift = bits - 4
    return (value >> shift) & 0x07 | (shift + 1) << 3


def _int4_to_long(encoded: int) -> int:
    """Lucene's SmallFloat.int4ToLong."""
    shift = (encoded >> 3) - 1
    return encoded & 0x07 if shift == -1 else (encoded & 0x07 | 0x08) << shift


# 255 - longToInt4(Integer.MAX_VALUE): the byte values left for exact lengths.
_FREE_VALUES = 255 - _long_to_int4(2**31 - 1)


def lucene_reference(length: int) -> int:
    """SmallFloat.byte4ToInt(SmallFloat.intToByte4(length)), ported literally."""
    if length < _FREE_VALUES:
        return length
    encoded = _FREE_VALUES + _long_to_int4(length - _FREE_VALUES)
    assert encoded <= 255  # it fits in one byte
    return _FREE_VALUES + _int4_to_long(encoded - _FREE_VALUES)


def test_the_reference_port_keeps_24_exact_values():
    assert _FREE_VALUES == 24


@pytest.mark.parametrize(
    ("length", "stored"),
    [(0, 0), (23, 23), (24, 24), (40, 40), (41, 40), (42, 42), (43, 42), (375, 344), (1110, 1048)],
)
def test_lucene_length_examples(length, stored):
    assert lucene_length(length) == stored


def test_lucene_length_matches_lucene_for_every_small_length():
    assert [lucene_length(n) for n in range(5000)] == [lucene_reference(n) for n in range(5000)]


@given(st.integers(min_value=0, max_value=2**31 - 1))
def test_lucene_length_matches_lucene_for_any_int(length):
    stored = lucene_length(length)
    assert stored == lucene_reference(length)
    assert lucene_length(stored) == stored  # storing again changes nothing
    assert length * 7 / 8 < stored <= length or stored == length == 0  # loses under 1/8


def test_lucene_length_never_reorders_lengths():
    stored = [lucene_length(n) for n in range(3000)]
    assert stored == sorted(stored)


@pytest.mark.parametrize("bad", [-1, 1.5, True, "3", None])
def test_lucene_length_rejects_non_lengths(bad):
    with pytest.raises(ValueError, match="length"):
        lucene_length(bad)


# ---------- 32-bit floats, as Java computes them ----------


def test_float32_rounds_to_the_nearest_32_bit_float():
    assert float32(1.7) == 1.7000000476837158
    assert float32(0.5) == 0.5
    assert float32(float32(1.3)) == float32(1.3)


def test_float32_breaks_ties_to_even_like_java():
    assert float32(1 + 2**-24) == 1.0  # halfway: round to the even neighbour
    assert float32(1 + 3 * 2**-24) == 1 + 2**-22


@pytest.mark.parametrize("bad", ["1.5", None, True])
def test_float32_needs_a_number(bad):
    with pytest.raises(TypeError, match="float32 needs"):
        float32(bad)


def test_float32_overflows_to_infinity_like_java():
    assert float32(1e39) == math.inf
    assert float32(-1e39) == -math.inf
    assert float32(math.inf) == math.inf


@pytest.mark.parametrize("big", [10**39, HUGE])
def test_float32_turns_ints_too_large_for_it_into_infinity(big):
    """struct refuses such an int with struct.error, not OverflowError."""
    assert float32(big) == math.inf
    assert float32(-big) == -math.inf


# ---------- combined_fields: weighted lengths and totals ----------


def test_one_field_of_weight_one_is_just_the_stored_length():
    weights = {"body": 1.0}
    assert all(lucene_weighted_length({"body": n}, weights) == lucene_length(n) for n in range(600))


def test_weighted_length_is_summed_in_32_bit_floats():
    """Title 2 words at 1.7, body 17 words at 1.3: exactly 3.4 + 22.1 = 25.5,
    which rounds up to 26. In 32-bit floats the sum is a hair under 25.5, so
    Lucene stores 25, and so must we."""
    weights = {"title": 1.7, "body": 1.3}
    assert math.isclose(1.7 * 2 + 1.3 * 17, 25.5)
    assert lucene_weighted_length({"title": 2, "body": 17}, weights) == 25
    # The rounded sum is then stored in one byte, like any length. Title 19
    # and body 277 (stored as 264) give a hair under 375.5: 375, stored as 344.
    assert lucene_weighted_length({"title": 19, "body": 277}, weights) == 344


def test_weighted_length_stops_at_the_largest_java_int():
    """Lucene rounds the weighted length with Java's Math.round, whose int
    result stops at 2**31 - 1, so a longer length is stored like that one."""
    biggest = lucene_length(JAVA_INT_MAX)
    assert biggest == 2_013_265_944
    # 2,400,001 words are stored as 2,359,320; times 1000 that passes 2**31 - 1.
    assert lucene_weighted_length({"body": 2_400_001}, {"body": 1000.0}) == biggest
    # 2,000,000 words are stored as 1,966,104; times 1000 that stays below it.
    assert lucene_weighted_length({"body": 2_000_000}, {"body": 1000.0}) == 1_879_048_216


def test_weighted_length_ignores_fields_without_a_weight():
    lengths = {"title": 5, "body": 7}
    assert lucene_weighted_length(lengths, {"title": 2.0}) == 10


def test_weighted_total_drops_the_fraction_after_each_field():
    weights = {"title": 1.7, "body": 1.3}
    assert math.isclose(29452 * 1.3 + 357 * 1.7, 38894.5)
    assert lucene_weighted_total({"body": 29452, "title": 357}, weights) == 38893


def test_weighted_total_with_whole_weights_is_exact():
    weights = {"title": 3.0, "body": 1.0}
    assert lucene_weighted_total({"title": 120, "body": 4567}, weights) == 4927


@pytest.mark.parametrize(
    ("lengths", "weights", "error"),
    [
        ([3], {"body": 1.0}, TypeError),  # lengths are not a mapping
        ({"body": 3}, [("body", 1.0)], TypeError),  # nor are the weights
        ({"body": 3}, {}, TypeError),  # nothing is weighted
        ({"body": 3}, {"title": 1.0}, ValueError),  # a weighted field without a length
        ({"body": 3}, {"body": "2"}, TypeError),
        ({"body": 3}, {"body": True}, TypeError),
        ({"body": 3}, {"body": MIN_FIELD_WEIGHT - 0.5}, ValueError),
        ({"body": 3}, {"body": MAX_FIELD_WEIGHT + 1}, ValueError),
        ({"body": 3}, {"body": math.nan}, ValueError),
    ],
)
def test_weighted_lengths_and_totals_check_their_weights(lengths, weights, error):
    with pytest.raises(error, match="weight"):
        lucene_weighted_length(lengths, weights)
    with pytest.raises(error, match="weight"):
        lucene_weighted_total(lengths, weights)


@pytest.mark.parametrize("bad", [-1, 1.5, "3", True])
def test_weighted_lengths_and_totals_check_their_lengths(bad):
    with pytest.raises(ValueError, match="length"):
        lucene_weighted_length({"body": bad}, {"body": 1.0})
    with pytest.raises(ValueError, match="total lengths"):
        lucene_weighted_total({"body": bad}, {"body": 1.0})


# ---------- BM25 in 32-bit floats, step by step, as Lucene computes it ----------
#
# Each example below picks values where rounding only once, at the end, gives
# the neighbouring 32-bit float instead: so each would fail if a step lost
# its rounding.


def test_a_phrase_idf_adds_its_terms_32_bit_idfs():
    """Lucene rounds each term's idf to 32 bits before adding them."""
    idfs = bm25_idf(3, 1), bm25_idf(3, 3)
    assert _lucene_idf(3, (1, 3)) == float32(float32(idfs[0]) + float32(idfs[1]))
    assert _lucene_idf(3, (1, 3)) == float32(1.1143606) != float32(sum(idfs))
    assert _lucene_idf(3, (1,)) == float32(idfs[0])  # a single term


def test_the_weight_is_idf_times_one_plus_k1():
    """Elasticsearch passes 1 + k1 to Lucene as a boost: its _explain shows "boost 2.2"."""
    idf = float32(1.1143606)
    assert _lucene_weight(idf, 1.2) == float32(float32(2.2) * idf)
    assert _lucene_weight(idf, 0.0) == idf


def test_a_boost_multiplies_one_plus_k1_before_the_idf():
    """Lucene merges a word that a query holds 3 times into one clause with
    boost 3: Elasticsearch's _explain shows "boost 6.6000004", 3 * 2.2 in 32 bits."""
    idf = float32(1.3862944)
    assert float32(3 * float32(2.2)) == float32(6.6000004)
    assert _lucene_weight(idf, 1.2, 3) == float32(float32(6.6000004) * idf)
    assert _lucene_weight(idf, 1.2, 1) == _lucene_weight(idf, 1.2)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (1.2, float32(1.2)),  # not halfway: the same as float32
        (1 + 2**-24, 1 + 2**-23),  # text "1.0000000596046448": above halfway, up
        (1 + 3 * 2**-24, 1 + 2**-23),  # text "1.0000001788139343": below halfway, down
        (16777217.0, 16777216.0),  # text exactly halfway: ties to even, as in Java
        (3 * 2**-150, 2**-149),  # between the two smallest floats; text below halfway
        (3, 3.0),
    ],
)
def test_parameters_are_read_from_their_text_as_java_reads_it(value, expected):
    """Elasticsearch gets k1, b and weights as decimal text and rounds the text
    to 32 bits once. Rounding the 64-bit float instead differs only when it
    lies exactly halfway between two 32-bit floats."""
    assert _from_text32(value) == expected


def test_k1_b_and_weights_are_read_from_their_text():
    """float32(1 + 2**-24) is 1.0 (ties to even), but Java reads its text up."""
    idf = float32(1.5)
    assert _lucene_weight(idf, 1 + 2**-24) == float32(float32(2 + 2**-23) * idf)
    halfway_b = _lucene_norm_inverses([1, 13], 10.0, 1.2, 0.5 + 2**-25)
    assert halfway_b == _lucene_norm_inverses([1, 13], 10.0, 1.2, 0.5 + 2**-24)
    assert halfway_b != _lucene_norm_inverses([1, 13], 10.0, 1.2, 0.5)


def test_weighted_counts_are_rounded_before_they_are_added():
    """Body 1 time at 1.3, title 3 times at 1.7: exactly 6.4. Lucene rounds
    each product to a 32-bit float, then their sum: 6.4000006, the next
    32-bit float up from 6.4."""
    assert _lucene_freqs([[1], [3]], [1.3, 1.7]) == [float32(6.4000006)]
    assert float32(float32(1.3) * 1 + float32(1.7) * 3) == float32(6.4)
    assert _lucene_freqs([[0, 2, 1], [1, 0, 0]], [1.0, 3.0]) == [3.0, 2.0, 1.0]


@given(
    st.lists(st.tuples(st.integers(0, 10_000), st.integers(0, 10_000)), min_size=1),
    st.tuples(st.floats(1, 1000), st.floats(1, 1000)),
)
def test_lucene_freqs_match_rounding_one_value_at_a_time(rows, weights):
    expected = []
    for counts in rows:
        freq = 0.0
        for count, weight in zip(counts, weights, strict=True):
            freq = float32(freq + float32(float32(weight) * count))
        expected.append(freq)
    columns = [[row[0] for row in rows], [row[1] for row in rows]]
    assert _lucene_freqs(columns, weights) == expected


def test_the_norm_inverse_rounds_every_step():
    """1 / (1.2 * (0.25 + 0.75 * 1 / 4)) is 1.9047619 rounded once; Lucene's
    steps give the 32-bit float below it."""
    assert _lucene_norm_inverses([1], 4.0, 1.2, 0.75) == [float32(1.9047618)]
    assert float32(1 / (1.2 * (1 - 0.75 + 0.75 * 1 / 4.0))) == float32(1.9047619)


@given(
    st.lists(st.integers(0, JAVA_INT_MAX), min_size=1),
    st.floats(min_value=1, max_value=1e9, width=32),
    st.floats(min_value=0, max_value=MAX_K1),
    st.floats(min_value=0, max_value=1),
)
def test_norm_inverses_of_many_lengths_match_rounding_one_step_at_a_time(lengths, avgdl, k1, b):
    """array("f") rounds a whole list at once; it must give the same bits as
    float32() after every step, for one length at a time."""
    k1_32, b_32 = float32(k1), float32(b)

    def one(length: int) -> float:
        share = float32(float32(b_32 * float32(length)) / avgdl)
        divisor = float32(k1_32 * float32(float32(1 - b_32) + share))
        return math.inf if divisor == 0 else float32(1 / divisor)

    assert _lucene_norm_inverses(lengths, avgdl, k1, b) == [one(length) for length in lengths]


@given(
    st.lists(st.tuples(st.integers(0, 10**6), st.integers(0, 10**6)), min_size=1),
    st.floats(MIN_FIELD_WEIGHT, MAX_FIELD_WEIGHT),
    st.floats(MIN_FIELD_WEIGHT, MAX_FIELD_WEIGHT),
)
def test_weighted_lengths_of_many_documents_match_one_at_a_time(rows, body, title):
    weights = {"body": body, "title": title}
    expected = [lucene_weighted_length({"body": b, "title": t}, weights) for b, t in rows]
    columns = [[b for b, _ in rows], [t for _, t in rows]]  # in field name order
    assert _lucene_weighted_lengths(columns, [body, title]) == expected


@pytest.mark.parametrize(("length", "k1", "b"), [(7, 0.0, 0.75), (0, 1.2, 1.0), (7, 1e-50, 0.5)])
def test_the_norm_inverse_is_infinite_when_its_divisor_is_zero(length, k1, b):
    """Java's division by a 32-bit zero gives infinity, where Python's raises.
    (1e-50 is 0 as a 32-bit float.) A clause then scores its whole weight."""
    [inverse] = _lucene_norm_inverses([length], 4.0, k1, b)
    assert inverse == math.inf
    assert _lucene_bm25(2.5, [3.0], [inverse]) == [2.5]


@given(
    st.floats(min_value=0, max_value=100, width=32),
    st.lists(
        st.tuples(
            st.floats(min_value=1, max_value=1e7, width=32),
            st.floats(min_value=0, max_value=1e6, width=32) | st.just(math.inf),
        )
    ),
)
@example(1.068413496017456, [(2.5, 0.4261632263660431)])  # 0.5511242, or 0.55112416 unrounded
def test_lucene_bm25_matches_rounding_one_value_at_a_time(weight, rows):
    """array("f") rounds a whole list at once; it must give the same bits as
    float32() after every step. The example needs freq * normInverse rounded
    before 1 is added."""
    expected = [
        float32(weight - float32(weight / float32(1 + float32(freq * inverse))))
        for freq, inverse in rows
    ]
    freqs = [freq for freq, _ in rows]
    inverses = [inverse for _, inverse in rows]
    assert _lucene_bm25(weight, freqs, inverses) == expected


# ---------- BM25 parameters ----------


@pytest.mark.parametrize(("k1", "b"), [(0, 0), (1.2, 0.75), (100, 1)])
def test_bm25_params_accept_sensible_values(k1, b):
    check_bm25_params(k1, b)


@pytest.mark.parametrize(
    ("k1", "b"),
    [(math.inf, 0.75), (math.nan, 0.75), (-1, 0.75), (1.2, -0.1), (1.2, 1.1), (1.2, math.nan)],
)
def test_bm25_params_reject_the_rest(k1, b):
    with pytest.raises(ValueError, match="k1"):
        check_bm25_params(k1, b)


def test_k1_is_bounded_so_32_bit_scores_stay_finite():
    """3e38 is still a finite 32-bit float, but (1 + k1) * idf would not be."""
    check_bm25_params(MAX_K1, 0.75)
    for too_large in (MAX_K1 * 10, 3e38):
        with pytest.raises(ValueError, match=r"k1 <= 1e\+30"):
            check_bm25_params(too_large, 0.75)


@pytest.mark.parametrize("avgdl", [0.5, 1e-300])
def test_bm25_tf_needs_an_average_length_of_at_least_1(avgdl):
    """Lucene's statistics never give less: every document they count has a
    term. With k1 = 0 and avgdl = 1e-300, dl / avgdl overflowed and the
    value was NaN."""
    with pytest.raises(ValueError, match="avgdl"):
        bm25_tf(1, 2e9, avgdl, k1=0)
    assert bm25_tf(1, 2e9, 1, k1=0) == 1.0


@given(
    st.floats(0, JAVA_INT_MAX),
    st.floats(0, JAVA_INT_MAX),
    st.floats(1, 2.0**63 - 1024),  # the largest float that is not above JAVA_LONG_MAX
    st.floats(0, MAX_K1),
    st.floats(0, 1),
)
def test_bm25_tf_is_finite_for_every_allowed_input(tf, dl, avgdl, k1, b):
    """Never NaN or infinity, and never above k1 + 1, give or take rounding."""
    value = bm25_tf(tf, dl, avgdl, k1=k1, b=b)
    assert 0 <= value <= (k1 + 1) * (1 + 1e-12)
