
import math

import pytest

from minisearch.tfidf import (
    term_frequency,
    inverse_document_frequency,
    tfidf_score,
)


def test_term_frequency():
    assert term_frequency("cat dog cat", "cat") == pytest.approx(2 / 3)


def test_missing_term():
    assert term_frequency("cat dog", "bird") == 0.0


def test_empty_document():
    assert term_frequency("", "cat") == 0.0


def test_case_insensitive():
    assert term_frequency("Python python", "PYTHON") == 1.0


def test_idf_for_common_term():
    assert inverse_document_frequency(10, 10) == 1.0


def test_idf_for_rare_term():
    rare = inverse_document_frequency(10, 1)
    common = inverse_document_frequency(10, 9)
    assert rare > common


def test_idf_formula():
    expected = math.log(11 / 3) + 1
    assert inverse_document_frequency(10, 2) == pytest.approx(expected)


def test_invalid_document_counts():
    with pytest.raises(ValueError):
        inverse_document_frequency(5, 6)


def test_tfidf_score():
    expected = (2 / 3) * (math.log(11 / 3) + 1)
    assert tfidf_score("cat dog cat", "cat", 10, 2) == pytest.approx(expected)
