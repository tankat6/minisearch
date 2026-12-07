
import unicodedata

import pytest

from minisearch.documents import DocumentCollection
from minisearch.inverted_index import InvertedIndex
from minisearch.tokenizer import tokenize


@pytest.mark.parametrize("text, expected", [
    ("Hello, World! Python 3", ["hello", "world", "python", "3"]),
    ("snake_case", ["snake", "case"]),
    ("don't", ["don", "t"]),
    ("3.14", ["3", "14"]),
    ("C++ and C#", ["c", "and", "c"]),
    ("  many   spaces\tand\nlines ", ["many", "spaces", "and", "lines"]),
])
def test_english_text(text, expected):
    assert tokenize(text) == expected


@pytest.mark.parametrize("text", ["", "   ", "!!!", "___", "-- ... --"])
def test_text_without_words_returns_empty_list(text):
    assert tokenize(text) == []


def test_accented_words_stay_whole():
    assert tokenize("Café naïve résumé Müller") == [
        "café", "naïve", "résumé", "müller",
    ]


def test_composed_and_decomposed_accents_match():
    composed = "naïve"
    decomposed = unicodedata.normalize("NFD", composed)

    assert composed != decomposed
    assert tokenize(decomposed) == tokenize(composed) == ["naïve"]


def test_accents_are_not_removed():
    assert tokenize("cafe") != tokenize("café")


@pytest.mark.parametrize("text, expected", [
    ("Привет, мир!", ["привет", "мир"]),
    ("Γειά σου κόσμε", ["γειά", "σου", "κόσμε"]),
    ("مرحبا بالعالم", ["مرحبا", "بالعالم"]),
    ("नमस्ते दुनिया", ["नमस्ते", "दुनिया"]),
    ("東京 タワー", ["東京", "タワー"]),
])
def test_non_english_text(text, expected):
    assert tokenize(text) == expected


def test_text_without_spaces_is_one_token():
    assert tokenize("東京タワー") == ["東京タワー"]


@pytest.mark.parametrize("upper, lower", [
    ("CAFÉ", "café"),
    ("MÜLLER", "müller"),
    ("ПРИВЕТ", "привет"),
    ("STRASSE", "Straße"),
    ("ΣΊΣΥΦΟΣ", "σίσυφος"),
])
def test_case_folding(upper, lower):
    assert tokenize(upper) == tokenize(lower)


def test_index_finds_non_english_documents():
    docs = DocumentCollection()
    docs.add("1", "Café Müller in Berlin")
    docs.add("2", "東京 タワー")
    docs.add("3", "Привет, мир!")

    index = InvertedIndex(docs)

    assert index.lookup("müller") == {"1"}
    assert index.lookup("東京") == {"2"}
    assert index.lookup("мир") == {"3"}
