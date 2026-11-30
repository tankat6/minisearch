
import math
from collections import Counter

from minisearch.tokenizer import tokenize


def term_frequency(text: str, term: str) -> float:
    words = tokenize(text)
    if not words:
        return 0.0

    normalized = tokenize(term)
    if len(normalized) != 1:
        return 0.0

    count = words.count(normalized[0])
    return count / len(words)


def inverse_document_frequency(
    total_docs: int, matching_docs: int
) -> float:
    if total_docs < 0 or matching_docs < 0:
        raise ValueError("document counts cannot be negative")

    if matching_docs > total_docs:
        raise ValueError("matching_docs cannot exceed total_docs")

    return math.log((total_docs + 1) / (matching_docs + 1)) + 1


def tfidf_score(
    text: str,
    term: str,
    total_docs: int,
    matching_docs: int,
) -> float:
    tf = term_frequency(text, term)
    idf = inverse_document_frequency(total_docs, matching_docs)
    return tf * idf
