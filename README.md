# MiniSearch

A small search engine built from scratch in Python. It starts with keyword matching
and will grow into TF-IDF, BM25, semantic (embedding) search and hybrid search.

## Status
-  Document collection (add, get, duplicate and blank-input checks)
-  Keyword search ranked by number of matching query terms
-  Planned: TF-IDF, BM25, semantic search, hybrid search, CLI

## Setup
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -e ".[dev]"
    pytest