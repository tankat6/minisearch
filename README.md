# MiniSearch

A lightweight document search engine built in Python. Includes multiple ranking algorithms, an inverted index, exact phrase matching, and a REST API.

## Features

- **Keyword search** — Ranks documents by matching query terms.
- **Inverted index** — Maps terms to matching documents for faster lookups.
- **TF-IDF ranking** — Uses term frequency and inverse document frequency to calculate relevance.
- **BM25 ranking** — Scores results using term frequency, document frequency, and document length.
- **Exact phrase search** — Matches consecutive words in their original order.
- **REST API** — Exposes search functionality through FastAPI.

## Installation

Requires Python 3.11 or newer.

```bash
git clone https://github.com/tankat6/minisearch.git
cd minisearch

python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

On Windows PowerShell, activate the virtual environment with `.venv\Scripts\Activate.ps1` instead.

## Command-Line Demo

Run the interactive demo:

```bash
python demo.py
```

Example queries:

```text
Search: python
Search: java python
Search: "machine learning"
Search: quit
```

Normal queries use BM25 ranking. Queries enclosed in double quotes use exact phrase matching.

## REST API

Start the server:

```bash
python -m uvicorn minisearch.api:app --reload
```

By default, it runs at `http://127.0.0.1:8000`.

| Endpoint | Description |
|---|---|
| `GET /health` | Returns the service's health status |
| `GET /search?q=python` | Searches documents using BM25 |
| `GET /search?q="machine learning"` | Searches for an exact phrase |
| `GET /docs` | Interactive API documentation |

Example using curl:

```bash
curl "http://127.0.0.1:8000/search?q=python"
```

The search endpoint returns JSON containing the query and matching documents with their IDs, relevance scores, and text.

Currently, the API uses a small, hardcoded sample collection rather than accepting arbitrary document uploads.

## Testing

Run the test suite:

```bash
python -m pytest -q
```

The project currently has 73 passing tests covering document operations, indexing, ranking, phrase matching, and API behavior.

## Project Structure

```text
minisearch/
├── minisearch/
│   ├── api.py
│   ├── bm25.py
│   ├── documents.py
│   ├── indexed_search.py
│   ├── inverted_index.py
│   ├── keyword.py
│   ├── phrase_search.py
│   ├── tfidf.py
│   ├── tfidf_search.py
│   └── tokenizer.py
├── tests/
├── benchmarks/
├── demo.py
├── pyproject.toml
└── README.md
```

## Benchmark

An earlier benchmark compared linear keyword search with inverted-index keyword search on 5,001 documents.

| Method | Average query time |
|---|---:|
| Linear search | 2.6938 ms |
| Indexed search | 0.0015 ms |

This was approximately a 1,806× speedup for that specific query and dataset. The measurement excludes index construction and is not a general performance guarantee.

Run the benchmark with:

```bash
python -m benchmarks.compare_search
```

## Current Limitations

- The API searches a fixed collection of sample documents.
- Exact phrase matching scans documents rather than using a positional index.
- The inverted index is built in memory and is not persisted between runs.
- Semantic or embedding-based search is not implemented.
