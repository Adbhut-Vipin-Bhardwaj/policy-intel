# Policy Intelligence Agent

A local-first, plain-Python **Policy Intelligence Agent** that ingests Indian Press Information Bureau (PIB) press releases into SQLite (`data/policy_intel.db`) with raw HTML archival (`data/raw/pib/`), clean Markdown parsing, hybrid search (`FTS5` + `sqlite-vec`), and a plain-Python ReAct tool-calling loop.

## Setup

Requires Python 3.13+ and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env
```

Set `LLM_BASE_URL`, `LLM_MODEL`, and `LLM_API_KEY` in `.env` (for example, OpenRouter by default or a local `llama.cpp` server). `.env` is gitignored.

## Usage

### Ingest PIB Press Releases
Fetches the PIB RSS feed, downloads unseen releases, archives raw HTML under `data/raw/pib/YYYY-MM-DD/{prid}.html`, and stores parsed Markdown + UTC timestamps in `data/policy_intel.db`:

```bash
uv run python scripts/run_ingest.py
```

To re-fetch already-stored PRIDs and update rows only when the raw HTML hash changes:

```bash
uv run python scripts/run_ingest.py --refetch
```

> Note: We currently do not have option to refresh rows even when the raw HTML content is unchanged.

### Chunk & Embed Releases
Chunks `documents.parsed_content`, populates `chunks_fts` (BM25) and `chunks_vec` (embeddings), skipping already-indexed documents:

```bash
uv run python scripts/run_index.py
```

Pass `--rebuild` to re-chunk and re-embed all stored documents.

### Run the Agent
One-shot question:

```bash
uv run --env-file .env python scripts/run_agent.py "What was approved in the latest Cabinet meeting?"
```

Interactive terminal prompt (each question runs as a fresh, stateless conversation; streams tokens by default, pass `--no-stream` to disable, `--show-trace` to print tool calls, or `-v` for DEBUG logs):

```bash
uv run --env-file .env python scripts/run_agent.py --show-trace
```

To use a local `llama.cpp` server instead of OpenRouter, update `.env`:

```bash
LLM_BASE_URL=http://localhost:8080/v1
LLM_MODEL=your-local-model
LLM_API_KEY=
```

### Run Tests

```bash
uv run pytest -v
```

### Inspect SQLite

```bash
sqlite3 data/policy_intel.db ".schema"
sqlite3 data/policy_intel.db "SELECT external_id, issuing_authority, published_at FROM documents LIMIT 5;"
```

## Project Layout

- `src/policy_intel/config.py` — Paths, feed URLs, embedding/search defaults, and LLM env config
- `src/policy_intel/storage/` — SQLite schema (`schema.sql`) and helpers (`db.py`)
- `src/policy_intel/ingestion/` — PIB RSS/HTML fetcher (`pib.py`) and offline HTML-to-Markdown parser (`parser.py`)
- `src/policy_intel/retrieval/` — Layout-aware chunker (`chunker.py`), embedder (`embedder.py`), and hybrid search (`search.py`)
- `src/policy_intel/agent/` — Tools (`tools.py`), OpenAI-compatible client (`llm.py`), ReAct loop (`loop.py`), and `system_prompt.md`
- `scripts/` — CLI entrypoints (`run_ingest.py`, `run_index.py`, `run_agent.py`)
- `docs/` — Design notes (`chunking.md`)
- `tests/` — Offline unit tests (`pytest`)

## Status

**Done**
- Idempotent PIB RSS ingestion, raw HTML archival, and clean Markdown parsing (UTC timestamps)
- Layout-aware chunking and hybrid search (`FTS5` BM25 + `sqlite-vec` with RRF and metadata filters)
- Plain-Python ReAct agent loop with citation enforcement and default SSE streaming (`--no-stream` to disable)

**To Do**
- Golden eval set and end-to-end benchmark runner
- Keep the database fresh, because RSS feed only has ~20 most recent releases, so we should we able to have some backfill method.
- Lightweight UI (helpful for interactive querying and eval curation later)

