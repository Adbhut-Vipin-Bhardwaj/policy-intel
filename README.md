# Policy Intelligence Agent

A local-first, plain-Python **Temporal Policy Intelligence Agent** that ingests Indian Press Information Bureau (PIB) press releases into SQLite (`data/policy_intel.db`) with raw HTML archival (`data/raw/pib/`), clean Markdown parsing, and hybrid retrieval (in progress).

## Setup

Requires Python 3.13+ and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
```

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

- `src/policy_intel/config.py` — Feed URLs, paths, timeouts, and retry settings
- `src/policy_intel/storage/` — SQLite schema (`schema.sql`) and helpers (`db.py`)
- `src/policy_intel/ingestion/` — PIB RSS/HTML fetcher (`pib.py`) and offline HTML-to-Markdown parser (`parser.py`)
- `scripts/run_ingest.py` — Ingestion CLI entrypoint
- `tests/` — Offline unit tests (`pytest`)

