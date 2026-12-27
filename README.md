# Policy Intelligence Agent

A local-first, plain-Python **Policy Intelligence Agent** that ingests Indian Press Information Bureau (PIB) press releases into SQLite (`data/policy_intel.db`) with raw HTML archival (`data/raw/pib/`), clean Markdown parsing, hybrid search (`FTS5` + `sqlite-vec`), and a plain-Python ReAct tool-calling loop.

## Setup

Requires Python 3.13+ and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync --extra cpu   # or: --extra xpu (Intel Arc/iGPU), --extra cuda (NVIDIA)
cp .env.example .env
```

> Use `uv run --extra <backend> ...` (or `uv run --no-sync ...`) so `uv run` doesn't swap out your chosen PyTorch wheel.

Set `LLM_BASE_URL`, `LLM_MODEL`, and `LLM_API_KEY` in `.env` (for example, OpenRouter by default or a local `llama.cpp` server). `.env` is gitignored. Optionally set `JUDGE_MODEL` (defaults to `google/gemma-4-31b-it`) and `SEARCH_MODE` (`hybrid` by default; also supports `bm25` or `vector`).

## Usage

### Ingest PIB Press Releases
Fetches the PIB RSS feed, downloads unseen releases, archives raw HTML under `data/raw/pib/YYYY-MM-DD/{prid}.html`, and stores parsed Markdown + UTC timestamps in `data/policy_intel.db`:

```bash
uv run --no-sync python scripts/run_ingest.py
```

To re-fetch already-stored PRIDs and update rows only when the raw HTML hash changes:

```bash
uv run --no-sync python scripts/run_ingest.py --refetch
```

> Note: We currently do not have option to refresh rows even when the raw HTML content is unchanged.

### Backfill Historical Releases
Backfill an inclusive IST date range via PIB's `allRel.aspx` archive page using the same idempotent fetch/archive/parse/upsert pipeline (supports `--refetch` and `--verbose`):

```bash
uv run --no-sync python scripts/run_backfill.py --from 2026-12-01 --to 2026-12-26
```

### Chunk & Embed Releases
Chunks `documents.parsed_content`, populates `chunks_fts` (BM25) and `chunks_vec` (embeddings), skipping already-indexed documents:

```bash
uv run --no-sync python scripts/run_index.py
```

Pass `--rebuild` to re-chunk and re-embed all stored documents.

### Run the Agent
One-shot question:

```bash
uv run --no-sync --env-file .env python scripts/run_agent.py "What was approved in the latest Cabinet meeting?"
```

Interactive terminal prompt (each question runs as a fresh, stateless conversation; streams tokens by default, pass `--no-stream` to disable, `--show-trace` to print tool calls, or `-v` for DEBUG logs):

```bash
uv run --no-sync --env-file .env python scripts/run_agent.py --show-trace
```

To use a local `llama.cpp` server instead of OpenRouter, update `.env`:

```bash
LLM_BASE_URL=http://localhost:8080/v1
LLM_MODEL=your-local-model
LLM_API_KEY=
```

### Run Evaluations
Run retrieval benchmarks (`vector_only` vs `bm25_only` vs `hybrid_rrf`, no LLM calls) against the local frozen snapshot `data/eval_snapshot.db`:

```bash
uv run --no-sync python scripts/run_eval.py
```

Run the end-to-end agent eval (LLM-as-a-Judge faithfulness, correctness, refusal accuracy, citation recall, and token usage) — or `--suite both` for retrieval + agent:

```bash
uv run --no-sync --env-file .env python scripts/run_eval.py --suite agent
```

See [docs/eval.md](docs/eval.md) for the snapshot workflow, authoring helpers (`scripts/export_preview.py`, `scripts/build_golden_set.py`), metrics, and baseline retrieval + agent eval results and findings. Each run also writes local, gitignored traces under `data/eval_runs/`.

### Run Tests

```bash
uv run --no-sync pytest -v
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
- `src/policy_intel/eval/` — Golden set (`golden_set.json`), reusable harness (`harness.py`), LLM judge (`judge.py`), and judge prompt Markdown files
- `scripts/` — CLI entrypoints (`run_ingest.py`, `run_backfill.py`, `run_index.py`, `run_agent.py`, `run_eval.py`, `export_preview.py`, `build_golden_set.py`)
- `docs/` — Design notes (`chunking.md`, `eval.md`)
- `tests/` — Offline unit tests (`pytest`)

## Status

**Done**
- Idempotent PIB RSS ingestion, date-range backfill (`scripts/run_backfill.py`), raw HTML archival, and clean Markdown parsing (UTC timestamps)
- Layout-aware chunking, auto `CUDA > XPU > CPU` embedding device selection (`cpu`/`xpu`/`cuda` extras), and configurable search (`hybrid` default, `bm25`, `vector` via `SEARCH_MODE`)
- Plain-Python ReAct agent loop with citation enforcement, safe AST `calculate` tool, UTC date context, `TokenUsage` tracking, and default SSE streaming (`--no-stream` to disable)
- Hand-authored 15-sample golden eval set (`src/policy_intel/eval/golden_set.json`), retrieval benchmark (`Recall@5`, `Hit@5`, `MRR`), and end-to-end agent eval with LLM-as-a-Judge (`1.000` across all metrics on 120 docs; `12/12` faithfulness, `10/12` correctness, `3/3` refusal accuracy at 1,420 docs for both OpenRouter `26b-a4b` and local `E2B` — see [docs/eval.md](docs/eval.md))

**To Do**
- Add harder paraphrase, multi-hop, and date-range eval samples and test weighted RRF at 1,420+ docs
- Automated scheduled ingestion (e.g. local cron/systemd timer or v2 GitHub Actions)
- Lightweight UI and multi-turn chat (helpful for interactive querying and eval curation)

