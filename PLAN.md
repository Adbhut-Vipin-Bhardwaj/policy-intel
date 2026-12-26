# PLAN.md — Policy Intelligence Agent Roadmap

## Architecture Summary
- **Bronze Layer (Disk):** Untouched raw HTML saved to `data/raw/pib/YYYY-MM-DD/{prid}.html`.
- **Silver Layer (SQLite):** `data/policy_intel.db` with `STRICT` tables, `WAL` mode, and `PRAGMA foreign_keys = ON`.
- **Decoupled Retrieval:** `documents.parsed_content` stores clean Markdown (with `![alt](url)` intact) for full reading; `chunks` stores lean, URL-free text (`[Image: alt]`) for BM25 + vector search.

---

## Milestone 1: Idempotent Ingestion Pipeline (Complete)
*Goal: Pull live PIB RSS releases, archive raw HTML, parse clean Markdown, and store in SQLite with zero duplicates on re-runs.*

- [x] **1.1 Database & Schema**
  - `src/policy_intel/storage/schema.sql` (`documents` table + `UNIQUE(source, external_id)` + authority/date indexes).
  - `src/policy_intel/storage/db.py` (`get_connection`, `init_db`).

- [x] **1.2 DB Repository Helpers (`src/policy_intel/storage/db.py`)**
  - Add `document_exists(conn, source: str, external_id: str) -> bool`.
  - Add `upsert_document(conn, doc: dict) -> int` using `INSERT INTO documents ... ON CONFLICT(source, external_id) DO UPDATE ...` (skipping update if `raw_content_hash` is unchanged).

- [x] **1.3 HTML-to-Markdown Parser (`src/policy_intel/ingestion/parser.py`)**
  - Input: Raw HTML string + URL. Output: Structured dict (`title`, `subtitle`, `issuing_authority`, `published_at`, `parsed_content`).
  - **Parsing Rules:**
    - Use `BeautifulSoup` + `markdownify` (preserve headings, bullet lists, and Markdown tables).
    - Strip `data:image/...` Base64 inline images and decorative site logos/icons; keep valid content image URLs (`![alt](https://...)`).
    - Strip trailing PIB officer sign-off initials (e.g., `***` followed by `MJPS/NSK/RK`).
    - Parse PIB's IST date string and convert to strict UTC ISO-8601 (`YYYY-MM-DDTHH:MM:SSZ`).
  - **Testability:** Must work purely offline on saved `.html` files in `data/raw/`.

- [x] **1.4 Two-Step RSS Fetcher (`src/policy_intel/ingestion/pib.py`)**
  - **Step 1 (Discover):** Fetch `https://www.pib.gov.in/RssMain.aspx?ModId=6&Lang=1&Regid=1&reg=1`, extract `(prid, title, url)`.
  - **Step 2 (Enrich):** For each `prid` where `document_exists()` is `False`:
    - Fetch HTML via `httpx` (with timeout + polite delay, e.g., `0.5s`).
    - Compute SHA-256 `raw_content_hash`.
    - Save raw HTML to `data/raw/pib/YYYY-MM-DD/{prid}.html`.
    - Parse via `parser.py` and save via `db.upsert_document()`.

- [x] **1.5 CLI Entrypoint & Verification (`scripts/run_ingest.py`)**
  - **Done Check:**
    1. Run `uv run python scripts/run_ingest.py` → inserts ~20–45 rows and saves raw HTML files.
    2. Run it a second time immediately → inserts **0 new rows** and makes **0 HTML network calls**.
    3. Inspect 2 rows in `sqlite3` to verify clean Markdown tables, no Base64 strings, no trailing initials, and valid UTC ISO-8601 dates.

- [x] **1.6 Stdlib Logging (`pib.py` + `run_ingest.py`)**
  - Use `logging.getLogger(__name__)` in library modules (`pib.py`, `parser.py`) to log retries and ingested/skipped counts without polluting `stdout`.
  - Configure `logging.basicConfig(...)` (with `--verbose` toggle) in CLI entrypoints (`scripts/run_ingest.py`).

---

## Milestone 2: Layout-Aware Chunking & Hybrid Search (Complete)
*Goal: Build naive vector search first, observe failure on ministry/date/acronym queries, then upgrade to Hybrid Search (Metadata Filter + BM25 + Vector).*

- [x] **2.1 Chunks Schema (`schema.sql` + `db.py`)**
  - Add `chunks` table (`id`, `document_id` with `ON DELETE CASCADE`, `chunk_index`, `chunk_text`).
  - Add `chunks_fts` (`FTS5` virtual table) for BM25 keyword search.
  - Load `sqlite-vec` and add `chunks_vec` (`vec0` virtual table) for vector embeddings.
  - Wrap document chunk regeneration in a single SQLite transaction.

- [x] **2.2 Layout-Aware Chunker (`src/policy_intel/retrieval/chunker.py`)**
  - Split `documents.parsed_content` by Markdown headings/paragraphs (~400–600 tokens with small overlap).
  - **Rule:** Never split a Markdown table (`| ... |`) in the middle.
  - **Rule:** Replace `![alt](https://...)` with `[Image: alt]` (or `[Image]`) in `chunk_text` so URLs don't pollute search scores while signaling the agent an image exists.

- [x] **2.3 Hybrid Search (`src/policy_intel/retrieval/search.py`)**
  - Implement `search_chunks(query, issuing_authority=None, date_from=None, date_to=None, top_k=5)`.
  - Combine filtered `FTS5` (BM25) results and filtered `sqlite-vec` results using **Reciprocal Rank Fusion (RRF)**.
  - **Done Check:** Verify an acronym query (e.g., `"PLI"`) and a ministry+date filtered query return the exact right release in Top 3.

---

## Milestone 3: Plain-Python Policy Agent (Complete)
*Goal: A transparent ~40-line ReAct tool-calling loop with strict citation enforcement.*

- [x] **3.1 Agent Tools (`src/policy_intel/agent/tools.py`)**
  - `search_releases(query: str, issuing_authority: str | None = None, date_from: str | None = None, date_to: str | None = None)` → returns top 5 chunks with `document_id`, `title`, `issuing_authority`, `published_at`, `snippet`.
  - `get_full_release(document_id: int)` → returns full `documents.parsed_content` (including tables and image URLs).

- [x] **3.2 ReAct Loop (`src/policy_intel/agent/loop.py`)**
  - Plain Python loop with `max_steps = 5` cap.
  - System prompt enforces:
    - Cite every factual claim with `[DOC:<document_id>]`.
    - If sources don't contain the answer, explicitly say `"Not found in ingested releases"`.
    - If a strict ministry filter returns 0 hits, broaden the search (`issuing_authority=None`).

---

## Milestone 4: Offline Eval Harness & Portfolio Polish (Complete)
*Goal: Hard before-and-after metrics for README.md and interviews.*

- [x] **4.1 Golden Eval Set (`src/policy_intel/eval/golden_set.json`)**
  - 15 real hand-authored questions covering: ministry/date-specific queries, exact acronyms, table numbers, cross-doc comparisons, and 3 unanswerable questions (to test refusal).

- [x] **4.2 Benchmark Runner (`src/policy_intel/eval/harness.py` + `scripts/run_eval.py`)**
  - Measure **Retrieval Recall@5** (Naive Vector vs. Hybrid RRF) using a pluggable `retrieve_fn` interface.
  - Measure **Citation Faithfulness** (LLM-as-a-Judge checking if every claim is supported by retrieved text), **Refusal Accuracy**, and **Latency**.
  - Print corpus stats (`doc_count`, date range, missing expected docs), a retrieval comparison table, and the agent eval summary to stdout.

---

## Future Scope (v2 — Do NOT Build Yet)
- Swap `storage/db.py` from SQLite to hosted Postgres (Supabase/Neon + `pgvector`).
- Add FastAPI backend + GitHub Actions daily cron + tablet-friendly web/Flutter UI.
- Optional: Decode Base64 images to local/S3 assets if real charts are ever dropped.
- Optional: Add a second source (RBI/SEBI) using the same `documents` table.
