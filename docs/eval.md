# Evaluation Guide

How the database snapshot was created, golden eval samples authored. And how to run benchmarks, and interpret the retrieval metrics.

---

## Files & Commands

| File                                    | Purpose                                                                                                                                        |
| --------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| `data/eval_snapshot.db`                 | Frozen, gitignored SQLite snapshot so eval runs stay reproducible as live ingestion grows.                                                     |
| `scripts/export_preview.py`             | Standalone read-only exporter turning `data/eval_snapshot.db` into browsable Markdown (`data/preview/_index.md`).                              |
| `scripts/build_golden_set.py`           | Low-friction authoring helper (plain triple-quoted globals) that validates `EXPECTED_DOCS`, skips duplicates, and appends samples to the json. |
| `src/policy_intel/eval/golden_set.json` | Single source of truth for hand-authored eval samples (`q001`–`q015`: 12 answerable, 3 unanswerable).                                          |
| `src/policy_intel/eval/harness.py`      | Reusable benchmark logic (`load_and_resolve_eval_samples`, `eval_retrieval`, `format_retrieval_summary`).                                      |
| `scripts/run_eval.py`                   | CLI entrypoint running `vector_only`, `bm25_only`, and `hybrid_rrf` against the same snapshot and golden set.                                  |

### Quick workflow

```bash
# 1. Freeze a WAL-safe snapshot (never commit anything inside data/)
sqlite3 data/policy_intel.db "VACUUM INTO 'data/eval_snapshot.db';"

# 2. Export rendered Markdown previews for manual browsing (using _index.md)
uv run python scripts/export_preview.py

# 3. After editing the globals in scripts/build_golden_set.py, append the new sample
uv run python scripts/build_golden_set.py

# 4. Run retrieval benchmarks
uv run python scripts/run_eval.py
```

Optional flags on `scripts/run_eval.py`: `--db`, `--golden`, `--top-k`.

---

## Golden Set Schema

Every expected document is referenced using the DB's natural unique key (`UNIQUE(source, external_id)`) instead of SQLite's auto-increment `document_id`, so `golden_set.json` stays portable across DB rebuilds:

```json
{
  "id": "q001",
  "question": "The DPDP act is what?",
  "answerable": true,
  "expected_docs": [
    { "source": "pib", "external_id": "2354304" }
  ],
  "expected_answer_hint": "...",
  "notes": ""
}
```

- Unanswerable / refusal samples set `"answerable": false` and `"expected_docs": []`.
- At eval time, `harness.py` resolves each `(source, external_id)` against the target DB and prints a loud warning if any expected doc is missing (instead of silently scoring it as a retrieval miss).
- **Avoid anchoring bias:** questions are written by hand from the raw preview docs, never from agent outputs.

---

## Retrieval Metrics Explained

Retrieval evaluation runs on the answerable samples with `expected_doc_ids`. Before scoring, results are **deduped by `document_id` in first-seen rank order** so multiple chunks from the same release don't crowd out rank calculations.

### `Recall@k`
Fraction of expected documents found in the top `k` unique documents:

$$\text{Recall@k} = \frac{|\text{expected} \cap \text{retrieved}_{1..k}|}{|\text{expected}|}$$

- Single-doc sample: `1.0` if found, `0.0` if missed.
- Two-doc sample: `0.0`, `0.5`, or `1.0`.

### `Hit@k`
Binary per sample: `1.0` if **at least one** expected document appears in the top `k`, else `0.0`.

- On a **single** sample, `Hit@k` adds nothing beyond `Recall@k > 0`.
- When **averaged across samples**, `Hit@k` separates *partial hits* from *complete strike-outs* (`0` relevant docs found):

| Sample                   | Expected docs | Retriever A |  A Recall  |   A Hit    | Retriever B |  B Recall  |   B Hit    |
| ------------------------ | :-----------: | :---------: | :--------: | :--------: | :---------: | :--------: | :--------: |
| `q001` (DPDP)            |       1       |     1/1     |   `1.0`    |    `1`     |   **0/1**   |   `0.0`    |  **`0`**   |
| `q002` (NSM)             |       1       |     1/1     |   `1.0`    |    `1`     |     1/1     |   `1.0`    |    `1`     |
| `q010` (Surat + Banaras) |       2       |     1/2     |   `0.5`    |    `1`     |     2/2     |   `1.0`    |    `1`     |
| `q012` (CIL + ECL)       |       2       |     1/2     |   `0.5`    |    `1`     |     2/2     |   `1.0`    |    `1`     |
| **Average**              |       —       |      —      | **`0.75`** | **`1.00`** |      —      | **`0.75`** | **`0.75`** |

Both retrievers average `Recall@5 = 0.75`, but **A** never strikes out while **B** completely misses `q001`.

### `MRR` (Mean Reciprocal Rank)
Rewards pushing the **first** relevant document to the top of the list:

$$\text{RR} = \begin{cases} \frac{1}{\text{rank of first expected doc}} & \text{if found in top } k \\ 0 & \text{otherwise} \end{cases}$$

- Rank 1 → `1.00`, Rank 2 → `0.50`, Rank 3 → `0.33`, Rank 4 → `0.25`, Rank 5 → `0.20`, Missing → `0.00`.
- `Recall@k` and `Hit@k` treat rank #1 and rank #5 identically; `MRR` captures ranking quality.

### Why Not `Precision@k`?
Most eval samples have only **1** expected document. With fixed `top_k = 5`, even a perfect retriever placing that document at rank #1 scores `Precision@5 = 1/5 = 0.20`, making it noisy and misleading for RAG.

### `Avg ms`
Average query latency in milliseconds per sample. `scripts/run_eval.py` calls `embed_query("warmup")` once before timing so cold-start model loading does not skew the first strategy.

---

## Baseline Retrieval Results (`2026-12-26`)

```text
DB: data/eval_snapshot.db | docs=120 | range=2026-12-18T13:21:00Z..2026-12-23T16:33:00Z | missing_expected=0

Strategy             | Samples | Recall@5 |  Hit@5 |    MRR |   Avg ms
----------------------------------------------------------------------
vector_only          |      12 |    0.833 |  0.833 |  0.750 |    233.8
bm25_only            |      12 |    1.000 |  1.000 |  0.958 |      1.6
hybrid_rrf           |      12 |    1.000 |  1.000 |  0.917 |    235.8
```

**Why keep `hybrid` as the default?** Even though `bm25_only` scored slightly higher on MRR (`0.958` vs `0.917`) and was much faster (`1.6 ms` vs `235.8 ms`), this eval was run on a small set of queries where many questions had exact acronyms and keywords - which does not mean it will hold true for real-world usage. `SEARCH_MODE` stays configurable (`bm25`, `vector`, `hybrid`) so we can easily switch or re-benchmark as the eval set grows.

---

## Baseline Agent Eval Results (`2026-12-26`)

Local run (gitignored): `data/eval_runs/20261226T151357Z_both/` (`react_agent (hybrid)`, agent: `google/gemma-4-26b-a4b-it`, judge: `google/gemma-4-31b-it`).

| Metric                   | Value                                                |
| ------------------------ | ---------------------------------------------------- |
| Citation Recall          | `0.833`                                              |
| Faithfulness             | `1.000 (12/12)`                                      |
| Correctness              | `0.833 (10/12)`                                      |
| Refusal Accuracy         | `1.000 (3/3)`                                        |
| Judge Errors             | `0`                                                  |
| Avg Steps                | `2.00`                                               |
| Avg Latency              | `5196.3 ms`                                          |
| Agent Tokens (avg / sum) | `3486.0` / `52290` (`prompt=49604, completion=2686`) |
| Judge Tokens (avg / sum) | `2462.5` / `36938` (`prompt=36240, completion=698`)  |

### Findings (no code changes yet)
- **`q004` (NBA total):** Agent pulled the right document and all three figures, then failed the mental addition (`3,49,24,485` instead of `3,79,23,585`). We need a calculator tool.
- **`q007` (MoD on 23 Dec):** Agent searched `date_from: "2023-12-23", date_to: "2023-12-23"` (wrong year!) because `system_prompt.md` has no current date. It properly retried without `issuing_authority`, so the root cause is missing temporal context (`today's date`) rather than search itself.
- **`q009` (Egypt Defence Minister):** Judge scored `faithful=True, correct=True`, but `citation_recall=0.0` because the agent formatted multiple citations as `[DOC:63, DOC:38]` instead of separate `[DOC:63] [DOC:38]` tags.

---

## Eval Iterations (Baseline → Iteration 3)

**Iteration 2 (`ee8c129`, `git_dirty: false`)** — changes since baseline:
1. Grouped citation regex (`[DOC:63, DOC:38]`, `[DOC:7, 8]`) in `src/policy_intel/eval/harness.py`.
2. Injected `<context>Today's date (UTC): YYYY-MM-DD</context>` into the user prompt in `src/policy_intel/agent/loop.py` (keeps system prompt static for caching).
3. Added safe AST-based `calculate(expression)` tool in `src/policy_intel/agent/tools.py` + instruction in `src/policy_intel/agent/system_prompt.md`.
4. Set `LLM_TEMPERATURE=0.0`, `JUDGE_TEMPERATURE=0.0`, and logged `git_commit` + `git_dirty` in run metadata.
- *Remaining finding (`q001`):* agent cited `[102]` / `[93]` without the `DOC:` prefix (`citation_recall=0.0`).

**Iteration 3 (`5cdfd71`, `git_dirty: false`)** — added concrete `[DOC:42]` example in `src/policy_intel/agent/system_prompt.md`.

Local runs (gitignored): `data/eval_runs/20261226T185805Z_both/` (Iteration 2), `data/eval_runs/20261226T191944Z_both/` (Iteration 3).

| Metric                   |      Baseline      | Iteration 2 (`ee8c129`) | Iteration 3 (`5cdfd71`) |
| ------------------------ | :----------------: | :---------------------: | :---------------------: |
| Citation Recall          |      `0.833`       |         `0.917`         |       **`1.000`**       |
| Faithfulness             |  `1.000 (12/12)`   |     `1.000 (12/12)`     |   **`1.000 (12/12)`**   |
| Correctness              |  `0.833 (10/12)`   |     `1.000 (12/12)`     |   **`1.000 (12/12)`**   |
| Refusal Accuracy         |   `1.000 (3/3)`    |      `1.000 (3/3)`      |    **`1.000 (3/3)`**    |
| Judge Errors             |        `0`         |           `0`           |           `0`           |
| Avg Steps                |       `2.00`       |         `2.07`          |         `2.07`          |
| Avg Latency              |    `5196.3 ms`     |       `3754.2 ms`       |     **`3424.5 ms`**     |
| Agent Tokens (avg / sum) | `3486.0` / `52290` |   `4119.0` / `61785`    |   `4141.9` / `62128`    |
| Judge Tokens (avg / sum) | `2462.5` / `36938` |   `2535.5` / `38033`    |   `2535.3` / `38029`    |

> **Next honesty check:** This 15-sample set is now saturated (`100%`) — adding harder paraphrase, multi-hop, and date-range queries will keep the eval informative as the project grows.

---

## XPU Embedding Latency Check (`6ad1976`, `git_dirty: false`)

Local run (gitignored): `data/eval_runs/20261226T223909Z_both/` on Intel Arc Graphics (`device=xpu`, `torch==2.15.0+xpu`).

| Strategy      | Recall@5 |  Hit@5  |   MRR   | CPU Avg ms | XPU Avg ms  |
| ------------- | :------: | :-----: | :-----: | :--------: | :---------: |
| `vector_only` | `0.833`  | `0.833` | `0.750` |  `233.8`   | **`113.0`** |
| `bm25_only`   | `1.000`  | `1.000` | `0.958` |   `1.6`    |    `2.1`    |
| `hybrid_rrf`  | `1.000`  | `1.000` | `0.917` |  `235.8`   | **`91.3`**  |

- Stored CPU embeddings matched fresh XPU embeddings to `cos = 1.00000000` (and `max_abs_diff <= 4.8e-7`) — no re-embedding needed.
- Agent eval held **`1.000`** across Citation Recall, Faithfulness (`12/12`), Correctness (`12/12`), and Refusal Accuracy (`3/3`), with `judge_errors=0` and `issues: []`.

---

## Full December 2026 Corpus: Scale & Remote vs Local (`fa21a5d`, `git_dirty: false`)

Corpus (gitignored): `data/policy_intel.db` (`1,420` docs, `2026-12-01T03:43:00Z` → `2026-12-27T11:19:00Z`, `missing_expected=0`).
Local runs (gitignored): `data/eval_runs/20261227T121222Z_both/` (OpenRouter) and `data/eval_runs/20261227T121515Z_both/` (local), both judged by `google/gemma-4-31b-it` at `temperature=0.0`.

### Retrieval (120 docs → 1,420 docs)

| Strategy      | Recall@5 (120) | Recall@5 (1,420) | Hit@5 (120) | Hit@5 (1,420) | MRR (120) | MRR (1,420) | Avg ms (120, XPU) | Avg ms (1,420, XPU) |
| ------------- | :------------: | :--------------: | :---------: | :-----------: | :-------: | :---------: | :---------------: | :-----------------: |
| `vector_only` |    `0.833`     |     `0.542`      |   `0.833`   |    `0.583`    |  `0.750`  |   `0.542`   |      `113.0`      |       `131.5`       |
| `bm25_only`   |    `1.000`     |   **`0.875`**    |   `1.000`   |  **`0.917`**  |  `0.958`  |   `0.694`   |       `2.1`       |        `9.6`        |
| `hybrid_rrf`  |    `1.000`     |     `0.792`      |   `1.000`   |    `0.833`    |  `0.917`  | **`0.729`** |      `91.3`       |       `108.1`       |

### Agent: Remote vs Local (`fa21a5d`)

| Metric                | `google/gemma-4-26b-a4b-it` (OpenRouter) | `gemma-4-E2B-it` (Local) |
| --------------------- | :--------------------------------------: | :----------------------: |
| Citation Recall       |               **`0.792`**                |         `0.708`          |
| Faithfulness          |           **`1.000 (12/12)`**            |   **`1.000 (12/12)`**    |
| Correctness           |           **`0.833 (10/12)`**            |   **`0.833 (10/12)`**    |
| Refusal Accuracy      |            **`1.000 (3/3)`**             |    **`1.000 (3/3)`**     |
| Judge Errors          |                   `0`                    |           `0`            |
| Avg Steps             |                  `2.20`                  |        **`1.93`**        |
| Avg Prompt Tokens     |                 `6678.3`                 |         `4184.9`         |
| Avg Completion Tokens |               **`192.9`**                |         `1012.3`         |
| Avg Latency           |             **`3952.7 ms`**              |       `83650.4 ms`       |

### Findings
- **Scale exposed retrieval weaknesses:** `vector_only` dropped sharply (`0.833 → 0.542` Recall@5) at 1,420 docs. `hybrid_rrf` beat `bm25_only` on **MRR** (`0.729` vs `0.694`), while equal-weight RRF trailed `bm25_only` on **Recall@5** (`0.792` vs `0.875`) — next experiment to try is **weighted RRF**.
- **Local `gemma-4-E2B-it` matched `26b-a4b` on quality:** identical Faithfulness (`12/12`), Correctness (`10/12`), and Refusal Accuracy (`3/3`). The real gap is **latency (`83.7s` vs `4.0s`)** and **completion verbosity (`1012` vs `193` tokens/query)**.
