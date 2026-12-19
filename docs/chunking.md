# Chunking Design — `policy-intel`

> **Goal:** Turn `documents.parsed_content` (clean Markdown) into lean, self-contained chunks for both BM25 (`chunks_fts`) and vector search (`chunks_vec`), without losing structure or silently truncating embeddings.

---

## 1. Core Parameters (v1 Defaults)

Instead of pulling in a heavy tokenizer dependency, we approximate `1 token ≈ 4 characters` for v1:

- **Target chunk size:** `~2,000 chars` (~500 tokens)
- **Overlap between adjacent prose chunks:** `~250 chars` (~60 tokens)
- **Hard ceiling for oversized blocks (including tables):** `~2,400 chars` (~600 tokens) — safely under typical embedding model context limits so nothing gets silently truncated at embedding time.

*(We can store these as constants in `config.py` or default arguments in `chunker.py`.)*

---

## 2. Step-by-Step Pipeline (Natural Language)

### Step A: Normalize & Clean Image URLs
Before splitting, replace every Markdown image tag with a URL-free placeholder:
- `![alt text](https://...)` → `[Image: alt text]`
- `![](https://...)` → `[Image]`

**Why:** CDN URLs inflate token counts and pollute BM25/vector scores. Keeping `[Image]` signals to the agent that visual context exists in the full release (accessible via `get_full_release()`).

---

### Step B: Split Into Atomic Blocks
Walk the Markdown line by line and group it into atomic blocks:
1. **Blank lines** end the current block.
2. **Markdown headings** (`#`, `##`, `###`, …) are their own block.
3. **Markdown tables** (consecutive lines starting and ending with `|`) stay glued together as a single block.
4. **Everything else** (paragraphs, bullet lists, numbered lists) is grouped into a paragraph/list block.

*(Optional guard: normalize stray `\r\n` line endings and ignore empty blocks.)*

---

### Step C: Protect Against Oversized Blocks
Normally we try to keep every block whole. When a single block exceeds the **hard ceiling** (`~2,400 chars`):

1. **Oversized Markdown Table (Header-Preserving Row Split)**
   - Separate the table's **header** (the first row + separator row `| --- | --- |`) from its **data rows**.
   - Pack data rows sequentially into chunks until adding the next row would exceed the target size.
   - **Prepend the header + separator row to every sub-chunk.**
   - **Result:** Every table chunk is a valid, self-contained Markdown table with full column context—never sliced mid-row, never silently truncated by the embedder.
   - *Edge case (malformed table):* If a table has no separator row, split by lines without assuming a header.
   - *Edge case (oversized single row / cell):* If a single row (with or without its header) exceeds the hard ceiling, split that row's text using the prose splitter (sentence → word → hard-character fallback), prepending the header + separator row when there is enough room so the sub-chunk stays strictly within the hard ceiling.

2. **Oversized Paragraph / List**
   - Split on sentence boundaries first (`. `, `? `, `! `), or newlines for bullet lists.
   - If a single sentence is still longer than the hard ceiling, split on word boundaries.
   - **Adversarial fallback (huge single word):** If a single token/word exceeds the hard ceiling, hard-slice it at `max_chars` so no chunk can ever exceed the ceiling.

---

### Step D: Pack Blocks Into Chunks (With Heading & Overlap Rules)
Walk through the blocks in order, filling a current chunk buffer:

1. **Heading rule (multi-level stack):** Track a stack of active heading levels (`#` … `######`). On a new heading, pop any level `>=` the new heading's level, push the new heading, and join with `" > "` (e.g., `Semiconductor Mission > Design Pillar`). Flush before a new heading so it stays attached to the section it introduces. Sub-heading chunks prepend their parent path (`[Section: Semiconductor Mission]`), and continuation chunks within a multi-chunk section prepend the full active path (`[Section: Semiconductor Mission > Design Pillar]`).
2. **Fit check:** If adding the next block keeps the chunk within the target size (`~2,000 chars`), append it (separated by `\n\n`).
3. **Flush & overlap:** If adding the next block would exceed the target size:
   - Flush the current chunk to the output list.
   - Carry over complete trailing **sentences** (up to `~250 chars`) into the start of the next chunk **only for prose**.
   - **No overlap for tables:** Don't repeat raw table rows or prepend trailing prose sentences onto a table sub-chunk—table sub-chunks already get their own header row from Step C.
4. **Tiny trailing chunk merge:** If the final chunk is `< 200 chars` and merging it with the previous chunk stays `<= hard ceiling` (`~2,400 chars`), merge them into the previous chunk.

---

## 3. Edge Cases to Cover in Tests

| Case | Expected Behavior |
|---|---|
| Empty / whitespace-only document | Return `[]` |
| Short release (< target size) | Return 1 chunk containing the whole cleaned release |
| Release with `![](https://...)` and `![chart](https://...)` | URLs removed; replaced with `[Image]` and `[Image: chart]` |
| Normal Markdown table (fits in target size) | Kept completely intact inside a single chunk |
| Huge Markdown table (exceeds hard ceiling) | Split by rows; **every** sub-chunk repeats the header + separator row |
| Huge single paragraph (no blank lines) | Split cleanly at sentence/word boundaries |
| Heading before a new section | Heading stays with its following paragraph, not orphaned at end of previous chunk |
| Deterministic output | Running the chunker twice on the same text produces byte-for-byte identical chunks |

---

## 4. Finalized Decisions

1. **Heading context prefix:** Yes — prepend `[Section: <heading>]` to continuation chunks within a multi-chunk section.
2. **Tiny trailing chunk:** Yes — merge the final chunk into the previous chunk if it is `< 200 chars` and the merged chunk stays `<= hard ceiling`.
3. **Overlap unit:** Sentence-based (carry over complete trailing sentences up to `overlap_chars`).
4. **Oversized row / cell & huge word protection:** Fall back to sentence → word → hard-character slicing at `max_chars` so adversarial/giant inputs never bypass the ceiling.
