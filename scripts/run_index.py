"""CLI entrypoint to chunk and embed stored documents into SQLite."""

import argparse
import logging

from policy_intel.retrieval.chunker import chunk_markdown
from policy_intel.retrieval.embedder import embed_texts
from policy_intel.storage.db import (
    get_connection,
    get_documents_for_indexing,
    init_db,
    replace_document_chunks,
)

logger = logging.getLogger(__name__)


def index_documents(*, rebuild: bool = False) -> dict[str, int]:
    """Chunk and embed documents missing chunks (or all documents if rebuild=True)."""
    init_db()
    with get_connection() as conn:
        docs = get_documents_for_indexing(conn, rebuild=rebuild)

    indexed = 0
    total_chunks = 0
    skipped_empty = 0

    for doc in docs:
        chunk_texts = chunk_markdown(doc["parsed_content"])
        if not chunk_texts:
            logger.warning("Skipping empty parsed_content for PRID %s", doc["external_id"])
            skipped_empty += 1
            continue

        embeddings = embed_texts(chunk_texts)
        payloads = [
            {"chunk_index": idx, "chunk_text": text, "embedding": vec}
            for idx, (text, vec) in enumerate(zip(chunk_texts, embeddings, strict=True))
        ]
        with get_connection() as conn:
            replace_document_chunks(conn, doc["id"], payloads)

        indexed += 1
        total_chunks += len(payloads)
        logger.debug("Indexed PRID %s (%d chunks)", doc["external_id"], len(payloads))

    return {
        "candidates": len(docs),
        "indexed": indexed,
        "chunks": total_chunks,
        "skipped_empty": skipped_empty,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Chunk and embed stored documents.")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Re-chunk and re-embed all documents, not just unindexed ones.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable DEBUG logging.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    stats = index_documents(rebuild=args.rebuild)
    print(
        f"Indexing complete: candidates={stats['candidates']}, "
        f"indexed={stats['indexed']}, chunks={stats['chunks']}, "
        f"skipped_empty={stats['skipped_empty']}"
    )


if __name__ == "__main__":
    main()

