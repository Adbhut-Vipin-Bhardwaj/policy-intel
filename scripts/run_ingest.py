"""CLI entrypoint to run the PIB ingestion pipeline."""

import argparse
import logging

from policy_intel.config import REFETCH_STORED_RELEASES
from policy_intel.ingestion.pib import ingest_pib_releases


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest PIB RSS press releases.")
    parser.add_argument(
        "--refetch",
        action="store_true",
        default=REFETCH_STORED_RELEASES,
        help="Re-fetch already-stored PRIDs to check for upstream HTML edits.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable DEBUG logging (including skipped PRIDs and HTTP logs).",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    if not args.verbose:
        # Suppress per-request httpx INFO logs unless debugging
        logging.getLogger("httpx").setLevel(logging.WARNING)

    stats = ingest_pib_releases(refetch_stored=args.refetch)
    print(
        f"PIB ingest complete: discovered={stats['discovered']}, "
        f"inserted={stats['inserted']}, skipped={stats['skipped']}"
    )


if __name__ == "__main__":
    main()

