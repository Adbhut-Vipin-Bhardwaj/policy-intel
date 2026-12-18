"""CLI entrypoint to run the PIB ingestion pipeline."""

import argparse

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
    args = parser.parse_args()

    stats = ingest_pib_releases(refetch_stored=args.refetch)
    print(
        f"PIB ingest complete: discovered={stats['discovered']}, "
        f"inserted={stats['inserted']}, skipped={stats['skipped']}"
    )


if __name__ == "__main__":
    main()

