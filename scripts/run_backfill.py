"""CLI entrypoint to backfill historical PIB press releases by IST date range.

Usage:
    uv run python scripts/run_backfill.py --from 2026-12-26 --to 2026-12-26
    uv run python scripts/run_backfill.py --from 2026-12-01 --to 2026-12-17 --verbose
"""

from __future__ import annotations

import argparse
from datetime import date
import logging

from policy_intel.ingestion.pib import backfill_pib_releases


def _parse_iso_date(raw: str) -> date:
    return date.fromisoformat(raw)


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill PIB releases across an IST date range.")
    parser.add_argument("--from", dest="start_date", type=_parse_iso_date, required=True)
    parser.add_argument("--to", dest="end_date", type=_parse_iso_date, required=True)
    parser.add_argument("--refetch", action="store_true", help="Re-fetch already-stored PRIDs.")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable DEBUG logs.")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)

    counts = backfill_pib_releases(
        args.start_date,
        args.end_date,
        refetch_stored=args.refetch,
    )
    print(
        f"Backfill complete ({args.start_date}..{args.end_date}): "
        f"discovered={counts['discovered']}, inserted={counts['inserted']}, skipped={counts['skipped']}"
    )


if __name__ == "__main__":
    main()

