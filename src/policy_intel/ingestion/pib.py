"""Network fetching for PIB RSS discovery and raw release HTML."""

from dataclasses import dataclass
from datetime import date, timedelta
import hashlib
import logging
from pathlib import Path
import time
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse
import xml.etree.ElementTree as ET

import httpx

from policy_intel.config import (
    DB_PATH,
    FETCH_DELAY_SECONDS,
    MAX_RETRIES,
    PIB_ARCHIVE_URL,
    PIB_LANG,
    PIB_REG,
    PIB_RELEASE_URL_TEMPLATE,
    PIB_RSS_URL,
    PROJECT_ROOT,
    RAW_PIB_DIR,
    REFETCH_STORED_RELEASES,
    REQUEST_TIMEOUT_SECONDS,
    RETRY_BASE_DELAY_SECONDS,
    USER_AGENT,
)
from policy_intel.ingestion.parser import (
    extract_archive_form_state,
    parse_archive_listing_html,
    parse_release_html,
)
from policy_intel.storage.db import document_exists, get_connection, init_db, upsert_document

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RssReleaseItem:
    """Minimal discovery record extracted from a PIB RSS item."""

    prid: str
    title: str
    url: str


def _extract_prid(url: str) -> str | None:
    """Extract the PRID query parameter from a PIB release URL."""
    query = parse_qs(urlparse(url).query)
    for key, values in query.items():
        if key.lower() == "prid" and values:
            return values[0].strip()
    return None


def _normalize_release_lang(url: str, lang: str = PIB_LANG) -> str:
    """Ensure the release URL requests the configured PIB language."""
    parsed = urlparse(url)
    params = [
        (k, v)
        for k, values in parse_qs(parsed.query, keep_blank_values=True).items()
        if k.lower() != "lang"
        for v in values
    ]
    params.append(("Lang", lang))
    return urlunparse(parsed._replace(query=urlencode(params)))


def _get_with_retry(
    client: httpx.Client,
    url: str,
    max_retries: int = MAX_RETRIES,
    base_delay: float = RETRY_BASE_DELAY_SECONDS,
) -> httpx.Response:
    """GET a URL with exponential backoff on transport errors, 429, and 5xx."""
    for attempt in range(max_retries + 1):
        try:
            response = client.get(url)
            if response.status_code == 429 or response.status_code >= 500:
                if attempt == max_retries:
                    response.raise_for_status()
                delay = base_delay * (2**attempt)
                logger.warning(
                    "HTTP %s for %s; retrying in %.1fs (attempt %d/%d)",
                    response.status_code,
                    url,
                    delay,
                    attempt + 1,
                    max_retries,
                )
                time.sleep(delay)
                continue
            response.raise_for_status()
            return response
        except httpx.TransportError as exc:
            if attempt == max_retries:
                raise
            delay = base_delay * (2**attempt)
            logger.warning(
                "Transport error for %s (%s); retrying in %.1fs (attempt %d/%d)",
                url,
                exc,
                delay,
                attempt + 1,
                max_retries,
            )
            time.sleep(delay)

    raise RuntimeError(f"Unreachable retry loop exit for {url}")


def fetch_rss_items(
    rss_url: str = PIB_RSS_URL,
    client: httpx.Client | None = None,
) -> list[RssReleaseItem]:
    """Fetch and parse PIB RSS feed items into (prid, title, url) records."""
    if client is None:
        with httpx.Client(
            headers={"User-Agent": USER_AGENT},
            timeout=REQUEST_TIMEOUT_SECONDS,
            follow_redirects=True,
        ) as owned_client:
            return fetch_rss_items(rss_url=rss_url, client=owned_client)

    response = _get_with_retry(client, rss_url)

    root = ET.fromstring(response.text)
    items: list[RssReleaseItem] = []
    for item in root.findall("./channel/item"):
        title = (item.findtext("title") or "").strip()
        url = (item.findtext("link") or "").strip()
        if not url:
            continue
        prid = _extract_prid(url)
        if not prid:
            continue
        items.append(
            RssReleaseItem(prid=prid, title=title, url=_normalize_release_lang(url))
        )
    return items


def fetch_release_html(
    url: str,
    client: httpx.Client | None = None,
) -> str:
    """Fetch raw HTML for a single PIB press release URL."""
    if client is None:
        with httpx.Client(
            headers={"User-Agent": USER_AGENT},
            timeout=REQUEST_TIMEOUT_SECONDS,
            follow_redirects=True,
        ) as owned_client:
            return fetch_release_html(url=url, client=owned_client)

    response = _get_with_retry(client, url)
    return response.text


def _relative_raw_path(raw_path: Path) -> str:
    """Store paths relative to PROJECT_ROOT when inside it for portability."""
    try:
        return str(raw_path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(raw_path)


def _post_with_retry(
    client: httpx.Client,
    url: str,
    data: dict[str, str],
    max_retries: int = MAX_RETRIES,
    base_delay: float = RETRY_BASE_DELAY_SECONDS,
) -> httpx.Response:
    """POST form data with exponential backoff on transport errors, 429, and 5xx."""
    for attempt in range(max_retries + 1):
        try:
            response = client.post(url, data=data)
            if response.status_code == 429 or response.status_code >= 500:
                if attempt == max_retries:
                    response.raise_for_status()
                delay = base_delay * (2**attempt)
                logger.warning(
                    "HTTP %s for POST %s; retrying in %.1fs (attempt %d/%d)",
                    response.status_code,
                    url,
                    delay,
                    attempt + 1,
                    max_retries,
                )
                time.sleep(delay)
                continue
            response.raise_for_status()
            return response
        except httpx.TransportError as exc:
            if attempt == max_retries:
                raise
            delay = base_delay * (2**attempt)
            logger.warning(
                "Transport error for POST %s (%s); retrying in %.1fs (attempt %d/%d)",
                url,
                exc,
                delay,
                attempt + 1,
                max_retries,
            )
            time.sleep(delay)

    raise RuntimeError(f"Unreachable retry loop exit for POST {url}")


def _release_url_for_prid(prid: str, lang: str = PIB_LANG) -> str:
    return PIB_RELEASE_URL_TEMPLATE.format(prid=prid, lang=lang)


def fetch_archive_items(
    target_day: date,
    client: httpx.Client,
    *,
    form_state: dict[str, str] | None = None,
    archive_url: str = PIB_ARCHIVE_URL,
) -> tuple[list[RssReleaseItem], dict[str, str]]:
    """Fetch one IST calendar day from PIB allRel.aspx and return (items, next_form_state)."""
    if form_state is None:
        get_resp = _get_with_retry(client, archive_url)
        form_state = extract_archive_form_state(get_resp.text)

    post_data = {
        **form_state,
        "__EVENTTARGET": "ctl00$ContentPlaceHolder1$ddlday",
        "__EVENTARGUMENT": "",
        "ctl00$Bar1$ddlregion": PIB_REG,
        "ctl00$Bar1$ddlLang": PIB_LANG,
        "ctl00$ContentPlaceHolder1$ddlMinistry": "0",
        "ctl00$ContentPlaceHolder1$ddlday": str(target_day.day),
        "ctl00$ContentPlaceHolder1$ddlMonth": str(target_day.month),
        "ctl00$ContentPlaceHolder1$ddlYear": str(target_day.year),
    }
    post_resp = _post_with_retry(client, archive_url, post_data)
    next_form_state = extract_archive_form_state(post_resp.text)
    raw_items = parse_archive_listing_html(post_resp.text)
    items = [
        RssReleaseItem(prid=prid, title=title, url=_release_url_for_prid(prid))
        for prid, title in raw_items
    ]
    return items, next_form_state


def _ingest_items(
    items: list[RssReleaseItem],
    *,
    conn,
    client: httpx.Client,
    raw_dir: Path,
    delay_seconds: float,
    refetch_stored: bool,
) -> tuple[int, int]:
    """Fetch, archive, parse, and upsert unseen (or refetched) PIB release items."""
    inserted = 0
    skipped = 0

    for item in items:
        if not refetch_stored and document_exists(conn, "pib", item.prid):
            logger.debug("Skipping existing PRID %s", item.prid)
            skipped += 1
            continue

        html = fetch_release_html(item.url, client=client)
        raw_hash = hashlib.sha256(html.encode("utf-8")).hexdigest()
        parsed = parse_release_html(html, item.url)

        date_dir = (parsed["published_at"] or "unknown")[:10]
        raw_path = raw_dir / date_dir / f"{item.prid}.html"
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_text(html, encoding="utf-8")

        upsert_document(
            conn,
            {
                "source": "pib",
                "external_id": item.prid,
                "title": parsed["title"] or item.title,
                "subtitle": parsed["subtitle"],
                "url": item.url,
                "raw_content_path": _relative_raw_path(raw_path),
                "raw_content_hash": raw_hash,
                "parsed_content": parsed["parsed_content"],
                "issuing_authority": parsed["issuing_authority"],
                "published_at": parsed["published_at"],
            },
        )
        # Commit per release so a network/parse error later doesn't roll back earlier docs
        conn.commit()
        logger.info("Ingested PRID %s (%s)", item.prid, parsed["published_at"])
        inserted += 1

        if delay_seconds > 0:
            time.sleep(delay_seconds)

    return inserted, skipped


def ingest_pib_releases(
    db_path: Path = DB_PATH,
    raw_dir: Path = RAW_PIB_DIR,
    rss_url: str = PIB_RSS_URL,
    delay_seconds: float = FETCH_DELAY_SECONDS,
    refetch_stored: bool = REFETCH_STORED_RELEASES,
) -> dict[str, int]:
    """Discover PIB RSS releases, archive raw HTML, parse Markdown, and store in SQLite."""
    init_db(db_path)

    with httpx.Client(
        headers={"User-Agent": USER_AGENT},
        timeout=REQUEST_TIMEOUT_SECONDS,
        follow_redirects=True,
    ) as client:
        items = fetch_rss_items(rss_url=rss_url, client=client)
        logger.info("Discovered %d RSS items from PIB", len(items))

        with get_connection(db_path) as conn:
            inserted, skipped = _ingest_items(
                items,
                conn=conn,
                client=client,
                raw_dir=raw_dir,
                delay_seconds=delay_seconds,
                refetch_stored=refetch_stored,
            )

    logger.info(
        "Ingest finished: discovered=%d inserted=%d skipped=%d",
        len(items),
        inserted,
        skipped,
    )
    return {"discovered": len(items), "inserted": inserted, "skipped": skipped}


def backfill_pib_releases(
    start_date: date,
    end_date: date,
    *,
    db_path: Path = DB_PATH,
    raw_dir: Path = RAW_PIB_DIR,
    archive_url: str = PIB_ARCHIVE_URL,
    delay_seconds: float = FETCH_DELAY_SECONDS,
    refetch_stored: bool = REFETCH_STORED_RELEASES,
) -> dict[str, int]:
    """Backfill PIB releases across an inclusive IST date range using allRel.aspx postbacks."""
    if start_date > end_date:
        raise ValueError(f"start_date {start_date} must be <= end_date {end_date}")

    init_db(db_path)
    total_discovered = 0
    total_inserted = 0
    total_skipped = 0

    with httpx.Client(
        headers={"User-Agent": USER_AGENT},
        timeout=REQUEST_TIMEOUT_SECONDS,
        follow_redirects=True,
    ) as client:
        form_state: dict[str, str] | None = None
        with get_connection(db_path) as conn:
            day = start_date
            while day <= end_date:
                items, form_state = fetch_archive_items(
                    day,
                    client,
                    form_state=form_state,
                    archive_url=archive_url,
                )
                inserted, skipped = _ingest_items(
                    items,
                    conn=conn,
                    client=client,
                    raw_dir=raw_dir,
                    delay_seconds=delay_seconds,
                    refetch_stored=refetch_stored,
                )
                total_discovered += len(items)
                total_inserted += inserted
                total_skipped += skipped
                logger.info(
                    "Backfill %s: found=%d inserted=%d skipped=%d",
                    day.isoformat(),
                    len(items),
                    inserted,
                    skipped,
                )
                day += timedelta(days=1)

    logger.info(
        "Backfill finished (%s..%s): discovered=%d inserted=%d skipped=%d",
        start_date.isoformat(),
        end_date.isoformat(),
        total_discovered,
        total_inserted,
        total_skipped,
    )
    return {
        "discovered": total_discovered,
        "inserted": total_inserted,
        "skipped": total_skipped,
    }

