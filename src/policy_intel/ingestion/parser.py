"""Offline HTML-to-Markdown parser for PIB press releases."""

from datetime import datetime, timezone
import re
from zoneinfo import ZoneInfo

from bs4 import BeautifulSoup
from markdownify import markdownify

IST = ZoneInfo("Asia/Kolkata")
_PIB_TIMESTAMP_RE = re.compile(
    r"\b(\d{1,2}\s+[A-Za-z]{3}\s+\d{4}\s+\d{1,2}:\d{2}\s*[AP]M)\b",
    re.IGNORECASE,
)


def parse_pib_datetime(raw_text: str) -> str:
    """Parse a PIB IST timestamp string and convert it to UTC ISO-8601."""
    match = _PIB_TIMESTAMP_RE.search(raw_text)
    if match is None:
        raise ValueError(f"Could not parse PIB timestamp from: {raw_text!r}")

    normalized = re.sub(r"\s+", " ", match.group(1)).strip()
    normalized = re.sub(r"\s+([AP]M)$", r"\1", normalized, flags=re.IGNORECASE)
    local_dt = datetime.strptime(normalized, "%d %b %Y %I:%M%p").replace(tzinfo=IST)
    return local_dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _extract_metadata(soup: BeautifulSoup) -> dict[str, str | None]:
    """Extract ministry, title, optional subtitle, and UTC published_at."""
    ministry_el = soup.select_one(".MinistryNameSubhead")
    title_el = soup.select_one(".ReleaseTitleSubhead, h2, #Titleh2")
    subtitle_el = soup.select_one(".ReleaseSubHead, h3")
    date_el = soup.select_one(".ReleaseDateSubHeaddateTime")

    issuing_authority = (
        ministry_el.get_text(" ", strip=True) if ministry_el else "PIB"
    )
    title = title_el.get_text(" ", strip=True) if title_el else None
    subtitle = subtitle_el.get_text(" ", strip=True) if subtitle_el else None
    if subtitle == title:
        subtitle = None

    date_text = date_el.get_text(" ", strip=True) if date_el else ""
    published_at = parse_pib_datetime(date_text)

    return {
        "title": title,
        "subtitle": subtitle,
        "issuing_authority": issuing_authority,
        "published_at": published_at,
    }


_TRAILING_BOILERPLATE_RE = re.compile(
    r"\n\s*(?:\*{3}|\\\*\\\*\\\*)\s*\n[\s\S]*$"
)
_RELEASE_ID_FOOTER_RE = re.compile(
    r"\n\s*\((?:Release ID|रिलीज़ आईडी)\s*:\s*\d+\)[\s\S]*$"
)


def _is_decorative_image(src: str) -> bool:
    """Return True for Base64 inline images and decorative site logos/icons."""
    if not src or src.startswith("data:image"):
        return True
    lowered_src = src.lower()
    return (
        "/specificdocs/" in lowered_src
        or "logo" in lowered_src
        or "icon" in lowered_src
    )


def _clean_markdown(markdown_text: str) -> str:
    """Strip trailing PIB officer sign-offs, release ID footers, and excess blank lines."""
    cleaned = _TRAILING_BOILERPLATE_RE.sub("", markdown_text)
    cleaned = _RELEASE_ID_FOOTER_RE.sub("", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def parse_release_html(html: str, url: str) -> dict[str, str | None]:
    """Parse raw PIB HTML into structured metadata and clean Markdown content."""
    soup = BeautifulSoup(html, "html.parser")
    metadata = _extract_metadata(soup)

    container = (
        soup.select_one("#PdfDiv")
        or soup.select_one(".innner-page-main-about-us-content-right-part")
        or soup.body
        or soup
    )

    # Strip scripts/styles and header fields already stored in dedicated DB columns
    for tag in container.select(
        "script, style, noscript, "
        ".MinistryNameSubhead, .ReleaseTitleSubhead, .ReleaseSubHead, "
        ".ReleaseDateSubHeaddateTime, #Titleh2"
    ):
        tag.decompose()

    # Strip inline Base64 images and decorative site logos/icons before Markdown conversion
    for img in container.select("img"):
        src = (img.get("src") or "").strip()
        if _is_decorative_image(src):
            img.decompose()

    raw_markdown = markdownify(str(container), heading_style="ATX")
    parsed_content = _clean_markdown(raw_markdown)

    return {
        **metadata,
        "url": url,
        "parsed_content": parsed_content,
    }

