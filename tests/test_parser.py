"""Unit tests for offline PIB HTML parsing."""

from bs4 import BeautifulSoup
import pytest

from policy_intel.ingestion.parser import (
    _extract_metadata,
    parse_pib_datetime,
    parse_release_html,
)


def test_parse_pib_datetime_converts_ist_to_utc() -> None:
    """IST timestamps (with Hindi prefix or spaces) convert to UTC ISO-8601."""
    raw = "प्रविष्टि तिथि:\n                18 DEC 2026 8:54PM by PIB Delhi"
    assert parse_pib_datetime(raw) == "2026-12-18T15:24:00Z"


def test_parse_pib_datetime_handles_midnight_rollover() -> None:
    """Early-morning IST timestamps roll back to the previous UTC date."""
    assert parse_pib_datetime("19 DEC 2026 1:15 AM by PIB Delhi") == "2026-12-18T19:45:00Z"


def test_parse_pib_datetime_raises_on_unrecognized_text() -> None:
    """Missing or malformed timestamps fail loudly instead of returning empty."""
    with pytest.raises(ValueError):
        parse_pib_datetime("Posted by PIB Delhi")


def test_extract_metadata_reads_pib_header_fields() -> None:
    """Metadata extractor pulls ministry, title, subtitle, and UTC date."""
    html = """
    <div id="PdfDiv">
      <div class="MinistryNameSubhead">Ministry of Finance</div>
      <div class="ReleaseTitleSubhead">Headline Here</div>
      <div class="ReleaseSubHead">Subhead Here</div>
      <div class="ReleaseDateSubHeaddateTime">18 DEC 2026 9:01PM by PIB Delhi</div>
    </div>
    """
    meta = _extract_metadata(BeautifulSoup(html, "html.parser"))
    assert meta == {
        "title": "Headline Here",
        "subtitle": "Subhead Here",
        "issuing_authority": "Ministry of Finance",
        "published_at": "2026-12-18T15:31:00Z",
    }


def test_parse_release_html_preserves_tables_and_strips_noise() -> None:
    """Parser keeps tables and content images, strips Base64, logos, and *** footer."""
    html = """
    <div class="innner-page-main-about-us-content-right-part">
      <div id="PdfDiv" style="display: none;">
        <table><tr><td>Hidden PDF layout wrapper</td></tr></table>
      </div>
      <div class="MinistryNameSubhead">Ministry of Finance</div>
      <div class="ReleaseTitleSubhead">Budget Summary</div>
      <div class="ReleaseDateSubHeaddateTime">18 DEC 2026 9:01PM by PIB Delhi</div>
      <img src="https://static.pib.gov.in/WriteReadData/specificdocs/photo/logo.png" alt="azadi ka amrit mahotsav" />
      <img src="data:image/png;base64,iVBORw0KGgoAAAANSUhEUg==" alt="inline" />
      <p>Key allocation numbers:</p>
      <table>
        <thead><tr><th>Sector</th><th>Crore</th></tr></thead>
        <tbody><tr><td>Infra</td><td>1000</td></tr></tbody>
      </table>
      <img src="https://static.pib.gov.in/WriteReadData/userfiles/image/2026/dec/chart.png" alt="Chart" />
      <p>***</p>
      <p>AA/BB/CC</p>
      <p>(Release ID: 2351689)</p>
    </div>
    """
    result = parse_release_html(
        html, url="https://www.pib.gov.in/PressReleasePage.aspx?PRID=2351689&Lang=1"
    )
    content = result["parsed_content"] or ""

    assert result["issuing_authority"] == "Ministry of Finance"
    assert result["published_at"] == "2026-12-18T15:31:00Z"
    assert "| Sector | Crore |" in content
    assert "| Infra | 1000 |" in content
    assert "![Chart](https://static.pib.gov.in/WriteReadData/userfiles/image/2026/dec/chart.png)" in content
    assert "data:image" not in content
    assert "specificdocs" not in content
    assert "AA/BB/CC" not in content
    assert "Release ID" not in content
    assert "Hidden PDF layout wrapper" not in content

