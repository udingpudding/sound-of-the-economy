"""How much of the 2022-2025 chart gap the Internet Archive can fill.

kworb publishes per-country daily Spotify charts but serves only today's page — there is no
archive link and no date parameter. The Wayback Machine is therefore the only route to the
years between the Kaggle backfill ending and this project starting.

What matters is snapshot *density*, not existence. One capture of Germany in 2023 is a
curiosity; two hundred is a usable series. The probe counts distinct captured days per
country-year and lets the report say plainly which markets are recoverable.

The CDX API is slow and frequently returns 504 under load. That is treated as an unknown
rather than a zero: reporting "the archive has nothing for Turkey" when the API simply
timed out would be a false finding, and it is the kind that quietly kills a research design.
"""

from __future__ import annotations

import collections
import logging
from dataclasses import dataclass

import httpx

log = logging.getLogger(__name__)

CDX = "https://web.archive.org/cdx/search/cdx"

#: A spread chosen for economic interest rather than chart size: currency crises (TR, AR),
#: sovereign default (LK), war (UA), plus large stable markets as controls.
PROBE_MARKETS = (
    "global",
    "us",
    "gb",
    "de",
    "fr",
    "jp",
    "br",
    "tr",
    "ar",
    "lk",
    "ua",
    "gr",
    "es",
    "in",
    "cl",
    "za",
)


@dataclass(slots=True)
class MarketCoverage:
    market: str
    reachable: bool
    days_by_year: dict[int, int]
    detail: str | None = None

    @property
    def total_days(self) -> int:
        return sum(self.days_by_year.values())


def parse_cdx(rows: list[list[str]]) -> dict[int, int]:
    """Count distinct captured days per year from a CDX ``timestamp`` listing.

    The first row is a header. Timestamps are ``YYYYMMDDhhmmss``; several captures of the
    same day count once, because what the backfill needs is one good copy per day.
    """
    days: set[str] = set()
    for row in rows[1:]:
        if row and len(row[0]) >= 8:
            days.add(row[0][:8])

    counter: collections.Counter[int] = collections.Counter()
    for day in days:
        counter[int(day[:4])] += 1
    return dict(sorted(counter.items()))


def probe_market(client: httpx.Client, market: str, *, timeout: float = 120.0) -> MarketCoverage:
    """Ask the CDX API what it holds for one country's kworb daily page."""
    url = f"kworb.net/spotify/country/{market}_daily.html"
    try:
        response = client.get(
            CDX,
            params={
                "url": url,
                "output": "json",
                "fl": "timestamp",
                "collapse": "timestamp:8",
                "from": "2021",
                "limit": "100000",
            },
            timeout=timeout,
        )
    except httpx.HTTPError as exc:
        return MarketCoverage(market, reachable=False, days_by_year={}, detail=str(exc))

    if response.status_code >= 400:
        return MarketCoverage(
            market, reachable=False, days_by_year={}, detail=f"HTTP {response.status_code}"
        )

    text = response.text.strip()
    if not text:
        # An empty body is a real answer from CDX: nothing archived under this URL.
        return MarketCoverage(market, reachable=True, days_by_year={})

    try:
        rows = response.json()
    except ValueError:
        return MarketCoverage(
            market, reachable=False, days_by_year={}, detail="unparseable CDX response"
        )

    return MarketCoverage(market, reachable=True, days_by_year=parse_cdx(rows))
