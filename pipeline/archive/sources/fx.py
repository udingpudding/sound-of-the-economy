"""Daily exchange rates against the dollar, as a macro covariate.

`docs/macro-coverage.md` records why this exists: OECD unemployment is missing for five of
the fourteen markets where chart concentration is computable, and they are not a random five
— Argentina, Brazil, India, Ukraine and South Africa carry the sharpest dislocations in the
window. In those economies the currency IS the felt crisis, it moves daily rather than
monthly, and daily is the chart data's own frequency.

Source is the ECB's reference rates, served keyless by Frankfurter. Verified live: it covers
TRY, BRL, INR, ZAR, MXN, PLN and HUF, and does NOT cover ARS, UAH or CLP. So this recovers
Brazil, India and South Africa; Argentina and Ukraine remain uncovered by any source checked
so far, and that gap is recorded rather than papered over.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

import polars as pl

BASE = "https://api.frankfurter.dev/v1"

#: Currencies to the single chart market they belong to. The euro is deliberately absent: it
#: covers twenty-odd markets at once, so attributing it to one would be wrong and attributing
#: it to all would turn one shared currency into twenty independent-looking observations.
CURRENCY_TO_MARKET = {
    "TRY": "TR",
    "BRL": "BR",
    "INR": "IN",
    "ZAR": "ZA",
    "MXN": "MX",
    "PLN": "PL",
    "HUF": "HU",
    "CZK": "CZ",
    "RON": "RO",
    "SEK": "SE",
    "NOK": "NO",
    "DKK": "DK",
    "GBP": "GB",
    "JPY": "JP",
    "KRW": "KR",
    "IDR": "ID",
    "PHP": "PH",
    "THB": "TH",
    "MYR": "MY",
    "SGD": "SG",
    "AUD": "AU",
    "NZD": "NZ",
    "CAD": "CA",
    "CHF": "CH",
    "ISK": "IS",
    "BGN": "BG",
    "ILS": "IL",
    "HKD": "HK",
    "CNY": "CN",
}

SCHEMA = {"market": pl.String, "date": pl.Date, "fx_per_usd": pl.Float64}


def url(start: dt.date | str, end: dt.date | str, base: str = "USD") -> str:
    return f"{BASE}/{start}..{end}?base={base}"


def parse_rates(payload: dict[str, Any]) -> pl.DataFrame:
    """One row per market-day, at units of local currency per dollar."""
    rows: list[dict[str, Any]] = []
    for day, quotes in (payload.get("rates") or {}).items():
        try:
            date = dt.date.fromisoformat(day)
        except ValueError:
            continue
        for currency, rate in (quotes or {}).items():
            market = CURRENCY_TO_MARKET.get(currency)
            if market is None or rate is None:
                continue
            rows.append({"market": market, "date": date, "fx_per_usd": float(rate)})
    return pl.DataFrame(rows, schema=SCHEMA).sort("market", "date")


def with_log_change(rates: pl.DataFrame) -> pl.DataFrame:
    """Add the daily log change, per market, in date order.

    The change rather than the level, because a peso is not comparable to a lira but a 3%
    daily depreciation is comparable to a 3% daily depreciation. A market's first observation
    gets a null rather than a zero: zero would assert the currency held steady on a day there
    is nothing to compare against.
    """
    return rates.sort("market", "date").with_columns(
        (pl.col("fx_per_usd").log() - pl.col("fx_per_usd").log().shift(1).over("market")).alias(
            "fx_log_change"
        )
    )
