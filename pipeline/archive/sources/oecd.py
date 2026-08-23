"""OECD harmonised unemployment, as a country-month panel.

The primary covariate in `docs/methodology.md`. Monthly, seasonally adjusted, no API key.

Note the endpoint: OECD retired `stats.oecd.org/SDMX-JSON` and the replacement lives at
`sdmx.oecd.org/public/rest`. Verified live before this module was written, because a source
that has already moved once is exactly the kind that is assumed rather than checked.

SDMX-JSON keys each observation by position — "0:0:0:0:0:0:0:0:0:3" indexes into ten
dimension lists — so parsing means resolving positions back to values. Dimensions are looked
up by NAME rather than index, because OECD has reordered them across API versions and reading
REF_AREA from index 0 would keep working silently while attributing every rate to the wrong
country.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

import polars as pl

BASE = "https://sdmx.oecd.org/public/rest/data"

#: Harmonised unemployment rate, monthly, both sexes, 15+, seasonally adjusted.
FLOW = "OECD.SDD.TPS,DSD_LFS@DF_IALFS_UNE_M,1.0"
KEY = "{countries}..._Z.Y._T.Y_GE15..M"

#: The charts are keyed on ISO 3166-1 alpha-2; OECD publishes alpha-3. Only the markets the
#: panel actually carries are listed — an unmapped code is kept as-is rather than dropped, so
#: a country never vanishes without leaving a trace of why.
ALPHA3_TO_ALPHA2 = {
    "AUS": "AU",
    "AUT": "AT",
    "BEL": "BE",
    "BGR": "BG",
    "BRA": "BR",
    "CAN": "CA",
    "CHE": "CH",
    "CHL": "CL",
    "COL": "CO",
    "CRI": "CR",
    "CZE": "CZ",
    "DEU": "DE",
    "DNK": "DK",
    "ESP": "ES",
    "EST": "EE",
    "FIN": "FI",
    "FRA": "FR",
    "GBR": "GB",
    "GRC": "GR",
    "HUN": "HU",
    "IDN": "ID",
    "IND": "IN",
    "IRL": "IE",
    "ISL": "IS",
    "ISR": "IL",
    "ITA": "IT",
    "JPN": "JP",
    "KOR": "KR",
    "LTU": "LT",
    "LUX": "LU",
    "LVA": "LV",
    "MEX": "MX",
    "NLD": "NL",
    "NOR": "NO",
    "NZL": "NZ",
    "POL": "PL",
    "PRT": "PT",
    "ROU": "RO",
    "SVK": "SK",
    "SVN": "SI",
    "SWE": "SE",
    "TUR": "TR",
    "USA": "US",
    "ZAF": "ZA",
}

SCHEMA = {"market": pl.String, "date": pl.Date, "unemployment_rate": pl.Float64}


def _observation_dimensions(payload: dict[str, Any]) -> list[dict[str, Any]]:
    data = payload.get("data", payload)
    structures = data.get("structures")
    if structures:
        return structures[0]["dimensions"]["observation"]
    return payload["structure"]["dimensions"]["observation"]


def _month_start(period: str) -> dt.date | None:
    """ "2024-01" is a month, and a date column that is really a month needs a convention."""
    try:
        year, month = period.split("-")[:2]
        return dt.date(int(year), int(month), 1)
    except (ValueError, IndexError):
        return None


def parse_unemployment(payload: dict[str, Any]) -> pl.DataFrame:
    """Flatten SDMX-JSON into one row per country-month.

    A null observation is dropped rather than zeroed: "not published" and "nobody is
    unemployed" are different claims, and only one of them is ever true.
    """
    dimensions = _observation_dimensions(payload)
    positions = {dimension["id"]: index for index, dimension in enumerate(dimensions)}
    if "REF_AREA" not in positions or "TIME_PERIOD" not in positions:
        return pl.DataFrame(schema=SCHEMA)

    areas = [value["id"] for value in dimensions[positions["REF_AREA"]]["values"]]
    periods = [value["id"] for value in dimensions[positions["TIME_PERIOD"]]["values"]]
    data = payload.get("data", payload)
    observations = data["dataSets"][0].get("observations", {})

    rows: list[dict[str, Any]] = []
    for key, value in observations.items():
        indices = [int(part) for part in key.split(":")]
        rate = value[0] if value else None
        if rate is None:
            continue
        area = areas[indices[positions["REF_AREA"]]]
        date = _month_start(periods[indices[positions["TIME_PERIOD"]]])
        if date is None:
            continue
        rows.append(
            {
                "market": ALPHA3_TO_ALPHA2.get(area, area),
                "date": date,
                "unemployment_rate": float(rate),
            }
        )
    return pl.DataFrame(rows, schema=SCHEMA).sort("market", "date")


def url(countries: list[str], start: str = "2016-01") -> str:
    """The request for a set of alpha-3 country codes."""
    key = KEY.format(countries="+".join(sorted(countries)))
    return (
        f"{BASE}/{FLOW}/{key}"
        f"?startPeriod={start}&dimensionAtObservation=AllDimensions&format=jsondata"
    )
