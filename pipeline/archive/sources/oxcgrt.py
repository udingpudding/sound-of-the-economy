"""Oxford COVID-19 Government Response Tracker: stringency as a daily per-country treatment.

`docs/methodology.md` names COVID the primary event study, "using the Oxford stringency index
as a daily per-country treatment with genuinely staggered timing". That last clause is why
this exists rather than a recession dummy: countries locked down weeks apart for reasons
largely outside their own economies, which is the closest thing this panel has to an
experiment. `docs/macro-coverage.md` ranks it the cleanest identification available, and it
depends on none of the macro series.

Keyless, a single CSV, national rows only. The dataset also ships subnational rows in some
files; those are dropped here, because one country-day has to yield one treatment.
"""

from __future__ import annotations

import io

import polars as pl

from pipeline.archive.sources.oecd import ALPHA3_TO_ALPHA2 as _OECD_ALPHA3

URL = (
    "https://raw.githubusercontent.com/OxCGRT/covid-policy-dataset/main/"
    "data/OxCGRT_compact_national_v1.csv"
)

#: The OECD map covers 43 of the 73 chart markets. The other 30 are exactly the ones
#: `docs/macro-coverage.md` records as outside the OECD — and they include Argentina, Ukraine
#: and Russia, which is to say most of the countries this study is actually about. Without
#: them the event study would quietly run on the stable economies again.
_EXTRA_ALPHA3 = {
    "ARE": "AE",
    "ARG": "AR",
    "BOL": "BO",
    "BLR": "BY",
    "DOM": "DO",
    "ECU": "EC",
    "EGY": "EG",
    "GTM": "GT",
    "HKG": "HK",
    "HND": "HN",
    "KAZ": "KZ",
    "MAR": "MA",
    "MYS": "MY",
    "NGA": "NG",
    "NIC": "NI",
    "PAN": "PA",
    "PER": "PE",
    "PHL": "PH",
    "PAK": "PK",
    "PRY": "PY",
    "RUS": "RU",
    "SAU": "SA",
    "SGP": "SG",
    "SLV": "SV",
    "THA": "TH",
    "TWN": "TW",
    "UKR": "UA",
    "URY": "UY",
    "VEN": "VE",
    "VNM": "VN",
}

ALPHA3_TO_ALPHA2 = {**_OECD_ALPHA3, **_EXTRA_ALPHA3}

SCHEMA = {"market": pl.String, "date": pl.Date, "stringency": pl.Float64}


def parse_stringency(payload: str | bytes) -> pl.DataFrame:
    """One row per market-day, at the average stringency index.

    A blank index becomes no row rather than a zero. Zero stringency asserts that no
    restrictions were in force, which is a real claim about a country on a date; a day the
    index was not published is not that claim.
    """
    text = payload.decode("utf-8", errors="replace") if isinstance(payload, bytes) else payload
    frame = pl.read_csv(
        io.StringIO(text),
        columns=["CountryCode", "Jurisdiction", "Date", "StringencyIndex_Average"],
        schema_overrides={"StringencyIndex_Average": pl.Float64, "Date": pl.Int64},
        ignore_errors=True,
    )
    return (
        frame.filter(
            (pl.col("Jurisdiction") == "NAT_TOTAL")
            & pl.col("StringencyIndex_Average").is_not_null()
            & pl.col("CountryCode").is_in(list(ALPHA3_TO_ALPHA2))
        )
        .select(
            pl.col("CountryCode").replace_strict(ALPHA3_TO_ALPHA2, default=None).alias("market"),
            pl.col("Date").cast(pl.String).str.to_date("%Y%m%d").alias("date"),
            pl.col("StringencyIndex_Average").alias("stringency"),
        )
        .drop_nulls("market")
        .unique(subset=["market", "date"], keep="first")
        .sort("market", "date")
    )
