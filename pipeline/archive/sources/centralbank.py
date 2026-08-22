"""Daily USD reference rates from the two central banks the ECB series does not reach.

`docs/macro-coverage.md` records the gap this closes. OECD unemployment misses five of the
markets where chart concentration is computable, ECB-via-Frankfurter recovers three of them,
and Argentina and Ukraine were left with no macro covariate at all — while being the two
sharpest natural experiments the chart data contains. Both central banks publish a daily
dollar rate, keyless, over the whole 2017-2026 window.

Both series are **administered rates**, and that is a limitation rather than a footnote.
Argentina ran a controlled official rate with a large parallel-market gap for most of the
window, and Ukraine pegged the hryvnia outright from July 2022 to October 2023. So these
measure the exchange rate a government was willing to post, not the one a household felt.
What they do capture accurately is the timing and size of the discrete devaluations —
Ukraine's +25.0% step on 2022-07-21, Argentina's +118.3% step on 2023-12-13 — which is the
part an event study needs.

Output matches `fx.SCHEMA` exactly: these are additional rows in the existing FX table, not
a parallel one.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

import polars as pl

from pipeline.archive.sources.fx import SCHEMA

NBU_BASE = "https://bank.gov.ua/NBU_Exchange/exchange_site"
BCRA_BASE = "https://api.bcra.gob.ar/estadisticascambiarias/v1.0/Cotizaciones"

#: BCRA caps a response at this many rows and the window needs about 2,350.
BCRA_PAGE = 1000


def nbu_url(start: dt.date | str, end: dt.date | str) -> str:
    """One request covers the whole window; NBU imposes no page limit worth paging around."""
    start = start.strftime("%Y%m%d") if isinstance(start, dt.date) else start.replace("-", "")
    end = end.strftime("%Y%m%d") if isinstance(end, dt.date) else end.replace("-", "")
    return f"{NBU_BASE}?start={start}&end={end}&valcode=usd&sort=exchangedate&order=asc&json"


def bcra_url(start: dt.date | str, end: dt.date | str, offset: int = 0) -> str:
    return f"{BCRA_BASE}/USD?fechadesde={start}&fechahasta={end}&limit={BCRA_PAGE}&offset={offset}"


def _nbu_date(value: str | None) -> dt.date | None:
    try:
        return dt.datetime.strptime(str(value), "%d.%m.%Y").date()
    except (ValueError, TypeError):
        return None


def parse_nbu(payload: list[dict[str, Any]]) -> pl.DataFrame:
    """One row per genuine rate calculation, at hryvnia per dollar.

    NBU publishes a rate for every calendar day, repeating the last computed one across
    weekends and holidays, and marks the day it was actually set in ``calcdate``. Keeping the
    repeats would put a zero log change on every carried day and let a week holding a single
    genuine observation clear a coverage threshold written for business days — a change in
    how often a source republishes, read as a change in the thing being measured. That is the
    failure mode this project has already met four times, so the repeats are dropped and the
    rate is dated to when it first applied.
    """
    rows: list[dict[str, Any]] = []
    for entry in payload or []:
        if (entry.get("cc") or "").upper() != "USD":
            continue
        date = _nbu_date(entry.get("exchangedate"))
        rate = entry.get("rate_per_unit", entry.get("rate"))
        if date is None or rate is None:
            continue
        calculated = _nbu_date(entry.get("calcdate"))
        if calculated is None:
            # Before 2019 NBU left calcdate empty and published all seven days, so there is
            # nothing marking a carried row. The weekend is the carry: across 2016-2018,
            # 96.8% of weekend rows repeat the previous day against 7.0% of weekday rows.
            # Dropping consecutive equal rates instead would catch the same weekends and also
            # delete 55 genuine weekday observations, where an unchanged rate on a working
            # day is a fact about the currency rather than a republication.
            if date.weekday() >= 5:
                continue
            calculated = date
        rows.append({"market": "UA", "date": date, "fx_per_usd": float(rate), "_calc": calculated})
    if not rows:
        return pl.DataFrame([], schema=SCHEMA)
    frame = pl.DataFrame(rows, schema={**SCHEMA, "_calc": pl.Date})
    return frame.sort("date").group_by("_calc").first().drop("_calc").sort("market", "date")


def parse_bcra(payload: dict[str, Any]) -> pl.DataFrame:
    """One row per business day, at pesos per dollar.

    BCRA serves newest-first and the log change is a shift over sorted dates, so the sort is
    load-bearing rather than cosmetic.
    """
    rows: list[dict[str, Any]] = []
    for entry in payload.get("results") or []:
        try:
            date = dt.date.fromisoformat(str(entry.get("fecha")))
        except ValueError:
            continue
        for quote in entry.get("detalle") or []:
            if (quote.get("codigoMoneda") or "").upper() != "USD":
                continue
            rate = quote.get("tipoCotizacion")
            if not rate:
                continue
            rows.append({"market": "AR", "date": date, "fx_per_usd": float(rate)})
    return pl.DataFrame(rows, schema=SCHEMA).sort("market", "date")
