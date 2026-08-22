# Macro coverage, and the problem with it

The preregistration names national unemployment as the primary covariate. This records what
is actually available, because the answer changes what the study can identify.

## What OECD gives

`pipeline macro` fetches OECD harmonised unemployment — monthly, seasonally adjusted, both
sexes, 15+, no API key — from `sdmx.oecd.org/public/rest`. Note the host: OECD retired
`stats.oecd.org/SDMX-JSON`, and the old endpoint is dead rather than deprecated.

**4,660 country-months, 37 markets, 2016-01 to 2026-07.**

The charts carry 73 markets. 43 map to OECD reporters, 37 of those return data, and 30 are
not OECD at all.

## The problem

The point of the geographic panel is that countries meet economic shocks at different times.
That requires countries that *have* shocks. Cross the macro coverage against the 14 markets
where recent chart concentration is computable:

| market | unemployment months |
|---|---:|
| US, GB, DE, FR, ES, GR, JP, TR, CL | 124-126 |
| **AR** (currency crisis) | **0** |
| **BR** | **0** |
| **IN** | **0** |
| **UA** (war) | **0** |
| **ZA** | **0** |

Five of fourteen are missing, and they are not a random five. Argentina, Ukraine, Brazil,
India and South Africa are the markets carrying the largest and sharpest economic
dislocations in the window. What remains is nine mostly-stable economies, of which Greece,
Spain and Turkey supply most of the variance.

**OECD membership is close to anti-correlated with the variation this study needs.** A panel
restricted to OECD reporters is a panel that has quietly dropped the treatment group.

## What was checked, and what each source actually gives

Probed live, because two of these have moved endpoints and one publishes projections that
look exactly like observations.

| source | keyless | frequency | verdict |
|---|---|---|---|
| OECD `sdmx.oecd.org` | yes | monthly | **used.** 37 markets. The old `stats.oecd.org` host is dead, not deprecated |
| ILOSTAT `sdmx.ilo.org` | yes | **annual only** | rejected as the monthly fix — and its later years are ILO *modelled projections*, which would be a serious error to treat as observations |
| ILO `rplumber` / bulk CSV | — | — | returned 0 bytes and 404 respectively |
| Stooq daily FX CSV | — | — | 404 on every pair tried |
| ECB via Frankfurter | yes | **daily** | **used.** Covers TRY, BRL, INR, ZAR, MXN, PLN, HUF; does *not* cover ARS, UAH, CLP |
| National Bank of Ukraine | yes | **daily** | **used.** 2,745 market-days, 2016-2026. Closes UAH |
| Banco Central de la República Argentina | yes | **daily** | **used.** 2,601 market-days, 2017-2026. Closes ARS |

## Where that leaves the panel

Across the 14 markets with computable recent chart concentration:

| covariate | markets |
|---|---|
| monthly unemployment | US, GB, DE, FR, ES, GR, JP, TR, CL — 9 |
| daily FX only | ZA, BR, IN, **AR**, **UA** — 5 |
| **nothing** | **none** |

**The gap is closed.** Every market with computable recent chart concentration now carries at
least one macro covariate. Argentina enters with 275 market-weeks of chart concentration and
FX together, Ukraine with 115.

Both were closed by going to the central banks directly, which the earlier pass had assumed
meant a paid API. Neither does: NBU serves a dated range in one keyless request, and BCRA
pages a keyless endpoint 1,000 rows at a time.

### What these two series do and do not measure

Both are **administered rates**, and treating them as market prices would overstate what they
show. Argentina ran a controlled official rate with a large parallel-market gap through most
of the window; Ukraine pegged the hryvnia outright from July 2022 to October 2023, which is
why 85.7% of its 2022 daily changes are exactly zero. So they measure the rate a government
was willing to post, not the one a household faced.

What they do capture, and capture precisely, is the timing and size of the discrete
devaluations — the two events that matter most for an event study:

| | date | step |
|---|---|---|
| Ukraine, wartime repeg | 2022-07-21 | 29.25 → 36.57, **+25.0%** in one day |
| Argentina, post-election devaluation | 2023-12-13 | 366.45 → 799.95, **+118.3%** in one day |

(Those are level changes. The covariate itself is the log change — 0.223 and 0.781 — so the
two must not be quoted interchangeably, which is easy to do and wrong by a factor of nearly
two on the Argentine step.)

### The publication-frequency trap in the NBU series

Worth recording because it was nearly shipped. NBU publishes a rate for every calendar day
and repeats the last working rate across weekends. After 2019 it marks the day a rate was
actually set in `calcdate`; before 2019 that field is **empty**, so the obvious rule — drop
rows whose `calcdate` repeats — silently kept every carried weekend in 2016-2018 and dropped
them afterwards. Ukraine's daily volatility would then have stepped up at an arbitrary date
with no exchange-rate event behind it.

The fix drops weekend rows where `calcdate` is absent. It is the targeted rule rather than the
easy one: across 2016-2018, 96.8% of weekend rows repeat the previous day against 7.0% of
weekday rows, so dropping consecutive equal rates instead would have caught the same weekends
and also deleted 55 genuine weekday observations, where an unchanged rate on a working day is
a fact about the currency rather than a republication. After the fix the series runs 249-262
observations a year across the whole window, and the residual 4-6.5% of zero-change weekdays
before 2019 is Ukrainian public holidays, which is the right size for eleven to thirteen of
them.

FX is not merely a substitute here. For Turkey, Argentina and Ukraine the currency is the
felt crisis, it moves daily rather than monthly, and daily is the chart data's own frequency.
Where both exist, both are reported.

## What to do about the rest, in preference order

1. ~~An ARS and UAH source.~~ **Done** — see above. Both central banks serve keyless daily
   rates over the full window.
2. **World Bank WDI** is keyless and covers essentially every country, but annual only.
   Annual unemployment against a weekly chart panel is a weak instrument — it would enter as
   a slow-moving control, not as the primary covariate.
3. **OxCGRT COVID stringency**, keyless and genuinely daily with staggered timing, is the
   cleanest identification available and does not depend on any of the above.

The preregistered primary specification uses unemployment, so closing the FX gap does not
change it: its sample is still 9,200 market-weeks across the 37 markets with a monthly
unemployment series, exactly as reported in `docs/results.md`. What Argentina and Ukraine
change is the **secondary** grid, where daily FX is a preregistered alternative covariate —
30 markets and 7,050 market-weeks now carry both chart concentration and a daily FX change.

## What is not affected

Component 6 for the pre-2023 window is computable for all 74 chart markets, because
`kaggle_legacy` carries stream counts everywhere. The macro side, not the music side, is what
narrows the panel.
