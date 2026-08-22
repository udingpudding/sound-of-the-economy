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

## Where that leaves the panel

Across the 14 markets with computable recent chart concentration:

| covariate | markets |
|---|---|
| monthly unemployment | US, GB, DE, FR, ES, GR, JP, TR, CL — 9 |
| daily FX only | ZA, BR, IN — 3 |
| **nothing** | **AR, UA — 2** |

FX recovers three of the five OECD missed. Argentina and Ukraine are still uncovered by any
source checked, and they are two of the most economically dislocated markets in the panel —
so the gap is stated in results rather than closed. An Argentine peso series exists behind
paid APIs and in central-bank publications; it has not been wired.

FX is not merely a substitute here. For Turkey, Argentina and Ukraine the currency is the
felt crisis, it moves daily rather than monthly, and daily is the chart data's own frequency.
Where both exist, both are reported.

## What to do about the rest, in preference order

1. **An ARS and UAH source.** These two markets are the strongest natural experiments in the
   panel and currently have no covariate at all. Central-bank series exist; neither is wired.
2. **World Bank WDI** is keyless and covers essentially every country, but annual only.
   Annual unemployment against a weekly chart panel is a weak instrument — it would enter as
   a slow-moving control, not as the primary covariate.
3. **OxCGRT COVID stringency**, keyless and genuinely daily with staggered timing, is the
   cleanest identification available and does not depend on any of the above.

The preregistered primary specification runs on the nine markets with monthly unemployment. That is worth stating in any result: not "the panel", but "the nine markets where a
monthly unemployment series and a computable chart concentration both exist".

## What is not affected

Component 6 for the pre-2023 window is computable for all 74 chart markets, because
`kaggle_legacy` carries stream counts everywhere. The macro side, not the music side, is what
narrows the panel.
