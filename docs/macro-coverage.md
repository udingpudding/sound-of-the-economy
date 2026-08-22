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

## What to do about it, in preference order

1. **ILOSTAT** publishes monthly unemployment for many non-OECD countries, keyless, and would
   cover Brazil, South Africa and India at the panel's native frequency. Best fit; needs its
   own source module and its own verification, since like OECD it has moved before.
2. **World Bank WDI** is keyless and covers essentially every country, but annual only.
   Annual unemployment against a weekly chart panel is a weak instrument — it would enter as
   a slow-moving control, not as the primary covariate.
3. **Daily log FX change**, already in the plan as a secondary covariate, is the honest
   answer for Argentina, Turkey and Ukraine specifically. In those economies the currency
   *is* the felt crisis, it is available daily from several keyless sources, and it matches
   the chart data's native frequency. For those markets it is arguably better than
   unemployment rather than a substitute for it.

Until at least one of these lands, the preregistered primary specification runs on nine
markets. That is worth stating in any result: not "the panel", but "the nine markets where a
monthly unemployment series and a computable chart concentration both exist".

## What is not affected

Component 6 for the pre-2023 window is computable for all 74 chart markets, because
`kaggle_legacy` carries stream counts everywhere. The macro side, not the music side, is what
narrows the panel.
