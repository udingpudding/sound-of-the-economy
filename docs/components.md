# Components 5 and 6, and why neither is ready

These two were built first because they need no audio, no lyrics and no external service —
the argument being that if the feature stack disappointed entirely, these would still
constitute a result. That argument still holds. What follows is what measuring them properly
revealed, which is that both carry a discontinuity at the boundary between data sources, and
one of them is close to unusable before 2023.

Recomputed 2026-08-21 over the full panel: 23.17M chart rows, 74 markets, 154,850
market-days.

| year | HHI | HHI coverage | catalog share | catalog "reliable" | market-days |
|---|---:|---:|---:|---:|---:|
| 2017 | 0.0253 | 100% | 0.008 | 2% | 19,767 |
| 2018 | 0.0237 | 100% | 0.015 | 48% | 20,589 |
| 2019 | 0.0246 | 100% | 0.019 | 91% | 22,526 |
| 2020 | 0.0240 | 100% | 0.033 | 92% | 24,141 |
| 2021 | 0.0248 | 100% | 0.029 | 96% | 22,999 |
| 2022 | 0.0245 | 100% | 0.067 | 100% | 882 |
| 2023 | 0.0242 | **13%** | **0.210** | 100% | 6,084 |
| 2024 | 0.0244 | **3%** | 0.170 | 100% | 25,674 |
| 2025 | 0.0237 | **9%** | 0.158 | 100% | 11,756 |

## Component 5 — catalog share is ~97% wrong before 2023

Catalog share is the fraction of chart streams from tracks older than 18 months. It needs a
release date per track. Published dates arrive only with the 2023-2025 archive; before that
the code falls back to a track's first chart appearance, on the reasoning that anything
entering the panel after it opened charts within days of release.

**That reasoning is wrong, and the error is measurable.** Take the 2,040,573 rows from 2023
onward that carry a published release date, and compute the catalog flag both ways on the
same rows:

| | catalog share |
|---|---:|
| published release dates | **17.5%** |
| first-charted fallback | **0.6%** |

The two agree on 83% of rows, but that agreement is almost entirely the shared "not catalog"
verdict. Of rows a published date calls catalog, the fallback calls **96.9% of them new**.

The reason is plain in hindsight. A catalog track re-entering the charts — a Christmas
record, a TikTok revival, a back catalogue hit — charts long after release, but *its first
appearance in our panel* is recent, so the fallback dates it to that appearance and calls it
brand new. Catalog tracks are precisely the tracks the fallback cannot see, which makes it
not a noisy estimator of catalog share but an anti-correlated one.

So the apparent rise from 0.008 in 2017 to 0.210 in 2023 is not a behavioural trend. It is
the moment real release dates became available. Any statistic run on that series would be
measuring the archive, not the music.

**`catalog_reliable` does not catch this.** It rates 2019-2022 at 91-100% reliable. That flag
measures panel depth — whether a track's first appearance is inside the observation window —
not whether the resulting date is any good. It gives false assurance and should not be read
as a data-quality signal for this component.

**What would fix it:** real release dates for pre-2023 tracks. Two sources are already
wired and already collect them — Deezer returns `release_date` on track detail (the audio
crawl stores it), and MusicBrainz has first-release dates. Neither has been run at the scale
this needs. Until then, component 5 is defensible from 2023 onward and not before.

### After the release-date crawl

`pipeline release-dates` dated the top 20,000 tracks by chart weight: 16,045 resolved, 4,001
unresolved. That lifted real-date coverage of 2017-2021 chart rows to about 70%, against 89%
in 2024, and roughly doubled the measured catalog share (2021: 0.029 to 0.063).

The remaining gap to 2023's 0.21 is partly still the fallback and partly real. Restricting to
rows that carry a real date removes the contamination entirely:

| year | catalog share, real dates only | rows | source |
|---|---:|---:|---|
| 2017 | 0.036 | 2.36M | kaggle_legacy |
| 2018 | 0.050 | 2.65M | kaggle_legacy |
| 2019 | 0.075 | 3.03M | kaggle_legacy |
| 2020 | 0.109 | 3.22M | kaggle_legacy |
| 2021 | 0.164 | 3.01M | kaggle_legacy |
| 2022 | 0.303 | 73k | kworb |
| 2023 | 0.381 | 36k | kworb |
| 2024 | 0.840 | 20k | kworb |
| 2025 | 0.520 | 26k | kworb |

**Read only the top block as a series.** Within `kaggle_legacy` — one source, 74 markets, a
consistent method — catalog share more than quadruples from 2017 to 2021. That is a real,
comparable trend, and it matches the documented industry shift toward catalog consumption.

The 2022+ rows are not a continuation of it. They are a different population: only `kworb`
carries stream counts after 2022, so the sample drops from three million rows across 74
markets to a few tens of thousands across 15. Source, market set and stream availability all
change at the same boundary, and 2024's 0.84 on 20k rows is the sort of number that produces.

**So component 5 is usable as a within-source series for 2017-2021, and separately for
2023+.** It must not be run across the 2022 boundary, and the two segments must not be
spliced into one line on a chart.

## Component 6 — HHI is sound, but only where stream counts exist

Chart concentration (Herfindahl-Hirschman across the top 200) needs stream counts to form
shares. Coverage by source:

| source | rows | with stream counts |
|---|---:|---:|
| kaggle_legacy (2017-2021) | 20.3M | 100% |
| kworb (Wayback backfill) | 0.25M | ~100% |
| **kaggle_modern (2023-2025)** | 2.09M | **0%** |

The 2023-2025 archive publishes ranks without streams. Since the source priority prefers
kworb where it exists, HHI in the recent window is computable exactly for the 15 markets the
Internet Archive backfill covered, and not for the other 59. That is the 3-13% coverage in
the table above.

Unlike component 5, nothing here is *wrong* — the HHI values that exist are computed from
real stream shares, and the series is notably stable (0.0233-0.0253 across nine years, where
a perfectly even top-200 would be 0.005). The limitation is geographic reach in the recent
window, which is the window a "what are people listening to now" dashboard would show.

**What would fix it:** backfill more markets from the Internet Archive. The machinery exists
and is resumable; it covered 15 markets in about 14 hours. Extending it is a question of time
rather than of method.

## What this means for the index

Neither component is disqualified, but neither is ready to enter a published index as-is:

- **Component 6** is usable now for the 15 backfilled markets across the whole period, and
  for all markets before 2023.
- **Component 5** is usable as two separate series — 2017-2021 and 2023+ — never as one.
  The crawl made the earlier segment real; it did not make the two comparable, because the
  source, the market set and stream availability all change together at 2022.

Both discontinuities sit at a source boundary rather than at a date with any economic
meaning, which is the specific hazard this project keeps rediscovering: a change in the
archive that reads as a change in the world. The preregistration in `docs/methodology.md`
must state the usable window per component before any statistics are run.
