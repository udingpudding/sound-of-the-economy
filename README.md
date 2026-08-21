# The Sound of the Economy

**Does music turn grey before the economy does?**

> **Status: work in progress.** Nothing here is a finding yet. The pipeline is being built
> in public and the data availability audit has not reported. This banner comes down when
> the methodology page is finished and the preregistered tests have run.

There is an old claim in fashion that hemlines fall and palettes turn grey ahead of a
downturn — that aggregate taste registers economic stress before the statistics do. This
project asks whether the same is true of music, across 68 years of American charts and
roughly seventy countries of streaming data.

---

## What would count as an answer

The hypothesis is not new. Pettijohn & Sacco's *Environmental Security Hypothesis* found
that US Billboard number ones in worse socioeconomic years were slower, longer and more
"meaningful"; "recession pop" is the same idea in current dress. What that work lacks is
geography — it is almost entirely US time-series, and a time-series cannot separate "music
responds to hardship" from "music and hardship both drift over decades."

Per-country daily streaming charts fix that. Countries meet shocks at different times, and
everyone else is the control group. That is the whole reason this project is worth building
rather than reading.

**A null result is a result.** The tests are preregistered in `docs/methodology.md` and
committed before they are run, so the git history shows the specification was not fitted to
the answer. If music turns out to track nothing, that is what gets published.

---

## The index

Six components, each z-scored within country and within era, published individually and as
an unweighted mean.

| # | Component | Grey direction |
|---|---|---|
| 1 | Tempo (BPM) | slower |
| 2 | Energy / loudness | lower |
| 3 | Minor-mode share | higher |
| 4 | Lyric sentiment | darker |
| 5 | Catalog share — share of chart streams from tracks over 18 months old | higher |
| 6 | Chart concentration — HHI across the top 200 | higher |

**There is no weighting scheme**, because a weighted index mostly encodes the weights
chosen to build it, and then the argument is about the weights instead of the data. The
components are published separately and the summary is a plain mean. The only thing
available to dispute is the arithmetic.

Components 5 and 6 need no audio and no lyrics — they are computed from chart metadata
alone, so they survive any deprecation or coverage gap in the feature stack. They are built
first, deliberately.

---

## Sources

All inputs are public and free. Attribution matters here, so it is stated up front rather
than in a footer.

| Pillar | Source | Status |
|---|---|---|
| US charts, 1958– | [Billboard Hot 100](https://github.com/mhollingshead/billboard-hot-100) weekly JSON | **Verified** — every chart since 1958-08-04 |
| Streaming charts by country | Spotify chart archives; [kworb](https://kworb.net) and [Apple Music RSS](https://rss.marketingtools.apple.com) for refresh | **Auditing** — see below |
| Recording identity | [MusicBrainz](https://musicbrainz.org) ISRC and search | **Verified** — 1 req/s |
| Audio features, catalog | [AcousticBrainz](https://acousticbrainz.org/download) frozen June 2022 dump | Planned |
| Audio features, modern | [Deezer](https://developers.deezer.com) 30s previews, analysed locally | **Verified** — no auth |
| Lyrics | [LRCLIB](https://lrclib.net) | **Verified** — no auth |
| US macro | [FRED](https://fred.stlouisfed.org) — unemployment, CPI, sentiment, NBER recession dates | Planned |
| Country macro | [OECD](https://data.oecd.org) and [Eurostat](https://ec.europa.eu/eurostat) — unemployment, consumer confidence | Planned |
| COVID timing | [Oxford COVID-19 Government Response Tracker](https://github.com/OxCGRT/covid-policy-tracker) | Planned |

Thanks are owed to all of these — this project is a re-presentation of their work, not a
replacement for it. Particular thanks to MetaBrainz, whose AcousticBrainz dump remains
downloadable years after the project stopped accepting submissions, and without which the
pre-2022 catalog would have no free feature source at all.

### What Spotify took away

Spotify deprecated `/audio-features` and `/audio-analysis` on 27 November 2024. Those
endpoints returned valence, energy, danceability and tempo, and almost every published
study of music and mood depends on them. They now return 403.

Nothing in this project depends on them. Tempo, energy and mode are computed here from
30-second previews, which means the numbers are ours, reproducible, and cannot be
deprecated out from under the analysis. It also means they will not match anyone's
Spotify-derived figures exactly, and that is the honest trade.

### What we cannot store

The pipeline's rule elsewhere is that every published figure traces back to a stored
original. Audio and lyrics break that rule: we cannot commit a preview MP3 or lyric text
without redistributing someone's copyrighted work.

So for those two pillars the rule becomes: **store the derived feature vector and the
identifiers — ISRC, MusicBrainz ID, LRCLIB id — that let anyone re-derive it.** The
copyrighted content passes through memory and is never written to disk. Every other
source is archived immutably with a manifest recording URL, fetch time, SHA-256 and HTTP
status.

---

## Known limitations

Stated here rather than discovered by a reader.

- **The wide panel is short.** Per-country daily charts begin in 2017. That is one macro
  cycle, and it is COVID. Cross-country event studies are strong; "does music predict
  recessions" is a question only the US spine can address.
- **The US spine is one country.** Sixty-eight years of depth, zero geographic variation.
  The two spines answer different halves of the question and neither answers both.
- **Charts are not listening.** A top-200 chart is the head of a very long tail, weighted
  toward new releases and playlist placement. It measures what is popular, not what is
  played, and those differ in ways that may correlate with exactly the thing being studied.
- **Feature coverage degrades with age.** AcousticBrainz skews toward catalog that someone
  once owned as a file. Coverage by decade is measured and published, not assumed.

---

## Layout

```
pipeline/
├── archive/    fetch and store originals, with a manifest
├── resolve/    chart row → ISRC → MusicBrainz ID, cached permanently
├── features/   AcousticBrainz, preview audio, lyrics, chart metadata
├── transform/  normalize, build the index, publish parquet
└── analysis/   long-run, panel, event studies
web/            Astro dashboard, reads data/public/site/
docs/           methodology and the data availability audit
```

## Licence

MIT for the code. The data belongs to the sources named above and is redistributed only
where their terms allow.
