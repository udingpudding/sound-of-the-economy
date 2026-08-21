# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Testing whether aggregate music taste registers economic stress the way the hemline index
claims fashion does. **`docs/handoff.md` is the authoritative status** — current phase,
resumable background jobs, and next steps. Read it before starting work.

## Commands

```bash
uv sync --group dev --group audio --group text   # audio = numpy/scipy, text = VADER + langdetect
uv run pytest -q                                  # full suite
uv run pytest pipeline/tests/test_audio.py -q     # one file
uv run pytest -q -m "not network"                 # what CI runs
uv run pytest -q -k tempo                         # one test by name
uv run ruff check pipeline/ --fix && uv run ruff format pipeline/
```

Tests marked `network` hit live hosts (MusicBrainz, Deezer, LRCLIB, the Internet Archive)
and are deselected in CI so a rate limiter having a bad afternoon never fails a build.

### Pipeline

```bash
uv run python -m pipeline fetch-billboard         # Hot 100, 1958- , one 44 MB request
uv run python -m pipeline ingest-kaggle           # both Kaggle chart archives
uv run python -m pipeline backfill --market us    # rebuild a market from Archive captures
uv run python -m pipeline resolve --service deezer    # identity crawl, resumable
uv run python -m pipeline build                   # unify -> chart_entries + track_features
uv run python -m pipeline components              # index components 5 and 6
```

`resolve` and `backfill` run for hours. Both are resumable and idempotent — every response is
cached and re-running skips completed work. `resolve` is ordered most-charted-first, so a
partial crawl covers most of the chart rows: at 8% of tracks it already covered 22% of rows.

## Architecture

**Two chart spines, because neither can test the claim alone.** Billboard Hot 100 gives 68
years and ~10 recessions but one country. The streaming panel gives 74 markets and real
identification — countries meet shocks at different times — but only one macro cycle. They
land in one table so a single index definition applies to both.

**Stages:** `archive/` fetches and stores originals with a manifest, never parsing them →
`resolve/` maps chart rows to ISRC and MusicBrainz ids → `features/` derives the index
components → `transform/` normalises and publishes → `analysis/` (not yet written).

**The star split is load-bearing.** `transform/normalize.py` produces two tables:
`chart_entries` takes one source per market-day so each day has one coherent ordering, and
`track_features` gathers song attributes once per track across every source. Modelling
features as properties of a chart row forces a choice that should not exist — a rank belongs
to one source's snapshot, a valence belongs to the song — and doing so put two different
songs at rank 3 on 2024-03-18.

**Sources disagree and each is half-blind.** The 2017-2021 Kaggle archive has streams and no
audio features; the 2023-2025 archive has Spotify's own features and no streams; Internet
Archive captures of kworb have streams and no features. `SOURCE_PRIORITY` puts
stream-carrying sources first so rank and streams always come from the same observation.

## Invariants that will bite you

- **Paths contain a trailing space** (`~/Desktop/Brain Dump /`). Always quote.
- **Absence stays null, never zero.** Zero streams is a measurement, zero valence means
  relentlessly bleak, a zero release date makes an old song new. Each pushes the index toward
  the answer the hypothesis predicts — the most expensive direction to be wrong in.
- **Chart depth stays normalised** (`normalize.top_n`, depth 50). Sources publish 200, 100
  and 50; HHI over 200 rows is mechanically lower than over 50, and source changes cluster in
  time, which is how a spurious "music got homogeneous in 2023" finding gets manufactured.
- **Never write audio or lyric text to disk.** They pass through memory and become a feature
  vector. Stored instead: the derived scores plus the identifiers (ISRC, MBID, LRCLIB id)
  that let anyone re-derive them. This is the project's one exception to "every figure traces
  to a stored original".
- **Lyrics are English-only.** VADER over Spanish returns a number, not an error, and its
  noise correlates with market wealth. `lyrics.score_if_english` is the guard.
- **`data/cache/resolve/` is the expensive artefact** — hours of rate-limited crawling. Do
  not delete it. It is gitignored; the distilled `data/public/resolution.parquet` is what
  gets committed, because raw payloads would put ~1.5 GB in git.
- **Match verification is strict on purpose.** Deezer and LRCLIB answer fuzzy queries with
  *something* for almost anything, including karaoke and tribute versions carrying the right
  title and the wrong audio. `names.matches` compares exactly after normalisation rather than
  by similarity ratio: "Stay" and "Stay With Me" score 62% similar, "Hey Jude" and "Hey Joe"
  87%, so every threshold admitting real variants admits those.
- **A service failing is not a service answering "none".** CDX returns an empty body when
  throttled; reading that as "nothing archived" once wrote an empty parquet over good data.
  `wayback.parse_snapshot_listing` distinguishes them.
- **`ruff format` rewrites lines**, silently breaking string-replace edits. Assert the target
  exists before replacing.

## Working here

Features go on `dev` via PR; `main` is production. TDD throughout — the synthetic audio tests
caught tempo coming back at exactly half for 120 and 140 BPM while 90 and 160 were correct,
an octave error that would have read as a finding about which songs are slow.

Before Phase 4, `docs/methodology.md` must be written and committed **with the preregistered
specification, before any test is run**. Git history is what proves the spec was not fitted
to the answer, and only if the commit precedes the analysis.
