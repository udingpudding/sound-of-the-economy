# Where this project is, and what to do next

Written 2026-08-21. Phases 0, 1 and 2 are built. Nothing has been analysed yet — no
statistics have been run and no finding exists.

## State

218 tests, lint and format clean, CI green. All work is on `dev`; PR #1 tracks the branch.

| Phase | Status |
|---|---|
| 0 — Data availability audit | **Done.** `docs/data-availability.md` |
| 1 — Chart spines and identity | **Done.** Crawls still filling in (below) |
| 2 — Feature components | **Built and tested.** Not yet run over real audio |
| 3 — The Greyscale Index | Not started |
| 4 — Statistics | Not started. **Preregister before running anything** |
| 5 — Dashboard | Not started |
| 6 — Trading signal | Deferred by decision |

### Data on disk

`data/` is gitignored apart from `data/public/`. Nothing below needs re-fetching.

| File | What it is |
|---|---|
| `normalized/chart_entries.parquet` | 23M rows. One source per market-day, depth-normalised to 50 |
| `normalized/track_features.parquet` | 178k distinct tracks with attributes gathered across sources |
| `normalized/unified.parquet` | Pre-split intermediate; rebuildable, safe to delete |
| `normalized/resolution_{deezer,musicbrainz}.parquet` | Identity crawl checkpoints |
| `normalized/spotify_daily_*.parquet` | Per-source chart archives |
| `public/components.parquet` | Components 5 and 6 per market-day |
| `public/coverage.parquet`, `public/wayback_coverage.parquet` | Phase 0 audit results |
| `cache/resolve/` | Every probe response. **The expensive artefact — do not delete** |

### Background jobs

Three ran detached. They are resumable and idempotent: everything is cached, and re-running
skips completed work. If they are no longer alive, restart with the same commands.

```
MUSICBRAINZ_CONTACT="us2055@stern.nyu.edu" uv run python -m pipeline resolve --service deezer
MUSICBRAINZ_CONTACT="us2055@stern.nyu.edu" uv run python -m pipeline resolve --service musicbrainz
bash /tmp/backfill_all.sh          # loops the 15 markets; recreate from docs if lost
```

Last observed:

| Job | Progress | Share of Hot 100 rows covered |
|---|---|---|
| Deezer (ISRC) | 29,700 / 32,683 tracks (90.9%), 74% resolve | **99.2%** |
| MusicBrainz (MBID) | 2,605 / 32,683 (8.0%), 89% resolve | 22.2% |
| Wayback captures | 2,103 of 4,556; markets `us`, `global`, `gb`, `de` complete, `za` in flight | — |

**The MusicBrainz crawl is not on the critical path.** Phase 0 demoted AcousticBrainz to a
cross-check, and every primary feature source keys off ISRC or artist/title. It can run for
another day without blocking anything.

## Next steps, in order

### 1. Crawl release dates, then rerun components

Catalog share is currently derived from first-chart-appearance, which cannot make a track
eighteen months old until the panel is eighteen months deep. `catalog_reliable` is false for
98% of 2017 and 52% of 2018 as a result. Real release dates fix it.

Deezer's `/track/isrc:{ISRC}` returns `release_date` and a fresh preview URL in one call, and
ISRC now covers 99% of Hot 100 rows. Write it as a resumable crawl in the shape of
`pipeline/resolve/crawl.py` — most-charted-first, checkpoint every 100 — then rerun
`pipeline components`.

### 2. Run the audio extraction and calibrate it

`pipeline/features/audio.py` is validated against synthetic signals only. It has never seen
real music.

The calibration set already exists: roughly 25,000 tracks in the 2023-2025 window carry
Spotify's own tempo, energy and mode alongside a Deezer preview. Extract features for those,
compare, and publish the agreement before trusting the extractor anywhere else. Expect the
tempo comparison to be the interesting one — the octave-error fix is a prior, not a
guarantee.

The same crawl feeds components 1-3 for the whole panel. Preview URLs are time-signed, so
fetch and decode in the same pass; never write audio to disk.

### 3. Build the index, then preregister

Components 1-6 exist but are not yet combined. Z-score within country and within era,
publish each component separately, and take an unweighted mean — no weighting scheme, for
the reason in the README.

Then **write `docs/methodology.md` and commit it before running a single test.** The
hypothesis, the primary specification, and the stopping rule. Git history is what proves the
spec was not fitted to the answer, and it only proves that if the commit precedes the
analysis.

## Things that will bite whoever picks this up

- **Paths contain a trailing space.** The repo lives under `~/Desktop/Brain Dump /`. Always
  quote.
- **Chart depth must stay normalised.** HHI over 200 rows is mechanically lower than over 50,
  and the sources publish different depths. `normalize.top_n` is not tidiness.
- **Absence must stay null.** Zero streams is a measurement, zero valence means relentlessly
  bleak, and a zero release date makes an old song new. Every one of those would push the
  index toward the answer the hypothesis predicts.
- **Lyrics are English-only.** VADER over Spanish returns a number, not an error, and its
  noise correlates with market wealth. Component 4's coverage must be published per market.
- **Never write audio or lyric text to disk.** Derived scores and identifiers only.
- **`ruff format` rewrites lines**, which silently breaks string-replace edits. Assert that a
  target exists before replacing it.

## Update — audio extractor fixes are running as a subagent initiative

`docs/calibration.md` measured the extractor against Spotify's own figures and found
components 1-3 unfit to use: tempo correlates 0.20 raw (0.88 octave-folded), and mode agrees
62% where a constant "major" scores 72%. The 156,000-track extraction crawl is therefore
**not** started — it is built, tested and resumable, and waits on the extractor.

**[SUPERSEDED — see the final section of this file. The figures below come from the
39-track sample and were all optimistic; the initiative has since completed.]**

Three fix tasks are being executed subagent-driven against
`docs/superpowers/plans/2026-08-21-audio-extractor-fixes.md`. Live state, resume steps and
model allocation are in `.superpowers/sdd/2026-08-21-audio-extractor-fixes/progress.md` —
**read that ledger before doing anything in this area.**

Also still running in the background, unaffected: the MusicBrainz identity crawl and the
Internet Archive backfill. Both resumable; see the commands above.

---

## Update — 2026-08-21, evening: the audio initiative finished, and two bigger findings

### The audio-extractor initiative is done, and the answer is no

All three tasks completed and reviewed. `docs/calibration.md` is the deliverable and the
place to start. Summary of where the index components stand:

| component | held-out result | status |
|---|---|---|
| 1 — tempo | 72.9% within 5%, 11% octave errors | misses the 75% bar; ~86% folded accuracy means an octave-robust form may be salvageable |
| 2 — energy | r = 0.54 loudness-to-loudness | weakest of the three |
| 3 — minor-mode share | Matthews +0.11, unstable across splits | drop, unless the sample-rate defect below explains it |

The 39-track calibration sample was replaced by a 196-track corpus with a preregistered
89/107 select/validate split. Every 39-track figure it had reported was optimistic.

**Do not run `pipeline audio` at scale.** The 156k-track crawl is still deferred, and it is
now more clearly premature than before: it would freeze a known-unfit extractor's output
into the production parquet. `pipeline calibrate` prints a loud banner when the extractor
postdates the data, which it currently does.

### Two findings that matter more than the initiative did

**1. Comma-credited artists never resolve.** `names.primary_artist` handles Billboard-style
credits ("Drake Featuring 21 Savage") but not the comma-separated form the Spotify spine
uses ("Olly, JVLI"), so `artist_matches` fails and the track gets no ISRC, no preview, no
audio, no lyrics. That is **37,295 of 156,182 distinct panel tracks (23.9%)**, and the
missingness is structured on both axes the study identifies from: 7.8% comma-credited in the
US against 52.8% in India and 52.4% in Chile, and ~0.7% before 2023 against ~39% after.
Country and date fixed effects cannot absorb it, because collaborations are not a random
musical subset. This is the third bug in this project whose shape mimics a real trend.
Fix sketch: match the full credit string OR any comma-separated segment, full string first
so "Tyler, The Creator" and "Earth, Wind & Fire" survive. Needs its own task and tests.

**2. Nothing resamples.** `TARGET_SR = 22050` appears only as a default argument;
`grep -rn resample pipeline/` returns nothing. Production decodes Deezer previews at
44,100 Hz, while every test in `test_audio.py` passes `sr=22050` explicitly — so the
synthetic suite has been validating a configuration production never runs. This is very
likely why two separate fixes passed every synthetic test and then failed on real music.
Chroma is the worst hit: at 44,100 Hz the band needs ~2 STFT bins per semitone to separate
pitch classes and only clears that above ~800 Hz, so most of the 100-2000 Hz chroma band
sits below its own resolution limit. All three components' numbers are **lower bounds**
until this is fixed. Fix sketch: resample on decode (makes every existing constant and test
honest at once); a longer chroma FFT is a separate, separately-measured change.

### Background jobs

The Internet Archive backfill **finished** — all 15 markets, ~830k rows
(`us` 593 chart days, `global` 686, down to `in` 129). The MusicBrainz identity crawl is
still running and is resumable.

### Suggested order from here

1. Fix comma-credit matching, then re-measure coverage — it changes what every later number
   is computed over, so it comes first.
2. Fix resampling, re-measure the three audio components once, and settle whether mode is
   permanently out.
3. Build components 5 and 6 (catalog share, chart concentration). They need neither audio
   nor lyrics, are unaffected by any of the above, and were always the defensible core.
4. Preregister `docs/methodology.md` before any statistics.

---

## Update — 2026-08-21, late: comma fix, and what re-measuring changed

### The comma-credit bug is fixed (0da67b7)

`artist_matches` compares full credits first, then falls back to `lead_act`, which cuts at
the first comma — on the chart side only. All four search sites (MusicBrainz, Deezer,
LRCLIB's query and its cache key) were also asking for the whole credit string, which was
the half that mattered: verifying a result is worthless if the search never returns it.

Measured on the 204 corpus tracks that had failed: **149 now resolve (73%)**, zero matches
where Deezer's artist does not contain the chart lead act.

### Tempo passes after all — the corpus was biased by the bug

The calibration corpus had been assembled with the broken matcher, so it over-represented
solo-credited Western repertoire. Re-crawling the failures added 148 tracks that form a
clean out-of-sample cohort. **Tempo scores 81.1% within 5% there, against a 75% bar it was
recorded as failing at 72.9%.** Component 1 is usable. Mode is settled the other way: its
out-of-sample Matthews correlation is +0.060, confirming the encouraging +0.225 held-out
figure was noise. See `docs/calibration.md`.

### Components 5 and 6 are NOT the safe pair I called them (a53113f)

Full write-up in `docs/components.md`. Two problems:

- **Catalog share is ~97% wrong before 2023.** It needs a release date per track; published
  dates arrive only with the 2023-2025 archive, and the first-charted fallback calls 96.9%
  of catalog rows new. A catalog track re-entering the charts is exactly a track whose first
  panel appearance is recent — so the fallback is anti-correlated with what it estimates,
  not merely noisy. The apparent rise from 0.008 (2017) to 0.210 (2023) is release dates
  arriving, not a trend. `catalog_reliable` rates 2019-2022 at 91-100% and does not catch
  it; that flag measures panel depth, not date quality.
- **HHI needs stream counts, and `kaggle_modern` has none.** Zero of its 2.09M rows carry
  streams, so 2023-2025 concentration is computable only for the 15 markets the Internet
  Archive backfill covered — the 3-13% coverage in the components table.

### Highest-value work remaining, in order

1. **Real release dates for pre-2023 tracks.** This is what unblocks component 5, and both
   sources are already wired: Deezer returns `release_date` on track detail (the audio crawl
   already stores it) and MusicBrainz has first-release dates. Neither has run at the needed
   scale. Until it does, component 5 is defensible from 2023 only.
2. **Backfill more markets from the Internet Archive** to widen HHI's recent-window reach.
   The machinery is resumable and covered 15 markets in ~14 hours.
3. **Fix the two audio defects** (nothing resamples; chroma's per-pitch-class bin imbalance)
   and re-measure once. Tempo is usable now but both numbers are lower bounds.
4. **Preregister `docs/methodology.md`** before any statistics, stating the usable window per
   component — 2023+ for catalog share, 15 markets for recent HHI.

### Still running

MusicBrainz identity crawl: 19% of the 32,683 Billboard tracks, covering 42.6% of chart
rows (it runs most-charted-first, so coverage front-loads). ~3 days to complete at its
current rate. It targets the Billboard spine only, where comma credits are 1.5% of rows, so
the comma fix does not require restarting it.
