# Fixing the audio extractor

## Context

`pipeline/features/audio.py` extracts tempo, energy and mode from 30-second previews. It
passes its synthetic tests — a click track really is 120 BPM, a C major triad really is
major — and then disagrees with reality. `docs/calibration.md` records the measurement
against Spotify's own figures on 39 overlapping tracks:

- **Tempo** correlates **0.20** raw and **0.88** once folded to the nearest octave. The
  periodicity is being found; the octave choice fails on 41% of tracks.
- **Mode** agrees **62%** of the time, against a **72%** baseline from always answering
  "major". The detector carries negative information.
- **Loudness** correlates 0.68 against Spotify's loudness and needs no work.

Until these are fixed, components 1-3 of the Greyscale Index cannot be computed, and the
156,000-track extraction crawl is not worth running.

## Global Constraints

- **TDD.** Every change starts with a failing test. The existing synthetic tests in
  `pipeline/tests/test_audio.py` must keep passing — they are the guard against a fix that
  games the calibration set.
- **No new heavy dependencies.** numpy and scipy only. librosa is unavailable here (numba →
  llvmlite needs a CMake toolchain).
- **Never write audio to disk.** Decode in memory, discard.
- **`uv run ruff check pipeline/` and `uv run ruff format --check pipeline/` must pass, and
  `uv run pytest -q` must be green** before any commit.
- The calibration set is `data/normalized/audio_features.parquet` joined to
  `data/normalized/track_features.parquet` on `spotify_track_id`. It is already on disk —
  **do not re-crawl it**, and do not hit the network at all.
- Do not tune a threshold until it fits 39 tracks. Prefer a method that is right in
  principle; report the number it achieves honestly, including if it fails.

## Task 1: Choose the tempo octave from the signal, not from a prior

`estimate_tempo` currently multiplies the autocorrelation by a log-normal prior centred on
120 BPM (`TEMPO_PRIOR_CENTRE`, `TEMPO_PRIOR_WIDTH`). That fixes synthetic click tracks and
fails on polyphony, where the strongest periodicity is often the bar rather than the beat.

Replace the fixed prior with octave selection driven by the autocorrelation's own structure.
The intended approach: for each candidate lag, score it by the support it receives across its
own harmonics and subharmonics (the autocorrelation at 2×, 3×, ½× the lag), and pick the
candidate whose harmonic family is best supported. A tempo whose double and half both show
strong peaks is a beat; one that appears alone is likely a bar or a subdivision.

Keep `MIN_BPM`/`MAX_BPM` bounds. You may keep a weak prior as a tiebreak but it must not be
the primary mechanism.

**Success criteria**, measured on the existing calibration set:
- Raw correlation with Spotify's tempo **≥ 0.70** (currently 0.20)
- Within 5% of Spotify **≥ 75%** (currently 59%)
- All existing synthetic tempo tests still pass

Write the measurement as a reusable script at `pipeline/features/calibrate.py` with a
function returning the statistics, so Task 3 can call it rather than re-deriving it.

## Task 2: Fix mode detection, or establish that it should be dropped

`estimate_key` correlates a chroma vector against Krumhansl-Schmuckler profiles. The chroma
is summed across every frame of the clip and across the full frequency range, which is
dominated by low-frequency energy and harmonic smear — flattening the difference between the
major and minor profiles and producing "major" 90% of the time.

Attempt a better chroma: compute it per frame, restrict to a mid-frequency band where pitch
is carried (roughly 100-2000 Hz is a reasonable starting point), normalise each frame before
aggregating so loud frames do not dominate, and consider log-magnitude rather than linear.

**Success criteria:**
- Agreement with Spotify's `mode` **≥ 80%** on the calibration set (currently 62%, and a
  constant "major" scores 72%)
- All existing synthetic mode tests still pass, including transposition equivariance

**If you cannot beat 80%**, that is an acceptable outcome and must be reported as such: leave
the best version you achieved, record the number, and state plainly in your report that
component 3 should be dropped. Do not tune until 39 tracks fit — a detector that beats the
baseline only on this sample is worse than an honest null.

## Task 3: Re-calibrate and rewrite the calibration document

Extend the calibration sample and regenerate the findings.

- Add a `calibrate` command to `pipeline/cli.py` that runs `pipeline/features/calibrate.py`
  over whatever is in `data/normalized/audio_features.parquet` and prints the statistics.
- Rewrite `docs/calibration.md` with the new numbers, keeping its structure: what was
  measured, the result per component, and what it means for the index. Keep the record of
  what the numbers were before these fixes, so the document shows the change.
- State explicitly which components are now fit to use and which are not.

Do not crawl for more tracks — Task 3 works with what is on disk.
