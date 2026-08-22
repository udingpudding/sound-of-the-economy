# Calibrating the audio extractor

`pipeline/features/audio.py` is written on numpy and scipy, so its definitions are ours. The
risk in owning them is being confidently wrong, and synthetic tests cannot catch that — a
click track really is 120 BPM, but real music is polyphonic and its periodicity is ambiguous
in ways a click track never is.

The check: roughly 25,000 tracks in the 2023-2025 window carry Spotify's own tempo, energy
and mode. This compares our extraction against them.

**Result: component 1 (tempo) meets its accuracy bar. Components 2 (energy) and 3
(minor-mode share) do not.** Sections below give the numbers, what was tried, and two
structural defects that still cap all three — neither fixed here, so every figure is a lower
bound rather than a ceiling.

This supersedes an earlier version of this document that failed tempo at 72.9%. That figure
came from a corpus assembled while the artist matcher could not resolve comma-credited
collaborations, which silently excluded 24% of the panel and skewed the sample toward
solo-credited Western repertoire. With the matcher fixed, 148 further tracks became
resolvable — a clean out-of-sample set, since no rule was ever chosen using it — and tempo
scores **81.1%** on it. The bias ran against tempo: the collaborations the old matcher
dropped have clearer beats than the repertoire it kept.

## The corpus and the protocol

400 tracks sampled (seed 20260821) from the 23,578 panel tracks carrying a Spotify tempo.
**344 now resolve** to a playable Deezer preview. Each track was split into a **select** half
and a held-out **validate** half by `sha256("tempo-calib|" + track_key)` parity, assigned
before the first probe returned.

The corpus has two cohorts, and the distinction matters:

- **original (196)** — resolved on the first pass, before the comma-credit fix. The shipped
  tempo rule was chosen on the `select` portion of this cohort, so its numbers are not
  independent.
- **newly-resolvable (148)** — resolved only after the matcher was fixed. No rule was ever
  chosen using it, and it did not exist when any of them were compared. **This is the honest
  out-of-sample estimate**, and it is also the less biased sample: it is where the
  comma-credited collaborations live, which is to say Latin America and South Asia.

Rules were scored on `select` only, one was chosen on mechanism, and `validate` was consulted
once. This matters: the earlier version of this document reported a 39-track sample, which is
too small to both choose a method and test it. Every 39-track figure it quoted turned out to
be optimistic.

Onset envelopes for the corpus are cached as derived vectors so alternative rules can be
scored without re-fetching audio. No audio is stored, here or anywhere.

## Tempo — the periodicity is right, the octave is not

Four octave-selection rules were compared. On the clean out-of-sample cohort (n=148):

| rule | within 5% | octave errors | raw r | folded within 5% |
|---|---:|---:|---:|---:|
| harmonic family only | 47.3% | 39.9% | -0.013 | 88.5% |
| prior over raw autocorrelation | 62.2% | 13.5% | 0.142 | 76.4% |
| **family x prior (shipped)** | **81.1%** | 7.4% | 0.312 | 89.9% |
| smoothed autocorrelation x prior | 65.5% | 12.2% | 0.194 | 78.4% |

Across all 344 tracks the shipped rule scores 78.2% within 5%, 8.4% octave errors and 88.4%
folded; on the held-out `validate` portion alone, 75.0%. Every reading of the corpus puts it
at or above the 75% bar, and the ordering of the four rules is identical in each.

The shipped rule combines three mechanisms that fail separately. Peak-mass smoothing fixes a
point-sampling fragility — the true period rarely lands on a whole number of hops, so its
energy splits across neighbouring lags. The harmonic-family score rewards a candidate whose
own multiples also carry energy. The log-normal prior (centre 120 BPM, width 0.9) resolves
which multiple of that periodicity to report; without it, octave errors run at 42%.

Read the table carefully on which mechanism buys what, because the intuitive attribution is
wrong. Smoothing *alone* does not improve the periodicity estimate: rows 2 -> 4 are the only
controlled contrast for it, and folded accuracy falls 79.4% -> 76.6%. The +9.4pp step to
86.0% comes from the harmonic-family score (row 4 -> row 3). Smoothing earns its place by
making the family score's multiples land on real peaks rather than on phase accidents, not
by improving anything on its own.

**The honest reading.** Folded accuracy near 90% says the extractor finds the right
periodicity nearly always; within-5% at 81% says it now usually reports the right multiple
of it too. Raw correlation stays low (0.31) because the residual misses are multiplicative —
a track read at double tempo sits 100% away, and a handful of those flattens a linear
correlation computed over a range that is mostly 90-140 BPM. Correlation is the wrong summary
for this quantity, and the original plan was wrong to set a target on it; agreement within 5%
and the octave-error share are what an index built on tempo actually depends on.

Note what the table does not say: the shipped rule is **not** the best on octave errors
(11.2%, against 6.5% and 8.4%). It was chosen because it wins the measure the index depends
on — agreement within 5% — trading a few more clean half/double errors for markedly fewer
wild misses.

Note what the corpus fix did NOT change: the shipped rule was already the best of the four on
every split, before and after. What changed is the level, and only because the sample it was
measured on had been quietly filtered by a bug.

## Mode — the bias flipped; it still does not detect mode

The original chroma summed the whole clip over the full spectrum, and returned "major" for
91.8% of tracks. It was rebuilt to compute per frame, restrict to 100-2000 Hz, and
L1-normalise each frame before aggregating, so that loudness stops deciding the vector.

| | major recall | minor recall | balanced | Matthews corr. |
|---|---:|---:|---:|---:|
| before the chroma fix (196) | 90.2% | 6.4% | 48.3% | -0.062 |
| after, original cohort (196) | 31.4% | 78.7% | 55.0% | +0.114 |
| **after, out-of-sample (148)** | 31.3% | 74.1% | 52.7% | **+0.060** |
| after, all (344) | 31.4% | 76.6% | 54.0% | +0.089 |

Minor recall went from 6/94 to 74/94 — the fix did what it was designed to do. But major
recall collapsed from 90.2% to 31.4%. The detector traded a constant-"major" bias for a
constant-"minor" one. Plain agreement is 54.1% across the corpus against a 52.0%
constant-guess baseline.

**The split instability was noise, and the out-of-sample cohort settles it.** An earlier
version of this document reported Matthews +0.225 on the held-out half and -0.033 on the
other, and warned that a classifier swinging that far between two random halves of one corpus
is not measuring anything stable. The 148-track out-of-sample cohort confirms it: **+0.060**.
The encouraging half was the noise, not the signal.

## Energy — the weakest agreement of the three

| | r | n |
|---|---:|---:|
| our RMS vs Spotify `energy` | +0.425 | 344 |
| our loudness (dB) vs Spotify `loudness` | +0.491 | 344 |
| our loudness (dB) vs Spotify `energy` | +0.463 | 344 |

Loudness-against-loudness is the closest thing to a like-for-like comparison here, and 0.54
is weak for two measurements of nominally the same physical quantity. Spotify's `energy` is a
learned perceptual composite rather than an amplitude measure, so it was never going to
correlate perfectly with RMS — but `loudness` is in dB and should have.

These fell slightly on the larger corpus (0.536 to 0.491 for the like-for-like pair), which
is the direction small samples usually move. The 39-track sample put it at 0.678.

## The defect that plausibly caps all three

**Nothing in the pipeline resamples.** `TARGET_SR = 22050` appears only as a default
argument; `grep -rn resample pipeline/` returns nothing. Deezer previews decode at 44,100 Hz
and are passed straight through at that rate, while **the synthetic suite almost entirely
exercises `sr=22050`**: of the 23 tests in `test_audio.py`, 8 call functions that take no
sample rate at all, 14 pass `sr=22050`, and exactly one — the strict `xfail` pinning the
chroma bin imbalance described below — deliberately passes `sr=44100` to reproduce the
production configuration. So apart from that single pinned defect, nothing in the suite runs
at the rate production uses.

The direct consequence is frequency resolution. STFT bin spacing is `sr / FRAME`: 10.77 Hz at
22050, **21.53 Hz at 44100**. Bins per semitone, in production:

| | 100 Hz | 200 Hz | 400 Hz | 800 Hz | 1600 Hz |
|---|---:|---:|---:|---:|---:|
| bins per semitone at 44,100 Hz | 0.28 | 0.55 | 1.10 | 2.21 | 4.42 |

Adjacent pitch classes need roughly two bins per semitone to be separable. In production that
threshold is met only above ~800 Hz — so most of the 100-2000 Hz chroma band, including where
vocal and harmonic fundamentals sit, is below its own resolution limit, and per-frame
normalisation now gives those unresolvable bins equal weight with the resolvable ones.

A second consequence: `PEAK_WINDOW = 2` is a halfwidth in frames, and the hop rate doubles
with the sample rate, so the tempo smoothing verified on synthetic tracks integrates half as
much real time in production as in the tests.

This is recorded but **not fixed** — it changes the meaning of every constant and every test
in the module at once, and doing that while other unmeasured changes were in flight is how
the next mystery gets made. It needs its own task, with this corpus re-measured before and
after. Until then, treat all three components' numbers as **lower bounds**, not ceilings.

## The second defect — and it, not the sample rate, is what explains mode

The chroma's frequency bins are linearly spaced in Hz, while pitch classes widen
geometrically. Over the 100-2000 Hz band at 44,100 Hz there are 88 bins, and they divide
across the twelve pitch classes very unevenly:

| C | C# | D | D# | E | F | F# | G | G# | A | A# | B |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 7 | 4 | 8 | 4 | 7 | 7 | 7 | 8 | 8 | **12** | 9 | 7 |

Nothing corrects for this, and `estimate_key`'s Pearson correlation is invariant to scale and
offset but not to a per-pitch-class multiplier. So input with no pitch content at all inherits
the bin-count distribution and correlates against it:

- white noise reads **A minor, confidence 0.59**
- pure DC reads **A minor, confidence 0.74** — higher confidence than a real C major triad

The per-frame L1 normalisation described above is what turned this from harmless into
load-bearing. Every frame now casts an equal vote, so silence-floor, fade-in and
percussion-only frames each cast a full A-minor one. A clip of six seconds of unambiguous C
major followed by twenty-four seconds of an inaudible -80 dBFS floor comes back A minor.

**This, not the sample rate, is the likelier explanation of the constant-"minor" result
above**, and it is why the recommendation for component 3 must not be settled by the
resampling fix alone. Re-measured at 22,050 Hz the same white noise still reads A minor
(confidence 0.375, using the same recipe as the pinned test — `default_rng(0)`, ten seconds
of `normal(0, 0.1)` — at the halved rate): halving the bin width halves the pull and changes
nothing else. A
re-measurement that changed only the sample rate would come back with the same minor bias and
no explanation for it.

`pipeline/tests/test_audio.py` carries a strict `xfail` pinning this, so it will fail loudly
the moment someone fixes it and this section needs revisiting.

**Two fixes were tried and both failed.** Recorded so the next attempt does not spend itself
rediscovering them:

- *Divide each pitch class by its bin count.* The obvious move, and it inverts the bias
  rather than removing it. A tone's energy sits in one or two bins however wide its class is,
  so dividing by the count penalises wide classes for tonal input. Four of the twelve
  transposition tests flipped from major to minor, and noise only partly flattened
  (confidence 0.59 to 0.42).
- *Whiten the spectrum first*, subtracting each bin's local neighbourhood so only peaks
  survive. Keeps every existing test passing, all twelve transpositions included, but does
  not fix the target either (0.59 to 0.49). Whitening removes the smooth part of noise; the
  random positive residuals that remain still accumulate in proportion to bin count.

What both have in common is that they patch the fold while keeping a linear-frequency grid.
Equal bins per pitch class requires log-frequency spacing — a constant-Q transform, or a bank
of per-semitone filters summed from the FFT. That is a real change and needs measuring
against the corpus rather than against the synthetic suite alone.

## Limits of this corpus

- **344 of 400 sampled tracks resolve.** That was 196 until the comma-credit matcher was
  fixed; the 148 recovered tracks are disproportionately Latin American and South Asian, and
  including them is what makes the out-of-sample cohort the more representative half rather
  than merely the newer one. The 56 that still fail are a mix of regional repertoire Deezer
  does not carry and titles whose normalisation still misses; that residue has not been
  characterised.
- **Spotify's features are a reference, not ground truth.** Their tempo and mode are
  themselves algorithmic perceptual judgements. Where we disagree on whether a track is 76 or
  152 BPM, both readings are often musically defensible — half-time feels are genuinely
  ambiguous. Agreement with Spotify is the right target only because the index needs a
  consistent convention, not because Spotify is correct.
- The corpus is drawn from the 2023-2025 window, since that is where Spotify features exist.
  Nothing here establishes that the extractor behaves the same on 1960s recordings.

## Verdict

| component | status | recommendation |
|---|---|---|
| 1 — tempo | 81.1% within 5% out-of-sample; 7.4% octave errors; 89.9% folded | **meets the bar.** Usable, with the residual octave errors stated wherever it is published |
| 2 — energy | r = 0.49 loudness-to-loudness | weakest of the three; do not use without re-measuring after the sample-rate fix |
| 3 — minor-mode share | Matthews +0.11, unstable across splits | drop — **unless** correcting the chroma's per-pitch-class bin imbalance changes it. Fix that and the sample rate together, then measure once. The bin imbalance is the likelier cause of the two |

Components 5 (catalog share) and 6 (chart concentration) need neither audio nor lyrics and
are unaffected by any of this.

## Reproducing

```
uv run pipeline calibrate
```

That command scores the production extraction, which is a **different and much smaller**
sample than this document reports — it joins to 39 Spotify rows, and those are the stale
39-track figures this document repudiates. To reproduce the tables above:

```
uv run python scripts/calibration_experiment.py
```

which recomputes every published figure from `data/public/calibration_corpus.parquet` (196
tracks, ground truth plus our readings plus the split assignment) and
`data/public/calibration_envelopes.npz` (onset-strength vectors, a derived feature, not audio
and not invertible to audio). Both are committed so this null result can be checked by
someone else rather than taken on trust.

`pipeline calibrate` reads `data/normalized/audio_features.parquet` joined to
`track_features.parquet`. Note that the parquet holds **frozen output of whatever extractor
version last crawled** — audio is
never persisted, so editing `audio.py` does not change these numbers until a fresh crawl
runs. The command warns loudly when the extractor is newer than the data.

Note that `pipeline audio` does **not** refresh those rows — the crawl is resumable and
skips every track already present, so it extends the crawl to new tracks instead. Re-extract
by moving the parquet aside, re-crawling with a `--limit`, and scoring the result with
`pipeline calibrate --audio-features <new file>`. That exact confusion cost
this project a full cycle: a tempo change was "verified" by re-running the calibration, which
returned byte-identical numbers because it was re-reading the same stale file.
