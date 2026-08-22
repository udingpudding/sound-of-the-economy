# Calibrating the audio extractor

`pipeline/features/audio.py` is written on numpy and scipy, so its definitions are ours. The
risk in owning them is being confidently wrong, and synthetic tests cannot catch that — a
click track really is 120 BPM, but real music is polyphonic and its periodicity is ambiguous
in ways a click track never is.

The check: roughly 25,000 tracks in the 2023-2025 window carry Spotify's own tempo, energy
and mode. This compares our extraction against them.

**Result: components 1 (tempo), 2 (energy) and 3 (minor-mode share) do not meet the accuracy
an index needs.** Reported here before any of them enters one. Sections below give the
numbers, what was tried, and two structural defects that plausibly cap all three — neither of
which was fixed here, so every figure below is a lower bound rather than a ceiling.

## The corpus and the protocol

400 tracks sampled (seed 20260821) from the 23,578 panel tracks carrying a Spotify tempo.
196 resolved to a playable Deezer preview; the rest could not be matched (see *Limits* below,
this is not random). Each track was split into a **select** half (89) and a held-out
**validate** half (107) by `sha256("tempo-calib|" + track_key)` parity, assigned before the
first probe returned.

Rules were scored on `select` only, one was chosen on mechanism, and `validate` was consulted
once. This matters: the earlier version of this document reported a 39-track sample, which is
too small to both choose a method and test it. Every 39-track figure it quoted turned out to
be optimistic.

Onset envelopes for the corpus are cached as derived vectors so alternative rules can be
scored without re-fetching audio. No audio is stored, here or anywhere.

## Tempo — the periodicity is right, the octave is not

Four octave-selection rules were compared. Held-out (n=107):

| rule | within 5% | octave errors | raw r | Spearman | folded within 5% |
|---|---:|---:|---:|---:|---:|
| harmonic family only | 43.9% | 42.1% | -0.021 | -0.053 | 89.7% |
| prior over raw autocorrelation | 69.2% | 8.4% | 0.109 | 0.245 | 79.4% |
| **family x prior (shipped)** | **72.9%** | 11.2% | 0.129 | 0.229 | 86.0% |
| smoothed autocorrelation x prior | 67.3% | 6.5% | 0.077 | 0.209 | 76.6% |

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

**The honest reading.** Folded accuracy near 86% says the extractor finds the right
periodicity most of the time. Within-5% at 72.9% says it reports the wrong multiple of it
often enough to matter. Raw correlation stays near zero because the residual misses are
multiplicative — a track read at double tempo sits 100% away, and a handful of those flattens
a linear correlation computed over a tempo range that is mostly 90-140 BPM.

Note what the table does not say: the shipped rule is **not** the best on octave errors
(11.2%, against 6.5% and 8.4%). It was chosen because it wins the measure the index depends
on — agreement within 5% — trading a few more clean half/double errors for markedly fewer
wild misses.

The select half was more flattering (79.8% within 5%, 6.7% octave errors). The gap between
79.8% and 72.9% is what a held-out split is for.

## Mode — the bias flipped; it still does not detect mode

The original chroma summed the whole clip over the full spectrum, and returned "major" for
91.8% of tracks. It was rebuilt to compute per frame, restrict to 100-2000 Hz, and
L1-normalise each frame before aggregating, so that loudness stops deciding the vector.

| | major recall | minor recall | balanced | Matthews corr. |
|---|---:|---:|---:|---:|
| before | 90.2% | 6.4% | 48.3% | -0.062 |
| after (all 196) | 31.4% | 78.7% | 55.0% | +0.114 |
| after (select, 89) | 30.2% | 66.7% | 48.4% | -0.033 |
| after (validate, 107) | 32.7% | 86.2% | 59.4% | +0.225 |

Minor recall went from 6/94 to 74/94 — the fix did what it was designed to do. But major
recall collapsed from 90.2% to 31.4%. The detector traded a constant-"major" bias for a
constant-"minor" one. Plain agreement is 54.1% across the corpus against a 52.0%
constant-guess baseline.

**Do not quote the held-out number alone.** The protocol pointed at `validate`, where the
result looks like a real gain (61.7% agreement, Matthews +0.225). `select` says the opposite
(44.9%, Matthews -0.033). A classifier whose Matthews correlation swings from -0.03 to +0.23
between two random halves of one corpus is not measuring anything stable, and reporting only
the half the protocol happened to name would be cherry-picking by accident.

## Energy — the weakest agreement of the three

| | r | n |
|---|---:|---:|
| our RMS vs Spotify `energy` | +0.489 | 196 |
| our loudness (dB) vs Spotify `loudness` | +0.536 | 196 |
| our loudness (dB) vs Spotify `energy` | +0.506 | 196 |

Loudness-against-loudness is the closest thing to a like-for-like comparison here, and 0.54
is weak for two measurements of nominally the same physical quantity. Spotify's `energy` is a
learned perceptual composite rather than an amplitude measure, so it was never going to
correlate perfectly with RMS — but `loudness` is in dB and should have.

The 39-track sample put this at 0.678. It was 39 tracks.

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

## Limits of this corpus

- **196 of 400 sampled tracks resolved.** The failures are not random: the matcher does not
  handle comma-separated artist credits (`"Olly, JVLI"`), which are 24% of the panel and
  concentrated in Latin American and South Asian markets. So this corpus over-represents
  solo-credited, US/European/Japanese repertoire, and the figures above may not transfer to
  the markets the geographic panel most depends on.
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
| 1 — tempo | 72.9% within 5% held-out; 11% octave errors | not fit as an absolute BPM series; an octave-robust formulation may be salvageable given ~86% folded accuracy |
| 2 — energy | r = 0.54 loudness-to-loudness | weakest of the three; do not use without re-measuring after the sample-rate fix |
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
