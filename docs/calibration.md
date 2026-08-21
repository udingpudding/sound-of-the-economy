# Calibrating the audio extractor

`pipeline/features/audio.py` is written on numpy and scipy, so its definitions are ours. The
risk in owning them is being confidently wrong, and the synthetic tests cannot catch that —
a click track really is 120 BPM, but real music is polyphonic and its periodicity is
ambiguous in ways a click track never is.

The check: roughly 25,000 tracks in the 2023-2025 window carry Spotify's own tempo, energy
and mode. This compares our extraction against them.

**Result on a first sample of 39 overlapping tracks: components 1-3 are not yet fit to use.**
Reported here before any of them enters an index.

## Tempo — the mechanism works, the octave choice does not

| | |
|---|---:|
| Within 5% of Spotify | 59% |
| Exactly half or double | 13% |
| Neither | 28% |
| Correlation, raw | **0.20** |
| Correlation, after folding to the nearest octave | **0.88** |

The gap between 0.20 and 0.88 is the whole finding. The onset detection and autocorrelation
are recovering the right periodicity; what fails is deciding *which* multiple of it to call
the tempo. Blinding Lights came back at 86 against Spotify's 171, Perfect at 178 against 95.

The log-normal prior fixed this for synthetic click tracks and does not survive real music,
where the strongest periodicity is often the bar rather than the beat. A raw correlation of
0.20 would enter the index as noise, and noise weighted toward slow readings is the worst
possible failure here — slow music *is* the hypothesis.

## Mode — worse than guessing

| | |
|---|---:|
| Our major share | 90% |
| Spotify's major share | 72% |
| Agreement | **62%** |

62% looks better than a coin flip until you notice that **always answering "major" scores
72%**. The detector is worse than a constant, so it carries negative information. Component 3
must not be computed from it.

The likely cause is that a Krumhansl-Schmuckler correlation over a whole 30-second chroma
summed across frames is dominated by low-frequency energy and harmonic smear, which flattens
the difference between the major and minor profiles.

## Energy — moderate, and loudness is the better measure

| | |
|---|---:|
| Our RMS vs Spotify `energy` | r = 0.55 |
| Our `loudness_db` vs Spotify `loudness` | r = 0.68 |

The loudness comparison is the like-for-like one and it is the stronger of the two. Spotify's
`energy` is a composite perceptual measure rather than an amplitude, so 0.55 is agreement
between two different constructs and should not be read as error.

## What this means

- **Do not run the full extraction yet.** Roughly 156,000 tracks at ~2s each is a day of
  crawling a free service for numbers that are, for mode, worse than a constant.
- **Tempo is fixable** and worth fixing: fold candidate tempos to a canonical octave using
  the onset envelope's own autocorrelation peaks rather than a fixed prior, then re-measure.
- **Mode needs a different method or should be dropped.** Chroma computed per frame and
  aggregated, restricted to a mid-frequency band, is the obvious next attempt.
- **Loudness can proceed** as the energy component, described as loudness rather than as
  Spotify's `energy`.
- Re-run this calibration on a larger sample after any change. 39 tracks is enough to show
  mode is broken; it is not enough to certify a fix.
