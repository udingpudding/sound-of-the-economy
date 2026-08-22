"""Components 1-3: tempo, energy and mode, from 30-second previews.

Written on numpy and scipy rather than librosa. The immediate reason is that librosa pulls
numba, which pulls llvmlite, which will not build here without a CMake toolchain. The better
reason is that the definitions become ours: the methodology can state exactly what "energy"
means in this project instead of deferring to a library default that changes between
releases.

The risk in owning them is being confidently wrong, so the extractor is checked twice. The
tests here use synthetic signals with known answers — a click track really is 120 BPM, a C
major triad really is major — and the calibration step compares the whole thing against
Spotify's own tempo, energy and mode on the ~25,000 tracks where both exist. The synthetic
tests are the more important half: calibration can only show agreement, which would look
identical if both implementations were wrong in the same direction.

**No audio is ever written to disk.** Previews are decoded from memory, become a feature
vector, and are discarded. See docs/methodology.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

#: The analysis sample rate. ``extract`` resamples every input to it, so a preview's encoder
#: cannot change the answer: the FFT bin width is ``sr / FRAME``, and at 48,000 Hz a semitone
#: near C5 spans barely one bin, which was enough to turn a C major triad into E minor while
#: 44,100 Hz called it correctly.
#:
#: 44,100 rather than the 22,050 this constant used to name, for two reasons. It is what
#: Deezer previews almost always decode to, so it leaves the figures already measured against
#: the corpus standing rather than requiring every one to be re-earned. And halving the rate
#: would halve the onset envelope's frame rate to 43 fps, where a 200 BPM track's period is
#: 12.9 frames and half-frame quantisation is already a 3.9% tempo error.
#:
#: The cost is on the other side: a lower rate gives finer *relative* frequency resolution, so
#: chroma is sharper at 22,050 (0.82 confidence on a clean triad against 0.75 at 44,100). The
#: way to buy that back without giving up tempo resolution is a longer frame for chroma alone,
#: which is a separate change and needs its own measurement.
TARGET_SR = 44100

FRAME = 2048
HOP = 512

#: Plausible tempo range. Autocorrelation peaks at harmonics as well as the true period, so
#: without bounds a 128 BPM track reports 64 or 256 — an octave error escaping into the
#: index rather than being caught.
MIN_BPM = 50.0
MAX_BPM = 210.0

#: Half-width, in analysis frames, of the local window summed around each candidate lag
#: before it is scored (see ``_peak_mass``).
#:
#: A single autocorrelation sample is fragile: the true period rarely lands on an exact
#: integer number of hops, so its energy is split across two or three adjacent lags rather
#: than concentrated in one — which, not any octave ambiguity, is why a 120 BPM click track
#: used to read 60.09 and a 140 BPM one 69.84 while 90 and 160 came out exact. Summing a
#: small neighbourhood recovers a candidate's true peak mass without smoothing away
#: structure a real onset envelope needs.
PEAK_WINDOW = 2

#: How many of a candidate lag's own integer multiples — itself, its double, triple, ... —
#: are summed when scoring it (see ``_harmonic_family_score``). Four reaches out to a
#: two-bar span for a quarter-note beat, which is enough to separate a genuine periodicity
#: from a lone, unsupported peak without paying for many lag evaluations per candidate.
N_HARMONICS = 4

#: Centre and width of a log-normal prior over tempo, multiplied into the harmonic-family
#: score before picking a peak.
#:
#: Restored in task-1-fix-1 after being measured against 196 real tracks with Spotify's own
#: tempo as ground truth. The family score alone made an octave error on 42% of the held-out
#: half of that corpus, against 8.4% for the pre-Task-1 code — which paired this prior with
#: the raw, unsmoothed autocorrelation and no family score. The prior has never been measured
#: in isolation, and could not be: with no audio-dependent term it would return the candidate
#: nearest 120 BPM for every track. The family score cannot resolve the octave by itself —
#: see ``_harmonic_family_score`` for why the argument that it could was wrong. The
#: prior is not a fudge factor standing in for that gap: 120 BPM is the empirical centre of
#: the tempo listeners spontaneously tap to (the "preferred tempo" effect), and Spotify's own
#: ground truth is itself a perceptual judgement, so a perceptual prior is measuring the same
#: thing the target measures. These two values are given, not tuned — do not adjust them.
TEMPO_PRIOR_CENTRE = 120.0
TEMPO_PRIOR_WIDTH = 0.9

#: Below this there is not enough signal to estimate a tempo. Deezer occasionally serves a
#: truncated preview, and a tempo from half a second of audio is not a tempo.
MIN_SECONDS = 5.0

#: Frequency band chroma is computed over, in Hz (see ``chroma``). Below ``CHROMA_MIN_HZ``
#: is sub-bass and kick-drum energy: loud, but poorly pitched relative to what a 2048-sample
#: frame can resolve. A bass line does carry real harmonic information down there — a low E
#: is about 41 Hz — so this band edge discards some genuine signal; it is the resolution
#: limit, not irrelevance, that justifies the cut. Above ``CHROMA_MAX_HZ`` the energy is
#: mostly cymbals, hi-hat and breath, though upper harmonics and high vocals reach up there
#: too, so this edge is an engineering approximation rather than a clean boundary.
#: Restricting to the band
#: where fundamentals and early harmonics of a mix's melodic/harmonic content actually sit is
#: standard practice in chroma extraction and a reasonable starting point taken directly from
#: task-2-brief — not a value tuned against the corpus, which this component cannot be (see
#: ``chroma``'s docstring for why).
CHROMA_MIN_HZ = 100.0
CHROMA_MAX_HZ = 2000.0

#: The band chroma actually uses, expressed in semitones rather than Hz, because the defect
#: this replaced was precisely that a band defined in Hz cannot contain a whole number of
#: octaves. 48 semitones from MIDI 45 (A2, 110 Hz) to MIDI 92 (G#6, 1661 Hz): exactly four
#: octaves, so every pitch class appears exactly four times and a flat spectrum produces a
#: flat chroma. Both edges sit inside the CHROMA_MIN_HZ-CHROMA_MAX_HZ range above, whose
#: reasoning still applies — this is that band rounded inward to an octave boundary.
CHROMA_MIN_MIDI = 45
CHROMA_OCTAVES = 4
CHROMA_SEMITONES = 12 * CHROMA_OCTAVES

#: Krumhansl-Schmuckler key profiles: the average distribution of pitch-class weight in
#: major and minor tonal music. Correlating an observed chroma against all twelve rotations
#: of both gives the key and the mode.
_KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


@dataclass(frozen=True, slots=True)
class AudioFeatures:
    """Derived numbers only — never audio, never a URL that expires."""

    tempo_bpm: float | None
    rms_energy: float
    loudness_db: float
    spectral_centroid_hz: float | None
    key: int | None
    mode: str | None
    key_confidence: float
    duration_seconds: float


def _mono(y: np.ndarray) -> np.ndarray:
    return y.mean(axis=1) if y.ndim > 1 else y


def rms_energy(y: np.ndarray) -> float:
    """Root-mean-square amplitude. A sine of amplitude a gives a/sqrt(2)."""
    y = _mono(np.asarray(y, dtype=np.float64))
    if y.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(y**2)))


def loudness_db(y: np.ndarray) -> float:
    """RMS in decibels, floored so digital silence does not return negative infinity."""
    rms = rms_energy(y)
    return float(20 * np.log10(max(rms, 1e-10)))


def _magnitude_spectrogram(y: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    from scipy.signal import stft

    freqs, _, spectrum = stft(
        _mono(np.asarray(y, dtype=np.float64)),
        fs=sr,
        nperseg=FRAME,
        noverlap=FRAME - HOP,
        boundary=None,
        padded=False,
    )
    return freqs, np.abs(spectrum)


def spectral_centroid(y: np.ndarray, sr: int = TARGET_SR) -> float | None:
    """Centre of mass of the spectrum — a brightness proxy."""
    freqs, magnitude = _magnitude_spectrogram(y, sr)
    total = magnitude.sum()
    if total <= 0:
        return None
    weights = magnitude.sum(axis=1)
    return float((freqs * weights).sum() / weights.sum())


def onset_envelope(y: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
    """Spectral flux: how much the spectrum brightens frame to frame.

    Only increases count. Energy falling away is a note ending, which is not an onset, and
    counting it would double every rhythmic event and halve the tempo.
    """
    _, magnitude = _magnitude_spectrogram(y, sr)
    flux = np.diff(magnitude, axis=1)
    return np.maximum(flux, 0).sum(axis=0)


def _peak_mass(correlation: np.ndarray, halfwidth: int = PEAK_WINDOW) -> np.ndarray:
    """Local peak mass at each lag: the (clipped-to-nonnegative) correlation summed over a
    small neighbourhood, rather than read from one sample.

    Point-sampling the raw autocorrelation is the thing that actually caused the old octave
    errors on synthetic click tracks: the true period rarely divides the hop size evenly, so
    its energy shows up split across two or three neighbouring lags instead of concentrated
    in one. Summing a small window turns that split mass back into a single comparable
    number per lag before any octave reasoning happens.
    """
    kernel = np.ones(2 * halfwidth + 1)
    return np.convolve(np.maximum(correlation, 0.0), kernel, mode="same")


def _harmonic_family_score(mass: np.ndarray, lag: int, n_harmonics: int = N_HARMONICS) -> float:
    """Sum of a candidate lag's own integer multiples — 1x, 2x, 3x, ... — never its
    fractions.

    Only checking multiples is deliberate. A real periodicity at lag L is, by definition,
    also periodic at 2L, 3L, ...: that reinforcement is what separates a genuine beat from
    an unsupported, one-off peak. Checking L's *half* as well was tried and rejected — a
    slower candidate's half position frequently lands exactly on a faster, unrelated true
    period, which lends the slower reading credit it did not earn.

    This function does NOT resolve the octave by itself, and an earlier version of this
    docstring claimed it did: for a true period P, candidate P scores {P, 2P, 3P, 4P} while
    candidate 2P scores {2P, 4P, 6P, 8P}. The second is not a subset of the first — it
    reaches to 6P and 8P, which the first never sees. Worse, every member of 2P's family
    lands on a metrically strong position (each is itself an even multiple of P), while P's
    own family includes 3P, an off-beat, syncopated position carrying little mass in most
    pop music. So the half-tempo candidate routinely out-scores the true period on real
    audio — measured directly at 42% octave errors on held-out real tracks when this score
    was used alone (see ``TEMPO_PRIOR_CENTRE``). Resolving that requires the perceptual
    prior below; this function only measures how well-reinforced a candidate is, not which
    reinforced candidate is the beat.
    """
    total = 0.0
    for multiple in range(1, n_harmonics + 1):
        index = lag * multiple
        if index < mass.size:
            total += float(mass[index])
    return total


def estimate_tempo(y: np.ndarray, sr: int = TARGET_SR) -> float | None:
    """Tempo in BPM, from the autocorrelation of the onset envelope.

    The octave — which multiple of the detected periodicity to report — is chosen by each
    candidate lag's harmonic-family score (see ``_harmonic_family_score``) multiplied by a
    log-normal prior over plausible tempos (``TEMPO_PRIOR_CENTRE``/``TEMPO_PRIOR_WIDTH``).
    Neither carries the decision alone. Measured against 196 real tracks, on the held-out
    half: the family score by itself made an octave error on 42%, the pre-Task-1 code (this
    prior over the raw, unsmoothed autocorrelation) on 8.4%, smoothing plus this prior
    without the family score on 6.5%, and the two combined on 11.2%.

    Note what that last pair says: the combination is NOT the best on octave errors alone.
    It was chosen because it wins the measures the index actually depends on — agreement
    within 5% of Spotify (72.9%, against 69.2% and 67.3%), raw correlation, and folded
    accuracy. It trades a few more clean half/double errors for markedly fewer wild misses.
    See ``task-1-fix-1-report.md`` and ``docs/calibration.md``.

    ``MIN_BPM``/``MAX_BPM`` still bound the search. Without *some* bound it would run into
    the near-zero lags, where the autocorrelation is largest for reasons that have nothing
    to do with a beat.
    """
    envelope = onset_envelope(y, sr)
    if envelope.size < 8 or not np.any(envelope > 0):
        return None

    envelope = envelope - envelope.mean()
    correlation = np.correlate(envelope, envelope, mode="full")[envelope.size - 1 :]
    if correlation[0] <= 0:
        return None

    frame_rate = sr / HOP
    min_lag = max(1, round(frame_rate * 60.0 / MAX_BPM))
    max_lag = min(correlation.size - 1, round(frame_rate * 60.0 / MIN_BPM))
    if max_lag <= min_lag:
        return None

    lags = np.arange(min_lag, max_lag + 1)
    window = correlation[min_lag : max_lag + 1]
    if not np.any(window > 0):
        return None

    mass = _peak_mass(correlation)
    scores = np.array([_harmonic_family_score(mass, lag) for lag in lags])
    if not np.any(scores > 0):
        return None

    candidate_bpm = 60.0 * frame_rate / lags
    prior = np.exp(-0.5 * (np.log2(candidate_bpm / TEMPO_PRIOR_CENTRE) / TEMPO_PRIOR_WIDTH) ** 2)
    lag = int(lags[np.argmax(scores * prior)])
    return float(60.0 * frame_rate / lag)


@lru_cache(maxsize=8)
def _pitch_class_filters(sr: int, n_bins: int) -> np.ndarray:
    """A (12, n_bins) matrix folding an FFT frame into pitch classes with equal class weight.

    This replaces assigning each bin to its nearest pitch class, which is what made white
    noise come back as A minor at 0.59 confidence. STFT bins are evenly spaced in Hz while
    pitch classes widen geometrically, so over the old 100-2000 Hz band pitch class A
    collected 12 of the 88 bins and C# collected 4; a per-class sum therefore reported the
    bin grid, and ``estimate_key``'s Pearson correlation is invariant to scale and offset
    but not to a per-class multiplier.

    Each of the 48 semitones in the band gets a triangular filter, one semitone wide either
    side, whose weights sum to one. A semitone's contribution is therefore independent of how
    many bins happen to land in it, and since the band spans exactly four octaves each pitch
    class collects exactly four semitones. Flat input gives flat chroma by construction
    rather than by tuning.

    **The low end is smeared, not resolved.** A 2048-sample frame at 44,100 Hz has 21.5 Hz
    bins, while a semitone at 110 Hz is 6.5 Hz wide, so semitones below about 362 Hz are
    narrower than one bin and adjacent ones necessarily draw on the same bins. A real
    constant-Q transform fixes that by using a longer window at low frequencies. This does
    not: it removes the *bias* — the defect, where a class's weight tracked its bin count —
    and leaves neighbouring low-register classes correlated. That is a resolution limit
    rather than a systematic error, and it does not manufacture a key from noise.
    """
    freqs = np.fft.rfftfreq(FRAME, d=1.0 / sr)[:n_bins]
    audible = freqs > 0
    semitones = CHROMA_MIN_MIDI + np.arange(CHROMA_SEMITONES)
    centres = 440.0 * 2.0 ** ((semitones - 69) / 12.0)

    # Distance in semitones from each filter centre to each bin; the triangle is defined on
    # that log-frequency axis, which is the whole point.
    distance = np.full((CHROMA_SEMITONES, n_bins), np.inf)
    distance[:, audible] = np.abs(12.0 * np.log2(freqs[audible][None, :] / centres[:, None]))
    weights = np.clip(1.0 - distance, 0.0, None)

    totals = weights.sum(axis=1)
    # A semitone narrower than the bin spacing can end up with no bin inside its triangle at
    # all. Falling back to its nearest bin keeps every semitone contributing exactly one
    # unit, which is what makes the class totals equal.
    for index in np.flatnonzero(totals == 0):
        weights[index, np.argmin(distance[index])] = 1.0
        totals[index] = 1.0
    weights /= totals[:, None]

    folded = np.zeros((12, n_bins))
    for index, semitone in enumerate(semitones):
        folded[semitone % 12] += weights[index]
    return folded


def chroma(y: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
    """Energy folded into twelve pitch classes, A4 = 440 Hz.

    Computed per frame and aggregated, rather than the earlier whole-clip sum over the full
    spectrum, which is what task-2-brief traced the major-mode bias to. Three changes, all
    aimed at the same target — letting pitch content, not loudness, decide the vector:

    - Restricted to ``CHROMA_MIN_HZ``-``CHROMA_MAX_HZ``. The earlier version summed the
      entire spectrum, so a track's low end — loud, harmonically smeared, and, for the
      lowest notes, below what a 2048-sample frame resolves into a clean pitch class at all
      — could swamp whatever the melodic/harmonic content was actually doing.
    - Each frame is L1-normalised over the band before it is added in. Previously a single
      loud bar (or a loud drum hit) contributed more raw energy than several quiet ones
      combined, so the whole-clip aggregate reflected which section was loudest more than
      which pitch classes were present. Normalising per frame gives every frame one vote
      regardless of its volume.
    - Magnitude is log-compressed (``log1p``) before normalising. This was intended to
      narrow the gap between a fundamental and a tonic's own upper harmonics — most
      relevantly its fifth harmonic, which lands on the major third. **Measured afterwards,
      it does essentially nothing here.** Previews decode to float32 in [-1, 1] and scipy's
      STFT divides by the window sum, so in-band magnitudes reach about 0.15 at the loudest
      and 1e-6 at the median, where ``log1p(x)`` is within a few percent of ``x``. Removing
      it shifts the normalised chroma by at most 0.003 and changed no key call under test.
      Left in because it costs nothing and would matter if the scaling changed, but it
      should not be credited with any of this function's behaviour.

    These changes were made to reduce the major bias task-2-brief documented (50.0%
    agreement against a 52.0% constant-"major" baseline). **The corpus has since been
    re-crawled and the answer is in: they did not fix mode, they inverted its bias.** Minor
    recall rose from 6/94 to 74/94 while major recall fell from 90.2% to 31.4%, leaving a
    Matthews correlation of +0.11 that is unstable across splits. ``docs/calibration.md``
    identifies the likelier culprit, which this change leaves untouched: the band's bins are
    linear in Hz while pitch classes widen geometrically, so pitch class A collects 12 of the
    88 band bins and C# collects 4, and input with no pitch content inherits that shape.
    """
    _, magnitude = _magnitude_spectrogram(y, sr)
    filters = _pitch_class_filters(sr, magnitude.shape[0])

    # Per-frame weighting happens on the band the filters cover, so a frame's one vote is
    # decided by its in-band content rather than by energy the filters will discard.
    in_band = filters.sum(axis=0) > 0
    log_magnitude = np.log1p(magnitude[in_band, :])

    frame_totals = log_magnitude.sum(axis=0)
    active = frame_totals > 0
    if not np.any(active):
        return np.zeros(12, dtype=np.float64)
    normalised = log_magnitude[:, active] / frame_totals[active]

    # One matrix multiply for "fold each frame's normalised bins into pitch classes, then add
    # the frames", rather than a Python loop over frames.
    return (filters[:, in_band] @ normalised).sum(axis=1)


def estimate_key(chroma_vector: np.ndarray) -> tuple[int | None, str | None, float]:
    """Key and mode by correlating a chroma vector against the Krumhansl-Schmuckler profiles.

    Returns ``(key, mode, confidence)``. A flat chroma — uniform energy across all twelve
    pitch classes — is noise rather than a key, and returns zero confidence.

    Unchanged by task-2-brief: the correlation is a standard Pearson correlation (mean-
    centred vector against each mean-centred, rotated profile), which is scale-invariant, so
    it does not care that ``chroma`` now returns a differently-scaled vector than before (one
    normalised per frame and log-compressed, rather than a raw whole-clip magnitude sum). No
    structural problem was found in this function itself — the bias task-2-brief measured is
    diagnosed there as coming from what ``chroma`` fed it, not from this correlation. Whether
    that diagnosis is right was settled by re-crawling the corpus: the new ``chroma`` did
    not fix mode, it inverted the bias. This function is still not the cause, but one of its
    properties matters for what is — a Pearson correlation is invariant to scale and offset,
    and NOT to a per-pitch-class multiplier, which is exactly what ``chroma``'s uneven bin
    counts hand it. See ``docs/calibration.md``.
    """
    vector = np.asarray(chroma_vector, dtype=np.float64)
    if vector.sum() <= 0 or np.allclose(vector, vector[0]):
        return None, None, 0.0

    centred = vector - vector.mean()
    if not np.any(centred):
        return None, None, 0.0

    best = (None, None, -np.inf)
    for mode_name, profile in (("major", _KS_MAJOR), ("minor", _KS_MINOR)):
        profile_centred = profile - profile.mean()
        for shift in range(12):
            rotated = np.roll(profile_centred, shift)
            denominator = np.linalg.norm(centred) * np.linalg.norm(rotated)
            score = float(centred @ rotated / denominator) if denominator else 0.0
            if score > best[2]:
                best = (shift, mode_name, score)

    key, mode_name, score = best
    return key, mode_name, max(0.0, score)


def _resample(y: np.ndarray, sr: int, target: int = TARGET_SR) -> np.ndarray:
    """Rate-convert to the analysis rate, exactly and cheaply when the rates are commensurate.

    ``resample_poly`` on the gcd-reduced ratio is a polyphase FIR, which is both faster and
    less prone to edge artefacts than an FFT resampler on clips this short. 44,100 and 48,000
    reduce to 147/160, so even the awkward case stays a rational conversion.
    """
    if sr == target:
        return y
    from math import gcd

    from scipy.signal import resample_poly

    divisor = gcd(int(sr), int(target))
    return resample_poly(y, int(target) // divisor, int(sr) // divisor).astype(np.float64)


def extract(y: np.ndarray, sr: int = TARGET_SR) -> AudioFeatures | None:
    """Every component from one decoded preview, or ``None`` if it is too short to measure."""
    mono = _mono(np.asarray(y, dtype=np.float64))
    duration = mono.size / sr
    if duration < MIN_SECONDS:
        return None

    # Duration is taken from the original rate, before resampling, because it is a fact about
    # the recording; everything below is a measurement and belongs at one common rate.
    mono = _resample(mono, sr)
    sr = TARGET_SR

    key, mode_name, confidence = estimate_key(chroma(mono, sr))
    return AudioFeatures(
        tempo_bpm=estimate_tempo(mono, sr),
        rms_energy=rms_energy(mono),
        loudness_db=loudness_db(mono),
        spectral_centroid_hz=spectral_centroid(mono, sr),
        key=key,
        mode=mode_name,
        key_confidence=confidence,
        duration_seconds=duration,
    )
