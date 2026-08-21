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

import numpy as np

#: Analysis sample rate. Previews are 30s; downmixing and resampling to this keeps the
#: transform cheap while leaving everything a tempo or chroma estimate needs.
TARGET_SR = 22050

FRAME = 2048
HOP = 512

#: Plausible tempo range. Autocorrelation peaks at harmonics as well as the true period, so
#: without bounds a 128 BPM track reports 64 or 256 — an octave error escaping into the
#: index rather than being caught.
MIN_BPM = 50.0
MAX_BPM = 210.0

#: Centre and width of a log-normal prior over tempo, applied to the autocorrelation before
#: picking a peak.
#:
#: Not a nicety. Autocorrelation peaks as strongly at twice the true period as at the period
#: itself, and which one wins depends on where the beat happens to fall between analysis
#: frames — so a 120 BPM track reported 60.09 and a 140 BPM track 69.84 while 90 and 160
#: came out correct. An octave error that strikes some tempos and not others is worse than a
#: uniform one: slow music is the hypothesis, so a bug that halves *some* tempos would look
#: like a finding about which songs are slow.
TEMPO_PRIOR_CENTRE = 120.0
TEMPO_PRIOR_WIDTH = 0.9

#: Below this there is not enough signal to estimate a tempo. Deezer occasionally serves a
#: truncated preview, and a tempo from half a second of audio is not a tempo.
MIN_SECONDS = 5.0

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


def estimate_tempo(y: np.ndarray, sr: int = TARGET_SR) -> float | None:
    """Tempo in BPM, from the autocorrelation of the onset envelope."""
    envelope = onset_envelope(y, sr)
    if envelope.size < 8 or not np.any(envelope > 0):
        return None

    envelope = envelope - envelope.mean()
    correlation = np.correlate(envelope, envelope, mode="full")[envelope.size - 1 :]
    if correlation[0] <= 0:
        return None

    frame_rate = sr / HOP
    min_lag = max(1, int(round(frame_rate * 60.0 / MAX_BPM)))
    max_lag = min(correlation.size - 1, int(round(frame_rate * 60.0 / MIN_BPM)))
    if max_lag <= min_lag:
        return None

    lags = np.arange(min_lag, max_lag + 1)
    window = correlation[min_lag : max_lag + 1]
    if not np.any(window > 0):
        return None

    candidate_bpm = 60.0 * frame_rate / lags
    prior = np.exp(-0.5 * (np.log2(candidate_bpm / TEMPO_PRIOR_CENTRE) / TEMPO_PRIOR_WIDTH) ** 2)
    lag = int(lags[np.argmax(window * prior)])
    return float(60.0 * frame_rate / lag)


def chroma(y: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
    """Energy folded into twelve pitch classes, A4 = 440 Hz."""
    freqs, magnitude = _magnitude_spectrogram(y, sr)
    weights = magnitude.sum(axis=1)

    usable = freqs > 0
    midi = 69 + 12 * np.log2(np.where(usable, freqs, 1) / 440.0)
    pitch_class = np.rint(midi).astype(int) % 12

    # bincount rather than a Python loop over bins: the loop ran once per frequency bin per
    # track and made the extraction slower than decoding the audio.
    return np.bincount(pitch_class[usable], weights=weights[usable], minlength=12).astype(
        np.float64
    )


def estimate_key(chroma_vector: np.ndarray) -> tuple[int | None, str | None, float]:
    """Key and mode by correlating a chroma vector against the Krumhansl-Schmuckler profiles.

    Returns ``(key, mode, confidence)``. A flat chroma — uniform energy across all twelve
    pitch classes — is noise rather than a key, and returns zero confidence.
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


def extract(y: np.ndarray, sr: int = TARGET_SR) -> AudioFeatures | None:
    """Every component from one decoded preview, or ``None`` if it is too short to measure."""
    mono = _mono(np.asarray(y, dtype=np.float64))
    duration = mono.size / sr
    if duration < MIN_SECONDS:
        return None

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
