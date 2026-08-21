"""Components 1-3: tempo, energy and mode, extracted from 30-second previews.

Written against numpy and scipy rather than librosa, so the definitions are ours and can be
stated exactly in the methodology instead of being "whatever the library's default onset
detector does in this release". The check on that decision is external: roughly 25,000
tracks carry Spotify's own tempo, energy and mode, and the calibration compares this
extraction against them before it is trusted anywhere.

These tests use synthetic signals with known answers. A click track really is 120 BPM; a
C major triad really is major. That is the only way to know the extractor is right rather
than merely self-consistent — the calibration can only show agreement with Spotify, which
would look identical if both were wrong in the same direction.
"""

from __future__ import annotations

import numpy as np
import pytest

from pipeline.features import audio


def click_track(bpm: float, seconds: float = 10.0, sr: int = 22050) -> np.ndarray:
    """Sharp impulses at a known rate, with a short decay so they have spectral content."""
    signal = np.zeros(int(seconds * sr), dtype=np.float32)
    interval = int(sr * 60.0 / bpm)
    decay = np.exp(-np.linspace(0, 12, 400)).astype(np.float32)
    noise = np.random.default_rng(0).standard_normal(400).astype(np.float32)
    for start in range(0, len(signal) - 400, interval):
        signal[start : start + 400] += decay * noise
    return signal


def tone(freq: float, seconds: float = 3.0, sr: int = 22050, amp: float = 0.5) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


# -- Tempo -------------------------------------------------------------------------


@pytest.mark.parametrize("bpm", [90.0, 120.0, 140.0])
def test_recovers_the_tempo_of_a_click_track(bpm: float) -> None:
    got = audio.estimate_tempo(click_track(bpm), sr=22050)
    assert got == pytest.approx(bpm, rel=0.06)


def test_tempo_of_silence_is_unknown_not_zero() -> None:
    """Zero BPM is a tempo — an infinitely slow one — and would drag the slowest-music
    component toward exactly the answer the hypothesis predicts."""
    assert audio.estimate_tempo(np.zeros(22050 * 3, dtype=np.float32), sr=22050) is None


def test_tempo_stays_in_a_plausible_range() -> None:
    """Autocorrelation peaks at harmonics too. Reporting 30 or 600 BPM would be an octave
    error escaping into the index rather than being caught here."""
    got = audio.estimate_tempo(click_track(128.0), sr=22050)
    assert got is not None
    assert audio.MIN_BPM <= got <= audio.MAX_BPM


def accented_click_track(
    bpm: float, seconds: float = 10.0, sr: int = 22050, accent: float = 2.0
) -> np.ndarray:
    """Clicks at the beat interval, with every other click louder — a plain model of a
    backbeat or a chord change landing on alternate beats.

    The autocorrelation's single tallest sample often sits at the *accent's* own period
    (double the beat) rather than at the beat itself: that lag catches two loud clicks
    where the beat's own lag catches one loud and one quiet. A selector that trusts the
    tallest raw sample reports half the true tempo here.
    """
    signal = np.zeros(int(seconds * sr), dtype=np.float32)
    interval = int(sr * 60.0 / bpm)
    decay = np.exp(-np.linspace(0, 12, 400)).astype(np.float32)
    noise = np.random.default_rng(1).standard_normal(400).astype(np.float32)
    click = decay * noise
    position, beat_index = 0, 0
    while position < len(signal) - 400:
        amplitude = accent if beat_index % 2 == 0 else 1.0
        signal[position : position + 400] += amplitude * click
        position += interval
        beat_index += 1
    return signal


@pytest.mark.parametrize("bpm,accent", [(155.0, 2.0), (165.0, 1.8)])
def test_recovers_the_beat_when_the_backbeat_outshines_it(bpm: float, accent: float) -> None:
    """Peak-mass smoothing plus the harmonic-family score, combined with the restored
    log-normal prior, correctly recover the beat for these two bpm/accent combinations —
    the pre-task-1 code (raw ACF times the prior alone, no smoothing, no family score)
    reported roughly half of each here, and so did the family score alone (task-1-fix-1
    found family-alone makes an octave error on 42% of real, held-out tracks). Note this is
    NOT because the beat's harmonic family is a superset of the accent's coarser one — that
    argument is false in general (see ``_harmonic_family_score``'s docstring) — it is these
    specific two constructions where the combination happens to land on the true tempo."""
    got = audio.estimate_tempo(accented_click_track(bpm, accent=accent), sr=22050)
    assert got == pytest.approx(bpm, rel=0.06)


@pytest.mark.parametrize("bpm,accent", [(160.0, 2.0), (165.0, 2.0)])
def test_the_prior_recovers_the_beat_when_family_score_alone_prefers_half_tempo(
    bpm: float, accent: float
) -> None:
    """Pins the fix in task-1-fix-1: on a 196-track real corpus, harmonic-family score
    alone (no prior) made an octave error on 42% of held-out tracks, against 8% for the
    old prior-based code — because, contra the argument this module's docstring used to
    make, a half-tempo candidate's own multiples are not a subset of the true beat's; they
    routinely land on metrically strong positions and out-score it. This construction
    reproduces that failure directly and pins its fix: without the log-normal prior,
    estimate_tempo reports roughly half of bpm here (verified before this fix landed);
    with it restored and multiplied into the family score, it recovers the true tempo."""
    got = audio.estimate_tempo(accented_click_track(bpm, accent=accent), sr=22050)
    assert got == pytest.approx(bpm, rel=0.06)


# -- Energy ------------------------------------------------------------------------


def test_a_louder_signal_has_more_energy() -> None:
    quiet = audio.rms_energy(tone(440, amp=0.1))
    loud = audio.rms_energy(tone(440, amp=0.8))
    assert loud > quiet


def test_rms_of_a_sine_matches_its_analytic_value() -> None:
    """A sine of amplitude a has RMS a/sqrt(2). If this drifts, the energy component is
    measuring the implementation rather than the audio."""
    assert audio.rms_energy(tone(440, amp=0.8)) == pytest.approx(0.8 / np.sqrt(2), rel=0.02)


def test_silence_has_no_energy() -> None:
    assert audio.rms_energy(np.zeros(1000, dtype=np.float32)) == pytest.approx(0.0)


# -- Brightness --------------------------------------------------------------------


def test_spectral_centroid_tracks_the_tone() -> None:
    low = audio.spectral_centroid(tone(220), sr=22050)
    high = audio.spectral_centroid(tone(3520), sr=22050)
    assert low is not None and high is not None
    assert high > low * 4


# -- Mode --------------------------------------------------------------------------


def chroma_for(pitch_classes: list[int]) -> np.ndarray:
    vector = np.full(12, 0.1)
    for pitch_class in pitch_classes:
        vector[pitch_class] = 1.0
    return vector


def test_a_major_triad_reads_as_major() -> None:
    key, mode, _ = audio.estimate_key(chroma_for([0, 4, 7]))  # C E G
    assert mode == "major"
    assert key == 0


def test_a_minor_triad_reads_as_minor() -> None:
    key, mode, _ = audio.estimate_key(chroma_for([0, 3, 7]))  # C Eb G
    assert mode == "minor"
    assert key == 0


def test_mode_detection_is_transposition_equivariant() -> None:
    """Transposing a chord up a semitone changes the key and not the mode. If it changed the
    mode, the minor-share component would be measuring what key songs happen to be in."""
    for shift in range(12):
        pitches = [(p + shift) % 12 for p in (0, 4, 7)]
        key, mode, _ = audio.estimate_key(chroma_for(pitches))
        assert mode == "major", shift
        assert key == shift


def test_key_estimate_reports_a_confidence() -> None:
    _, _, clear = audio.estimate_key(chroma_for([0, 4, 7]))
    _, _, flat = audio.estimate_key(np.full(12, 1.0))
    assert clear > flat


def test_a_flat_chroma_has_no_key() -> None:
    """Uniform energy across all twelve pitch classes is noise, not a key."""
    _, _, confidence = audio.estimate_key(np.full(12, 1.0))
    assert confidence == pytest.approx(0.0, abs=1e-6)


# -- End to end --------------------------------------------------------------------


def test_extract_returns_every_component() -> None:
    features = audio.extract(click_track(120.0) + tone(440, seconds=10.0), sr=22050)
    assert features is not None
    assert features.tempo_bpm == pytest.approx(120.0, rel=0.06)
    assert features.rms_energy > 0
    assert features.mode in {"major", "minor"}
    assert features.duration_seconds == pytest.approx(10.0, rel=0.01)


def test_extract_refuses_a_signal_too_short_to_measure() -> None:
    """Deezer occasionally serves a truncated preview. A tempo from half a second of audio
    is not a tempo."""
    assert audio.extract(np.zeros(1000, dtype=np.float32), sr=22050) is None


@pytest.mark.parametrize("bpm", [100.0, 128.0, 160.0, 175.0])
def test_recovers_tempo_across_the_common_range(bpm: float) -> None:
    """Added after 120 and 140 came back at exactly half while 90 and 160 were correct.
    An octave error that strikes only some tempos would look like a finding about which
    songs are slow, which is the thing under test."""
    got = audio.estimate_tempo(click_track(bpm), sr=22050)
    assert got == pytest.approx(bpm, rel=0.06)
