"""Reproduce the tables in ``docs/calibration.md`` from the committed corpus.

This is a one-off analysis script, not part of the pipeline. It exists so the null result
in that document can be checked by someone else: it recomputes every published figure from
``data/public/calibration_corpus.parquet`` and ``calibration_envelopes.npz``, both committed.

The envelopes are onset-strength vectors (about 2.6k float32 each at the
44,100 Hz production rate) — a derived feature, not audio,
and not invertible to audio. They are stored because the tempo comparison scores four
octave-selection rules against each other, and re-deriving them would otherwise mean
re-fetching 196 previews from Deezer whose URLs have long since expired.

Run: uv run python scripts/calibration_experiment.py
"""

from __future__ import annotations

import numpy as np
import polars as pl

from pipeline.features.audio import (
    HOP,
    MAX_BPM,
    MIN_BPM,
    N_HARMONICS,
    PEAK_WINDOW,
    TEMPO_PRIOR_CENTRE,
    TEMPO_PRIOR_WIDTH,
    _peak_mass,
)

CORPUS = "data/public/calibration_corpus.parquet"
ENVELOPES = "data/public/calibration_envelopes.npz"

#: Deezer previews decode at this rate. See docs/calibration.md on why nothing resamples.
PRODUCTION_SR = 44100


def _rules(envelope: np.ndarray, frame_rate: float) -> dict[str, float | None]:
    """Tempo in BPM under each of the four octave-selection rules compared in the doc."""
    e = envelope.astype(np.float64)
    e = e - e.mean()
    correlation = np.correlate(e, e, mode="full")[e.size - 1 :]
    if correlation[0] <= 0:
        return {}

    min_lag = max(1, round(frame_rate * 60.0 / MAX_BPM))
    max_lag = min(correlation.size - 1, round(frame_rate * 60.0 / MIN_BPM))
    if max_lag <= min_lag:
        return {}

    lags = np.arange(min_lag, max_lag + 1)
    raw = correlation[min_lag : max_lag + 1]
    mass = _peak_mass(correlation, PEAK_WINDOW)
    bpm = 60.0 * frame_rate / lags
    prior = np.exp(-0.5 * (np.log2(bpm / TEMPO_PRIOR_CENTRE) / TEMPO_PRIOR_WIDTH) ** 2)

    family = np.zeros(lags.size)
    for multiple in range(1, N_HARMONICS + 1):
        index = lags * multiple
        inside = index < mass.size
        family[inside] += mass[index[inside]]

    def pick(score: np.ndarray) -> float | None:
        return float(bpm[int(np.argmax(score))]) if np.any(score > 0) else None

    return {
        "prior over raw autocorrelation": pick(raw * prior),
        "harmonic family only": pick(family),
        "family x prior (shipped)": pick(family * prior),
        "smoothed autocorrelation x prior": pick(mass[lags] * prior),
    }


def _tempo_scores(ours: np.ndarray, theirs: np.ndarray) -> dict[str, float]:
    keep = ~np.isnan(ours) & ~np.isnan(theirs) & (theirs > 0)
    ours, theirs = ours[keep], theirs[keep]
    ratio = ours / theirs
    folded = np.abs(np.log2(ratio) - np.round(np.log2(ratio)))
    return {
        "within5": float(np.mean(np.abs(ratio - 1) <= 0.05)),
        "octave": float(np.mean((np.abs(ratio - 0.5) <= 0.02) | (np.abs(ratio - 2.0) <= 0.02))),
        "r": float(np.corrcoef(ours, theirs)[0, 1]),
        "folded": float(np.mean(folded <= np.log2(1.05))),
    }


def _mode_scores(spotify_major: np.ndarray, ours_major: np.ndarray) -> dict[str, float]:
    tp = int((spotify_major & ours_major).sum())
    tn = int((~spotify_major & ~ours_major).sum())
    fp = int((~spotify_major & ours_major).sum())
    fn = int((spotify_major & ~ours_major).sum())
    major = tp / max(tp + fn, 1)
    minor = tn / max(tn + fp, 1)
    denominator = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))) or 1.0
    return {
        "agreement": (tp + tn) / max(tp + tn + fp + fn, 1),
        "major_recall": major,
        "minor_recall": minor,
        "balanced": (major + minor) / 2,
        "mcc": (tp * tn - fp * fn) / denominator,
    }


def main() -> None:
    corpus = pl.read_parquet(CORPUS)
    envelopes = np.load(ENVELOPES)
    frame_rate = PRODUCTION_SR / HOP

    original = corpus.filter(pl.col("cohort") == "original").height
    fresh = corpus.filter(pl.col("cohort") == "newly-resolvable").height
    print(
        f"corpus: {corpus.height} tracks — {original} original, {fresh} that only became\n"
        f"resolvable after the comma-credit fix. The second group is a clean out-of-sample\n"
        f"set: no rule was ever chosen using it.\n"
    )

    predictions: dict[str, list[float]] = {}
    truth: list[float] = []
    groups: list[str] = []
    for row in corpus.iter_rows(named=True):
        key = row["track_key"]
        if key not in envelopes:
            continue
        picked = _rules(envelopes[key], frame_rate)
        if not picked:
            continue
        for name, value in picked.items():
            predictions.setdefault(name, []).append(value if value is not None else np.nan)
        truth.append(row["spotify_bpm"])
        groups.append("newly-resolvable" if row["cohort"] == "newly-resolvable" else row["split"])

    truth_array = np.array(truth)
    group_array = np.array(groups)
    for group in ("select", "validate", "newly-resolvable", "all"):
        mask = np.ones(group_array.size, bool) if group == "all" else group_array == group
        if not mask.any():
            continue
        print(f"TEMPO — {group} (n={int(mask.sum())})")
        print(f"  {'rule':<34}{'within5':>9}{'octave':>9}{'raw r':>9}{'folded':>9}")
        for name, values in predictions.items():
            s = _tempo_scores(np.array(values)[mask], truth_array[mask])
            print(
                f"  {name:<34}{s['within5']:>8.1%}{s['octave']:>9.1%}"
                f"{s['r']:>9.3f}{s['folded']:>9.1%}"
            )
        print()

    print("MODE")
    print(f"  {'':<26}{'major rec':>11}{'minor rec':>11}{'balanced':>10}{'MCC':>8}")
    scored = corpus.filter(pl.col("mode_after").is_in(["major", "minor"]))
    before = corpus.filter(pl.col("mode_before").is_in(["major", "minor"]))
    constant_q = corpus.filter(pl.col("mode_constant_q").is_in(["major", "minor"]))
    rows = (
        ("before the chroma fix", before, "mode_before"),
        ("after, original", scored.filter(pl.col("cohort") == "original"), "mode_after"),
        (
            "after, newly-resolvable",
            scored.filter(pl.col("cohort") == "newly-resolvable"),
            "mode_after",
        ),
        ("after, all", scored, "mode_after"),
        # The bin-imbalance fix. Reported on the same cohorts so the comparison is direct:
        # removing the artefact did not make mode measurable, which is the finding.
        (
            "constant-Q, original",
            constant_q.filter(pl.col("cohort") == "original"),
            "mode_constant_q",
        ),
        (
            "constant-Q, newly-resolvable",
            constant_q.filter(pl.col("cohort") == "newly-resolvable"),
            "mode_constant_q",
        ),
        ("constant-Q, all", constant_q, "mode_constant_q"),
    )
    for label, frame, column in rows:
        if not frame.height:
            continue
        s = _mode_scores(np.array(frame["spotify_mode"] == 1), np.array(frame[column] == "major"))
        print(
            f"  {label:<26}{s['major_recall']:>10.1%}{s['minor_recall']:>11.1%}"
            f"{s['balanced']:>10.1%}{s['mcc']:>+8.3f}  (n={frame.height})"
        )

    print(f"\nENERGY (n={corpus.height})")
    for label, ours, theirs in (
        ("our RMS vs spotify energy", "our_rms", "spotify_energy"),
        ("our loudness vs spotify loudness", "our_loudness", "spotify_loudness"),
        ("our loudness vs spotify energy", "our_loudness", "spotify_energy"),
    ):
        a = corpus[ours].to_numpy().astype(float)
        b = corpus[theirs].to_numpy().astype(float)
        keep = ~np.isnan(a) & ~np.isnan(b)
        print(f"  {label:<36}r={np.corrcoef(a[keep], b[keep])[0, 1]:+.3f}  (n={int(keep.sum())})")


if __name__ == "__main__":
    main()
