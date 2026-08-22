"""The two index components computable from chart metadata alone.

Component 5, catalog share: the fraction of a chart's listening that goes to tracks more
than eighteen months old. The hypothesis is that hard times send people to what they already
know rather than to what is new.

Component 6, concentration: how unevenly listening is spread across the chart, as an HHI of
stream shares. The hypothesis is that uncertainty produces herding — everyone converges on
the same few songs.

Both are built first because neither needs audio, lyrics, or any external service, so both
survive every deprecation and coverage gap in the feature stack. If the rest of Phase 2
disappointed entirely, these two would still be a result.
"""

from __future__ import annotations

import datetime as dt

import polars as pl
import pytest

from pipeline.features import metadata


def chart(streams: list[int], ages_days: list[int], market: str = "US") -> pl.DataFrame:
    """A one-day chart. ``ages_days`` is each track's age at the chart date."""
    day = dt.date(2024, 3, 18)
    return pl.DataFrame(
        {
            "chart": ["spotify_daily"] * len(streams),
            "market": [market] * len(streams),
            "date": [day] * len(streams),
            "rank": list(range(1, len(streams) + 1)),
            "spotify_track_id": [f"id{i}" for i in range(len(streams))],
            "streams": streams,
            "release_date": [day - dt.timedelta(days=a) for a in ages_days],
        },
        schema_overrides={"rank": pl.Int16, "streams": pl.Int64},
    )


# -- Component 6: concentration ----------------------------------------------------


def test_perfectly_even_listening_gives_the_minimum_hhi() -> None:
    """Four tracks with equal streams: HHI is 4 * (1/4)^2 = 0.25, the floor for four."""
    out = metadata.concentration(chart([100, 100, 100, 100], [0, 0, 0, 0]))
    assert out["hhi"].item() == pytest.approx(0.25)


def test_one_track_taking_everything_gives_the_maximum() -> None:
    out = metadata.concentration(chart([100, 0, 0, 0], [0, 0, 0, 0]))
    assert out["hhi"].item() == pytest.approx(1.0)


def test_concentration_rises_as_listening_narrows() -> None:
    even = metadata.concentration(chart([100, 100, 100, 100], [0] * 4))["hhi"].item()
    skewed = metadata.concentration(chart([700, 100, 100, 100], [0] * 4))["hhi"].item()
    assert skewed > even


def test_hhi_is_scale_invariant() -> None:
    """Doubling every stream count is the same chart. If HHI moved with market size it would
    track how big Spotify got, which grew monotonically over exactly the study window."""
    small = metadata.concentration(chart([100, 200, 300, 400], [0] * 4))["hhi"].item()
    large = metadata.concentration(chart([1000, 2000, 3000, 4000], [0] * 4))["hhi"].item()
    assert small == pytest.approx(large)


def test_concentration_is_computed_per_market_day() -> None:
    frame = pl.concat([chart([100, 100], [0, 0], "US"), chart([190, 10], [0, 0], "GB")])
    out = metadata.concentration(frame).sort("market")
    assert out.height == 2
    assert (
        out.filter(pl.col("market") == "US")["hhi"].item()
        < out.filter(pl.col("market") == "GB")["hhi"].item()
    )


def test_a_day_without_streams_yields_no_concentration() -> None:
    """The modern archive publishes no stream counts. A null is the honest answer; a zero
    would read as perfectly even listening, which is the opposite of missing."""
    frame = chart([100, 100], [0, 0]).with_columns(pl.lit(None, dtype=pl.Int64).alias("streams"))
    out = metadata.concentration(frame)
    assert out.height == 0 or out["hhi"].null_count() == out.height


# -- Component 5: catalog share ----------------------------------------------------


def test_all_new_releases_give_zero_catalog_share() -> None:
    out = metadata.catalog_share(chart([100, 100], [10, 20]))
    assert out["catalog_share"].item() == pytest.approx(0.0)


def test_all_old_tracks_give_a_full_catalog_share() -> None:
    out = metadata.catalog_share(chart([100, 100], [1000, 2000]))
    assert out["catalog_share"].item() == pytest.approx(1.0)


def test_catalog_share_is_weighted_by_listening_not_by_track_count() -> None:
    """One old track taking 90% of streams is a market listening to old music, even though
    only one track in four is old. Counting tracks would call that 25%."""
    frame = chart([900, 40, 30, 30], [1000, 10, 10, 10])
    assert metadata.catalog_share(frame)["catalog_share"].item() == pytest.approx(0.9)


def test_the_boundary_is_eighteen_months() -> None:
    just_new = metadata.catalog_share(chart([100], [547]))["catalog_share"].item()
    just_old = metadata.catalog_share(chart([100], [549]))["catalog_share"].item()
    assert just_new == pytest.approx(0.0)
    assert just_old == pytest.approx(1.0)


def test_tracks_with_no_release_date_are_excluded_not_counted_as_new() -> None:
    """Release dates are missing for most of the panel. Treating unknown as new would make
    every market look like it listened only to new releases — and the gap is not random, so
    the bias would move with source coverage rather than with the economy."""
    frame = chart([100, 100], [1000, 10]).with_columns(
        pl.when(pl.col("rank") == 2)
        .then(None)
        .otherwise(pl.col("release_date"))
        .alias("release_date")
    )
    out = metadata.catalog_share(frame)
    assert out["catalog_share"].item() == pytest.approx(1.0)
    assert out["catalog_coverage"].item() == pytest.approx(0.5)


def test_a_day_with_no_release_dates_at_all_yields_null() -> None:
    frame = chart([100, 100], [0, 0]).with_columns(
        pl.lit(None, dtype=pl.Date).alias("release_date")
    )
    out = metadata.catalog_share(frame)
    assert out.height == 0 or out["catalog_share"].null_count() == out.height


def test_falls_back_to_stream_free_weighting_when_streams_are_missing() -> None:
    """The modern archive has release dates but no streams. Rather than lose the component
    for that entire window, weight equally and record which weighting was used."""
    frame = chart([100, 100, 100, 100], [1000, 1000, 10, 10]).with_columns(
        pl.lit(None, dtype=pl.Int64).alias("streams")
    )
    out = metadata.catalog_share(frame)
    assert out["catalog_share"].item() == pytest.approx(0.5)
    assert out["catalog_weighting"].item() == "equal"


# -- Release date fallback ---------------------------------------------------------
#
# Release dates arrive only with the 2023-2025 archive, so for 2017-2021 the only dated
# tracks are the ones still charting years later — enduring hits. Catalog share computed on
# that subsample tracked its own coverage rather than any behaviour.
#
# A track's first chart appearance is a usable stand-in. For anything that entered the panel
# after it opened, first-charted is within days of release. It is left-censored for tracks
# already charting on the first day, and those must be excluded rather than dated to the
# panel's opening — that would date a 1975 song to 2017 and call it a new release.


def panel(rows: list[tuple[str, str, int]]) -> pl.DataFrame:
    """(track id, ISO date, streams) rows across one market."""
    return pl.DataFrame(
        {
            "chart": ["spotify_daily"] * len(rows),
            "market": ["US"] * len(rows),
            "date": [dt.date.fromisoformat(r[1]) for r in rows],
            "rank": [1] * len(rows),
            "spotify_track_id": [r[0] for r in rows],
            "streams": [r[2] for r in rows],
        },
        schema_overrides={"rank": pl.Int16, "streams": pl.Int64},
    )


def test_first_charted_is_the_earliest_appearance_of_a_track() -> None:
    frame = panel([("a", "2019-05-01", 10), ("a", "2020-06-01", 10), ("b", "2020-01-01", 10)])
    out = metadata.add_first_charted(frame).unique(subset="spotify_track_id")
    got = dict(zip(out["spotify_track_id"], out["first_charted"], strict=True))
    assert got["a"] == dt.date(2019, 5, 1)
    assert got["b"] == dt.date(2020, 1, 1)


def test_a_track_present_on_the_first_day_is_marked_censored() -> None:
    """Its real release date is before the panel opens and is unknowable from charts alone."""
    frame = panel([("old", "2017-01-01", 10), ("new", "2019-05-01", 10)])
    out = metadata.add_first_charted(frame).unique(subset="spotify_track_id")
    got = dict(zip(out["spotify_track_id"], out["first_charted_censored"], strict=True))
    assert got["old"] is True
    assert got["new"] is False


def test_censoring_is_per_market_because_panels_open_at_different_times() -> None:
    """A market the Archive only starts covering in 2022 has its own left edge. Using one
    global edge would mark that market's entire catalog as uncensored and date it all to 2022."""
    us = panel([("a", "2017-01-01", 10)])
    gb = panel([("a", "2022-03-01", 10)]).with_columns(pl.lit("GB").alias("market"))
    out = metadata.add_first_charted(pl.concat([us, gb])).sort("market")
    assert out["first_charted_censored"].to_list() == [True, True]


def test_known_release_date_wins_over_first_charted() -> None:
    """Where the archive publishes a real release date it is authoritative; the chart-derived
    estimate is only a stand-in."""
    frame = panel([("a", "2024-03-18", 10)]).with_columns(
        pl.lit(dt.date(2020, 5, 1)).alias("release_date")
    )
    out = metadata.add_first_charted(frame)
    assert out["release_estimate"].item() == dt.date(2020, 5, 1)
    assert out["release_source"].item() == "published"


def test_first_charted_fills_in_when_no_release_date_is_published() -> None:
    # An earlier row establishes where the panel opens, so track "a" genuinely enters
    # after it rather than sitting on the left edge.
    frame = panel([("earlier", "2017-01-01", 10), ("a", "2019-05-01", 10)]).with_columns(
        pl.lit(None, dtype=pl.Date).alias("release_date")
    )
    out = metadata.add_first_charted(frame).filter(pl.col("spotify_track_id") == "a")
    assert out["release_estimate"].item() == dt.date(2019, 5, 1)
    assert out["release_source"].item() == "first_charted"


def test_censored_tracks_get_no_estimate_at_all() -> None:
    """Excluded, not dated to the panel edge. Dating a 1975 song to 2017 would call the
    single most catalog-ish record on the chart a new release."""
    frame = panel([("a", "2017-01-01", 10)]).with_columns(
        pl.lit(None, dtype=pl.Date).alias("release_date")
    )
    out = metadata.add_first_charted(frame)
    assert out["release_estimate"].item() is None
    assert out["release_source"].item() == "censored"


def test_catalog_share_is_flagged_unreliable_until_the_panel_is_deep_enough() -> None:
    """With first-chart-appearance standing in for release date, no track can be eighteen
    months old until the panel itself is. Catalog share in a panel's opening months is
    therefore near zero by arithmetic, not by behaviour, and it climbs mechanically for the
    first eighteen months regardless of what anyone listened to.

    That rising artefact runs straight through 2017-2018 and would be trivially mistaken for
    a trend. The flag makes the unusable stretch explicit in the data rather than in a
    footnote nobody reads.
    """
    rows = [("a", "2017-01-01", 10), ("b", "2017-06-01", 10), ("c", "2019-06-01", 10)]
    out = metadata.add_first_charted(panel(rows))
    reliable = dict(zip(out["date"].cast(pl.String), out["catalog_reliable"], strict=True))
    assert reliable["2017-01-01"] is False
    assert reliable["2017-06-01"] is False
    assert reliable["2019-06-01"] is True


def test_published_release_dates_are_reliable_immediately() -> None:
    """A published date needs no panel depth — it is not derived from the chart at all."""
    frame = panel([("a", "2017-01-01", 10)]).with_columns(
        pl.lit(dt.date(2010, 1, 1)).alias("release_date")
    )
    out = metadata.add_first_charted(frame)
    assert out["catalog_reliable"].item() is True


def _with_dates(
    rows: list[tuple[str, str, int]],
    published: dict[str, str] | None = None,
    crawled: dict[str, str] | None = None,
) -> pl.DataFrame:
    frame = panel(rows)
    for column, mapping in (("release_date", published), ("crawled_release_date", crawled)):
        values = [
            dt.date.fromisoformat(mapping[t]) if mapping and t in mapping else None
            for t in frame["spotify_track_id"]
        ]
        frame = frame.with_columns(pl.Series(column, values, dtype=pl.Date))
    return frame


def test_a_crawled_release_date_is_used_when_the_archive_has_none() -> None:
    """The fix for the defect in docs/components.md: the first-charted fallback calls 96.9%
    of catalog rows new, because a catalog track re-entering the charts is exactly a track
    whose first panel appearance is recent. A real release date, from wherever, ends that."""
    frame = _with_dates([("a", "2020-06-01", 10)], crawled={"a": "2015-03-01"})
    out = metadata.add_first_charted(frame).unique(subset="spotify_track_id")
    assert out["release_estimate"][0] == dt.date(2015, 3, 1)
    assert out["release_source"][0] == "crawled"


def test_the_archives_own_date_wins_over_a_crawled_one() -> None:
    """Both are label release dates, but the archive's travels with the chart row it came
    from, so it needs no identity resolution to be right."""
    frame = _with_dates(
        [("a", "2020-06-01", 10)], published={"a": "2019-01-01"}, crawled={"a": "2015-03-01"}
    )
    out = metadata.add_first_charted(frame).unique(subset="spotify_track_id")
    assert out["release_estimate"][0] == dt.date(2019, 1, 1)
    assert out["release_source"][0] == "published"


def test_a_crawled_date_makes_catalog_share_reliable() -> None:
    """`catalog_reliable` exists because a chart-derived date cannot make a track 18 months
    old until the panel is 18 months deep. A real date carries no such dependence, so it
    lifts the flag the same way a published one does."""
    frame = _with_dates([("a", "2017-01-02", 10)], crawled={"a": "2010-01-01"})
    out = metadata.add_first_charted(frame).unique(subset="spotify_track_id")
    assert out["catalog_reliable"][0] is True


def test_without_any_real_date_the_fallback_still_applies() -> None:
    frame = _with_dates([("a", "2017-01-01", 10), ("b", "2019-05-01", 10)])
    out = metadata.add_first_charted(frame).unique(subset="spotify_track_id")
    got = dict(zip(out["spotify_track_id"], out["release_source"], strict=True))
    assert got["a"] == "censored"
    assert got["b"] == "first_charted"
