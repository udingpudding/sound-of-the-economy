"""Command line entry point.

Phase 0 only. The commands here answer "what data can this project actually get?" — nothing
yet builds an index or runs a test, because designing either before the answer is known is
how a research project ends up with a beautiful pipeline over data that cannot support it.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import httpx
import polars as pl

from pipeline import atomic, paths
from pipeline.analysis import panel as analysis_panel
from pipeline.archive import store
from pipeline.archive.fetcher import Fetcher
from pipeline.archive.sources import backfill, billboard, centralbank, fx, kaggle, kworb, oecd
from pipeline.audit import cache, report, runner, sampling, wayback
from pipeline.features import calibrate, crawl_audio, metadata, release_dates
from pipeline.resolve import crawl
from pipeline.transform import normalize

#: The extractor whose output `calibrate()` scores. Not imported for its code — only its
#: mtime matters here — so editing this module never requires touching `audio.py` itself.
AUDIO_MODULE_PATH = paths.REPO_ROOT / "pipeline" / "features" / "audio.py"


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )


def cmd_fetch_billboard(args: argparse.Namespace) -> int:
    """Archive the full Hot 100 history — one 44 MB request, not 3,551 small ones."""
    paths.ensure_dirs()
    with Fetcher() as fetcher:
        result = fetcher.fetch(billboard.SOURCE, "all", billboard.ALL_URL, force=args.force)
        dates = fetcher.fetch(
            billboard.SOURCE, "valid_dates", billboard.DATES_URL, force=args.force
        )
        fetcher.save()

    for label, outcome in (("all.json", result), ("valid_dates.json", dates)):
        print(f"{label}: {outcome.outcome}" + (f" ({outcome.detail})" if outcome.detail else ""))
    return 0 if result.ok else 1


def _load_billboard() -> pl.DataFrame:
    from pipeline.archive.manifest import Manifest

    entry = Manifest.load().latest(billboard.SOURCE, "all")
    if entry is None:
        raise SystemExit("Hot 100 not archived yet — run: pipeline fetch-billboard")
    return billboard.parse_all(store.read_blob(billboard.SOURCE, entry.sha256, ".json"))


def cmd_chart_summary(_: argparse.Namespace) -> int:
    """What the long spine actually contains, before anyone relies on it."""
    frame = _load_billboard()
    by_decade = (
        frame.with_columns((pl.col("date").dt.year() // 10 * 10).alias("decade"))
        .group_by("decade")
        .agg(
            pl.len().alias("rows"),
            pl.col("date").n_unique().alias("weeks"),
            pl.struct("artist", "title").n_unique().alias("distinct_tracks"),
        )
        .sort("decade")
    )
    print(f"rows: {frame.height:,}")
    print(f"weeks: {frame['date'].n_unique():,}")
    print(f"range: {frame['date'].min()} .. {frame['date'].max()}")
    print(f"distinct tracks: {frame.select(pl.struct('artist', 'title').n_unique()).item():,}")
    print()
    print(by_decade)
    return 0


def cmd_wayback(args: argparse.Namespace) -> int:
    """Measure how much of the 2022-2025 gap the Internet Archive can fill."""
    paths.ensure_dirs()
    rows = []
    with httpx.Client(headers={"User-Agent": runner.USER_AGENT}, follow_redirects=True) as client:
        for market in wayback.PROBE_MARKETS:
            coverage = wayback.probe_market(client, market, timeout=args.timeout)
            status = "ok" if coverage.reachable else f"UNREACHABLE ({coverage.detail})"
            print(f"{market:>7}  {coverage.total_days:>6} days  {status}")
            if coverage.days_by_year:
                print(f"         {coverage.days_by_year}")
            rows.append(
                {
                    "market": market,
                    "reachable": coverage.reachable,
                    "total_days": coverage.total_days,
                    "days_by_year": json.dumps(coverage.days_by_year),
                    "detail": coverage.detail,
                }
            )

    out = paths.PUBLIC / "wayback_coverage.parquet"
    atomic.write_parquet(pl.DataFrame(rows), out)
    print(f"\nwrote {out}")
    return 0


def cmd_coverage(args: argparse.Namespace) -> int:
    """The headline Phase 0 question: can we get features for this music, by decade?"""
    paths.ensure_dirs()
    frame = _load_billboard()
    sample = sampling.stratify_by_decade(frame, per_decade=args.per_decade, seed=args.seed)
    print(f"probing {sample.height} tracks across {sample['decade'].n_unique()} decades\n")

    store = cache.JsonCache(paths.RESOLVE_CACHE)
    contact = os.environ.get("MUSICBRAINZ_CONTACT", "via repository issues")
    with runner.Client(store, contact) as client:
        verdicts = runner.run(sample, client)

    out = paths.PUBLIC / "coverage.parquet"
    atomic.write_parquet(verdicts, out)
    print(f"\nwrote {out}")
    return 0


def cmd_report(_: argparse.Namespace) -> int:
    """Assemble the Phase 0 findings into docs/data-availability.md."""
    coverage_path = paths.PUBLIC / "coverage.parquet"
    wayback_path = paths.PUBLIC / "wayback_coverage.parquet"
    for path in (coverage_path, wayback_path):
        if not path.exists():
            raise SystemExit(f"missing {path} — run the coverage and wayback commands first")

    verdicts = pl.read_parquet(coverage_path)
    summary = report.summarise(verdicts)

    resolution = report.distil_resolution(verdicts)
    atomic.write_parquet(resolution, paths.PUBLIC / "resolution.parquet")

    chart = _load_billboard()
    distinct_tracks = chart.select(pl.struct("artist", "title").n_unique()).item()
    body = [
        "## Chart spine\n",
        f"- **Rows:** {chart.height:,}",
        f"- **Weeks:** {chart['date'].n_unique():,} "
        f"({chart['date'].min()} to {chart['date'].max()})",
        f"- **Distinct tracks:** {distinct_tracks:,}\n",
        "## Feature coverage by decade\n",
        "Unweighted counts every distinct song equally. Weighted counts each song by its",
        "weeks on chart, which is what the index is actually computed over.\n",
        report.render_coverage_table(summary),
        "\n## Streaming chart backfill via the Internet Archive\n",
        report.render_wayback_table(pl.read_parquet(wayback_path)),
    ]

    out = paths.DOCS / "data-availability.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    existing = out.read_text(encoding="utf-8") if out.exists() else ""
    marker = "<!-- generated:begin -->"
    prose = existing.split(marker)[0] if marker in existing else "# Data availability audit\n\n"
    out.write_text(prose + marker + "\n\n" + "\n".join(body), encoding="utf-8")

    print(summary)
    print(f"\nwrote {out}")
    print(f"wrote {paths.PUBLIC / 'resolution.parquet'}")
    return 0


def _list_captures(market: str, since: int, timeout: float) -> list[str]:
    """Capture timestamps for one market, cached on disk and retried.

    Cached because the listing barely changes and CDX is the flakiest thing this project
    touches — it is slow, it throttles under exactly the load a multi-market backfill
    produces, and a re-run should not re-ask a question already answered. The first attempt
    at a full backfill wedged for six minutes on retries for a market whose listing had been
    fetched successfully twenty minutes earlier.

    Failure raises. An earlier version made two CDX calls and read the second one's throttled
    empty body as "nothing archived", then wrote an empty chart file over good data — a
    service failure wearing the costume of a finding.
    """
    store = cache.JsonCache(paths.RESOLVE_CACHE)
    key = f"{market}|{since}"
    if store.has("cdx", key):
        cached = store.get("cdx", key)
        if cached:
            return list(cached)

    last: Exception | None = None
    with httpx.Client(headers={"User-Agent": runner.USER_AGENT}, follow_redirects=True) as client:
        for attempt in range(4):
            try:
                response = client.get(
                    wayback.CDX,
                    params={
                        "url": backfill.KWORB.format(market=market),
                        "output": "json",
                        "fl": "timestamp",
                        "collapse": "timestamp:8",
                        "from": str(since),
                        "limit": "100000",
                    },
                    timeout=timeout,
                )
                timestamps = wayback.parse_snapshot_listing(
                    response.text, status_code=response.status_code
                )
                store.put("cdx", key, timestamps)
                return timestamps
            except (wayback.CdxUnavailable, httpx.HTTPError) as exc:
                last = exc
                logging.getLogger("backfill").warning(
                    "CDX attempt %d for %s failed: %s", attempt + 1, market, exc
                )
                time.sleep(10 * (attempt + 1))
    raise wayback.CdxUnavailable(f"{market}: {last}")


def cmd_backfill(args: argparse.Namespace) -> int:
    """Rebuild one market's streaming chart history from Internet Archive captures."""
    paths.ensure_dirs()
    market = args.market
    source = "kworb_wayback"
    out = paths.NORMALIZED / f"spotify_daily_{market}.parquet"

    try:
        timestamps = _list_captures(market, args.since, args.timeout)
    except wayback.CdxUnavailable as exc:
        print(f"{market}: SKIPPED — {exc}")
        return 1

    if args.limit:
        timestamps = timestamps[: args.limit]
    print(f"{market}: {len(timestamps)} captures to fetch")
    if not timestamps:
        print(f"{market}: nothing archived; leaving {out.name} untouched")
        return 0

    frames = []
    skipped = 0
    with Fetcher(min_interval=2.0) as fetcher:
        for index, timestamp in enumerate(timestamps, start=1):
            key = f"{market}/{timestamp}"
            result = fetcher.fetch(source, key, backfill.snapshot_url(market, timestamp))
            entry = result.entry or fetcher.manifest.latest(source, key)
            if not result.ok or entry is None:
                skipped += 1
                continue
            try:
                html = store.read_blob(source, entry.sha256, ".html").decode("utf-8", "replace")
                frame = kworb.parse(html, market=market)
            except kworb.ChartDateMissing:
                skipped += 1  # partial capture; expected for some fraction
                continue
            except Exception as exc:
                skipped += 1
                logging.getLogger("backfill").warning("%s %s: %s", market, timestamp, exc)
                continue
            frames.append(frame.with_columns(pl.lit(timestamp).alias("capture_timestamp")))
            if index % 25 == 0:
                logging.getLogger("backfill").info(
                    "%s: %d/%d captures, %d usable", market, index, len(timestamps), len(frames)
                )
        fetcher.save()

    charts = backfill.reduce_captures(frames)
    if charts.height == 0:
        # Every capture failed. That is a fetching problem, not an empty market, and
        # overwriting a good file with it would destroy work and look like a result.
        print(f"{market}: no usable captures from {len(timestamps)} tried; {out.name} untouched")
        return 1

    atomic.write_parquet(charts, out)
    print(
        f"{market}: {charts['date'].n_unique()} chart days, {charts.height:,} rows "
        f"({skipped} captures unusable) -> {out}"
    )
    return 0


def cmd_resolve(args: argparse.Namespace) -> int:
    """Crawl one service for track identity, resumably.

    MusicBrainz allows one request per second, so the full Hot 100 is an eleven-hour run.
    It is ordered most-charted-first and checkpointed every 100 tracks, so stopping it at
    any point leaves usable results rather than a wasted afternoon.
    """
    paths.ensure_dirs()
    chart = _load_billboard()
    path = crawl.checkpoint_path(args.service, paths.NORMALIZED)

    before = crawl.progress(chart, already_done=crawl.load_done(path))
    print(
        f"{args.service}: {before.tracks_done:,}/{before.tracks_total:,} tracks "
        f"({before.track_fraction:.1%}), covering {before.week_fraction:.1%} of chart rows"
    )

    store = cache.JsonCache(paths.RESOLVE_CACHE)
    contact = os.environ.get("MUSICBRAINZ_CONTACT", "via repository issues")
    with runner.Client(store, contact) as client:
        crawl.run(
            chart,
            client,
            service=args.service,
            path=path,
            limit=args.limit,
            log=lambda message: logging.getLogger("crawl").info(message),
        )

    after = crawl.progress(chart, already_done=crawl.load_done(path))
    print(
        f"{args.service}: {after.tracks_done:,}/{after.tracks_total:,} tracks "
        f"({after.track_fraction:.1%}), covering {after.week_fraction:.1%} of chart rows"
    )
    print(f"checkpoint: {path}")
    return 0


def cmd_ingest_kaggle(_: argparse.Namespace) -> int:
    """Normalise both Kaggle chart archives into the shared schema.

    Streamed rather than loaded: charts.csv is 26.2M rows and 3.5 GB uncompressed.
    """
    paths.ensure_dirs()
    raw = paths.RAW / "kaggle"

    legacy = raw / "charts.csv"
    if legacy.exists():
        out = paths.NORMALIZED / "spotify_daily_2017_2021.parquet"
        kaggle.parse_legacy(pl.scan_csv(legacy, infer_schema_length=10000)).sink_parquet(out)
        frame = pl.scan_parquet(out)
        summary = frame.select(
            pl.len().alias("rows"),
            pl.col("market").n_unique().alias("markets"),
            pl.col("date").min().alias("first"),
            pl.col("date").max().alias("last"),
        ).collect()
        print("2017-2021:", summary.row(0))

    modern = raw / "universal_top_spotify_songs.csv"
    if modern.exists():
        out = paths.NORMALIZED / "spotify_daily_2023_2025.parquet"
        kaggle.parse_modern(pl.scan_csv(modern, infer_schema_length=10000)).sink_parquet(out)
        frame = pl.scan_parquet(out)
        summary = frame.select(
            pl.len().alias("rows"),
            pl.col("market").n_unique().alias("markets"),
            pl.col("date").min().alias("first"),
            pl.col("date").max().alias("last"),
            (pl.col("valence").null_count() / pl.len()).alias("valence_missing"),
        ).collect()
        print("2023-2025:", summary.row(0))
    return 0


def cmd_build(_: argparse.Namespace) -> int:
    """Unify every spine and attach whatever identity has been resolved so far.

    Streamed. The unified table is ~23M rows once both Kaggle archives are in, and the point
    of the lazy path is never to hold it whole.

    Deliberately runs against partial crawls, joining left, so it produces a usable table at
    any point during the eleven-hour resolution run and reports the honest current coverage
    rather than implying completeness.
    """
    paths.ensure_dirs()
    long_spine = _load_billboard().lazy().with_columns(pl.lit("billboard").alias("source"))

    def _source_of(stem: str) -> str:
        if stem.endswith("2017_2021"):
            return "kaggle_legacy"
        if stem.endswith("2023_2025"):
            return "kaggle_modern"
        return "kworb"

    wide = [
        pl.scan_parquet(path).with_columns(pl.lit(_source_of(path.stem)).alias("source"))
        for path in sorted(paths.NORMALIZED.glob("spotify_daily_*.parquet"))
    ]
    print(f"spines: 1 long + {len(wide)} wide")

    combined = normalize.unify_lazy([long_spine, *wide])

    for service, columns in (
        ("musicbrainz", ["track_key", "mbid"]),
        ("deezer", ["track_key", "isrc", "has_preview"]),
    ):
        path = crawl.checkpoint_path(service, paths.NORMALIZED)
        if path.exists():
            resolution = pl.scan_parquet(path).select(columns).unique(subset="track_key")
            combined = combined.join(resolution, on="track_key", how="left")

    # Materialised once, then projected twice. The two outputs derive from the same scans,
    # and the backfill rewrites market files while this runs — so re-executing the plan for
    # the second output can read a file that was replaced since the first, which surfaces as
    # a torn parquet page. One pass over the sources fixes that and is cheaper besides.
    unified_path = paths.NORMALIZED / "unified.parquet"
    staging = unified_path.with_name(f".{unified_path.name}.tmp")
    combined.sink_parquet(staging)
    staging.replace(unified_path)
    unified = pl.scan_parquet(unified_path)

    chart_path = paths.NORMALIZED / "chart_entries.parquet"
    staging = chart_path.with_name(f".{chart_path.name}.tmp")
    normalize.select_chart_rows(unified).sink_parquet(staging)
    staging.replace(chart_path)

    features_path = paths.NORMALIZED / "track_features.parquet"
    staging = features_path.with_name(f".{features_path.name}.tmp")
    normalize.extract_track_features(unified).sink_parquet(staging)
    staging.replace(features_path)

    chart = pl.scan_parquet(chart_path)
    print(
        chart.group_by("chart")
        .agg(
            pl.len().alias("rows"),
            pl.col("market").n_unique().alias("markets"),
            pl.col("date").min().alias("first"),
            pl.col("date").max().alias("last"),
        )
        .sort("chart")
        .collect()
    )

    features = pl.scan_parquet(features_path)
    n_tracks = features.select(pl.len()).collect().item()
    print(f"\ntrack_features: {n_tracks:,} distinct tracks")
    coverage = features.select(
        [
            (pl.col(name).is_not_null().mean()).alias(name)
            for name in ("isrc", "mbid", "release_date", "valence", "tempo")
            if name in features.collect_schema().names()
        ]
    ).collect()
    for name, value in zip(coverage.columns, coverage.row(0), strict=True):
        print(f"  {name:14} {value:.1%}")

    print(f"\nwrote {chart_path}")
    print(f"wrote {features_path}")
    return 0


def cmd_release_dates(args: argparse.Namespace) -> int:
    """Resolve release dates for tracks the chart archives never dated.

    Component 5 is unusable before 2023 without these: the chart-derived fallback calls
    96.9% of catalog rows new. See docs/components.md.
    """
    paths.ensure_dirs()
    chart_path = paths.NORMALIZED / "chart_entries.parquet"
    if not chart_path.exists():
        raise SystemExit("no chart table - run: pipeline build")

    tracks = (
        pl.scan_parquet(chart_path)
        .filter(pl.col("track_key").is_not_null())
        .group_by("track_key")
        .agg(
            pl.col("artist").first(),
            pl.col("title").first(),
            pl.col("spotify_track_id").drop_nulls().first(),
            pl.len().alias("chart_weight"),
        )
        .collect()
    )
    print(f"{tracks.height:,} distinct tracks in the panel")

    # Tracks the archive already dates need no request. They are concentrated in 2023-2025,
    # which is also where chart weight is highest, so skipping them is not a marginal saving:
    # without it the crawl would spend its first hours re-dating the only window that never
    # needed it.
    features_path = paths.NORMALIZED / "track_features.parquet"
    if features_path.exists():
        published = (
            pl.scan_parquet(features_path)
            .filter(pl.col("release_date").is_not_null() & pl.col("spotify_track_id").is_not_null())
            .select("spotify_track_id")
            .collect()
        )
        before = tracks.height
        tracks = tracks.filter(~pl.col("spotify_track_id").is_in(published["spotify_track_id"]))
        print(f"{before - tracks.height:,} already dated by the archive, {tracks.height:,} to date")

    out = paths.NORMALIZED / "release_dates.parquet"
    store = cache.JsonCache(paths.RESOLVE_CACHE)
    contact = os.environ.get("MUSICBRAINZ_CONTACT", "via repository issues")
    http = _Http(contact)
    try:
        with runner.Client(store, contact) as client:
            release_dates.run(tracks, client, http, path=out, limit=args.limit)
    finally:
        http.close()

    if out.exists():
        done = pl.read_parquet(out)
        print(done.group_by("status").len().sort("len", descending=True))
        print(f"\n{done.height:,} tracks probed -> {out}")
    return 0


def _fetch_fx(start: str) -> None:
    """Daily FX against the dollar, for the markets OECD unemployment does not reach.

    Fetched a year at a time: the range endpoint is happy to serve a decade in one response,
    but a decade in one response is also a decade lost to one timeout.
    """
    first = dt.date.fromisoformat(f"{start}-01" if len(start) == 7 else start)
    today = dt.date.today()
    frames = []
    year = first.year
    while year <= today.year:
        lo = max(first, dt.date(year, 1, 1))
        hi = min(today, dt.date(year, 12, 31))
        response = httpx.get(fx.url(lo, hi), timeout=90.0, follow_redirects=True)
        response.raise_for_status()
        frames.append(fx.parse_rates(response.json()))
        year += 1

    frames.extend(_fetch_central_banks(first, today))
    rates = fx.with_log_change(pl.concat(frames, how="vertical")) if frames else pl.DataFrame()
    out = paths.NORMALIZED / "macro_fx.parquet"
    atomic.write_parquet(rates, out)
    if rates.height:
        print(f"{rates.height:,} market-days of FX, {rates['market'].n_unique()} markets")
    print(f"wrote {out}")


def _fetch_central_banks(first: dt.date, today: dt.date) -> list[pl.DataFrame]:
    """Argentina and Ukraine, which the ECB reference rates do not carry.

    Kept separate from the ECB fetch because a failure here must not cost the seven markets
    that one covers: these two endpoints are national rather than pan-European, and an
    outage at either is a missing country, not a missing panel. Both are administered rates
    -- see ``centralbank`` for what that does and does not measure.
    """
    frames: list[pl.DataFrame] = []

    try:
        response = httpx.get(centralbank.nbu_url(first, today), timeout=90.0, follow_redirects=True)
        response.raise_for_status()
        ua = centralbank.parse_nbu(response.json())
        frames.append(ua)
        print(f"{ua.height:,} market-days of FX for UA (National Bank of Ukraine)")
    except (httpx.HTTPError, ValueError) as error:
        print(f"  NBU unavailable, Ukraine has no covariate: {error}")

    try:
        rows: list[pl.DataFrame] = []
        offset = 0
        while True:
            response = httpx.get(
                centralbank.bcra_url(first, today, offset=offset),
                timeout=90.0,
                follow_redirects=True,
            )
            response.raise_for_status()
            page = centralbank.parse_bcra(response.json())
            rows.append(page)
            # A short page is the last page. Counting against the advertised total instead
            # would trust a metadata figure that already disagrees with the rows served.
            if page.height < centralbank.BCRA_PAGE:
                break
            offset += centralbank.BCRA_PAGE
        ar = pl.concat(rows, how="vertical") if rows else pl.DataFrame([], schema=fx.SCHEMA)
        frames.append(ar)
        print(f"{ar.height:,} market-days of FX for AR (Banco Central de la Republica Argentina)")
    except (httpx.HTTPError, ValueError) as error:
        print(f"  BCRA unavailable, Argentina has no covariate: {error}")

    return frames


def cmd_macro(args: argparse.Namespace) -> int:
    """Fetch OECD harmonised unemployment for the markets the panel actually carries.

    The primary covariate in docs/methodology.md. Requesting only the panel's markets keeps
    the response small and makes the coverage gap explicit: any market the charts cover and
    OECD does not is printed, because a silently absent country is a country dropped from
    the analysis without a record.
    """
    paths.ensure_dirs()
    chart_path = paths.NORMALIZED / "chart_entries.parquet"
    if not chart_path.exists():
        raise SystemExit("no chart table - run: pipeline build")

    markets = set(
        pl.scan_parquet(chart_path)
        .filter(pl.col("market").is_not_null() & (pl.col("market") != "GLOBAL"))
        .select("market")
        .unique()
        .collect()["market"]
        .to_list()
    )
    alpha2_to_alpha3 = {v: k for k, v in oecd.ALPHA3_TO_ALPHA2.items()}
    wanted = sorted(alpha2_to_alpha3[m] for m in markets if m in alpha2_to_alpha3)
    missing = sorted(m for m in markets if m not in alpha2_to_alpha3)
    print(f"{len(markets)} chart markets; {len(wanted)} covered by OECD")
    if missing:
        print(f"  not in OECD: {', '.join(missing)}")

    response = httpx.get(oecd.url(wanted, start=args.start), timeout=90.0, follow_redirects=True)
    response.raise_for_status()
    frame = oecd.parse_unemployment(response.json())

    out = paths.NORMALIZED / "macro_unemployment.parquet"
    atomic.write_parquet(frame, out)
    _fetch_fx(args.start)
    span = (
        frame.select(pl.col("date").min().alias("lo"), pl.col("date").max().alias("hi")).row(0)
        if frame.height
        else ("-", "-")
    )
    print(
        f"\n{frame.height:,} country-months, {frame['market'].n_unique()} markets, "
        f"{span[0]} to {span[1]}"
    )
    print(f"wrote {out}")
    return 0


def cmd_components(_: argparse.Namespace) -> int:
    """Compute the metadata components of the Greyscale Index."""
    chart_path = paths.NORMALIZED / "chart_entries.parquet"
    features_path = paths.NORMALIZED / "track_features.parquet"
    if not chart_path.exists():
        raise SystemExit("no chart table — run: pipeline build")

    chart = pl.scan_parquet(chart_path).drop("release_date")
    features = (
        pl.scan_parquet(features_path)
        .select("spotify_track_id", "release_date")
        .filter(pl.col("spotify_track_id").is_not_null())
    )
    joined = chart.join(features, on="spotify_track_id", how="left")

    # The crawled dates, where they exist. Keyed on track_key rather than spotify_track_id
    # because the crawl resolves by name: the same recording carries different Spotify ids
    # across markets and re-releases, and track_key is what unifies them.
    crawled_path = paths.NORMALIZED / "release_dates.parquet"
    if crawled_path.exists():
        crawled = (
            pl.scan_parquet(crawled_path)
            .filter(pl.col("release_date").is_not_null())
            .select("track_key", pl.col("release_date").alias("crawled_release_date"))
            .unique(subset="track_key")
        )
        joined = joined.join(crawled, on="track_key", how="left")
        dated = crawled.select(pl.len()).collect().item()
        print(f"{dated:,} tracks carry a crawled release date")
    else:
        print("no release_dates.parquet - catalog share before 2023 rests on the chart")
        print("fallback, which calls 96.9% of catalog rows new. See docs/components.md.")

    # Release estimates before components: catalog share needs a date for every track,
    # and published dates only exist for the 2023-2025 window.
    with_dates = metadata.add_first_charted(normalize.top_n(joined))
    result = metadata.components(with_dates).collect()
    out = paths.PUBLIC / "components.parquet"
    atomic.write_parquet(result, out)

    print(f"{result.height:,} market-days")
    summary = (
        result.group_by(pl.col("date").dt.year().alias("year"))
        .agg(
            pl.col("hhi").mean().round(4).alias("hhi"),
            pl.col("hhi").is_not_null().mean().round(2).alias("hhi_cov"),
            pl.col("catalog_share").mean().round(4).alias("catalog"),
            pl.col("catalog_coverage").mean().round(2).alias("cat_cov"),
            pl.col("catalog_reliable").mean().round(2).alias("cat_ok"),
            pl.len().alias("days"),
        )
        .sort("year")
    )
    print(summary)
    print(f"\nwrote {out}")
    return 0


class _Http:
    """Thin live client for the audio crawl: JSON that is never cached (preview URLs expire)
    and binary downloads that are never stored."""

    def __init__(self, contact: str) -> None:
        self._client = httpx.Client(
            timeout=45.0,
            follow_redirects=True,
            headers={"User-Agent": f"{runner.USER_AGENT}; contact: {contact}"},
        )

    def get(self, url: str) -> dict:
        response = self._client.get(url)
        return response.json() if response.status_code < 400 else {}

    def download(self, url: str) -> bytes:
        response = self._client.get(url)
        return response.content if response.status_code < 400 else b""

    def close(self) -> None:
        self._client.close()


def cmd_audio(args: argparse.Namespace) -> int:
    """Crawl release dates and audio features together, most-charted-first."""
    paths.ensure_dirs()
    chart_path = paths.NORMALIZED / "chart_entries.parquet"
    if not chart_path.exists():
        raise SystemExit("no chart table — run: pipeline build")

    tracks = (
        pl.scan_parquet(chart_path)
        .filter(pl.col("track_key").is_not_null())
        .group_by("track_key")
        .agg(
            pl.col("artist").first(),
            pl.col("title").first(),
            pl.col("spotify_track_id").drop_nulls().first(),
            pl.len().alias("chart_weight"),
        )
        .collect()
    )
    print(f"{tracks.height:,} distinct tracks in the panel")

    out = paths.NORMALIZED / "audio_features.parquet"
    store = cache.JsonCache(paths.RESOLVE_CACHE)
    contact = os.environ.get("MUSICBRAINZ_CONTACT", "via repository issues")
    http = _Http(contact)
    try:
        with runner.Client(store, contact) as client:
            crawl_audio.run(tracks, client, http, path=out, limit=args.limit)
    finally:
        http.close()

    if out.exists():
        done = pl.read_parquet(out)
        print(done.group_by("status").len().sort("len", descending=True))
        print(f"\n{done.height:,} tracks probed -> {out}")
    return 0


@dataclass(frozen=True, slots=True)
class Freshness:
    """How `data_path`'s age compares to `code_path`'s.

    `calibrate()` never re-runs the extractor — it only reads whatever
    `data/normalized/audio_features.parquet` already holds, frozen from whichever version of
    `pipeline/features/audio.py` was live the last time the crawl ran. A change to `audio.py`
    is invisible to a re-run of the calibration until the crawl runs again, and a tempo-
    estimator regression was once "verified" this way: byte-identical numbers, because it was
    the same stale parquet. This is the check that makes that unnoticeable-by-default failure
    loud instead.
    """

    data_path: Path
    code_path: Path
    data_mtime: float
    code_mtime: float

    @property
    def stale(self) -> bool:
        """True once the extractor code postdates the data it supposedly produced."""
        return self.code_mtime > self.data_mtime

    @property
    def age_seconds(self) -> float:
        return abs(self.code_mtime - self.data_mtime)


def check_freshness(data_path: Path, code_path: Path) -> Freshness:
    """Compare a data file's mtime against the extractor code's mtime."""
    return Freshness(
        data_path=data_path,
        code_path=code_path,
        data_mtime=data_path.stat().st_mtime,
        code_mtime=code_path.stat().st_mtime,
    )


def _freshness_banner(freshness: Freshness) -> str:
    """A warning that cannot be mistaken for a footnote when it fires, and says nothing
    extra when it doesn't."""
    data_when = dt.datetime.fromtimestamp(freshness.data_mtime).isoformat(
        sep=" ", timespec="seconds"
    )
    code_when = dt.datetime.fromtimestamp(freshness.code_mtime).isoformat(
        sep=" ", timespec="seconds"
    )

    if not freshness.stale:
        return (
            f"extractor freshness: OK — {freshness.code_path} unchanged since "
            f"{freshness.data_path.name} was written ({data_when})."
        )

    bar = "!" * 78
    age = dt.timedelta(seconds=round(freshness.age_seconds))
    return "\n".join(
        [
            bar,
            "STALE EXTRACTION — these numbers are not about the code you have now",
            bar,
            f"  {freshness.code_path} last modified   {code_when}",
            f"  {freshness.data_path} last written  {data_when}",
            f"  the extractor is {age} newer than the data it is being scored against.",
            "",
            "  audio is never persisted, so calibrate() can only re-read this frozen",
            "  parquet — it CANNOT tell you whether a change to audio.py helped or hurt.",
            "",
            "  `pipeline audio` will NOT fix this. That crawl is resumable and skips every",
            "  track already present, so it would extend the crawl to new tracks and leave",
            "  these rows exactly as stale as they are. To re-extract, move the parquet",
            "  aside first and re-crawl with a --limit, scoring the new file with",
            "  --audio-features rather than overwriting the old one.",
            bar,
        ]
    )


def cmd_panel(args: argparse.Namespace) -> int:
    """Assemble the country-week frame the preregistered specification runs on.

    Builds only. It runs no test and reports no estimate, so the data assembly and the
    specification can be reviewed separately. See docs/methodology.md.
    """
    paths.ensure_dirs()
    components_path = paths.PUBLIC / "components.parquet"
    if not components_path.exists():
        raise SystemExit("no components - run: pipeline components")

    components = pl.read_parquet(components_path).filter(pl.col("chart") == "spotify_daily")

    def _read(name: str) -> pl.DataFrame:
        path = paths.NORMALIZED / name
        return pl.read_parquet(path) if path.exists() else pl.DataFrame()

    unemployment = _read("macro_unemployment.parquet")
    rates = _read("macro_fx.parquet")
    if unemployment.is_empty() and rates.is_empty():
        raise SystemExit("no macro series - run: pipeline macro")

    frame = analysis_panel.build(components, unemployment, rates, minimum_weeks=args.min_weeks)
    out = paths.PUBLIC / "panel.parquet"
    atomic.write_parquet(frame, out)

    covered = frame.group_by("market").agg(
        pl.col("unemployment_rate").is_not_null().any().alias("has_unemployment"),
        pl.col("fx_log_change").is_not_null().any().alias("has_fx"),
    )
    print(
        f"{frame.height:,} market-weeks, {frame['market'].n_unique()} markets "
        f"(>= {args.min_weeks} weeks each)"
    )
    print(f"  with unemployment: {covered['has_unemployment'].sum()}")
    print(f"  with FX:           {covered['has_fx'].sum()}")
    print(
        "  with neither:      "
        f"{covered.filter(~pl.col('has_unemployment') & ~pl.col('has_fx')).height}"
    )
    print(f"wrote {out}")
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    """Score the audio extractor against Spotify's own track features.

    Prints the extraction's freshness relative to `pipeline/features/audio.py` before
    anything else — see `Freshness` for why that check exists at all — then the tempo, mode
    and energy agreement statistics from `pipeline.features.calibrate.calibrate`.
    """
    audio_features_path = Path(args.audio_features)
    track_features_path = Path(args.track_features)
    for label, path in (
        ("audio features", audio_features_path),
        ("track features", track_features_path),
    ):
        if not path.exists():
            raise SystemExit(f"missing {label} parquet: {path}")

    freshness = check_freshness(audio_features_path, AUDIO_MODULE_PATH)
    print(_freshness_banner(freshness))
    print()

    result = calibrate.calibrate(audio_features_path, track_features_path)

    t = result.tempo
    print(f"tempo    n={t.n}")
    print(f"  raw correlation            {t.raw_correlation:.3f}")
    print(f"  within 5%                  {t.within_5pct:.1%}")
    print(f"  half/double share          {t.half_or_double_share:.1%}")
    print(f"  neither                    {t.neither_share:.1%}")
    print(f"  octave-folded correlation  {t.octave_folded_correlation:.3f}")

    m = result.mode
    print(f"\nmode     n={m.n}")
    print(f"  agreement                  {m.agreement:.1%}")
    print(f"  baseline (majority class)  {m.baseline_majority_share:.1%}")
    print(f"  our major share            {m.our_major_share:.1%}")
    print(f"  spotify major share        {m.spotify_major_share:.1%}")

    e = result.energy
    print(f"\nenergy   n={e.n}")
    print(f"  rms vs energy correlation  {e.rms_vs_energy_correlation:.3f}")
    print(f"  loudness correlation       {e.loudness_correlation:.3f}")

    return 0


def main(argv: list[str] | None = None) -> int:
    _configure_logging()
    parser = argparse.ArgumentParser(prog="pipeline", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("fetch-billboard", help="archive the full Hot 100 history")
    p.add_argument("--force", action="store_true", help="re-fetch even if already archived")
    p.set_defaults(func=cmd_fetch_billboard)

    p = sub.add_parser("chart-summary", help="describe the archived Hot 100")
    p.set_defaults(func=cmd_chart_summary)

    p = sub.add_parser("wayback", help="probe Internet Archive coverage of kworb charts")
    p.add_argument("--timeout", type=float, default=120.0)
    p.set_defaults(func=cmd_wayback)

    p = sub.add_parser("coverage", help="probe feature coverage by decade")
    p.add_argument("--per-decade", type=int, default=60)
    p.add_argument("--seed", type=int, default=20260821)
    p.set_defaults(func=cmd_coverage)

    p = sub.add_parser("backfill", help="rebuild a market's charts from Archive captures")
    p.add_argument("--market", required=True)
    p.add_argument("--since", type=int, default=2021)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--timeout", type=float, default=120.0)
    p.set_defaults(func=cmd_backfill)

    p = sub.add_parser("resolve", help="crawl a service for track identity (resumable)")
    p.add_argument("--service", choices=crawl.SERVICES, required=True)
    p.add_argument("--limit", type=int, default=None, help="stop after N new tracks")
    p.set_defaults(func=cmd_resolve)

    p = sub.add_parser("ingest-kaggle", help="normalise the Kaggle chart archives")
    p.set_defaults(func=cmd_ingest_kaggle)

    p = sub.add_parser("build", help="unify both spines with resolved identity")
    p.set_defaults(func=cmd_build)

    p = sub.add_parser("audio", help="crawl release dates and audio features")
    p.add_argument("--limit", type=int, default=None)
    p.set_defaults(func=cmd_audio)

    p = sub.add_parser("release-dates", help="date the tracks the archives never dated")
    p.add_argument("--limit", type=int, default=None)
    p.set_defaults(func=cmd_release_dates)

    p = sub.add_parser("macro", help="fetch OECD unemployment for the panel's markets")
    p.add_argument("--start", default="2016-01")
    p.set_defaults(func=cmd_macro)

    p = sub.add_parser("components", help="compute the metadata index components")
    p.set_defaults(func=cmd_components)

    p = sub.add_parser("panel", help="assemble the country-week analysis frame")
    p.add_argument("--min-weeks", type=int, default=analysis_panel.MIN_WEEKS)
    p.set_defaults(func=cmd_panel)

    p = sub.add_parser("calibrate", help="score the audio extractor against Spotify's features")
    p.add_argument(
        "--audio-features",
        type=Path,
        default=calibrate.DEFAULT_AUDIO_FEATURES,
        help="score an alternative extraction without overwriting the default one",
    )
    p.add_argument(
        "--track-features",
        type=Path,
        default=calibrate.DEFAULT_TRACK_FEATURES,
        help="an alternative Spotify track-features table to compare against",
    )
    p.set_defaults(func=cmd_calibrate)

    p = sub.add_parser("report", help="write docs/data-availability.md")
    p.set_defaults(func=cmd_report)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
