"""Running the coverage probe against the live services.

Politeness is a functional requirement here, not manners. MusicBrainz, LRCLIB and
AcousticBrainz are volunteer-funded; Deezer's open endpoints are a courtesy. All four could
withdraw access and the project has no fallback for any of them. So: one request per second
to MusicBrainz as their documentation requires, an identifying User-Agent with a contact
address, everything cached permanently, and failures recorded rather than retried in a loop.
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass
from typing import Any

import httpx
import polars as pl
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from pipeline.audit import cache, probes

log = logging.getLogger(__name__)

USER_AGENT = (
    "SoundOfTheEconomyBot/0.1 (+https://github.com/udingpudding/sound-of-the-economy) "
    "academic research on music and macroeconomics"
)

#: MusicBrainz asks for at most one request per second, per their rate-limiting policy.
#: The margin is deliberate: their limiter is a hard 503 and a run that trips it wastes
#: more time than the margin ever costs.
MB_INTERVAL = 1.25

#: Everything else gets a lighter touch. Deezer's documented ceiling is ~50 requests per
#: five seconds; this stays an order of magnitude under it.
OTHER_INTERVAL = 0.25


@dataclass(slots=True)
class Verdict:
    """What every service said about one track."""

    decade: int
    artist: str
    title: str
    chart_weeks: int
    mb_candidates: int
    mbid: str | None
    has_ab_features: bool
    isrc: str | None
    has_preview: bool
    has_lyrics: bool
    error: str | None = None

    @property
    def resolved(self) -> bool:
        """Whether the track could be pinned to a MusicBrainz recording at all. Everything
        downstream of identity depends on this, so it is reported as its own rate."""
        return self.mbid is not None


class Throttled(Exception):
    """The service asked us to slow down. Worth waiting for, unlike a 404."""


class Client:
    """Rate-limited, cached access to the four probe services."""

    def __init__(self, store: cache.JsonCache, contact: str) -> None:
        self._store = store
        self._http = httpx.Client(
            timeout=30.0,
            follow_redirects=True,
            headers={"User-Agent": f"{USER_AGENT}; contact: {contact}"},
        )
        self._last: dict[str, float] = {}

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> Client:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _wait(self, host: str, interval: float) -> None:
        last = self._last.get(host)
        if last is not None:
            remaining = interval - (time.monotonic() - last)
            if remaining > 0:
                time.sleep(remaining)
        self._last[host] = time.monotonic()

    def _fetch(
        self,
        namespace: str,
        key: str,
        url: str,
        params: dict[str, Any] | None,
        interval: float,
    ) -> Any:
        if self._store.has(namespace, key):
            return self._store.get(namespace, key)

        try:
            response = self._get_with_retry(namespace, url, params, interval)
        except httpx.HTTPError as exc:
            # Not cached: a transport failure is about the network, not about the song, and
            # caching it would bake a transient outage into the published coverage figure.
            raise RuntimeError(f"{namespace}: {exc}") from exc
        except Throttled as exc:
            raise RuntimeError(f"{namespace}: {exc}") from exc

        if response.status_code == 404:
            payload = None  # A definitive "not here" — worth remembering.
        elif response.status_code >= 400:
            raise RuntimeError(f"{namespace}: HTTP {response.status_code}")
        else:
            payload = response.json()

        self._store.put(namespace, key, payload)
        return payload

    @retry(
        retry=retry_if_exception_type((Throttled, httpx.TimeoutException, httpx.TransportError)),
        wait=wait_exponential(multiplier=2, min=2, max=45),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    def _get_with_retry(
        self, namespace: str, url: str, params: dict[str, Any] | None, interval: float
    ) -> httpx.Response:
        """One request, backing off when the service pushes back.

        MusicBrainz answers a burst with 503 even when the average rate is inside its
        published limit. Without this the first audit run lost 94 of 480 tracks to
        throttling and reported the losses as missing data.
        """
        self._wait(namespace, interval)
        response = self._http.get(url, params=params)
        if response.status_code in (429, 503) or response.status_code >= 500:
            raise Throttled(f"HTTP {response.status_code}")
        return response

    def musicbrainz_search(self, artist: str, title: str) -> dict[str, Any]:
        from pipeline.resolve import names

        query = (
            f'artist:"{names.escape_lucene(names.primary_artist(artist))}" '
            f'AND recording:"{names.escape_lucene(title)}"'
        )
        return (
            self._fetch(
                "musicbrainz",
                query,
                "https://musicbrainz.org/ws/2/recording",
                {"query": query, "fmt": "json", "limit": 25},
                MB_INTERVAL,
            )
            or {}
        )

    def acousticbrainz(self, mbid: str) -> dict[str, Any]:
        return (
            self._fetch(
                "acousticbrainz",
                mbid,
                f"https://acousticbrainz.org/api/v1/{mbid}/high-level",
                None,
                OTHER_INTERVAL,
            )
            or {}
        )

    def deezer_search(self, artist: str, title: str) -> dict[str, Any]:
        from pipeline.resolve import names

        query = f'track:"{title}" artist:"{names.primary_artist(artist)}"'
        return (
            self._fetch(
                "deezer",
                query,
                "https://api.deezer.com/search",
                {"q": query, "limit": 10},
                OTHER_INTERVAL,
            )
            or {}
        )

    def lrclib_search(self, artist: str, title: str) -> list[dict[str, Any]]:
        from pipeline.resolve import names

        key = f"{names.primary_artist(artist)}|{title}"
        return (
            self._fetch(
                "lrclib",
                key,
                "https://lrclib.net/api/search",
                {"track_name": title, "artist_name": names.primary_artist(artist)},
                OTHER_INTERVAL,
            )
            or []
        )


def probe_track(
    client: Client, *, decade: int, artist: str, title: str, chart_weeks: int
) -> Verdict:
    """Ask every service about one track and record what came back."""
    verdict = Verdict(
        decade=decade,
        artist=artist,
        title=title,
        chart_weeks=chart_weeks,
        mb_candidates=0,
        mbid=None,
        has_ab_features=False,
        isrc=None,
        has_preview=False,
        has_lyrics=False,
    )

    try:
        candidates = probes.mb_candidates(
            client.musicbrainz_search(artist, title), artist=artist, title=title
        )
        verdict.mb_candidates = len(candidates)
        if candidates:
            verdict.mbid = candidates[0]

        # Every sibling recording is a separate chance at features; stop at the first hit.
        for mbid in candidates:
            if probes.ab_has_features(client.acousticbrainz(mbid)):
                verdict.has_ab_features = True
                verdict.mbid = mbid
                break

        hit = probes.deezer_pick(client.deezer_search(artist, title), artist=artist, title=title)
        if hit is not None:
            verdict.isrc = hit.isrc
            verdict.has_preview = hit.preview_url is not None

        verdict.has_lyrics = probes.lrclib_has_lyrics(
            client.lrclib_search(artist, title), artist=artist, title=title
        )
    except Exception as exc:  # one bad track must not end a twenty-minute run
        verdict.error = f"{type(exc).__name__}: {exc}"
        log.warning("probe failed for %s - %s: %s", artist, title, exc)

    return verdict


def run(sample: pl.DataFrame, client: Client, *, progress_every: int = 25) -> pl.DataFrame:
    """Probe every track in a sample, returning one verdict row each."""
    verdicts: list[dict[str, Any]] = []
    total = sample.height

    for index, row in enumerate(sample.iter_rows(named=True), start=1):
        verdicts.append(
            asdict(
                probe_track(
                    client,
                    decade=row["decade"],
                    artist=row["artist"],
                    title=row["title"],
                    chart_weeks=row["chart_weeks"],
                )
            )
        )
        if index % progress_every == 0 or index == total:
            log.info("probed %d/%d", index, total)

    return pl.DataFrame(verdicts)
