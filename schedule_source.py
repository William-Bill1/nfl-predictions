"""Read nflverse schedules directly, without nfl_data_py's obsolete mirror."""
import csv
import http.client
import io
import ssl
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import pandas as pd

import season_utils

SOURCE_URL = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"
MAX_BYTES = 8 * 1024 * 1024
TIMEOUT = 45            # seconds per socket operation
DEADLINE = 120          # seconds per attempt for the whole body
CHUNK = 256 * 1024
RETRY_DELAYS = (2, 5)   # so at most 3 attempts
TRANSIENT_HTTP = {429, 500, 502, 503, 504}
REQUIRED = {"game_id", "season", "week", "game_type", "gameday", "gametime",
            "home_team", "away_team", "home_score", "away_score", "stadium"}


class IncompleteDownload(ConnectionError):
    """The body ended before the advertised Content-Length, or stalled."""


class ScheduleDownloadError(RuntimeError):
    """Every attempt failed with a transient transport error."""


def _download_once():
    with urlopen(SOURCE_URL, timeout=TIMEOUT) as response:
        declared = response.headers.get("Content-Length")
        if declared is not None:
            if not declared.strip().isdigit():
                raise ValueError(f"Invalid Content-Length: {declared!r}")
            declared = int(declared)
            if declared > MAX_BYTES:
                raise ValueError("Schedule exceeds download size limit")
        # http.client's read(amt) returns short data at premature EOF instead of
        # raising, so read to EOF and compare with Content-Length ourselves.
        chunks, total, started = [], 0, monotonic()
        while chunk := response.read(CHUNK):
            total += len(chunk)
            if total > MAX_BYTES:
                raise ValueError("Schedule exceeds download size limit")
            if monotonic() - started > DEADLINE:
                raise IncompleteDownload(f"Download exceeded {DEADLINE}s after {total} bytes")
            chunks.append(chunk)
    if declared is not None and total != declared:
        raise IncompleteDownload(f"Received {total} of {declared} bytes")
    return b"".join(chunks)


def _transient(error):
    if isinstance(error, HTTPError):
        return error.code in TRANSIENT_HTTP
    if isinstance(error, URLError):   # connection-level failure wrapped by urllib
        return not isinstance(error.reason, ssl.SSLCertVerificationError)
    return isinstance(error, (ConnectionError, TimeoutError, http.client.IncompleteRead))


def fetch_payload():
    """Download the complete file, retrying only transient transport failures."""
    for attempt, delay in enumerate((*RETRY_DELAYS, None), start=1):
        try:
            return _download_once()
        except Exception as error:
            if not _transient(error):
                raise
            if delay is None:
                raise ScheduleDownloadError(
                    f"Schedule download failed after {attempt} attempts: {error}") from error
            print(f"Schedule download attempt {attempt} failed ({error}); retrying in {delay}s")
            sleep(delay)


def not_started(seasons, today=None):
    """Seasons that haven't kicked off yet. Between the 1 March rollover and the
    NFL's spring schedule release, nflverse has no rows for such a season."""
    return {s for s in seasons if s > season_utils.latest_pbp_season(today)}


def import_schedules(seasons, optional=()):
    """Fetch once, validate before returning, and preserve all provider columns.
    Every requested season must be present, except those in `optional` (see
    not_started), which may be absent; nfl_data_py silently returned whatever existed."""
    seasons = set(seasons)
    optional = set(optional) & seasons
    if not seasons:
        raise ValueError("At least one season is required")
    payload = fetch_payload()
    reader = csv.reader(io.StringIO(payload.decode("utf-8-sig"), newline=""))
    header = next(reader, [])
    if len(header) != len(set(header)) or not REQUIRED.issubset(header):
        raise ValueError("Schedule missing required columns or has duplicate headers")
    rows = list(reader)
    if any(len(row) != len(header) for row in rows):
        raise ValueError("Malformed schedule row")
    frame = pd.read_csv(io.StringIO(payload.decode("utf-8-sig")))
    numeric = pd.to_numeric(frame["season"], errors="raise")
    if numeric.isna().any() or (numeric % 1 != 0).any():
        raise ValueError("Invalid schedule season")
    frame = frame.loc[numeric.isin(seasons)].copy()
    if seasons - set(frame["season"]) - optional:
        raise ValueError("Requested season missing from schedule")
    if frame["game_id"].isna().any() or frame["game_id"].duplicated().any():
        raise ValueError("Missing or duplicate game IDs")
    for column in ("home_team", "away_team", "gameday", "game_type", "week"):
        if frame[column].isna().any():
            raise ValueError(f"Missing schedule identity: {column}")
    if (frame["home_team"] == frame["away_team"]).any():
        raise ValueError("A team cannot play itself")
    pd.to_datetime(frame["gameday"], format="%Y-%m-%d", errors="raise")
    return frame.reset_index(drop=True)
