"""Read nflverse schedules directly, without nfl_data_py's obsolete mirror."""
import csv
import io
from urllib.request import urlopen

import pandas as pd

import season_utils

SOURCE_URL = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"
MAX_BYTES = 8 * 1024 * 1024
REQUIRED = {"game_id", "season", "week", "game_type", "gameday", "gametime",
            "home_team", "away_team", "home_score", "away_score", "stadium"}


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
    with urlopen(SOURCE_URL, timeout=45) as response:
        payload = response.read(MAX_BYTES + 1)
    if len(payload) > MAX_BYTES:
        raise ValueError("Schedule exceeds download size limit")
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
