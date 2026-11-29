import io
from datetime import date
from pathlib import Path
import runpy
from urllib.error import HTTPError

import pandas as pd
import pytest

import schedule_source as source
import season_utils

HEADER = 'game_id,season,week,game_type,gameday,gametime,home_team,away_team,home_score,away_score,stadium,extra\n'
ROW = '2026_12_SEA_SF,2026,12,REG,2026-11-29,16:25,SF,SEA,,,Levis,retained\n'


def install(monkeypatch, payload):
    def fetch(url, timeout):
        assert url.startswith('https://raw.githubusercontent.com/nflverse/')
        assert timeout == 45
        return io.BytesIO(payload.encode())
    monkeypatch.setattr(source, 'urlopen', fetch)


def test_filter_and_preserve(monkeypatch):
    install(monkeypatch, HEADER + ROW + ROW.replace('2026', '2025'))
    result = source.import_schedules([2026])
    assert result.game_id.tolist() == ['2026_12_SEA_SF']
    assert result.extra.tolist() == ['retained']
    assert result.home_score.isna().all()


@pytest.mark.parametrize('payload', [
    '<html>unavailable</html>', HEADER + ROW + ROW,
    HEADER + ROW.rstrip() + ',extra\n',
    HEADER.replace('season,', 'season,season,') + ROW,
    HEADER + ROW.replace(',2026,', ',2026.5,'),
    HEADER + ROW.replace(',SF,SEA,', ',SF,SF,'),
    HEADER + ROW.replace('2026-11-29', '2026-99-29'),
])
def test_bad_response_refused(monkeypatch, payload):
    install(monkeypatch, payload)
    with pytest.raises(ValueError):
        source.import_schedules([2026])


def test_missing_season(monkeypatch):
    install(monkeypatch, HEADER + ROW)
    with pytest.raises(ValueError, match='season missing'):
        source.import_schedules([2025, 2026])


def test_size_bound(monkeypatch):
    install(monkeypatch, HEADER + ROW)
    monkeypatch.setattr(source, 'MAX_BYTES', 10)
    with pytest.raises(ValueError, match='size limit'):
        source.import_schedules([2026])


@pytest.mark.parametrize('script,filename,sep', [
    ('update_schedule.py', 'nfl_schedule_2026.csv', ','),
    ('create-nfl-historical.py', 'nfl_games_historical.csv', '\t'),
])
def test_scripts_isolated_outputs_and_failure_preserves(monkeypatch, tmp_path, script, filename, sep):
    script_path = Path(__file__).resolve().parents[1] / script
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'data_files').mkdir()
    monkeypatch.setattr(season_utils, 'upcoming_or_current_season', lambda: 2026)
    monkeypatch.setattr(season_utils, 'season_range', lambda: [2026])
    install(monkeypatch, HEADER + ROW)
    runpy.run_path(str(script_path), run_name='__main__')
    output = tmp_path / 'data_files' / filename
    before = output.read_bytes()
    frame = pd.read_csv(output, sep=sep)
    if script == 'update_schedule.py':
        assert frame.columns.tolist() == ['week', 'date', 'home_team', 'away_team', 'venue', 'status']
        assert frame.venue.tolist() == ['Levis']
    else:
        assert frame.extra.tolist() == ['retained']
    def fail(*args, **kwargs):
        raise HTTPError(source.SOURCE_URL, 404, 'Not Found', {}, None)
    monkeypatch.setattr(source, 'urlopen', fail)
    with pytest.raises(HTTPError):
        runpy.run_path(str(script_path), run_name='__main__')
    assert output.read_bytes() == before


def test_unstarted_season_may_be_absent_but_started_seasons_are_required(monkeypatch):
    install(monkeypatch, HEADER + ROW.replace('2026', '2025'))
    result = source.import_schedules([2025, 2026], optional=[2026])
    assert result.season.tolist() == [2025]
    with pytest.raises(ValueError, match='season missing'):
        source.import_schedules([2024, 2025, 2026], optional=[2026])
    assert source.import_schedules([2026], optional=[2026]).empty
    assert source.not_started([2026, 2027], today=date(2027, 3, 15)) == {2027}
    assert source.not_started([2026, 2027], today=date(2027, 9, 15)) == set()


# Before the spring release (pbp season 2026) and after kickoff (pbp season 2027).
MARCH, SEPTEMBER = 2026, 2027
PUBLISHED = HEADER + ROW.replace('2026', '2025') + ROW   # 2025 and 2026 rows only


def run_script(monkeypatch, tmp_path, script, pbp_season):
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'data_files').mkdir(exist_ok=True)
    monkeypatch.setattr(season_utils, 'upcoming_or_current_season', lambda: 2027)
    monkeypatch.setattr(season_utils, 'season_range', lambda: range(2025, 2028))
    monkeypatch.setattr(season_utils, 'latest_pbp_season', lambda today=None: pbp_season)
    install(monkeypatch, PUBLISHED)
    runpy.run_path(str(Path(__file__).resolve().parents[1] / script), run_name='__main__')


def test_historical_before_schedule_release_keeps_published_seasons(monkeypatch, tmp_path):
    run_script(monkeypatch, tmp_path, 'create-nfl-historical.py', MARCH)
    frame = pd.read_csv(tmp_path / 'data_files' / 'nfl_games_historical.csv', sep='\t')
    assert frame.season.tolist() == [2025, 2026]


def test_historical_after_kickoff_still_requires_the_season(monkeypatch, tmp_path):
    out = tmp_path / 'data_files' / 'nfl_games_historical.csv'
    out.parent.mkdir()
    out.write_text('existing\n')
    with pytest.raises(ValueError, match='season missing'):
        run_script(monkeypatch, tmp_path, 'create-nfl-historical.py', SEPTEMBER)
    assert out.read_text() == 'existing\n'


def test_schedule_before_release_writes_nothing(monkeypatch, tmp_path):
    existing = tmp_path / 'data_files' / 'nfl_schedule_2026.csv'
    existing.parent.mkdir()
    existing.write_text('existing\n')
    with pytest.raises(SystemExit) as stop:
        run_script(monkeypatch, tmp_path, 'update_schedule.py', MARCH)
    assert stop.value.code == 0
    assert sorted(p.name for p in existing.parent.iterdir()) == ['nfl_schedule_2026.csv']
    assert existing.read_text() == 'existing\n'


def test_schedule_after_kickoff_missing_season_fails(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match='season missing'):
        run_script(monkeypatch, tmp_path, 'update_schedule.py', SEPTEMBER)
    assert not (tmp_path / 'data_files' / 'nfl_schedule_2027.csv').exists()
