"""Tests for the raw store helpers and each source parser."""

from datetime import date

import pandas as pd
import pytest

from ercot_bess.config import load_config
from ercot_bess.ingest import weather
from ercot_bess.ingest.gridstatus_io import API_KEY_ENV, latest_before_deadline, require_key
from ercot_bess.ingest.raw_store import (
    RETRIEVED_AT,
    add_retrieved_at,
    cache_days,
    date_range,
    local_day_bounds,
    partition_path,
)

pytestmark = pytest.mark.ingest

_NOW = pd.Timestamp("2026-07-07T12:00:00Z")


def test_date_range_is_inclusive_of_both_ends():
    days = date_range(date(2024, 1, 1), date(2024, 1, 3))
    assert days == [date(2024, 1, 1), date(2024, 1, 2), date(2024, 1, 3)]


def test_date_range_rejects_backwards_window():
    with pytest.raises(ValueError):
        date_range(date(2024, 1, 3), date(2024, 1, 1))


@pytest.mark.parametrize(
    ("start", "end", "first", "after_last"),
    [
        # a winter day in Texas runs from 06:00 UTC, a summer day from 05:00 UTC
        (date(2024, 1, 1), date(2024, 1, 1), "2024-01-01T06:00Z", "2024-01-02T06:00Z"),
        (date(2024, 7, 1), date(2024, 7, 2), "2024-07-01T05:00Z", "2024-07-03T05:00Z"),
        # the spring clock change day has 23 hours and the autumn one 25
        (date(2024, 3, 10), date(2024, 3, 10), "2024-03-10T06:00Z", "2024-03-11T05:00Z"),
        (date(2024, 11, 3), date(2024, 11, 3), "2024-11-03T05:00Z", "2024-11-04T06:00Z"),
    ],
)
def test_local_day_bounds_follow_daylight_saving(start, end, first, after_last):
    bounds = local_day_bounds(start, end, "America/Chicago")
    assert bounds == (pd.Timestamp(first), pd.Timestamp(after_last))


def test_local_day_bounds_reject_a_backwards_window():
    with pytest.raises(ValueError):
        local_day_bounds(date(2024, 1, 2), date(2024, 1, 1), "America/Chicago")


def test_the_publish_filter_names_the_configured_bid_deadline():
    deadline = load_config().market.market.day_ahead_bid_deadline
    assert latest_before_deadline(deadline) == "latest_before:-1 day@10:00:00"


def test_partition_path_is_dated_and_dataset_scoped(tmp_path):
    path = partition_path(tmp_path, "ercot_spp_da", date(2024, 1, 1))
    assert path == tmp_path / "ercot_spp_da" / "date=2024-01-01" / "data.parquet"


def test_add_retrieved_at_stamps_every_row():
    frame = pd.DataFrame({"price": [10.0, 20.0, 30.0]})
    stamped = add_retrieved_at(frame, _NOW)
    assert (stamped[RETRIEVED_AT] == _NOW).all()
    assert list(frame.columns) == ["price"]


def test_cache_days_writes_one_partition_per_day(tmp_path):
    def fetch_day(day):
        return pd.DataFrame({"value": [1.0], "day": [day.isoformat()]})

    frame = cache_days("demo", date(2024, 1, 1), date(2024, 1, 2), fetch_day, tmp_path, now_utc=_NOW)

    assert len(frame) == 2
    assert (frame[RETRIEVED_AT] == _NOW).all()
    assert partition_path(tmp_path, "demo", date(2024, 1, 1)).exists()
    assert partition_path(tmp_path, "demo", date(2024, 1, 2)).exists()


def test_cache_days_skips_existing_and_force_refetches(tmp_path):
    calls = []

    def fetch_day(day):
        calls.append(day)
        return pd.DataFrame({"value": [1.0]})

    window = ("demo", date(2024, 1, 1), date(2024, 1, 2), fetch_day, tmp_path)
    cache_days(*window, now_utc=_NOW)
    assert calls == [date(2024, 1, 1), date(2024, 1, 2)]

    calls.clear()
    cache_days(*window, now_utc=_NOW)
    assert calls == []

    partitions = list((tmp_path / "demo").glob("date=*/data.parquet"))
    assert len(partitions) == 2

    cache_days(*window, force=True, now_utc=_NOW)
    assert calls == [date(2024, 1, 1), date(2024, 1, 2)]
    assert len(list((tmp_path / "demo").glob("date=*/data.parquet"))) == 2


def test_require_key_reads_the_dotenv_file_when_the_variable_is_unset(tmp_path, monkeypatch):
    monkeypatch.delenv(API_KEY_ENV, raising=False)
    dotenv = tmp_path / ".env"
    dotenv.write_text('# a comment\nOTHER=1\nGRIDSTATUS_API_KEY="from-the-file"\n')
    assert require_key(dotenv=dotenv) == "from-the-file"


def test_an_exported_key_wins_over_the_dotenv_file(tmp_path, monkeypatch):
    monkeypatch.setenv(API_KEY_ENV, "from-the-shell")
    dotenv = tmp_path / ".env"
    dotenv.write_text("GRIDSTATUS_API_KEY=from-the-file\n")
    assert require_key(dotenv=dotenv) == "from-the-shell"


def test_an_empty_exported_key_falls_back_to_the_dotenv_file(tmp_path, monkeypatch):
    monkeypatch.setenv(API_KEY_ENV, "")
    dotenv = tmp_path / ".env"
    dotenv.write_text("GRIDSTATUS_API_KEY=from-the-file\n")
    assert require_key(dotenv=dotenv) == "from-the-file"


def test_dotenv_lines_read_like_a_shell(tmp_path, monkeypatch):
    monkeypatch.delenv(API_KEY_ENV, raising=False)
    dotenv = tmp_path / ".env"
    # an export prefix and a trailing comment are both shell habits, and the later line wins
    dotenv.write_text("GRIDSTATUS_API_KEY=old\nexport GRIDSTATUS_API_KEY=abc123  # my key\n")
    assert require_key(dotenv=dotenv) == "abc123"
    dotenv.write_text("GRIDSTATUS_API_KEY='has # inside'\n")
    assert require_key(dotenv=dotenv) == "has # inside"
    dotenv.write_text('export\tGRIDSTATUS_API_KEY="abc"  # note\n')
    assert require_key(dotenv=dotenv) == "abc"


def test_a_key_line_holding_only_a_comment_counts_as_missing(tmp_path, monkeypatch):
    monkeypatch.delenv(API_KEY_ENV, raising=False)
    dotenv = tmp_path / ".env"
    dotenv.write_text("GRIDSTATUS_API_KEY= # paste your key here\n")
    with pytest.raises(RuntimeError, match=API_KEY_ENV):
        require_key(dotenv=dotenv)


def test_a_missing_or_blank_key_raises_a_clear_error(tmp_path, monkeypatch):
    monkeypatch.delenv(API_KEY_ENV, raising=False)
    with pytest.raises(RuntimeError, match=API_KEY_ENV):
        require_key(dotenv=tmp_path / "no-such.env")
    blank = tmp_path / ".env"
    blank.write_text("GRIDSTATUS_API_KEY=\n")
    with pytest.raises(RuntimeError, match=API_KEY_ENV):
        require_key(dotenv=blank)


def test_weather_missing_era5_token_raises_clear_error(tmp_path):
    cfg = load_config()
    cfg.data.sources.weather.source = "era5"

    with pytest.raises(RuntimeError, match="cdsapirc"):
        weather.fetch_weather(
            cfg, date(2024, 1, 1), date(2024, 1, 1), tmp_path, home=tmp_path
        )
