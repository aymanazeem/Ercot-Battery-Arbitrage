"""Integration tests for the fetchers against a fake gridstatus.io client, no network."""

from datetime import date

import pandas as pd
import pytest

from ercot_bess.config import load_config
from ercot_bess.ingest import __main__ as cli
from ercot_bess.ingest.ercot import fetch_da_spp, fetch_demand_forecast
from ercot_bess.ingest.raw_store import local_day_bounds
from ercot_bess.ingest.weather import fetch_weather

pytestmark = pytest.mark.ingest

_NOW = pd.Timestamp("2026-07-07T12:00:00Z")
_START = date(2024, 1, 1)
_END = date(2024, 1, 2)
_TZ = "America/Chicago"

_HOSTED_DA = "ercot_spp_day_ahead_hourly"
_HOSTED_RT = "ercot_spp_real_time_15_min"
_HOSTED_DEMAND = "ercot_load_forecast_by_forecast_zone"
_HOSTED_TEMPERATURE = "ercot_temperature_forecast_by_weather_zone"
_ZONES = ["coast", "east", "far_west", "north", "north_central", "south_central", "southern", "west"]
_AT_BID_DEADLINE = "latest_before:-1 day@10:00:00"


class FakeClient:
    """Stand in for GridStatusClient that returns tiny ranged frames and logs each query.

    The real client pulls a whole range of local days in one paginated call, so the fake returns
    one row at each local midnight in the range, in the hosted snake case shape, and records
    every call it gets.
    """

    def __init__(self):
        self.calls = []

    def query(
        self,
        dataset,
        start,
        end,
        *,
        filter_column=None,
        filter_values=None,
        publish_time=None,
        page_size=None,
    ):
        points = tuple(filter_values) if filter_values else None
        self.calls.append((dataset, start, end, points, publish_time))
        days = pd.date_range(start.tz_convert(_TZ), end.tz_convert(_TZ), freq="D", inclusive="left")
        days = days.tz_convert("UTC")
        if dataset in (_HOSTED_DA, _HOSTED_RT):
            frames = [
                pd.DataFrame({"interval_start_utc": days, "location": point, "spp": 30.0 + offset})
                for offset, point in enumerate(filter_values or ["HB_HUBAVG"])
            ]
            return pd.concat(frames, ignore_index=True)
        published = days - pd.Timedelta(20, "h")
        if dataset == _HOSTED_DEMAND:
            return pd.DataFrame(
                {"interval_start_utc": days, "publish_time_utc": published, "system_total": 45000.0}
            )
        if dataset == _HOSTED_TEMPERATURE:
            columns = {"interval_start_utc": days, "publish_time_utc": published}
            columns.update({zone: 50.0 for zone in _ZONES})
            return pd.DataFrame(columns)
        raise AssertionError(f"unexpected dataset {dataset}")


def test_fetch_da_spp_two_day_window_has_expected_columns_and_stamp(tmp_path):
    cfg = load_config()
    fake = FakeClient()

    frame = fetch_da_spp(cfg, _START, _END, tmp_path, client=fake, now_utc=_NOW)

    assert not frame.empty
    expected = {"interval_start_utc", "location", "spp", "retrieved_at_utc"}
    assert expected <= set(frame.columns)
    assert (frame["retrieved_at_utc"] == _NOW).all()
    # one ranged query covering the two local days, filtered to the configured hub
    assert len(fake.calls) == 1
    dataset, start, end, points, publish_time = fake.calls[0]
    assert dataset == _HOSTED_DA
    assert (start, end) == local_day_bounds(_START, _END, _TZ)
    # a winter local day in Texas starts at six in the morning UTC
    assert start == pd.Timestamp("2024-01-01T06:00Z")
    assert points == ("HB_HUBAVG",)
    assert publish_time is None

    one_hub_two_days = 2
    assert len(frame) == one_hub_two_days
    assert (tmp_path / "ercot_spp_da" / "date=2024-01-01" / "data.parquet").exists()
    assert (tmp_path / "ercot_spp_da" / "date=2024-01-02" / "data.parquet").exists()


class LateEveningClient:
    """Returns one price at 23:00 Texas time on 1 January, which is 05:00 UTC on 2 January."""

    def query(self, dataset, start, end, **options):
        late = pd.Timestamp("2024-01-02T05:00Z")
        return pd.DataFrame({"interval_start_utc": [late], "location": "HB_HUBAVG", "spp": [30.0]})


def test_partitions_follow_the_local_day_not_the_utc_day(tmp_path):
    cfg = load_config()
    fetch_da_spp(cfg, _START, _END, tmp_path, client=LateEveningClient(), now_utc=_NOW)

    first = pd.read_parquet(tmp_path / "ercot_spp_da" / "date=2024-01-01" / "data.parquet")
    second = pd.read_parquet(tmp_path / "ercot_spp_da" / "date=2024-01-02" / "data.parquet")
    # the late evening hour belongs to 1 January in Texas, though its UTC date is 2 January
    assert list(first["interval_start_utc"]) == [pd.Timestamp("2024-01-02T05:00Z")]
    assert second.empty


def test_rerun_does_not_refetch_or_duplicate_partitions(tmp_path):
    cfg = load_config()
    fake = FakeClient()

    fetch_da_spp(cfg, _START, _END, tmp_path, client=fake, now_utc=_NOW)
    fake.calls.clear()

    frame = fetch_da_spp(cfg, _START, _END, tmp_path, client=fake, now_utc=_NOW)

    assert fake.calls == []
    assert len(frame) == 2
    partitions = list((tmp_path / "ercot_spp_da").glob("date=*/data.parquet"))
    assert len(partitions) == 2


def test_force_refetches_without_duplicating(tmp_path):
    cfg = load_config()
    fake = FakeClient()

    fetch_da_spp(cfg, _START, _END, tmp_path, client=fake, now_utc=_NOW)
    fake.calls.clear()

    fetch_da_spp(cfg, _START, _END, tmp_path, client=fake, force=True, now_utc=_NOW)

    assert len(fake.calls) == 1
    partitions = list((tmp_path / "ercot_spp_da").glob("date=*/data.parquet"))
    assert len(partitions) == 2


def test_fetch_demand_forecast_asks_for_the_version_at_the_bid_deadline(tmp_path):
    cfg = load_config()
    fake = FakeClient()

    frame = fetch_demand_forecast(cfg, _START, _END, tmp_path, client=fake, now_utc=_NOW)

    assert {"system_total", "publish_time_utc", "retrieved_at_utc"} <= set(frame.columns)
    assert len(fake.calls) == 1
    dataset, _, _, _, publish_time = fake.calls[0]
    assert dataset == _HOSTED_DEMAND
    assert publish_time == _AT_BID_DEADLINE
    assert (tmp_path / "ercot_load_forecast" / "date=2024-01-01" / "data.parquet").exists()


def test_fetch_weather_asks_for_the_version_at_the_bid_deadline(tmp_path):
    cfg = load_config()
    fake = FakeClient()

    frame = fetch_weather(cfg, _START, _END, tmp_path, client=fake, now_utc=_NOW)

    assert {"coast", "west", "publish_time_utc", "retrieved_at_utc"} <= set(frame.columns)
    assert len(fake.calls) == 1
    dataset, _, _, _, publish_time = fake.calls[0]
    assert dataset == _HOSTED_TEMPERATURE
    assert publish_time == _AT_BID_DEADLINE
    assert (tmp_path / "weather" / "date=2024-01-01" / "data.parquet").exists()


def test_cli_routes_source_start_end_to_the_fetcher(tmp_path, monkeypatch):
    captured = {}

    def stub(cfg, start, end, raw_root, *, force=False):
        captured["args"] = (start, end, force)
        return pd.DataFrame({"value": [1.0]})

    monkeypatch.setitem(cli._FETCHERS, "ercot_demand", stub)

    cli.main(["--source", "ercot_demand", "--start", "2024-01-01", "--end", "2024-01-02"])

    assert captured["args"] == (date(2024, 1, 1), date(2024, 1, 2), False)


def test_cli_defaults_to_every_source_over_the_configured_window(monkeypatch):
    calls = []

    def stub_for(name):
        def stub(cfg, start, end, raw_root, *, force=False):
            calls.append((name, start, end))
            return pd.DataFrame({"value": [1.0]})

        return stub

    for name in list(cli._FETCHERS):
        monkeypatch.setitem(cli._FETCHERS, name, stub_for(name))

    cli.main([])

    window = load_config().data.window
    assert calls == [(name, window.data_start, window.data_end) for name in cli._FETCHERS]
