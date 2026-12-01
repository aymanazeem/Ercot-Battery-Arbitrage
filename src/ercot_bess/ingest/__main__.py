"""Command line entry point for ingestion.

Run python -m ercot_bess.ingest to download every source for the data window in data.yaml, or
narrow it, for example --source ercot_spp_da --start 2024-01-01 --end 2024-01-02.
"""

from __future__ import annotations

import argparse
import logging
from datetime import date
from pathlib import Path

from ..config import Config, load_config
from .ercot import fetch_da_spp, fetch_demand_forecast, fetch_rt_spp
from .weather import fetch_weather

_REPO_ROOT = Path(__file__).resolve().parents[3]

_FETCHERS = {
    "ercot_spp_da": fetch_da_spp,
    "ercot_spp_rt": fetch_rt_spp,
    "ercot_demand": fetch_demand_forecast,
    "weather": fetch_weather,
}

# the sources the pipeline needs, so --source all pulls exactly these, which is every fetcher
_PIPELINE_SOURCES = list(_FETCHERS)

log = logging.getLogger("ercot_bess.ingest")


def _raw_root(cfg: Config) -> Path:
    return _REPO_ROOT / cfg.data.paths.raw


def _run_source(name: str, cfg: Config, start: date, end: date, raw_root: Path, force: bool) -> int:
    frame = _FETCHERS[name](cfg, start, end, raw_root, force=force)
    log.info("ingested %s rows for %s from %s to %s", len(frame), name, start, end)
    return len(frame)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="ercot_bess.ingest")
    parser.add_argument("--source", default="all", choices=[*_FETCHERS, "all"])
    parser.add_argument("--start", type=date.fromisoformat, help="default: data_start in data.yaml")
    parser.add_argument("--end", type=date.fromisoformat, help="default: data_end in data.yaml")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config()
    raw_root = _raw_root(cfg)
    start, end = cfg.data.window.span(args.start, args.end)

    names = _PIPELINE_SOURCES if args.source == "all" else [args.source]
    for name in names:
        _run_source(name, cfg, start, end, raw_root, args.force)


if __name__ == "__main__":
    main()
