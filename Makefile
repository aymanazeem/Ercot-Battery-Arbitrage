# ERCOT battery arbitrage, common tasks. Run `make help` for the list.
# setup creates ./.venv with a Python 3.12 to 3.14 interpreter; PYTHON=... picks one.

PYTHON ?= python3
PY ?= .venv/bin/python

.PHONY: help setup test lint \
	test-config test-ingest test-validate test-features test-forecast test-optimise \
	test-backtest test-api test-dashboard \
	ingest build features forecast backtest refresh charts serve dashboard

help:
	@echo "Targets, with the pipeline stages in the order they run:"
	@echo "  setup      create ./.venv and install the pinned packages (needs Python 3.12 to 3.14; PYTHON=python3.13 picks one)"
	@echo "  ingest     download the raw data for the window in config/data.yaml (needs GRIDSTATUS_API_KEY in .env)"
	@echo "  build      clean the raw data into the processed tables and the data quality report"
	@echo "  features   build the model input table"
	@echo "  forecast   run the walk-forward price forecast"
	@echo "  backtest   run the battery backtest and its summaries"
	@echo "  refresh    run ingest to backtest end to end"
	@echo "  charts     redraw the README charts in docs/images from the results tables"
	@echo "  dashboard  open the dashboard at http://localhost:8501"
	@echo "  serve      start the read-only API at http://localhost:8000"
	@echo "  test       run the test suite (test-<stage> runs one part)"
	@echo "  lint       run ruff"
	@echo "Pass extra options with ARGS, for example: make ingest ARGS=\"--source ercot_spp_da\""

setup:
	@$(PYTHON) -c 'import sys; v = sys.version_info[:2]; sys.exit("Python 3.12 to 3.14 is needed, found %s. Try: make setup PYTHON=python3.13" % sys.version.split()[0]) if not (3, 12) <= v <= (3, 14) else None'
	$(PYTHON) -m venv --clear .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -e ".[dev]"

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check .

test-config:
	$(PY) -m pytest -m config

test-ingest:
	$(PY) -m pytest -m ingest

test-validate:
	$(PY) -m pytest -m validate

test-features:
	$(PY) -m pytest -m features

test-forecast:
	$(PY) -m pytest -m forecast

test-optimise:
	$(PY) -m pytest -m optimise

test-backtest:
	$(PY) -m pytest -m backtest

test-api:
	$(PY) -m pytest -m api

test-dashboard:
	$(PY) -m pytest -m dashboard

ingest:
	$(PY) -m ercot_bess.ingest $(ARGS)

build:
	$(PY) -m ercot_bess.validate $(ARGS)

features:
	$(PY) -m ercot_bess.features $(ARGS)

forecast:
	$(PY) -m ercot_bess.forecast $(ARGS)

backtest:
	$(PY) -m ercot_bess.backtest $(ARGS)

# download any raw days missing from the configured window, then rebuild every table
refresh:
	$(PY) -m ercot_bess.api.orchestrator $(ARGS)

charts:
	$(PY) -m ercot_bess.dashboard.charts $(ARGS)

serve:
	$(PY) -m uvicorn ercot_bess.api.app:app $(ARGS)

dashboard:
	$(PY) -m streamlit run src/ercot_bess/dashboard/app.py $(ARGS)
