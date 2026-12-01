# ERCOT Market Intelligence and Battery Arbitrage Platform

Forecasting day ahead power prices and optimising grid battery arbitrage on real ERCOT market data.

This project takes wholesale electricity prices from ERCOT, the grid operator for most of Texas.
It forecasts the next day of prices, then works out how a grid battery should charge and discharge
to earn the most from the price swings. It runs end to end, from downloading raw market data, to a
tested price forecast, an exact battery optimiser, a backtest, a small web service, and a dashboard
you can click through.

**[Open the live dashboard](https://ercot-battery-arbitrage.streamlit.app)**, or run it locally with `make dashboard`.

## The idea

A battery only earns when prices move, and it can only act on the prices it can predict. So the
number that matters most is how much of the best possible profit a real operator can actually reach.

The backtest reports two numbers. The first is a perfect foresight ceiling, the most a battery could
earn if it knew every price in advance. The second is what a forecast driven operator earns, choosing
its schedule from a forecast and then living with the real prices. The gap between them is the cost of
not seeing the future. The ratio between them is the capture rate, which is how the industry grades a
battery operator. On this data the operator, scheduling from LightGBM's forecast, captures about 75
percent of the ceiling's total profit over the backtest, 1 January to 30 November 2025, with the
battery limited to one full cycle a day. Scheduling from my LEAR model, built to a published benchmark
design, would capture about 92 percent instead, and even a naive forecast, the same hour a week
earlier, about 81 percent.
A capture rate near 100 percent is not a good sign, it usually means future prices have leaked into
the test. I found no sign of that behind LEAR's 92 percent: its newest prices are a day older than the
day it forecasts, its load and weather inputs were all published before the bid deadline, and a test
checks that changing the delivery day's real prices leaves its forecast unchanged. It earns more by
picking the right hours, finding 78.0 percent of each day's two dearest hours against LightGBM's 62.5
percent.

## Why ERCOT, and why I built it

ERCOT is the most volatile large power market in the United States, and it has no capacity market. So
a battery there earns almost all of its money from how far and how often prices swing inside a day. In
this project's two years of data the average hub price is about 30 dollars per MWh. Yet day ahead
prices spike past 2,000 dollars on the worst days, and real time prices past 4,900, and the ten best
days alone carry about 18 percent of the battery's perfect foresight profit over the backtest. Low average prices broken by a few
big days is exactly the setting where a careless model does badly and careful work pays off.

I built it to answer the capture rate question end to end, on real data. Batteries are the fastest
growing asset on the grid and their business case is arbitrage, so the useful number is not the
theoretical maximum but how close a real operator gets to it. It also works as a portfolio piece. It
shows data engineering across messy public sources, price forecasting judged against a published
benchmark, and a battery optimisation and backtest built the way the industry frames the problem.

## What it looks like

The dashboard has four tabs, all live at the link above. You pick a forecast model once in the
sidebar, and the tabs follow that choice. Everything below is drawn from the real data, the ERCOT
hub average from 1 January 2024 to 30 November 2025, with the backtest on 1 January to 30 November
2025.

**Prices.** The day ahead and real time price history for the chosen hub, with the latest price of
each shown above its chart. Prices sit low and calm for long stretches, near 30 dollars per MWh, then
spike hard on the worst days, past 2,000 dollars in the day ahead market and past 4,900 in real time.
That pattern, quiet prices broken by sharp peaks, is the whole reason a battery earns anything.

**Forecast.** The forecast against what really happened for the chosen model, with the error scores
above. The default model, LightGBM, is off by about 12 dollars per MWh on average. Its error measured
against a naive same hour last week guess is 0.86, so it makes about fourteen percent less error than
that baseline. It only narrowly beats a simpler baseline, the average price for the same weekday and
hour, which is off by about 12.1 dollars against its 11.9. LEAR does far better, off by about 7.7
dollars, 0.56 of the naive error. LightGBM sees each earlier day's price only at the hour being
forecast, while LEAR sees every earlier day's whole price curve and tames spikes before fitting. The
gap probably reflects those choices more than trees against a linear model, though I have not yet
given LightGBM LEAR's inputs to check. The
line chart shows the predicted and the real prices for the latest delivery day, 30 November 2025. The
forecast gets the overnight hours right, adds an early morning bump that did not happen, and sits 6 to
21 dollars below the real prices from late morning through the evening peak.

**Dispatch.** The battery schedule for a chosen day. The top chart is the real price through the day,
the middle chart is the charge and discharge power, and the bottom chart is the state of charge
filling and emptying. The battery buys in the cheap hours and sells into the evening peak. The tab
opens on a typical day, the one with the median profit, where the forecast driven operator earned 66
percent of what perfect foresight would have. Across the backtest, 1 January to 30 November 2025, the
capture rate is about 75 percent, which is the headline.

**Results.** The headline numbers. The first table is annualised profit per kW of battery, swept
across one, two, and four hour batteries, with the one cycle a day limit and without it, for both the
ceiling and the forecast driven operator. A two hour battery limited to a cycle a day earns about 34
dollars per kW year at the ceiling, and about 25 as a forecast driven operator. Without the limit it
would earn about 39 and 28, by cycling about twice a day. Longer batteries earn more. The second table
shows what the same battery earns when each forecast model drives it: about 31 dollars per kW year
with LEAR, 27 with the naive forecast, 25 with LightGBM and 24 with the weekday and hour average. The
naive forecast misses by more on average than LightGBM but earns more. A battery's profit depends on
which hours it buys and sells in, so the table also shows how often each forecast found the day's two
dearest and two cheapest hours. The naive forecast finds more of the dearest hours, where the battery
sells, 66.1 percent of them against LightGBM's 62.5 percent. The two curves below plot cumulative
profit against days ranked from best to worst, and both show the known result that a small share of
days carry much of the profit.

## How it fits together

```mermaid
flowchart TD
    cfg[/config/]

    subgraph pipeline ["batch pipeline, run by make refresh"]
        direction TB
        src([gridstatus.io API]) -->|download| ingest[ingest]
        ingest --> raw[(raw parquet)]
        raw -->|"clean, dedup, tag regime"| build[validate and build]
        build --> proc[(processed tables)]
        proc -->|day ahead matrix| feat[features]
        feat --> matrix[(model matrix)]
        matrix -->|"walk forward, no leakage"| fc["forecast, four models"]
        fc --> fcres[(forecasts and metrics)]
        proc -->|realised prices| bt["backtest, ceiling vs forecast driven"]
        fcres -->|predicted prices| bt
        bt --> btres[(backtest results)]
    end

    opt[["optimise, MILP"]]

    subgraph serving ["read only services"]
        api([API])
        dash([dashboard])
    end

    cfg -.-> pipeline
    opt -.-> bt
    opt -.-> dash
    proc --> serving
    fcres --> serving
    btres --> serving
```

The batch pipeline runs top to bottom, and each stage writes the tables the next one reads, so
`make refresh` runs the whole chain end to end. The cylinders are the files on disk. The forecast is
trained walk forward, so no future price leaks into a past prediction, and the backtest scores two
runs, a perfect foresight ceiling and a forecast driven operator, whose ratio is the capture rate.
The optimiser is the shared MILP the backtest and the dashboard both call. Config drives every stage,
and the two services only read the finished tables, so what they show cannot drift from the output.

## How it works

**Collecting the data.** Downloads the raw inputs. ERCOT day ahead and real time prices, ERCOT's
system load forecast, and its weather zone temperature forecast all come from the hosted
gridstatus.io API, which serves years of history the free public feed cannot reach. Day-ahead bids
for a delivery day close at 10:00 Texas time the day before, so for the two forecasts it downloads
only the version that stood at that deadline. It works in ERCOT's local days, midnight to midnight in
Texas. Every raw file is saved by date and never overwritten, so the history stays fixed and any run
can be repeated later.

**Cleaning it.** Turns the raw files into tidy tables. It parses every timestamp to UTC, keeps one row
per interval, checks the columns, types, and value ranges, and tags each row with the market rule in
force at the time. Negative prices are kept, because they are real in ERCOT. For each forecast hour it
keeps the latest version published by the bid deadline, with its publish time. It refuses to write a
table that does not cover the whole data window, so a partial download cannot replace a complete one.

**Building the model inputs.** Builds the table the forecast learns from. This is recent prices at set
delays, calendar facts like the hour and the day of the week, and the load and temperature forecasts
for the day being predicted. A guard checks the publish time of every forecast value against the bid
deadline for its delivery day, and stops the build if any came later, so training cannot cheat.

**Forecasting tomorrow's prices.** Predicts the next day of prices. It trains a gradient boosted tree
model and LEAR, a published linear benchmark ([Lago et al., 2021](https://doi.org/10.1016/j.apenergy.2021.116983)),
and it measures both against two simple baselines. LEAR fits one LASSO regression for each hour, each
seeing the whole price curve of earlier days, after a transformation that tames price spikes. Unlike
the published version, it uses only the delivery day's forecasts and one training window. The test walks forward through time, so every day is predicted using
only the data that existed before it, never a random split that would leak later prices backwards.

**Scheduling the battery.** Given a day of prices and a battery, this finds the charge and discharge
plan that earns the most. It is written as an exact optimisation, not a rule of thumb, so the answer is
the true best plan for those prices. One rule stops the battery charging and discharging at the same
time. Another makes the battery end each day at the same charge it started, so no day can look better
by selling off a full battery it began with. A third limits it to one full cycle a day, the limit most
battery warranties set.

**Running the backtest.** Runs the optimiser across the history in the two ways that matter. The
ceiling plan is solved on the real prices, which is the best anyone could have done while knowing the
future. The forecast driven plan is solved on the forecast, then settled against the real prices, which
is what a real operator would have earned. The distance between them is the cost of forecast error, and
their ratio is the capture rate. One check refuses to run across two different market rule periods at
once, and the tests check that a forecast driven plan never earns more than the ceiling.

**Serving the results.** A small read only web service returns the finished tables as data. It never
calculates anything inside a request, it just serves what the pipeline already produced, so it stays
fast and cannot drift from the stored results.

**The dashboard.** A web page that lets anyone explore the prices, the forecast against reality, a day
of battery dispatch, and the headline results without touching the code.

## Assumptions

**The battery.** The default is a 1 MW battery that holds two hours of energy, close to the 1.83 hour
average of ERCOT's batteries at the end of 2025 ([Potomac Economics, 2025 State of the Market Report](https://potomaceconomics.com/wp-content/uploads/2026/06/2025-State-of-the-Market-Report-for-ERCOT.pdf)).
Its 85 percent round trip efficiency, split evenly across charging and discharging, is NREL's figure
([Cole and Karmakar, 2023](https://docs.nlr.gov/docs/fy23osti/85332.pdf)). It cycles at most once a
day, because "most warranties limit the user to one full 100% DOD equivalent cycle per day" ([US DOE,
2022](https://www.energy.gov/sites/default/files/2022-09/2022%20Grid%20Energy%20Storage%20Technology%20Cost%20and%20Performance%20Assessment.pdf)).
It starts and ends each day half full. Results are reported per unit of power so they scale to any
size, and the results view also runs a one hour and a four hour battery, and every battery without
the cycle limit, for comparison.

**The market and the horizon.** The arbitrage backtest uses day ahead hourly prices. Day ahead clears
once a day, which keeps the framing simple. Forecast the next day, schedule against the forecast, then
settle against what actually cleared. Real time prices are collected and shown, but the headline
backtest is on day ahead.

**The location.** The price is an ERCOT hub average rather than a single node, so the result
reflects system wide value and not one location's congestion quirks.

**Market rule changes.** ERCOT has changed its price cap over the years, and each period has a
different price distribution. The default backtest window sits entirely inside one period, and the code
refuses to blend two periods into a single result without saying so.

**Limits.** The battery is treated as a price taker that does not move the market, which is fair for a
small asset. The ceiling assumes perfect foresight and perfect dispatch, which is why it is a ceiling
and not a plan. Efficiency is a single constant. Battery wear is held back by the one cycle a day limit
rather than charged as a cost, and the slow loss of capacity over a battery's life is left out.
Ancillary service income is left out. Each day is scheduled on its own, with no
carrying of energy across midnight. The two daylight saving change days each year, which run twenty
three and twenty five hours rather than a clean twenty four, are left out of the backtest. Each of
these is stated plainly so the numbers are read for what they are.

## Setup

You need Python 3.12 to 3.14. A Mac ships an older `python3`, so install a newer one first, for
example with `brew install python@3.13` or `uv python install 3.13`. On a Mac, LightGBM also needs
the OpenMP runtime, which `brew install libomp` provides.

```
make setup                    # or choose the interpreter: make setup PYTHON=python3.13
```

This creates a local environment in `.venv` and installs the pinned dependencies. If your default
`python3` is outside 3.12 to 3.14, `make setup` stops and says so. Then copy `.env.example` to
`.env` and add a gridstatus.io API key, which the data collection step needs.

## Seeing it run

The finished tables from a full real run are already in the repository, the processed prices and the
results. So you can see everything straight away. Open the live dashboard linked at the top of this
page, or run it locally with the command in the dashboard section below. Nothing has to be rebuilt
first. The load and temperature forecast tables are not in the repository, so rebuilding the model
inputs and the forecast needs your own gridstatus.io key and `make ingest`.

## Running the real pipeline

Each stage has its own command. They run in order, and each one writes the tables the next one reads.
Rebuilding from raw needs the gridstatus.io API key from the setup step.

```
make ingest       # download the raw market data
make build        # clean it into price tables
make features     # build the model input table
make forecast     # train the models and forecast prices
make backtest     # run the arbitrage backtest
```

`make ingest` downloads every source for the data window in `config/data.yaml`, 1 January 2024 to
30 November 2025. It downloads only the stretch from the first to the last day missing on disk, so a
second run downloads nothing. Pass `ARGS` to narrow it, for example
`make ingest ARGS="--source ercot_spp_da --start 2025-01-01 --end 2025-01-31"`. `make help` lists
every target.

## The dashboard

```
make dashboard
```

This opens the dashboard in your browser at http://localhost:8501. Pick a forecast model in the
sidebar, then move through the four tabs described above. A hosted version can be deployed to
Streamlit Community Cloud, and once it is the live link sits at the top of this page.

## The API

```
make serve
```

This starts the read only service at http://localhost:8000. It answers on a health check, the latest
prices for a hub, the latest forecast against real prices, and the headline backtest summary. Times are
given in UTC in ISO 8601 form, missing numbers come back as null, and a table the pipeline has not
produced yet returns a clean not found rather than an error.

## Testing

```
make test              # the whole suite
make test-forecast     # one part on its own
```

Every part of the pipeline has its own test group, so any part can be checked on its own. The suite has
over a hundred tests across nine groups, config, ingest, validate, features, forecast, optimise,
backtest, api, and dashboard.

## Configuration

Every setting lives in a set of small config files and is loaded into typed, checked objects. So a
single mistyped setting fails at once with a clear message, rather than deep inside a model run. Nothing
is hard coded, so the battery size, the price hubs, the model settings, and the backtest window can all
be changed in one place.

## Data sources

- ERCOT day ahead and real time hub prices, ERCOT's seven-day system load forecast (report
  NP3-560-CD) and its weather zone temperature forecast (report NP4-722-CD), all from the hosted
  gridstatus.io API. Data from [Grid Status](https://www.gridstatus.io). The price tables in this
  repository come from Grid Status and the results are derived from its data; the forecast tables
  stay on the machine that downloads them. [docs/decisions.md](docs/decisions.md) explains why.
- ERCOT's day-ahead timeline, bids and offers due by 10:00 on the day before delivery:
  [ERCOT, Day-Ahead Market Operations](https://www.ercot.com/files/docs/2025/08/22/2026_08-Day-Ahead-Market-Operations.pdf).
- The LEAR benchmark: Lago, Marcjasz, De Schutter and Weron, [Forecasting day-ahead electricity
  prices: a review of state-of-the-art algorithms, best practices and an open-access benchmark](https://doi.org/10.1016/j.apenergy.2021.116983),
  Applied Energy, 2021.
- Battery round trip efficiency, 85 percent: NREL, [Cost Projections for Utility-Scale Battery
  Storage: 2023 Update](https://docs.nlr.gov/docs/fy23osti/85332.pdf).
- One cycle a day: US DOE, [2022 Grid Energy Storage Technology Cost and Performance Assessment](https://www.energy.gov/sites/default/files/2022-09/2022%20Grid%20Energy%20Storage%20Technology%20Cost%20and%20Performance%20Assessment.pdf).
- The average duration of ERCOT's batteries, 1.83 hours at the end of 2025: Potomac Economics,
  [2025 State of the Market Report for the ERCOT Electricity Markets](https://potomaceconomics.com/wp-content/uploads/2026/06/2025-State-of-the-Market-Report-for-ERCOT.pdf).

## Refreshing the data

`make refresh` runs the whole pipeline end to end from the local machine. It downloads raw days
missing from the data window in `config/data.yaml` in the same way as `make ingest`, rebuilds every
table, and writes the results in place. It needs the gridstatus.io key from the setup step, and the
raw data stays on the machine that runs it.

## Continuous integration

Every pull request and every push to `main` runs the lint and the full test suite on GitHub Actions,
on Python 3.12 and 3.14. The tests use synthetic and fixture data, so they need no API key and no
network, which makes them a fast and reproducible check that the whole pipeline still works.
