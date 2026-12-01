# ERCOT battery arbitrage

How much of the best possible profit can a grid battery in Texas earn if it plans each day from a price forecast?

I built this study to answer that question with real market data, end to end: it forecasts tomorrow's electricity prices using only what was known when bids were due, schedules a battery against that forecast with an exact optimiser, and measures what the plan earns against the real prices.

**[Open the live dashboard](https://ercot-battery-arbitrage.streamlit.app)** to explore the prices, each model's latest forecast and the battery's schedule for any day. It has four tabs: the price history, each model's forecast for the last day of the study against the real prices (choose the model in the sidebar), the battery's schedule for any day, and the profit tables and charts shown in this README. It sleeps when nobody has used it for a while; the button on the page wakes it.

Price data from [Grid Status](https://www.gridstatus.io), which serves ERCOT's published prices.

## In short

I simulated a battery with 1 megawatt (MW) of power and two hours of storage, limited to one full charge and discharge a day, trading in the day-ahead market of ERCOT, which runs most of the Texas grid and sets each hour's price the day before, at its hub average price, an average over its four main trading hubs. Over the 332 days from 1 January to 30 November 2025 (the two clock-change days are left out), the battery:

- would have earned at most **$33.72 per kilowatt (kW) of battery power per year** had it known every price in advance, the *perfect-foresight ceiling*;
- would have earned **$25.26 per kW-year**, **74.9%** of the ceiling, planning each day from my LightGBM forecast, a machine-learning model;
- would have earned $31.17, **92.4%** of the ceiling, with my LEAR forecast, a linear model adapted from a published benchmark, and even $27.15 with the naive forecast "same hour a week earlier";
- would have made only 14% of the ceiling's profit on the most valuable day, 20 February 2025, because the forecast put a morning price spike an hour late. That one day accounts for 15% of its shortfall against the ceiling over the whole period.

These profits are simulated: they are what the battery would have earned under the assumptions below, not money a real battery made. The ceiling is an upper bound, not a plan anyone could follow.

## The question

**The market.** ERCOT, the Electric Reliability Council of Texas, runs the power grid and the wholesale electricity market for about 90% of Texas's electricity use ([ERCOT](https://www.ercot.com/about/)). Its *day-ahead market* sets a price for every hour of tomorrow: generators, batteries and buyers send their offers and bids by 10:00 Texas time, and ERCOT posts the resulting prices by 13:30 ([ERCOT, Day-Ahead Market Operations](https://www.ercot.com/files/docs/2025/08/22/2026_08-Day-Ahead-Market-Operations.pdf)). Prices are in US dollars per megawatt-hour ($/MWh), the price of the energy a 1 MW supply delivers over an hour. I use the *hub average*, a reference price ERCOT publishes from its four main trading hubs, North, South, Houston and West, each built from the prices at several points on the high-voltage grid ([ERCOT Nodal Protocols, section 3.5](https://www.ercot.com/mktrules/nprotocols/current)).

**The battery.** A grid battery earns from *arbitrage*: it charges when power is cheap and discharges when it is dear. It loses some energy on the way: in this study, of each MWh it takes in, it gives back 0.85 MWh. To trade in the day-ahead market it must send its offers and bids by 10:00 today, before tomorrow's prices are known. In this study it sends a fixed schedule, planned from a price forecast.

**The measure.** I replay 1 January to 30 November 2025 day by day, a *backtest*, and compare two runs of the same battery:

- the **perfect-foresight ceiling**, the schedule that earns the most with the real prices known in advance, which no real operator could achieve;
- the **forecast-driven operator**, which plans each day from the forecast and is then paid the real prices.

The **capture rate** is the operator's total profit divided by the ceiling's. It shows how much of the available profit a forecast turns into money. Profit is quoted per kW of battery power per year, the usual unit for comparing battery revenue: $25.26 per kW-year is $25,260 a year for each MW of battery.

## What I found

All results come from a full run on 1 December 2026 at the standard settings: the data window and battery in `config/`, the prices from Grid Status, and the load and weather forecasts as they stood at the bid deadline.

### The forecast-driven battery earns three quarters of the ceiling

![Profit by forecast model](docs/images/earnings_by_model.png)

| Forecast that plans the battery | $ per kW-year | Capture rate | Dearest two hours found | Cheapest two hours found |
|---|---|---|---|---|
| LEAR | 31.17 | 92.4% | 78.0% | 59.3% |
| Naive, the same hour a week earlier | 27.15 | 80.5% | 66.1% | 46.2% |
| **LightGBM, the headline** | **25.26** | **74.9%** | 62.5% | 52.4% |
| Average for the same weekday and hour | 23.77 | 70.5% | 58.1% | 39.8% |
| Perfect-foresight ceiling | 33.72 | 100% | | |

The headline operator uses LightGBM, the model the project set out to test. I keep it rather than switch to whichever forecast did best in the backtest, because choosing on the test period itself would flatter the result, and my data window is too short to hold back a separate year for that choice. The table shows instead what every forecast would have earned with the same battery. [docs/decisions.md](docs/decisions.md) records this and the other main design decisions.

The dearest-hours column explains the ranking better than forecast accuracy does: it puts the four forecasts in the same order as their profits. A battery's profit depends on which hours it sells and buys in more than on the average size of the forecast's misses. "Dearest two hours found" is the share of each day's two most expensive hours that the forecast also ranked among its two most expensive, two being the battery's duration in hours; "cheapest two hours found" is the same for the two cheapest hours, where the battery buys. The naive forecast misses by more on average than LightGBM, and finds fewer of the cheapest hours, but it finds more of the dearest, where the battery sells, and so earns more.

A capture rate as high as LEAR's 92.4% can be a sign that real prices leaked into the forecast. I found no sign of that: the newest prices any model sees are the previous day's, every load and weather forecast it uses was published before the bid deadline, and a test checks that changing the delivery day's real prices leaves LEAR's forecast unchanged.

### LEAR forecasts best, and every model struggles in the evening

![Forecast error by hour](docs/images/forecast_errors.png)

| Forecast | Mean absolute error, $/MWh | Error relative to the naive forecast |
|---|---|---|
| LEAR | 7.75 | 0.56 |
| LightGBM | 11.91 | 0.86 |
| Average for the same weekday and hour | 12.09 | 0.87 |
| Naive, the same hour a week earlier | 13.90 | 1.00 |

The *mean absolute error* is the average gap between forecast and real price, whichever way it falls, over all 7,968 hours of the backtest. The last column divides each model's error by the naive forecast's, so a value below 1 beats the naive forecast. Every model misses most in the hour from 19:00, when prices peak: by $23.26 per MWh on average for LEAR and $35.84 for LightGBM.

The four forecasts are:

- **LEAR** (LASSO-estimated autoregressive model, one that predicts prices from their own past), adapted from the open benchmark of [Lago, Marcjasz, De Schutter and Weron (2021)](https://doi.org/10.1016/j.apenergy.2021.116983): 24 linear regressions, one per hour of the day, each seeing the whole price curve of the previous three days and of a week before, the day's load and temperature forecasts, and the day of the week. The LASSO method keeps only the inputs that help. Prices pass through a transformation that stops spikes from dominating the fit. It leaves out two parts of the published design, the load and temperature forecasts for earlier days and an average over several training windows, as [docs/decisions.md](docs/decisions.md) explains.
- **LightGBM**, a widely used machine-learning method that builds many small decision trees, each correcting the errors of the ones before it. It sees the same days' prices, but only at the hour being forecast, with that hour's load and temperature forecasts and calendar facts: the hour, the day of the week, the month and whether it is a public holiday.
- Two simple baselines that any useful model should beat: the price at the same hour a week earlier, and the average price for the same weekday and hour over all earlier days.

Each day's forecast uses only the days before it, and the models are retrained every day, so no forecast learns from the future. I think LEAR does better because it sees every earlier day's whole price curve and tames spikes before fitting, while LightGBM sees each earlier day only at the hour it forecasts. I have not yet tested that by giving LightGBM LEAR's inputs.

### A few days carry much of the profit, and missing one is costly

![Profit concentration](docs/images/profit_concentration.png)

The ten most profitable days, 3% of the 332, carry 17.8% of the ceiling's profit, and the best quarter of days carries about half. So the forecast matters most on the rare days when prices spike. The operator's curve rises just above 100% before the end because it lost money on a few days.

The most valuable day was 20 February 2025. Prices jumped to $803 per MWh in the hour from 06:00 and $813 in the hour from 07:00. LightGBM forecast the peak for the hour from 08:00, at $382, when the real price was $252. The ceiling earned $1,348.59 that day for each MW of battery and the operator $186.49. That one day accounts for 15% of the operator's shortfall against the ceiling over all 332 days, and February's capture rate was 39.6%, the lowest of any month. On 9 days the operator lost money; the worst was 31 July 2025, a loss of $63.37 per MW.

### A day in the life of the battery

![The battery's schedule on 17 November 2025](docs/images/dispatch_day.png)

The top panel shows the real price through the day and LightGBM's forecast of it, the middle one the battery's charging (below zero) and discharging (above zero), and the bottom one the energy stored at the end of each hour. 17 November 2025 sits in the middle of the 332 days ranked by the operator's profit, with 165 days earning less and 166 more. LightGBM forecast the evening peak for the hours from 16:00 and 18:00, at $148 and $127 per MWh; the real prices then were $51 and $63, and the real peak, $77.46, came in the hour from 17:00, between them. The battery charged in the cheap mid-morning, discharged in the two hours the forecast picked, and recharged late at night to end the day half full, as every day must. It earned $51.69 per MW, 66% of the ceiling's $77.87.

### Longer batteries earn more per kW, and the cycle limit costs the ceiling more than the operator

| Battery | Cycle limit | Ceiling, $/kW-year | Operator, $/kW-year | Cycles a day, ceiling | Cycles a day, operator |
|---|---|---|---|---|---|
| 1 hour | one a day | 18.20 | 13.34 | 1.00 | 1.00 |
| 1 hour | none | 21.80 | 13.50 | 2.00 | 2.66 |
| **2 hours** | **one a day** | **33.72** | **25.26** | **1.00** | **1.00** |
| 2 hours | none | 39.48 | 27.97 | 1.89 | 2.26 |
| 4 hours | one a day | 52.87 | 40.67 | 1.00 | 1.00 |
| 4 hours | none | 57.41 | 42.98 | 1.53 | 1.68 |

Profit here is per kW of power, so a 4-hour battery has twice the storage of a 2-hour one to earn it with; with the one-cycle limit, per kWh of storage the order reverses. A *cycle* is one full charge and discharge. The headline battery is limited to one a day because "most warranties limit the user to one full 100% DOD equivalent cycle per day" ([US Department of Energy, 2022](https://www.energy.gov/sites/default/files/2022-09/2022%20Grid%20Energy%20Storage%20Technology%20Cost%20and%20Performance%20Assessment.pdf)); DOD is depth of discharge, and a 100% DOD cycle empties and refills the battery. Without the limit, the 2-hour battery's ceiling rises by $5.76 per kW-year but the operator's profit by only $2.71: the operator turns less than half of what the extra cycles add into profit, against three quarters overall. Without the limit the operator also cycles more than the ceiling, chasing price swings the forecast expected, many of which did not come.

### The prices

![ERCOT day-ahead prices](docs/images/prices.png)

The chart's scale is even up to $100 and squeezed above it, so that ordinary days and spikes both show. Over the 700 Texas days from 1 January 2024 to 30 November 2025, the day-ahead hub average price averaged $30.68 per MWh and its typical hour, the median, was $23.96. It peaked at $2,221.48. The real-time price, which ERCOT sets through the day to balance supply and demand and settles in 15-minute intervals, peaked at $4,964.84. Prices were negative in 0.23% of day-ahead hours and 2.48% of real-time intervals. The price tables have no missing hours.

## How it works

```mermaid
flowchart TD
    cfg[/config/]

    subgraph pipeline ["batch pipeline, run by make refresh"]
        direction TB
        src([gridstatus.io API]) -->|download| ingest[ingest]
        ingest --> raw[(raw files)]
        raw -->|"clean, keep forecasts known by 10:00"| build[validate and build]
        build --> proc[(processed tables)]
        proc -->|"one row per hour, with past prices and forecasts"| feat[features]
        feat --> matrix[(model matrix)]
        matrix -->|"walk forward, retrained daily"| fc["forecast, four models"]
        fc --> fcres[(forecasts and errors)]
        proc -->|real prices| bt["backtest, ceiling and operator"]
        fcres -->|forecast prices| bt
        bt --> btres[(backtest results)]
    end

    opt[["optimiser"]]

    subgraph serving ["read-only services"]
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

Each stage writes the tables the next one reads, and every setting lives in the YAML files in `config/`.

1. **Collecting the data.** The pipeline downloads ERCOT's day-ahead and real-time hub prices, its system load forecast and its temperature forecasts for eight weather zones from the gridstatus.io API, a web service for market data. For the two forecasts it asks for the version that stood at 10:00 on the day before delivery, the bid deadline. It works in Texas days, midnight to midnight local time, and saves each day's raw file once, so a later run repeats the same history.
2. **Cleaning it.** It converts every timestamp to UTC (universal time), keeps one row per hour or interval, gives each column a fixed type, records each price table's range and any price above the offer cap (the highest price a seller may offer) in a data-quality report, and keeps negative prices, which are real. For each forecast hour it keeps the latest version published by the deadline, with its publish time, and it refuses to write a table that does not cover the whole data window.
3. **Building the model inputs.** One row per delivery hour: the prices one, two, three and seven days earlier, calendar facts, the load forecast and the average of the eight zones' temperature forecasts for that hour. A check compares every forecast's publish time with the deadline for its delivery day and stops the build if any came later. The configuration refuses a price from the delivery day itself. Days with a clock change, 23 or 25 hours long, are left out.
4. **Forecasting tomorrow's prices.** It walks forward through the backtest one day at a time, training each model on all earlier days and forecasting the next day's 24 prices, then scores the forecasts.
5. **Scheduling the battery.** For a day of prices, an exact optimiser finds the charge and discharge plan that earns the most. It is written as a mixed-integer linear programme, a standard form of optimisation problem, and solved with the open-source CBC solver, so the answer is the best possible plan for those prices, not a rule of thumb. The battery cannot charge and discharge in the same hour, starts and ends every day half full, and is limited to one cycle a day.
6. **Running the backtest.** For every day, it solves the plan twice: on the real prices for the ceiling, and on the forecast for the operator, whose plan is then paid the real prices. It also reruns the operator with each forecast model, and the battery with other durations and without the cycle limit.
7. **Serving the results.** A small read-only web service (API) and the dashboard show the finished tables, so they cannot drift from the results, and both credit Grid Status. The dashboard reruns the optimiser only to draw a chosen day's schedule, the same plan the backtest scored.

## How to read these numbers

I keep four kinds of statement apart:

| Kind | Examples here | Where it comes from |
|---|---|---|
| Market facts | the 10:00 bid deadline, the hub average, the offer caps | ERCOT's documents, linked in the sources table |
| Research findings | most warranties allow one full cycle a day; NREL's cost projections assume batteries return 85% of the energy they take in; ERCOT's batteries held 1.83 hours of storage on average at the end of 2025 | published reports, linked in the sources table |
| Assumptions | the ones listed below | my choices, stated here and in `config/` |
| Results | every forecast error, profit and capture rate | the run described above |

A rerun at the standard settings reproduces every results table exactly. On some days a forecast puts two or more hours at exactly the same price, so two schedules tie on the forecast but are paid differently at the real prices. The CBC solver's choice decides, so another solver could change some results slightly.

**Assumptions.**

- The battery has 1 MW of power and two hours of storage, close to the 1.83-hour average of ERCOT's batteries at the end of 2025 ([Potomac Economics](https://potomaceconomics.com/wp-content/uploads/2026/06/2025-State-of-the-Market-Report-for-ERCOT.pdf)), and returns 85% of the energy it takes in, NREL's figure ([Cole and Karmakar, 2023](https://docs.nlr.gov/docs/fy23osti/85332.pdf)), split evenly between charging and discharging. Results are per kW, so they scale to any size.
- It starts and ends every day half full, so no day can borrow energy from another.
- It sends a fixed hourly schedule, always accepted in full. Real bidders can also send offers that depend on the price, which can soften the cost of a wrong forecast.
- It is a price taker: its trades do not move prices, which is fair for one small battery.
- It trades only in the day-ahead market, at the hub average. A real battery is paid the price at its own connection to the grid, its node, which can differ widely from the hub average when lines are congested, and it also earns from real-time prices and from ancillary services, the reserves ERCOT buys to keep the grid stable. So these figures are not a battery's full revenue.
- Battery wear is handled by the one-cycle limit, not by a cost per MWh, and the slow loss of capacity over a battery's life is left out.
- US federal holidays stand in for ERCOT's holiday calendar in the model inputs.
- The study ends on 30 November 2025. ERCOT changed its market on 5 December 2025, when it began buying reserves in real time alongside energy and modelling batteries as single devices ([ERCOT](https://www.ercot.com/news/release/12052025-ercot-goes-live)). Every day studied falls under one set of rules, with an offer cap of $5,000 per MWh ([ERCOT Board, 2022](https://www.ercot.com/files/docs/2022/02/28/4.2%20High%20System-Wide%20Offer%20Cap%20%28HCAP%29%20Parameter%20Change.pdf)), and the code refuses to mix periods with different caps.

Ideas I have not done yet, such as the new market, fairer model selection and other revenue streams, are in [docs/future_work.md](docs/future_work.md).

## Running it yourself

### Setup

You need Python 3.12 to 3.14. A Mac ships an older `python3`, so install a newer one first, for example with `brew install python@3.13` or `uv python install 3.13`. On a Mac, LightGBM also needs the OpenMP runtime: `brew install libomp`.

```
make setup                    # or choose the interpreter: make setup PYTHON=python3.13
```

This creates a local environment in `.venv` and installs the pinned dependencies; it stops with a message if your `python3` is outside 3.12 to 3.14. `make help` lists every command.

### Seeing the results without a download

The processed price tables and every results table from the run above are in the repository, so the dashboard, the API and the charts work straight away, with no key and no network.

```
make dashboard    # the dashboard at http://localhost:8501
make serve        # the API at http://localhost:8000
make charts       # redraw the charts in docs/images from the committed tables
```

The API answers a health check and returns the latest prices for a hub, the latest forecast against the real prices, and the backtest summary. Times are in UTC, missing numbers come back as null, and a table the pipeline has not built yet returns "not found".

### Rebuilding everything

Downloading the data needs a [gridstatus.io](https://www.gridstatus.io) API key: copy `.env.example` to `.env` and add your key. The load and temperature forecast tables are not in the repository, so rebuilding the model inputs needs the download.

```
make ingest       # download the raw data for the window in config/data.yaml
make build        # clean it into tables
make features     # build the model inputs
make forecast     # train the models and forecast every backtest day
make backtest     # run the battery backtest
```

`make refresh` runs all five in order; it does not redraw the charts, so run `make charts` after it. `make ingest` downloads only the days missing on disk, so a second run downloads nothing; pass `ARGS` to narrow it, for example `make ingest ARGS="--source ercot_spp_da --start 2025-01-01 --end 2025-01-31"`. The whole window is about 117,600 rows and 5 requests, well inside the free gridstatus.io plan. A full backtest takes about half an hour, most of it in the optimiser.

### Tests

```
make test              # the whole suite
make test-forecast     # one stage on its own
make lint
```

Every stage has its own test group. The tests use small synthetic tables, so they need no key and no network. GitHub Actions runs the lint and the full suite on Python 3.12 and 3.14 for every pull request and every change to `main`.

## Sources

| What | Source | Used for |
|---|---|---|
| ERCOT day-ahead hourly and real-time 15-minute settlement point prices | [Grid Status](https://www.gridstatus.io), datasets `ercot_spp_day_ahead_hourly` and `ercot_spp_real_time_15_min` | The price tables in `data/processed/` and every result |
| ERCOT seven-day load forecast by forecast zone (report NP3-560-CD) | Grid Status, dataset `ercot_load_forecast_by_forecast_zone` | Model input; kept local, not in the repository |
| ERCOT temperature forecast by weather zone (report NP4-722-CD) | Grid Status, dataset `ercot_temperature_forecast_by_weather_zone` | Model input; kept local, not in the repository |
| ERCOT's share of Texas electricity use | [ERCOT, About ERCOT](https://www.ercot.com/about/) | Background |
| Bids due by 10:00 the day before delivery, prices posted by 13:30 | [ERCOT, Day-Ahead Market Operations (2026)](https://www.ercot.com/files/docs/2025/08/22/2026_08-Day-Ahead-Market-Operations.pdf) | The bid deadline every input must meet |
| The hub average and the hubs it is built from | [ERCOT Nodal Protocols, section 3.5](https://www.ercot.com/mktrules/nprotocols/current) | The price the battery trades at |
| $5,000 offer cap from 1 January 2022, down from $9,000 | [ERCOT Board, HCAP parameter change (2022)](https://www.ercot.com/files/docs/2022/02/28/4.2%20High%20System-Wide%20Offer%20Cap%20%28HCAP%29%20Parameter%20Change.pdf) | The offer-cap periods in `config/market.yaml` |
| Day-ahead cap of $5,000 and real-time cap of $2,000 from 5 December 2025 | [ERCOT, Day-Ahead Market Operations (2025)](https://www.ercot.com/files/docs/2025/08/22/2025_10-Day-Ahead-Market-Operations.pdf) | The offer-cap periods in `config/market.yaml` |
| The market change of 5 December 2025 | [ERCOT news release](https://www.ercot.com/news/release/12052025-ercot-goes-live) | The end of the study window |
| The LEAR benchmark | [Lago, Marcjasz, De Schutter and Weron (2021), Applied Energy 293](https://doi.org/10.1016/j.apenergy.2021.116983), and its reference code, [epftoolbox](https://github.com/jeslago/epftoolbox) | The LEAR model |
| 85% round-trip efficiency | [NREL, Cole and Karmakar (2023), Cost Projections for Utility-Scale Battery Storage: 2023 Update](https://docs.nlr.gov/docs/fy23osti/85332.pdf) | The battery |
| One full cycle a day | [US DOE (2022), Grid Energy Storage Technology Cost and Performance Assessment](https://www.energy.gov/sites/default/files/2022-09/2022%20Grid%20Energy%20Storage%20Technology%20Cost%20and%20Performance%20Assessment.pdf) | The cycle limit |
| ERCOT's batteries averaged 1.83 hours of storage at the end of 2025 | [Potomac Economics (2026), 2025 State of the Market Report for the ERCOT Electricity Markets](https://potomaceconomics.com/wp-content/uploads/2026/06/2025-State-of-the-Market-Report-for-ERCOT.pdf) | The battery's duration |
| Terms for ERCOT's data | [ERCOT Terms of Use, section 5](https://www.ercot.com/help/terms) | Licence and credits |
| Terms for Grid Status's data | [Grid Status Terms of Use](https://www.gridstatus.io/legal/terms_of_use.pdf) and [pricing page](https://www.gridstatus.io/pricing) | Licence and credits |

## Licence and credits

The code is released under the [MIT licence](LICENSE).

The data keep their publishers' terms. The hub prices in `data/processed/` come from Grid Status, which serves ERCOT's published settlement point prices, the prices at which ERCOT settles trades, and the results in `data/results/` are derived from them and from Grid Status's load and temperature forecasts: **Data from [Grid Status](https://www.gridstatus.io)**. ERCOT's public market data may be reproduced and redistributed in compilations, charts and analyses under section 5 of [ERCOT's Terms of Use](https://www.ercot.com/help/terms), and I credit ERCOT as its source. The load and temperature forecast tables are not redistributed. [docs/decisions.md](docs/decisions.md) explains the choice of source and its open question: I have not yet asked Grid Status for permission to publish the price tables.
