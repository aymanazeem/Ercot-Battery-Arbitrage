# Design decisions

This file records the main choices behind the study: what I decided, what I considered instead, the evidence, and what is still uncertain.

## Forecast inputs as they stood at the bid deadline

**Decision.** The model's two forecast inputs, ERCOT's system load forecast and its weather zone temperature forecast, are the versions that stood at 10:00 Central time on the day before delivery, the day-ahead bid deadline. The download asks gridstatus.io for exactly that version (`publish_time=latest_before:-1 day@10:00:00` on the market's clock), and the pipeline checks it twice:
- the build keeps, for each delivery hour, only the latest version published by that hour's deadline;
- the feature build stops with an error if any forecast value was published after its deadline or carries no publish time.

**Why.** ERCOT's day-ahead market takes bids and offers until 10:00 on the day before delivery and posts its prices by 13:30 ([ERCOT, Day-Ahead Market Operations](https://www.ercot.com/files/docs/2025/08/22/2026_08-Day-Ahead-Market-Operations.pdf)). Anything published later was not known to a bidder, so the study must not use it.

**Alternatives.**
- **ERCOT's 14:30 load forecast**, gridstatus.io's `ercot_load_forecast_dam`, described as "the load forecast for each interval based on 14:30 CT forecast from the previous day". It comes out four and a half hours after the deadline, and after the day-ahead prices are public.
- **Every hourly version, filtered locally.** ERCOT republishes its seven-day load forecast every hour, so each delivery hour appears in roughly 145 to 170 versions. For 700 days that is millions of rows, several times the free gridstatus.io plan of 500,000 rows a month.
- **The latest temperature file before the delivery day starts.** ERCOT publishes one file a day at 5am, so on its current schedule this picks the same file, but it would let a later file in if the schedule changed.
- **A check on column names alone.** A forecast carries its delivery hour as its timestamp, so its name says nothing about when it was known; only its publish time does. The feature build also keeps a name check, which stops a realised series such as actual load reaching the models.

**Evidence.**
- The data quality report shows every load forecast was published half an hour before the deadline (ERCOT's 09:30 posting) and every temperature file four to five hours before it (the 5am file).
- The 14:30 forecast differs from the 09:30 one by 570 MW an hour on average, and by up to 8,262 MW.
- The late forecast is worth little. In a sensitivity run that swaps it in, breaking the rule on purpose, LightGBM's mean error over 1 January to 29 November 2025 is $11.92 per MWh, against $11.91 with the 10:00 inputs, and LEAR's is $12.46 against $12.30. The two baselines use no forecasts and score the same either way. So the rule matters for honesty more than for the numbers.
- Tests cover a forecast published exactly at the deadline (kept), half an hour after it (refused), one with no publish time (refused), and deadlines either side of the clock changes.

**Trade-offs.**
- The download relies on gridstatus.io's publish time filter, so the local checks are there to catch it if that filter ever behaves differently.
- 10:00 is the deadline in ERCOT's rules, but a real bidder needs time to prepare, so a real forecast would use slightly older inputs. Half an hour is a small difference against a day-ahead horizon.

## Market days, not UTC days

**Decision.** The download, the raw partitions and the processed tables all follow ERCOT's local days, midnight to midnight in Texas, so a day runs from 06:00 to 06:00 UTC in winter and from 05:00 to 05:00 UTC in summer.

**Why.** The forecast and the battery schedule both work on Texas days. A download on UTC days would bring in six hours of 31 December 2023 (UTC midnight on 1 January is 18:00 the evening before in Texas) and cut the last six hours of 30 November 2025, which would then drop out of the backtest.

**Evidence.** The tables run from local midnight on 1 January 2024 to the last hour of 30 November 2025, and 30 November is in the backtest. Tests cover the day bounds in winter, in summer and on both clock change days, and a late evening hour that falls on the next UTC day.

## The configured windows drive the run

**Decision.** The data window and the backtest window in `config/data.yaml` decide what every stage does.
- `make ingest` and `make refresh` download the data window, 1 January 2024 to 30 November 2025.
- The build keeps only the data window, and refuses to write any table that does not cover all of it, so a partial download can never replace a complete table.
- The forecast is scored, and the backtest run, on exactly the backtest window, 1 January to 30 November 2025. Each day's forecast is trained on every earlier day.
- The first backtest day must have at least 350 days of history (`min_train_days`), about a year, so every season is in its training data.
- Only days with exactly 24 hourly prices become rows of the model's table, so the 23 and 25 hour clock change days stay out of training and out of the backtest, while their prices still feed later days' lags.

**Why.** Each stage reads the same two windows, so the backtest starts on the configured day rather than whenever enough history happens to exist, and a download over a different span cannot quietly replace the committed tables.

**Alternatives.** Requiring 365 days of training would mean starting the data a week before the study window, because 1 January 2025 has 357 days of history before it: 2024 less its first week, which the seven-day price lag needs, and its two clock change days.

**Trade-offs.** The first forecasts train on slightly less than a full year, so the first week of January is the one stretch of the calendar they have not seen.

## Prices committed from gridstatus.io, forecasts kept local

**Decision.** The hub prices come from gridstatus.io, which serves ERCOT's published settlement point prices. The processed price tables and everything derived from them are committed, credited "Data from Grid Status" with a link in the README, the dashboard and the API, and the README says plainly where the prices came from. The load and weather forecast tables stay on the machine that downloads them.

**Why.** The dashboard and the API need the price tables and results in the repository. ERCOT's terms let anyone reproduce and redistribute its raw public data in compilations, charts and analyses ([ERCOT Terms of Use, section 5](https://www.ercot.com/help/terms)). Grid Status's terms allow publishing derived work with credit, but ask to be contacted before their data is republished ([Grid Status pricing page](https://www.gridstatus.io/pricing), [Terms of Use](https://www.gridstatus.io/legal/terms_of_use.pdf)).

**Alternatives.**
- **ERCOT's yearly price archives** (reports NP4-180-ER and NP6-785-ER), which ERCOT's terms clearly allow anyone to redistribute. ERCOT's website refuses the machine I work on (403 Forbidden on every page), so I could not download them.
- **Commit nothing.** The live dashboard would then have nothing to show.

**Trade-offs and open risk.** The committed price tables are close to a copy of gridstatus.io's data for one hub. I have not asked Grid Status for permission. If they object, the price tables come out of the repository and the dashboard needs another source, such as ERCOT's archives downloaded from a network ERCOT allows. Anyone rebuilding the forecasts needs their own gridstatus.io key, because the forecast tables are not in the repository.
