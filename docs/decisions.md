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
- The late forecast is worth little. In a sensitivity run that swaps it in, breaking the rule on purpose, LightGBM's mean error over 1 January to 29 November 2025 is $11.92 per MWh, against $11.91 with the 10:00 inputs, and LEAR's is $7.76 against $7.73. The two baselines use no forecasts and score the same either way. So the rule matters for honesty more than for the numbers.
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

## The headline battery cycles at most once a day

**Decision.** The headline battery may move at most one full cycle of energy a day: the energy it takes in plus the energy it gives out is at most twice its capacity. It pays no extra wear cost per MWh. The same battery with no limit is a sensitivity.

**Why.** Grid batteries are warranted for about one cycle a day. The US Department of Energy's [2022 Grid Energy Storage Technology Cost and Performance Assessment](https://www.energy.gov/sites/default/files/2022-09/2022%20Grid%20Energy%20Storage%20Technology%20Cost%20and%20Performance%20Assessment.pdf) notes that "most warranties limit the user to one full 100% DOD equivalent cycle per day". NREL's battery cost projections set the maintenance budget that offsets wear for "approximately one cycle per day", and warn it "might not be sufficient" at much higher cycling ([Cole and Karmakar, 2023](https://docs.nlr.gov/docs/fy23osti/85332.pdf)). With no limit, the optimiser runs the 2-hour battery about two cycles a day, wear its warranty and cost assumptions do not cover.

**Alternatives.**
- **No limit**, kept as the sensitivity. It earns more on paper by using the battery up faster.
- **A wear cost per MWh.** This needs a replacement cost and a cycle life. Published cycle lives for lithium iron phosphate cells run from about 2,500 to 6,250 cycles at 80% depth of discharge (DOE 2022), and pack prices move quickly, so any single figure would be a placeholder.
- **A yearly budget of 365 cycles shared across days.** It is closer to how warranties count, but it links the days, which a day-by-day schedule cannot do. The daily limit is slightly stricter, since a real operator could save cycles for the best days.

**Evidence.** With the limit, the 2-hour battery averages one cycle a day. Its ceiling falls from $39.48 to $33.72 per kW-year and the LightGBM operator's profit from $27.97 to $25.26, so the capture rate rises from 70.8% to 74.9%. The limit removes $5.76 of the ceiling's profit but only $2.71 of the operator's: the operator turns less than half of what second cycles add into profit, against three quarters overall.

**Trade-offs.** The limit ignores calendar ageing and the slow loss of capacity over a battery's life.

## LEAR follows the published benchmark

**Decision.** The LEAR model follows the open benchmark of [Lago, Marcjasz, De Schutter and Weron (2021)](https://doi.org/10.1016/j.apenergy.2021.116983): one LASSO regression for each hour of the day, every hour seeing the same 151 inputs, which are:
- all 24 hourly prices one, two, three and seven days earlier;
- the delivery day's 24 hourly load and temperature forecasts;
- seven weekday dummies.

Prices and forecasts pass through the asinh transformation after centring on the median and scaling by the median absolute deviation. Each hour's penalty is chosen by the Akaike information criterion with LARS, then the LASSO is refitted with it, and the model is retrained every day on all earlier days.

**Why.** The study measures LightGBM against LEAR as a published reference, so LEAR has to be the published design. Two things make it strong: every hour's model sees the whole price curve of the earlier days, and the asinh transformation stops a price spike from dominating a linear fit.

**Alternatives.** A per-hour LASSO that sees only the same hour of earlier days, with prices standardised in the usual way, is simpler but lacks both of those strengths.

**Departures from the benchmark.**
- It feeds in only the delivery day's forecasts; the benchmark also uses the forecasts of the day before and the week before.
- It trains on one expanding window. The benchmark averages four models trained on 56, 84, 1,092 and 1,456 days, which this data is too short for.
- It runs on scikit-learn 1.9. The benchmark's reference code ran on an older version whose LARS normalised inputs by default; newer versions estimate the noise variance by least squares, which is why each fit needs more training days than inputs. The same calls can choose a different penalty.

**Evidence.** Over the backtest, LEAR's mean error is $7.75 per MWh, 0.56 of the naive baseline's, against $11.91 for LightGBM and $12.09 for the weekday-and-hour average. Driving the headline battery, LEAR's forecast captures 92.4% of the perfect-foresight profit, against 74.9% for LightGBM's.

**Trade-offs.** It needs more than 152 days of training for each fit. On 29% of the hourly fits, the LASSO refit reaches the reference code's limit of 2,500 iterations before it has fully settled, because the hourly inputs are highly correlated; I keep the reference limit.

## The operator keeps LightGBM rather than the backtest's best model

**Decision.** The headline operator schedules the battery from LightGBM's forecast, the model the project set out to test. A separate table shows what the same battery earns when each forecast drives it.

**Why.** Choosing the headline model because it did best in the backtest would choose on the test period itself and flatter the result. A fair choice needs a validation period before the backtest, and the data window is too short to give one alongside a year of training.

**Evidence.** With the same battery, limited to one cycle a day, each forecast gives:

| Forecast | $/kW-year | Capture | Dearest two hours found | Cheapest two hours found |
|---|---|---|---|---|
| LEAR | 31.17 | 92.4% | 78.0% | 59.3% |
| Naive, the same hour a week earlier | 27.15 | 80.5% | 66.1% | 46.2% |
| LightGBM, the headline | 25.26 | 74.9% | 62.5% | 52.4% |
| Average for the same weekday and hour | 23.77 | 70.5% | 58.1% | 39.8% |

The ranking differs from the forecast errors: the naive forecast has the largest mean error but earns more than LightGBM. A battery's profit depends on which hours it buys and sells in, not on the size of the average miss, so the backtest also scores each forecast on finding them. "Dearest two hours found" is the share of each day's two highest real prices that the forecast also ranked among its two highest, two being the battery's duration in hours; "cheapest" is the same for the two lowest. The naive forecast finds fewer of the cheapest hours than LightGBM but more of the dearest, where the battery sells. LEAR finds the most of both.

A capture rate as high as LEAR's can be a sign that real prices leaked into the forecast. I found no sign of that. The feature build refuses any load or weather forecast published after the bid deadline. The newest prices any model sees are those for the day before delivery, which ERCOT posts by 13:30 two days before delivery; the configuration refuses a price lag shorter than one day. And a test checks that changing the delivery day's real prices leaves LEAR's forecast unchanged.

**Trade-offs.** The headline understates what a better forecast earns, by a wide margin. The table makes the difference visible, and the README says so beside the headline.

## Capture is the ratio of total profits

**Decision.** The capture rate for a month, a year or the whole backtest is the operator's total profit over the ceiling's total profit. Each day's own ratio stays in the daily table.

**Why.** A day should count in proportion to what it could earn. An average of daily ratios weighs a quiet day, where the ceiling earns a few dollars and the ratio swings widely, as much as a volatile day that carries much of the year's profit.

**Evidence.** Over the backtest, the operator's total is 74.9% of the ceiling's; the average of the daily ratios is 72.3%.

## Prices committed from gridstatus.io, forecasts kept local

**Decision.** The hub prices come from gridstatus.io, which serves ERCOT's published settlement point prices. The processed price tables and everything derived from them are committed, credited "Data from Grid Status" with a link in the README, the dashboard and the API, and the README says plainly where the prices came from. The load and weather forecast tables stay on the machine that downloads them.

**Why.** The dashboard and the API need the price tables and results in the repository. ERCOT's terms let anyone reproduce and redistribute its raw public data in compilations, charts and analyses ([ERCOT Terms of Use, section 5](https://www.ercot.com/help/terms)). Grid Status's terms allow publishing derived work with credit, but ask to be contacted before their data is republished ([Grid Status pricing page](https://www.gridstatus.io/pricing), [Terms of Use](https://www.gridstatus.io/legal/terms_of_use.pdf)).

**Alternatives.**
- **ERCOT's yearly price archives** (reports NP4-180-ER and NP6-785-ER), which ERCOT's terms clearly allow anyone to redistribute. ERCOT's website refuses the machine I work on (403 Forbidden on every page), so I could not download them.
- **Commit nothing.** The live dashboard would then have nothing to show.

**Trade-offs and open risk.** The committed price tables are close to a copy of gridstatus.io's data for one hub. I have not asked Grid Status for permission. If they object, the price tables come out of the repository and the dashboard needs another source, such as ERCOT's archives downloaded from a network ERCOT allows. Anyone rebuilding the forecasts needs their own gridstatus.io key, because the forecast tables are not in the repository.
