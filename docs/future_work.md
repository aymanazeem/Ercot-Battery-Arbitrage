# Future work

Ideas I have not done yet, grouped by theme.

## The new market

ERCOT changed its market on 5 December 2025 with real-time co-optimisation plus batteries (RTC+B): ancillary services are now bought in real time alongside energy, and batteries are modelled as single devices with a state of charge ([ERCOT](https://www.ercot.com/news/release/12052025-ercot-goes-live)). The study stops on 30 November 2025 so that every day sits under one set of market rules. Once a full year of the new market has passed, the same pipeline can be rerun on it, with its own year of training data.

## Choosing the forecast fairly

The headline operator uses LightGBM because that is the model the project set out to test. LEAR, and even the naive forecast, would earn more. A fair way to pick the operator's forecast is to compare the models on a validation year before the backtest, which needs data from 2023.

## Better forecasts

- Give LightGBM what makes LEAR strong: every earlier day's whole price curve, and a target that tames spikes (an absolute error objective or the asinh transform). Tune it on the validation year, not the backtest.
- Bring LEAR closer to the benchmark: add the forecasts of the day before and the week before, and average models trained on several window lengths once the data is long enough.
- Tune the models on what matters for a battery, such as finding the day's dearest and cheapest hours, which the backtest already reports, rather than on the mean error alone.
- Forecast spike days directly, for example with a separate model for the chance of a spike, since a handful of days carry much of the profit and the forecasts miss them worst.

## A more realistic battery

- Share a yearly budget of 365 cycles across days instead of a limit of one each day, so the battery can cycle twice on the best days. This needs an optimiser that looks across days.
- Model the slow loss of capacity over a battery's life, and calendar ageing.
- Use the price at the battery's own connection to the grid, its node, instead of the hub average, so local congestion shows up.

## More markets

Real batteries in ERCOT also earn from ancillary services and from real-time prices. Adding them would turn the arbitrage-only number into something closer to a battery's full revenue.

## Data and code

- Take the hub prices from ERCOT's own yearly archives (reports NP4-180-ER and NP6-785-ER) from a network ERCOT allows, or ask Grid Status for permission to publish the price tables.
- Break exact ties in a forecast deterministically in the optimiser, for example by preferring earlier hours, so that results do not depend on which of two equally good schedules the solver picks.
- Move to PuLP's newer model API (`prob.add_variable` and `COIN_CMD`) before PuLP 4 removes the old one. The old calls raise tens of thousands of deprecation warnings in the test run.
