# Strategy: volatility targeting (#19)

Does a better volatility forecast change what you would actually do, after costs? This
note covers the infrastructure and the baseline forecasts only. No signal forecast has
been run through it.

    uv run python experiments/run_strategy.py --forecast results/baselines.csv --horizon 21
    uv run python experiments/run_strategy.py --forecast results/forecasts/<name>_h<h>.csv

Code:

- `macro/strategy/vol_target.py`: rule, timing, simulation
- `macro/strategy/costs.py`
- `macro/strategy/forecasts.py`: reads forecast files
- `macro/strategy/metrics.py`

Tests: `tests/test_strategy.py`, `tests/test_run_strategy.py`. Results:
`results/strategy.csv`, one block of rows per forecast file and horizon, replaced on rerun.

## Fixed strategy assumptions

Fixed before any strategy result and not tuned. #19 specifies the cap, the monthly
rebalance, DTB3 cash and the cost levels; the rest were set here.

| Assumption | Value |
|---|---|
| Target volatility | **10%** a year (not specified in #19) |
| SPY weight | 10% / sqrt(forecast annualized variance at the decision date) |
| Maximum exposure | **1.5x** SPY |
| Rebalance | **monthly**, at month-end decision dates; positions drift in between |
| Execution | **one session after the forecast date**, at that session's close |
| SPY returns | **total return from Yahoo's SPY adjusted close** (`SPY_TR`) |
| Cash and borrowing | **lagged DTB3**: each session accrues the rate usable at the previous session's close (FRED's one-session posting lag already applied). Discount basis converted to a money-market yield d / (1 - 91d/360), accrued actual/360 |
| Borrowing spread | **0**: weight above 1.0 borrows at the same T-bill rate. **Optimistic**; real leverage costs more |
| Costs | **bps x \|target weight - drifted weight\|** of portfolio value at each rebalance; 5 bps default, 0/5/10 bps reported |
| Initial trade | **charged costs** (buy-and-hold pays them once); excluded from the turnover statistic |
| Buy-and-hold | weight 1.0 every month on the same dates; never trades after the purchase |

## Forecast horizon vs rebalance frequency

These are separate. The strategy always decides and rebalances monthly. At each
month-end it uses whichever annualized variance forecast the file holds.

Any horizon the repo writes is accepted: `run_signal.py` files `<name>_h<h>.csv` (5, 21
and 63 by default; 126 and 252 for #14's claims and ANFCI runs) and
`results/baselines.csv` with `--horizon <h>`. A file is accepted when all three hold:

- **Structure.** A `decision_date` column with unique dates, at least one `*_variance`
  column, numeric values, a positive integer horizon, no `_holdout` name and no date
  after 2017-12-31.
- **Benchmark horizon.** When benchmarks are requested (the default), the baselines file
  must have GARCH and VIX forecasts at the **same horizon**. `results/baselines.csv` has
  5, 21 and 63, so an h = 126 or 252 file stops with an error unless run with
  `--benchmarks none`. No other horizon is substituted.
- **Holding period.** Each decision date's one-month holding period must end within the
  development period. Trailing month-ends that cannot are dropped and reported (h = 5:
  2017-11-30, which would be held to 2018-01-02).

The 21-session forecast matches a monthly holding period best. Other horizons are the
caller's choice, recorded in the output (`horizon` column).

## Timing (no lookahead)

| Step | When |
|---|---|
| Forecast row *t* | uses data through the close of *t* (VIX close at 16:15 ET) |
| Weight decided | after the close of *t* |
| Trade executed | at the close of the next session, *t*+1 |
| New position earns | returns from the close of *t*+1 to the next month-end's *t*'+1 close |
| Session *t*+1's own return | still earned by the previous position |

- **Same-close trading.** Trading at *t*'s close would use the close the forecast is
  built from, so `holding_schedule` rejects lag 0.
- **Target column.** Only `*_variance` columns are read; the realized `target` never
  enters the strategy (tested).
- **End of sample.** A month-end whose holding period would run past 2017 is dropped and
  reported, never held into the holdout. The h = 5 grid's last month-end, 2017-11-30,
  would be held to 2018-01-02, so it is dropped.

## Aligned samples

Signals start on different dates (2003 for noise and funding, 2009 for the TRACE signals
and #16). An early-starting strategy compared with a later-starting one measures the
sample, not the forecast. Each run therefore puts every strategy on **one set of decision
dates**:

1. **Signal file columns.** All of the file's forecast columns (`baseline`, `model`,
   `baseline+<refs>`) are restricted to the month-ends where every one of them exists.
   Leading or trailing dates covered by only some columns are dropped; an inner gap is
   an error.
2. **Trailing dates.** Any trailing month-end that cannot be held within 2017 is dropped.
3. **Benchmarks.** GARCH and VIX are read from `results/baselines.csv` at the **same
   horizon** as the file (`--benchmarks` chooses another file; `none` skips them) and
   cut to exactly those dates. A benchmark missing on any of them is an error, never a
   shorter sample.
4. **Buy-and-hold.** Runs on the same dates.

Every output row carries the sample: `first_decision`, `last_decision`, `rebalances`
(decision dates, including the initial purchase), `start` (first execution) and `end`
(end of the last holding period), plus `dropped_trailing`. The run raises if the rows
disagree on any of them. The printout states the sample and, when the file has a
`baseline` column, each strategy's difference from `vol_target:baseline` on those months.
That difference, the same rule on the baseline forecast vs the signal forecast over the
same months, is the signal's strategy effect.

## Metrics

Months are holding periods: execution close to the next execution close, net of the cost
of the trade that opened the period.

| Metric | Definition |
|---|---|
| ann_return | compound annual growth of the NAV |
| ann_vol | std of monthly returns × √12 |
| sharpe | mean / std of monthly returns in excess of the period's cash return, × √12 |
| max_drawdown | daily NAV |
| worst_month | lowest monthly return |
| turnover | one-way \|Δweight\| per year after the initial purchase |
| avg_weight, share_capped | average target weight; share of months at the 1.5x cap |

## Baseline results (development period, h = 21)

214 rebalances: decisions 2000-01-31 to 2017-10-31, held 2000-02-01 to 2017-12-01, at
the default 5 bps:

| Strategy | Ann. return | Ann. vol | Sharpe | Max drawdown | Worst month | Turnover/yr | Avg weight | Capped |
|---|---|---|---|---|---|---|---|---|
| Vol target, GARCH | 5.22% | 8.3% | 0.46 | -28.2% | -6.8% (Aug 2015) | 1.37 | 0.69 | 0% |
| Vol target, VIX | 4.23% | 6.9% | 0.40 | -22.2% | -7.1% (Aug 2015) | 0.90 | 0.57 | 0% |
| Vol target, HAR | 5.16% | 8.5% | 0.44 | -28.9% | -6.4% (Aug 2015) | 1.87 | 0.70 | 0% |
| Vol target, trailing RV | 6.19% | 9.2% | 0.52 | -28.6% | -7.4% (Aug 2015) | 2.64 | 0.79 | 5.6% |
| Buy-and-hold SPY | 5.54% | 16.1% | 0.32 | -55.2% | -16.3% (Oct 2008) | 0 | 1.00 | — |

Cost sensitivity: from 0 to 10 bps the Sharpe ratio falls by 0.017 (GARCH), 0.013 (VIX),
0.022 (HAR) and 0.029 (RV). It scales with turnover. Every row is in
`results/strategy.csv`.

Reading:

- Vol targeting roughly halves volatility and maximum drawdown against buy-and-hold, at
  a higher Sharpe ratio.
- Realized volatility (6.9–9.2%) is below the 10% target because the forecasts run above
  realized variance on average. VIX runs highest (the variance risk premium), so it has
  the lowest exposure.
- Every vol-targeted version's worst month is August 2015: forecasts were low going in.
- These rows cover 2000–2017. A signal run reports GARCH, VIX and buy-and-hold again, cut
  to that signal's months; compare against those, not against this table.

## Vol-selling proxy: deferred to a follow-up issue

`macro/strategy/vrp_proxy.py` is not implemented. #19 asks for "VIX² minus realized
variance scaled by forecast", labelled as a proxy, but does not specify:

- **Realized-variance window.** The next 21 sessions after the trade (the payoff of
  selling variance at VIX²)? A trailing window? Which sessions relative to execution?
- **Scaling convention.** "Scaled by forecast": divided by the forecast variance or
  forecast vol, or sized as target vol / forecast vol like the main strategy? In variance
  or vol units?
- **Capital base and return construction.** A variance-swap payoff is not a return. Its
  notional, margin or capital base, the treatment of losses beyond that capital, and
  costs must be fixed before it can sit next to the vol-targeting results.

These are project-level methodological decisions, not implementation details. Rather
than invent a method here, the proxy is deferred to a follow-up issue that settles these
three points first.

## Other open items

- **Holdout.** `run_strategy.py` has no holdout mode; #20 will need one (`load` only
  reads the development period).
- **Borrowing spread.** Zero is optimistic; a positive spread would lower the levered
  months' returns. Only the RV forecast reaches the cap in the baselines (5.6% of months).
