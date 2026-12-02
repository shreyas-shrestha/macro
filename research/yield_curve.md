# Signal: rates and yield curve

Issue #12 · Owner: Michael Zuo · Status: **not advancing**

## Result in one line

Adding yield-curve features to the RV + VIX baseline made S&P 500 volatility forecasts
worse at 5, 21 and 63 sessions, so the signal does not meet its threshold.

| Horizon (sessions) | Forecasts | QLIKE, baseline | QLIKE, with yield curve | QLIKE reduction | Clark–West p |
|---|---|---|---|---|---|
| 5 | 179 | 0.2461 | 0.2523 | −2.5% | 0.48 |
| 21 | 178 | 0.2581 | 0.2739 | −6.1% | 0.28 |
| 63 | 177 | 0.3231 | 0.3393 | −5.0% | 0.31 |

QLIKE is a forecast error, so lower is better and a negative reduction means the signal
made things worse. Forecasts are monthly, January 2003 through late 2017, from the shared
harness (`experiments/run_signal.py`, #10). Rows are in `results/scorecard.csv`.

## Question

Does the shape of the Treasury yield curve say anything about future S&P 500 volatility
that the VIX and recent realized volatility do not already say?

The idea: a flat or fast-moving curve reflects a changing growth or policy outlook, and
turbulence in rates can spill into equities. The competing view is that equity option
prices react to the same news on the same day, so the VIX already contains it.

## Features (`macro/features/yield_curve.py`)

| Column | Definition | What it measures |
|---|---|---|
| `t10y2y_level` | 10-year minus 2-year Treasury yield | Slope of the curve today |
| `t10y2y_change_20` | Slope minus its value 20 sessions earlier | How fast the curve is moving |
| `t10y2y_z_252` | Slope standardized by the previous 252 sessions (excludes *t*) | How unusual today's slope is |
| `dgs10_vol_20` | Standard deviation of daily 10-year yield changes, 20 sessions | How jumpy rates have been |

Inputs are T10Y2Y and DGS10 from FRED, read with `macro.data.series.load` (one-session
lag, carry of at most three sessions). Windows match the credit and MOVE signals.

T10Y3M is listed on the issue but not used. It tracks T10Y2Y closely, and with the
3-month rate near zero from late 2008 to late 2015 it was mostly the 10-year yield.

Candidates considered and dropped: an inversion flag (only two inversions in 2000–2017),
the short-rate level (near zero for about seven years), and the signed change in the
10-year yield (falling yields in 2008 and rising yields in 2013 both came with equity
volatility, so one coefficient cannot fit both).

## Pre-registered threshold

Posted on #12 on 17 November, before any run: advancing if the augmented model improves
QLIKE by at least 2% over the RV + VIX benchmark at one or more horizons, with
Clark–West p < 0.05. Any effect was expected at h = 63, not h = 5.

No horizon meets either condition: every reduction is negative and every p-value is
above 0.25. The config (`configs/yield_curve.yaml`) takes one threshold horizon and names
h = 63; the other two rows were checked against the same bar by hand.

## How it was tested

The shared harness, unchanged:

- **Baseline.** Ridge regression of log realized variance over the next *h* sessions on
  log trailing 21-session realized variance and log VIX squared.
- **Model.** The same plus the four features.
- **Walk-forward.** Both refit once a year on all data up to that point and forecast the
  following year's month-end dates. No forecast uses later data.
- **Same rows.** Both train on identical rows, so the only difference is the four columns.
- **Scores.** QLIKE on the variance forecasts and a one-sided Clark–West test on the
  log-variance forecasts, with Newey–West standard errors.

The baseline QLIKE values match the harness's own noise check row for row, which confirms
the run used the same baseline as every other signal.

## Reading the result

**The signal hurt at every horizon.** The model was worse than the baseline in 9 of 15
years at h = 5, 8 of 15 at h = 21 and 9 of 15 at h = 63. It is not a case of a good
signal spoiled by one bad stretch.

**Most of the damage is 2008.** That year alone accounts for 89%, 86% and 75% of the
total QLIKE gap at h = 5, 21 and 63. Leaving 2008 out, the reductions would be −0.3%,
−1.1% and −1.9%: close to zero, still negative. This is arithmetic on the yearly table,
done after seeing the results, so it describes the result and does not change the label.

| | h = 5 | h = 21 | h = 63 |
|---|---|---|---|
| 2008, baseline QLIKE | 0.271 | 0.864 | 1.599 |
| 2008, model QLIKE | 0.353 | 1.066 | 1.778 |
| 2008 crisis window (7 forecasts), reduction | −28% | −48% | −38% |

**A possible reason, not verified.** The curve steepened through 2008 as the Fed cut
short rates. In the earlier training years a steep curve went with calm markets, so the
model may have read the steepening as reassuring just as volatility rose. Checking this
needs the fitted coefficients, which the harness does not save.

**No sign of an effect at 63 sessions.** An earlier stand-in evaluation hinted at one
(Clark–West p = 0.09). Under the harness it is p = 0.31, so that hint does not hold up.

**The smaller stress windows are too short to read.** The 2010, 2011 and 2015 episodes
hold two or three forecasts each. The model does better in some of them at h = 63, but
nothing can be concluded from so few points.

See `results/figures/yield_curve_cumulative_qlike.png` for the cumulative QLIKE gain over
time at each horizon.

## Quantile extension: the 90th percentile (optional task on #12)

**Also not advancing.** The same four features do not improve a forecast of the 90th
percentile of realized volatility. Pinball loss is worse at every horizon.

| Horizon (sessions) | Forecasts | Pinball, baseline | Pinball, with yield curve | Reduction | Coverage, baseline | Coverage, model | p |
|---|---|---|---|---|---|---|---|
| 5 | 179 | 0.0111 | 0.0115 | −3.7% | 0.894 | 0.872 | 0.84 |
| 21 | 178 | 0.0139 | 0.0152 | −10.0% | 0.888 | 0.865 | 0.85 |
| 63 | 177 | 0.0172 | 0.0181 | −4.8% | 0.881 | 0.870 | 0.88 |

**What this asks.** The main test scores the forecast of typical volatility. This one
scores a ceiling: the level volatility should stay under 90% of the time. A macro signal
could say little about a normal month and still say something about a bad one.

**How it was tested** (`experiments/run_quantile.py`, `macro/backtest/quantile.py`).
Linear quantile regression at the 0.9 quantile, with the same baseline columns, rows,
yearly refits and month-end dates as the main harness. Scores are pinball loss (lower is
better), coverage (share of outcomes at or below the forecast; 0.90 is the target) and a
Diebold–Mariano test on the loss difference, which is conservative for nested models.
The threshold in `configs/yield_curve_q90.yaml` was set before the run: pinball loss at
least 2% lower at h = 21 with p < 0.05.

**Reading.**

- *The method behaves.* Baseline coverage is 0.88 to 0.89 against a target of 0.90, so
  the baseline's ceiling held about as often as it should.
- *The signal lowers the ceiling at the wrong time.* In 2008 the baseline's ceiling held
  in 75% of months at h = 21 and the model's in 58%. Coverage in 2008 is lower for the
  model at all three horizons (h = 5: 67% vs 58%; h = 63: 58% vs 50%).
- *2008 drives the short horizons.* On the rounded yearly figures, 2008 accounts for
  nearly all of the loss gap at h = 5 and h = 21. At h = 63 most of the gap is 2003.
  This is description after the fact and does not change the label.

Together with the main result, the yield curve fails on both the typical level and the
upper tail, and for the same reason: going into the 2008 crisis it pointed toward calm.

Rows are in `results/quantile_scorecard.csv`; forecasts in
`results/forecasts/yield_curve_q90_h{5,21,63}.csv`, in annualized volatility.

## Second run: the issue's exact feature list (`rates`, exploratory)

**Also not advancing.** #12 lists six features: the DGS10 21-session change and rolling
standard deviation of daily changes, and the level and 21-session change of both T10Y2Y
and T10Y3M. The main run above used four features and left three of those out. This run
scores the issue's list as written (`macro/features/rates.py`, `configs/rates.yaml`).

| Horizon (sessions) | Forecasts | QLIKE, baseline | QLIKE, with rates | QLIKE reduction | Clark–West p |
|---|---|---|---|---|---|
| 5 | 179 | 0.2461 | 0.2532 | −2.9% | 0.40 |
| 21 | 178 | 0.2581 | 0.2696 | −4.5% | 0.10 |
| 63 | 177 | 0.3231 | 0.3588 | −11.0% | 0.94 |

Threshold, posted on #12 before the run: the issue's default, QLIKE at least 5% lower at
h = 21 with Clark–West p < 0.10. QLIKE is 4.5% higher, so it fails. The feature list
predates every result, but the decision to score it came after the main run failed, so
this is exploratory. The issue gives no window for the DGS10 standard deviation; 21
sessions was chosen before the run.

**Reading.**

- *Leaving three features out did not cost anything.* The six-feature set is about the
  same as the four-feature set at h = 5 and h = 21, and clearly worse at h = 63 (−11.0%
  against −5.0%).
- *The loss is spread wider.* 2008 is still the largest single year at h = 5 and h = 21,
  but at h = 63 most of the gap comes from 2003, 2005, 2007 and 2011. Two slope levels
  that move together give the model more room to fit noise, which is what the longer
  horizon shows.
- *The Clark–West p of 0.10 at h = 21 is not a pass.* It sits beside a QLIKE that got
  worse, the same pattern the stand-in run showed and the harness did not confirm.

This is the third test of the yield curve on the same sample (four features, the 90th
percentile, the issue's six features), and all three fail. Each further variant on this
sample makes a chance pass more likely, so any that are run should be read with that in mind.

## Caveats

- **Overlap with MOVE.** `dgs10_vol_20` is realized rates volatility and MOVE (#13) is
  implied rates volatility. This run scores the yield curve alone against the baseline.
- **Holiday effect.** On sessions where the previous yield is carried forward (Columbus
  Day, Veterans Day), the daily change is zero and the next is a two-day change. This is
  what was knowable on those sessions and is left as is.
- **Features tested as a group.** The result does not say which of the four is weakest.

## Checks

- `tests/test_yield_curve.py`: `assert_no_lookahead` at three cutoffs, hand-computed
  values for each feature, and a test that today's value is outside its own z-score
  window. Both a full-sample z-score and a window that includes today make the tests fail.
- No holdout data (2018 onward) was loaded.

## Reproduce

```bash
uv run pytest
uv run --with matplotlib python experiments/run_signal.py --config configs/yield_curve.yaml
uv run python experiments/run_quantile.py --config configs/yield_curve_q90.yaml
uv run --with matplotlib python experiments/run_signal.py --config configs/rates.yaml
```

## Possible follow-ups (exploratory, not part of the pre-registered test)

- A stress interaction, so a feature can matter only when the VIX is already high.
- The slope level alone, to see whether fewer features lose less.
- Saving the yearly coefficients to test the 2008 explanation above.
