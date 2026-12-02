# Signal: credit spreads (BAA10Y)

Issue #11 · Owner: Sahil Ravani · Status: **not advancing**

## Hypothesis

Corporate credit spreads price default risk and the risk premium on it. Bond investors
often reprice credit risk before equity option sellers do. If so, a high or rising
Baa–Treasury spread should predict higher S&P 500 realized variance over the next month,
beyond what is already in the VIX and trailing realized volatility. The competing view
is that credit and equity volatility respond to the same shocks on the same day. In that
case the VIX already contains the spread's information and the increment is about zero.

## Data

BAA10Y, DBAA and DAAA from FRED through `macro.data.series.load`, which stamps each value
by FRED's posting day and uses it one session later. A value observed on *s* normally
enters at *s* + 2, because FRED can post after the 16:00 ET close. ALFRED shows no
revisions (0 of 943 BAA10Y and DBAA observations, 2014–2017). Gaps are single
bond-market holidays only (73 sessions since 1986, none longer than one day).
Moody's yields for 2016-10-07 to 2017-03-15 reached FRED late, all on 2017-03-22. The
robustness run blanks them (`Credit(exclude_backfill=True)`).
FRED now serves only three years of the ICE BofA HY OAS (BAMLH0A0HYM2), so it is not
usable for 2000–2017. #24 covers HY spreads from TRACE.

## Features (`macro/features/credit.py`)

| Column | Definition |
|---|---|
| `baa10y_level` | BAA10Y, percentage points |
| `baa10y_change_20` | BAA10Y minus its value 20 sessions earlier |
| `baa10y_z_252` | Level standardized by mean and std of the previous 252 sessions (excludes *t*) |
| `baa_aaa_level` | DBAA − DAAA: default-risk spread that does not move with Treasury yields |

Four features, all point-in-time. `tests/test_credit.py` serves synthetic data through
the real loader. It runs `assert_no_lookahead` at three cutoffs (and on the backfill
variant), and checks the two-session lag and hand-computed change and z-score values.

## Pre-registered threshold

Posted on #11 before any run: at h = 21, QLIKE at least 5% lower than the VIX + RV
no-signal model, with Clark–West p < 0.10 (Newey–West lag 21). h = 5 and h = 63 are
reported but do not decide the label. The "credit + MOVE" run is reported alongside and
does not change the label.

## Scorecard

Scored with the shared harness (#10): `experiments/run_signal.py` with
`configs/credit.yaml`, `configs/credit_ex_backfill.yaml` and
`configs/credit_move.yaml`. Ridge on log realized variance; baseline log trailing RV and
log VIX²; yearly expanding refit, embargo *h*; month-end grid; every model on identical
rows; the first refit with 504 training rows is the one for 2003. The baseline is refit
on the rows where credit exists, so its scores can differ slightly from other signals'
runs (0.3231 here at *h* = 63, 0.3233 for #15).

Development period only. Gain is the QLIKE reduction against the baseline on the same
rows (positive is better); *p* is one-sided Clark–West; R²_OOS is on squared errors of
log volatility. The two crisis rows come from `experiments/score_excluding.py --forecasts
results/forecasts/credit_h21.csv --exclude 2007-08-01 2009-06-30`.

| Rows | *h* | *n* | QLIKE baseline | QLIKE signal | Gain | R²_OOS | CW *p* |
|---|---|---|---|---|---|---|---|
| all | 5 | 179 | 0.2461 | 0.2508 | −1.9% | −0.024 | 0.10 |
| all | **21** | 178 | 0.2581 | 0.2622 | **−1.6%** | −0.044 | **0.41** |
| all | 63 | 177 | 0.3231 | 0.3676 | −13.8% | −0.309 | 0.99 |
| without 2007-08 to 2009-06 | 21 | 155 | 0.2189 | 0.2272 | −3.8% | −0.058 | 0.71 |
| 2007-08 to 2009-06 only | 21 | 23 | 0.5224 | 0.4977 | +4.7% | 0.018 | 0.22 |
| without backfill | 5 | 165 | 0.2307 | 0.2364 | −2.5% | −0.025 | 0.09 |
| without backfill | 21 | 165 | 0.2633 | 0.2681 | −1.8% | −0.048 | 0.43 |
| without backfill | 63 | 165 | 0.3234 | 0.3708 | −14.6% | −0.333 | 0.99 |
| credit + MOVE | 5 | 143 | 0.2828 | 1.1929 | −321.9% | −0.784 | 0.98 |
| credit + MOVE | 21 | 142 | 0.3681 | 4.5612 | −1139.0% | −1.703 | 0.98 |
| credit + MOVE | 63 | 129 | 0.6597 | 7.9514 | −1105.3% | −2.698 | 0.98 |
| credit + MOVE vs. + MOVE | 5 | 143 | 0.3084 | 1.1929 | −286.8% | −0.683 | 0.98 |
| credit + MOVE vs. + MOVE | 21 | 142 | 0.5196 | 4.5612 | −777.8% | −1.326 | 0.98 |
| credit + MOVE vs. + MOVE | 63 | 129 | 1.0229 | 7.9514 | −677.3% | −2.050 | 0.98 |

The credit + MOVE rows start in 2006 (2007 at *h* = 63), when MOVE's history allows the
first refit. Forecasts are in `results/forecasts/credit_h{5,21,63}.csv`,
`credit_ex_backfill_h{5,21,63}.csv` and `credit_move_h{5,21,63}.csv`.

**Label: `not-advancing`.** The primary test fails, with a gain of −1.6% against the 5%
bar and *p* = 0.41.

## Reading

- **Credit loses in 10 of 15 years at *h* = 21.** Summed over the 178 month-ends, the
  QLIKE improvement is −0.73. The 2008-09-30 forecast gains 1.23, more than 2008's total
  of 0.81, so the rest of 2008 nets −0.42. The largest losses are 2003 (−0.67), 2015
  (−0.44) and 2011 (−0.35); outside 2007–2009 the largest single gain is September 2005
  (0.44). The forecast is usually close to the baseline: median ratio 0.99, 10th–90th
  percentile 0.89–1.21.
- **At *h* = 63 it overshoots after stress.** 2009 alone costs 4.09: from January to
  April the forecast was 3.0–4.8 times the baseline while realized variance came in at
  0.4–0.9 times it. 2003 costs 2.81 the same way (1.3–1.9 times the baseline from
  February to June, realized 0.4–0.8 times).
- **At *h* = 5, Clark–West *p* is 0.09–0.10 while QLIKE is 1.9–2.5% worse.** Clark–West
  tests the log forecasts, QLIKE the variance forecasts; this is not a gain.
- **The backfill cannot be tested here.** The z-score needs 245 valid sessions out of
  252, and blanking 2016-10-12 to 2017-03-17 removes about 108, so it stays missing
  until about early 2018. The robustness run therefore has no forecasts from October
  2016 on: 14, 13 and 12 fewer month-ends at *h* = 5, 21 and 63. On the 165 month-ends
  both runs score, the forecasts are identical: features up to 2016-09-30 use only past
  data, and every refit through 2016 trains before the backfill. The run only rescores
  the same forecasts on fewer dates, so the question data/README.md asks #11 is still
  open.
- **Credit + MOVE breaks down in late 2008.** It is reported, not judged. Its refits
  use only the rows where every credit and MOVE feature exists, so the one for 2008
  trains on 2003-11 to 2007-11. That fit has small negative standardized slopes on
  `baa_aaa_level` (−0.10) and `baa10y_level` (−0.07). On 2008-10-31 those two were 23
  and 16 training s.d. above their means and took 3.5 off the log forecast (−2.37 and
  −1.09), against +2.99 from log VIX²; `move_level` (−0.77) and log RV (−0.49) pulled
  it down further. The *h* = 21 forecast of annualized variance fell to 0.003 (about 5%
  volatility) against a realized 0.56 (75%). The five forecasts from August to December
  2008 make up 591 of its 648 total QLIKE loss at *h* = 21. Without them it still loses:
  QLIKE 0.41, against 0.26 for the baseline and 0.28 for baseline + MOVE on the same
  rows.
