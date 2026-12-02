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

`configs/credit.yaml`, run with `experiments/run_signal.py`: VIX + RV baseline vs.
baseline + credit, ridge refit yearly, month-end decision dates 2003–2017 (the first
refit with 504 training rows is the one for 2003). Both models use the same rows.

| Run | h | n | QLIKE base | QLIKE + credit | Gain | R²_OOS | CW p |
|---|---|---|---|---|---|---|---|
| credit | 5 | 179 | 0.2461 | 0.2508 | −1.9% | −0.024 | 0.10 |
| credit | **21** | 178 | 0.2581 | 0.2622 | **−1.6%** | −0.044 | **0.41** |
| credit | 63 | 177 | 0.3231 | 0.3676 | −13.8% | −0.309 | 0.99 |
| without backfill | 5 | 165 | 0.2307 | 0.2364 | −2.5% | −0.025 | 0.09 |
| without backfill | 21 | 165 | 0.2633 | 0.2681 | −1.8% | −0.048 | 0.43 |
| without backfill | 63 | 165 | 0.3234 | 0.3708 | −14.6% | −0.333 | 0.99 |

Gain is the QLIKE reduction; R²_OOS is on log volatility (MSE). **The pre-registered
test fails:** at h = 21 credit makes QLIKE 1.6% worse, against a 5% improvement
required, with *p* = 0.41. Forecasts are in `results/forecasts/credit_h{5,21,63}.csv`
and `credit_ex_backfill_h{5,21,63}.csv`.

Without August 2007 to June 2009 (`experiments/score_excluding.py`), h = 21 is −3.8%
(*p* = 0.71); inside that window it is +4.7% (*p* = 0.22).

## Reading

- **Credit loses in most years.** At h = 21 the summed QLIKE improvement over 178
  month-ends is −0.73. 2008 gains 0.81, almost all of it from the 2008-09-30 forecast
  (1.23); 2003, 2011 and 2015 lose the most. Outside 2007–2009 the largest single gain
  is September 2005 (0.44). The forecast is usually close to the baseline (median ratio
  0.99, 10th–90th percentile 0.89–1.21), so credit mostly adds noise.
- **h = 63 overshoots after stress.** 2009 alone costs 4.09: from January to April the
  forecast was 3.0–4.8 times the baseline while realized variance came in at 0.4–0.9
  times it. 2003 costs 2.81 the same way (1.3–1.9 times the baseline from February to
  June, realized 0.4–0.8 times).
- **The h = 5 *p* of 0.09–0.10 is not a gain.** Clark–West tests the log forecasts while
  QLIKE is 1.9% worse, the same split as in #15.
- **The backfill does not matter.** Blanking 2016-10-12 to 2017-03-17 leaves the
  z-score without 245 of its 252 sessions until after the sample, so the robustness run
  simply has no forecasts from October 2016 on. On the 165 month-ends both runs score,
  the forecasts are identical, because every refit through 2016 trains before the
  backfill. The only forecasts the backfill could touch are the 13–14 month-ends it removes.
- **Credit + MOVE (#13)** waits for PR #34 to merge. MOVE alone makes h = 21 QLIKE 41%
  worse (PR #34), so it is not expected to rescue credit; it is reported, not judged.
