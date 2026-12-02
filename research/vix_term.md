# VIX term structure: VIX vs VIX3M (#16)

## Hypothesis

VIX prices the next 30 days of S&P 500 volatility and VIX3M the next 3 months. Usually
VIX3M is higher. When VIX jumps above it (the curve "inverts"), traders are paying more
for protection right now than later. The question: does the shape of the curve help
forecast realized variance beyond the VIX level and recent realized variance?

This is a market-only signal, so it is also the control the macro signals get compared
against. Johnson (2017) finds the slope mostly reflects the price of variance risk, not
expected changes in volatility, so a small or zero gain was a real possibility going in.

## Data and timing

- `^VIX` and `^VIX3M` closes from Yahoo through `macro.data.series.load`. VIX3M starts
  2006-07-17 (it was VXV before the rename; Yahoo has the full history under `^VIX3M`).
- Both closes are struck at 16:15 ET, used at lag 0 like the VIX baseline
  (data/README.md). The lag-1 run below shifts every feature one session later.
- 2000 to 2017 only. With 504 training rows required, the first refit with enough rows
  is the end of 2008, so forecasts start 2009-01-30. 2008 itself is never scored.

## Features (fixed before any scoring)

| Feature | Definition |
|---|---|
| `vix_slope` | log(VIX / VIX3M); above 0 means inverted |
| `vix_slope_change_5d` | slope minus the slope 5 sessions earlier |
| `vix_inverted` | 1 if the slope is above 0, else 0 |

Over 2006 to 2017 the curve is inverted on 12.8% of sessions, 47% in 2008, 0% in 2012.

## Pre-registered threshold (posted on #16 before any run)

At h = 21, QLIKE at least 5% lower than the log RV + log VIX baseline, with Clark-West
p < 0.10 (Newey-West lag 1 row). h = 5 and h = 63 are reported and do not carry the label.

## Scorecard

`uv run python experiments/run_signal.py --config configs/vix_term.yaml` (and
`configs/vix_term_lag1.yaml`). Gain is the QLIKE reduction vs the baseline on the same
rows; p is one-sided Clark-West.

| Run | h | n | QLIKE baseline | QLIKE signal | Gain | CW p |
|---|---|---|---|---|---|---|
| lag 0 | 5 | 107 | 0.2865 | 0.2657 | +7.3% | 0.007 |
| lag 0 | **21** | 106 | 0.2772 | 0.2849 | **-2.8%** | **0.48** |
| lag 0 | 63 | 105 | 0.3090 | 0.3441 | -11.4% | 0.95 |
| lag 1 | 5 | 107 | 0.2865 | 0.2683 | +6.4% | 0.008 |
| lag 1 | 21 | 106 | 0.2772 | 0.2926 | -5.6% | 0.74 |
| lag 1 | 63 | 105 | 0.3087 | 0.3378 | -9.4% | 0.95 |

Forecasts: `results/forecasts/vix_term_h{5,21,63}.csv` and `vix_term_lag1_h*.csv`.
Figure: `results/figures/vix_term_cumulative_qlike.png`.

**Label: `not-advancing`.** At h = 21 the signal is 2.8% worse than the baseline
(p = 0.48), far from the 5% bar.

## Reading

- **h = 21 comes down to two months.** July 2011 (just before the US downgrade) adds
  +0.98 to the summed QLIKE gain; July 2015 (just before the China devaluation selloff)
  takes away -1.21. In July 2015 the curve was calm, so the model forecast slightly less
  variance than the baseline (0.0085 vs 0.0102), and realized variance came in at 0.0706.
  Summed over all 106 months the gain is -0.82.
- **h = 63 loses almost all of it in 2009** (-3.42 of the -3.69 total). The curve stayed
  inverted into early 2009 while volatility was already coming down, so the model kept
  forecasting more variance than happened.
- **h = 5 is the one horizon that helps:** +7.3% with p = 0.007, and +6.4% (p = 0.008)
  with the lag-1 features, so it is not just the 15-minute timing edge. That fits the
  idea that an inverted curve signals a short burst of stress that fades within weeks.
  It was not the pre-registered horizon, so it does not change the label; it could be a
  follow-up test with its own threshold posted first.
- Small sample: 9 years and one inverted episode of any length after 2008 (2011), so
  none of these results is strong evidence either way.

## References

- Johnson, T. L. (2017). Risk Premia and the VIX Term Structure. *Journal of Financial
  and Quantitative Analysis* 52(6), 2461-2490.
