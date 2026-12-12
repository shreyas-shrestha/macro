# Signal: EM sovereign spreads (EMBIG)

Issue #17 · Owner: Sahil Ravani · Status: **not advancing**: worse than the baseline at every horizon

## Hypothesis

Emerging-market sovereign spreads price global risk appetite and dollar funding stress.
Foreign investors pull out of EM debt early in risk-off episodes (1998, 2008, the 2013
taper tantrum, 2015's China and commodity sell-off), so widening EM spreads might signal
US equity turbulence before it shows up in realized volatility. The competing view is that
EM spreads react to the same global shocks on the same day as the VIX, or later, and add
nothing once the VIX is in the model.

## Data

J.P. Morgan EMBIG spreads in basis points, redistributed free by the Central Reserve Bank
of Peru (BCRP), daily from 1998. Stamped by observation date and used two NYSE sessions
later, with at most three sessions carried over a gap. Values dated on days the NYSE is
closed never enter before the next session's own value (`data/README.md`). BCRP
discontinued its global series in January 2017, so the all-EM "Economías emergentes"
series stands in for EMBIG Global. BCRP's terms allow reproduction with the source cited.

Checks (`experiments/em_spreads_diagnostics.py`, plot in `em_spreads_diagnostics.png`):

- **No gaps.** Every series has a value on every NYSE session from its start to 2017-12-29.
  BCRP also dates 184 values on NYSE-closed weekdays; the loader never uses them early.
- **Continuity.** Over 1998-12 to 2016-12 the all-EM series matches the discontinued
  global one: level correlation 0.997, daily-change correlation 0.927, median difference
  0 bps (max 177). The old series is also frozen for 130 days from 2006-01-31.
- **Stale values.** Runs of 3+ identical days are short (mostly 3–4) and cluster around
  US Thanksgiving. All-EM has 6, Latam 54. Chile is the least liquid: 217 runs, up to 11
  days in 2006. All are within the loader's 3-session carry or are real repeated quotes.
- **Revisions:** not checked yet. The first snapshot is saved; a rerun after BCRP's next
  update will compare.

## Features (`macro/features/em_spreads.py`)

| Column | Definition |
|---|---|
| `embig_em_level` | All-EM spread, bps |
| `embig_em_change_20` | All-EM spread minus its value 20 sessions earlier |
| `embig_em_z_252` | All-EM level standardized by the previous 252 sessions (excludes *t*) |
| `embig_latam_level` | Latin America spread, bps |
| `embig_dispersion` | Cross-country std of 20-session log changes (8 countries, at least 5 needed) |

Dispersion uses log changes so countries in or near default (Argentina 2001–05,
Venezuela 2017) count by how much their spreads move, not by their level.
`tests/test_em_spreads.py` serves synthetic data through the real loader. It runs
`assert_no_lookahead` at three cutoffs (and fails on a planted lookahead bug), and checks
the two-session lag, NYSE-holiday values, gap carry, and hand-computed features.

## Pre-registered threshold

Posted on #17 before running: at h = 21, QLIKE at least 5% lower than the VIX + RV
baseline, with Clark–West p < 0.10 (Newey–West lag: 21 trading days, one monthly row).
h = 5 and h = 63 reported, not deciding. **Not met.**

## Scorecard

`uv run --with matplotlib python experiments/run_signal.py --config configs/em_spreads.yaml`,
month-end decision dates 2003-01 to 2017-11 (development sample only).

| h | n | QLIKE baseline | QLIKE + EM | Reduction | R²_OOS (log vol) | CW t | CW p | Threshold |
|---|---|---|---|---|---|---|---|---|
| 5 | 179 | 0.246 | 0.300 | −22.0% | −0.155 | −2.68 | 0.996 | — |
| 21 | 178 | 0.258 | 0.313 | −21.3% | −0.200 | −1.37 | 0.915 | not met |
| 63 | 177 | 0.323 | 0.512 | −58.3% | −0.418 | −1.02 | 0.846 | — |

h = 21 by year (QLIKE reduction vs. baseline; positive is better): 2003 −59%, 2004 +32%,
2005 −44%, 2006 −51%, 2007 −171%, 2008 −15%, 2009 −25%, then between −6% and +5% every
year from 2010 to 2017. Stress episodes: 2008 crisis −2%, 2011 downgrade −108%, 2015
China devaluation +16% (two months).

## Reading

EM sovereign spreads do not add information about next-month S&P variance once the VIX
and realized volatility are in the model. The model with EM features is worse than the
baseline at all three horizons, and Clark–West finds no sign of a hidden gain
(p = 0.92 at h = 21).

The losses come almost entirely from 2003–2009. The first fits use about two years of
data, from 2001–02, when EM spreads were near their highs (all-EM around 1,000 bps,
Argentina in default). Spreads then fell steadily to about 150 bps by 2007, levels the
model had never seen, so the level coefficients extrapolated into badly wrong forecasts.
2007 is the worst year at every horizon. From 2010, with a longer training window, the
EM model tracks the baseline within a few percent either way. That fits the competing
view: EM spreads move with global risk appetite on the same days as the VIX, so once the
VIX is known they carry nothing new.

What this does not rule out: a version built only from changes (20-session change,
z-score, dispersion), which would not depend on the spread level, might avoid the early
extrapolation. It was not pre-registered and is not run here. If anyone wants it, it
should be posted as a separate threshold first. Given the near-zero effect after 2010,
it is unlikely to clear 5%.

## Stretch track

The IMF fundamentals panel on country spread changes was conditional on this signal
advancing. It did not, so no issue is opened.
