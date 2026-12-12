# Signal: EM sovereign spreads (EMBIG)

Issue #17 · Owner: Sahil Ravani · Status: **features built; data checks and scored runs pending a local run**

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

*To fill in from `experiments/em_spreads_diagnostics.py`:* gaps, stale runs, values on
NYSE-closed days, old global vs. all-EM continuity, revisions (second run).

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
h = 5 and h = 63 reported, not deciding.

## Scorecard

*Pending:* `uv run --with matplotlib python experiments/run_signal.py --config configs/em_spreads.yaml`

| h | QLIKE baseline | QLIKE + EM | Reduction | CW p | Threshold |
|---|---|---|---|---|---|
| 5 | | | | | |
| 21 | | | | | |
| 63 | | | | | |

## Reading

*To be written after the run.*

## Stretch track

The IMF fundamentals panel on country spread changes is left for a separate issue, to be
opened only if this signal advances.
