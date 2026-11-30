## MOVE and S&P 500 variance

**Hypothesis.** Treasury option-implied volatility (MOVE) carries rate uncertainty that
reaches equities, so it should add information about S&P variance beyond VIX and
realized variance.

**Features.** Yahoo `^MOVE` close used one session late: the level, its 20-session point
change, and a z-score on the 252 sessions before the decision date. Timing, fill rule
(carry at most three sessions) and gaps are in [data/README.md](../data/README.md).

**Design.** At h = 5, 21 and 63 sessions, compare VIX + RV with and without MOVE on
identical decision dates, scored by QLIKE with a one-sided Clark–West p-value. A second
run adds the credit features to both models, to see whether any gain survives credit.
Development sample only (2000–2017); 2018 onward stays locked.

**Pre-registered threshold** (the default stated in issue #13, restated in a comment there): at least 5% lower QLIKE than
the no-signal model at h = 21 with Clark–West p < 0.10.

**Scorecard.** Development sample, monthly refits, evaluated against the VIX + RV baseline
(`results/scorecard.csv`). QLIKE reduction is relative to the baseline; negative means worse.

| h | n | QLIKE baseline | QLIKE with MOVE | Reduction | Clark–West p |
|---|---|---|---|---|---|
| 5 | 143 | 0.2828 | 0.3084 | −9.1% | 0.897 |
| 21 | 142 | 0.3681 | 0.5196 | −41.1% | 0.951 |
| 63 | 129 | 0.6597 | 1.0229 | −55.1% | 0.922 |

**Threshold met?** No. At h = 21 the reduction is −41.1% against the required +5%, and the
Clark–West p is 0.951 against the required < 0.10. Issue #13 is labeled `not-advancing`.

**Honest reading.** Adding the MOVE features made the VIX + RV forecast worse at every
horizon, and the p-values near 0.9 say the models are worse, not merely tied. Most of
the loss is 2008: at h = 21 QLIKE in 2008 was 3.16 with MOVE against 1.47 without. In other
years the differences are small and mixed in sign. One possible reason is that MOVE
reached levels in 2008 far outside the 2003–2007 range the model first trained on, so the
fitted coefficients extrapolated badly; this was not tested. The result rests on 142
monthly forecasts from 2006 to 2017 and essentially one crisis, so it is weak evidence
either way. The comparison with credit features was not run because the credit signal
(#11) is not merged yet.

## MOVE data and diagnostic plot

Source: [Yahoo Finance ^MOVE historical prices](https://finance.yahoo.com/quote/%5EMOVE/history/). The plot uses unadjusted daily closes from 2003 through 2017.

[View the diagnostic plot](move_diagnostics.png)

The three panels show the daily close, the change in index points from 20 NYSE sessions earlier, and the NYSE sessions with no Yahoo close. The plot uses raw closes before applying the signal's release lag or forward-fill.

### Reproduce the plot

Run this from the repository root, where `pyproject.toml` is located, with `macro/features/move.py` present on your local branch.

```bash
uv run --with matplotlib python - <<'PY'
import matplotlib.pyplot as plt
import pandas as pd

from macro.data.calendar import nyse_sessions
from macro.features.move import load_move

start = pd.Timestamp("2003-01-01")
end = pd.Timestamp("2017-12-31")
close = load_move(start, end).reindex(nyse_sessions(start, end))
change = close.diff(20)
missing_dates = close.index[close.isna()]

fig, axes = plt.subplots(
    3, 1, sharex=True, figsize=(10, 6),
    layout="constrained", height_ratios=[2, 2, 1],
)

axes[0].set_title(
    "Yahoo Finance MOVE | Development sample, 2003–2017",
    loc="left", weight="bold",
)
axes[0].plot(close.index, close, color="#24537b", linewidth=0.85)
axes[0].set_ylabel("Daily close")

axes[1].plot(change.index, change, color="#197971", linewidth=0.75)
axes[1].axhline(0, color="#748291", linewidth=0.6)
axes[1].set_ylabel("20-session change")

axes[2].eventplot(
    missing_dates, lineoffsets=0.5, linelengths=0.7, colors="#bd4a2d",
)
axes[2].set_ylim(0, 1)
axes[2].set_yticks([])
axes[2].set_ylabel("Missing close")

for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.2)

fig.savefig("research/move_diagnostics.png", dpi=150)
```
