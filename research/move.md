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

**Pre-registered threshold** (posted on #13 before running): at least 5% lower QLIKE than
the no-signal model at h = 21 with Clark–West p < 0.10.

**Scorecard.** TODO after the run: paste the `move` rows from `results/scorecard.csv`.

**Threshold met?** TODO: yes or no at h = 21, with the QLIKE reduction and p-value.

**Honest reading.** TODO: two or three sentences on what the numbers show at each
horizon, whether the credit comparison changes it, and the limits.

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
