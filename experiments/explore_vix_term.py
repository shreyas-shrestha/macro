"""Exploration for #16: VIX vs VIX3M over the development sample only (through 2017).

Run: uv run --with matplotlib python experiments/explore_vix_term.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf

from macro.config import DEV_END

px = yf.download(
    ["^VIX", "^VIX3M"],
    start="2000-01-01",
    end=DEV_END + pd.Timedelta(days=1),
    progress=False,
    auto_adjust=False,
)["Close"].dropna()
px.columns = ["VIX", "VIX3M"]
px = px.loc[:DEV_END]
slope = np.log(px["VIX"] / px["VIX3M"])  # > 0 means inverted (backwardation)
inverted = slope > 0

print(f"Sample: {px.index[0].date()} to {px.index[-1].date()}, {len(px)} days")
print(f"Inverted on {inverted.mean():.1%} of days")
q05, q95 = slope.quantile(0.05), slope.quantile(0.95)
print(f"log(VIX/VIX3M): median {slope.median():.3f}, 5th pct {q05:.3f}, 95th pct {q95:.3f}")
print("\nInverted days by year:")
print(inverted.groupby(inverted.index.year).mean().map("{:.0%}".format).to_string())

fig, (a, b) = plt.subplots(2, 1, figsize=(11, 6), sharex=True, height_ratios=[2, 1])
a.plot(px.index, px["VIX"], lw=0.8, label="VIX (30-day)")
a.plot(px.index, px["VIX3M"], lw=0.8, label="VIX3M (3-month)")
a.set_ylabel("implied vol")
a.legend(frameon=False)
b.plot(slope.index, slope, lw=0.7, color="k")
b.axhline(0, color="red", lw=0.8)
b.fill_between(slope.index, 0, slope, where=inverted, color="red", alpha=0.3)
b.set_ylabel("log(VIX / VIX3M)")
a.set_title("VIX term structure, 2006 to 2017 (red = inverted)")
fig.tight_layout()
fig.savefig("results/figures/vix_term_explore.png", dpi=130)
print("\nSaved results/figures/vix_term_explore.png")
