"""vix term structure (#16) - is short-term fear above long-term fear?

simply: compare VIX (30-day fear) w/ VIX3M (3-month fear). normally VIX3M is higher.
when VIX jumps above it (curve "inverted"), people are scared RIGHT NOW

    vix_slope             log(VIX / VIX3M), > 0 = inverted
    vix_slope_change_5d   slope minus slope 5 sessions earlier (is fear building fast?)
    vix_inverted          1 if inverted, else 0 (lets the model treat inversion as its own thing)

both closes are struck at 16:15 ET, 15 min after the cutoff (see data/README.md), so
they're used at lag 0 like the VIX baseline. lag=1 is the robustness run the README asks
for: every feature shifted one session later
"""

import numpy as np
import pandas as pd

from macro.data.series import load
from macro.features.base import Signal


class VixTerm(Signal):
    name = "vix_term"
    source = "Yahoo (^VIX, ^VIX3M)"
    start_date = pd.Timestamp("2006-07-17")  # first VIX3M close on Yahoo
    release_lag = 0

    def __init__(self, lag: int = 0):
        # lag in sessions, 0 = same-day closes, 1 = the robustness run
        self.release_lag = lag

    def build(self, end_date: pd.Timestamp) -> pd.DataFrame:
        vix = load("VIX", end_date)
        vix3m = load("VIX3M", end_date)

        # > 0 means short-term fear is above long-term fear (inverted)
        slope = np.log(vix / vix3m)
        out = pd.DataFrame(
            {
                "vix_slope": slope,
                "vix_slope_change_5d": slope - slope.shift(5),
                "vix_inverted": (slope > 0).astype(float).where(slope.notna()),
            }
        )
        # lag=1 -> each row only sees yesterday's closes
        out = out.shift(self.release_lag)
        return out.loc[self.start_date :]
