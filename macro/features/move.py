"""Treasury implied volatility features (issue #13).

Input, read with ``macro.data.series.load`` (Yahoo ``^MOVE``, unadjusted close; used one
session after it is struck, with at most three sessions carried over a gap; see
data/README.md):
    MOVE  ICE BofA MOVE index, annualised basis points of Treasury implied volatility

Features at decision date t:
    move_level      MOVE
    move_change_20  MOVE minus its value 20 sessions earlier
    move_z_252      (level - mean) / std over the 252 sessions before t

The z-score window ends the session before t, so it is fit on past data only.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd

from macro.data.calendar import INDEX_NAME
from macro.data.series import load
from macro.features.base import Signal

COLUMNS = ("move_level", "move_change_20", "move_z_252")
CHANGE_WINDOW = 20
Z_WINDOW = 252
Z_MIN_PERIODS = 245

Loader = Callable[[str, pd.Timestamp], pd.Series]


class Move(Signal):
    name = "move"
    source = "Yahoo Finance (^MOVE)"
    start_date = pd.Timestamp("2003-01-02")
    release_lag = 1  # observation to first use, in sessions

    def __init__(self, loader: Loader = load):
        self.loader = loader

    def build(self, end_date: pd.Timestamp) -> pd.DataFrame:
        level = self.loader("MOVE", end_date)
        if end_date < self.start_date or level.empty:
            index = pd.DatetimeIndex([], name=INDEX_NAME)
            return pd.DataFrame(index=index, columns=list(COLUMNS), dtype=float)

        past = level.shift(1).rolling(Z_WINDOW, min_periods=Z_MIN_PERIODS)
        std = past.std()
        out = pd.DataFrame(
            {
                "move_level": level,
                "move_change_20": level - level.shift(CHANGE_WINDOW),
                "move_z_252": (level - past.mean()) / std.where(std > 0),
            },
            index=level.index,
        ).astype(np.float64)
        return out.loc[self.start_date :]
