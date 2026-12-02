"""Rates features exactly as listed on issue #12 (exploratory second run).

The issue, written before any result existed, asks for: "DGS10 21-day change and rolling
std of daily yield changes; T10Y2Y and T10Y3M level and 21-day change". ``YieldCurve``
(``macro/features/yield_curve.py``) departed from that list; this class builds the list
as written so it can be scored as a separately named run, ``rates``.

Inputs, read with ``macro.data.series.load`` (FRED daily, lag 1 session, carry 3):
    DGS10   10-year Treasury constant-maturity yield, percent
    T10Y2Y  10-year minus 2-year yield, percentage points
    T10Y3M  10-year minus 3-month yield, percentage points

Features (decision date t):
    dgs10_change_21   DGS10 minus its value 21 sessions earlier
    dgs10_vol_21      standard deviation of session-to-session DGS10 changes, last 21
    t10y2y_level      T10Y2Y
    t10y2y_change_21  T10Y2Y minus its value 21 sessions earlier
    t10y3m_level      T10Y3M
    t10y3m_change_21  T10Y3M minus its value 21 sessions earlier

Windows. The changes use 21 sessions because the issue's feature line says "21-day"; the
team's other signals (yield curve, credit, MOVE) use 20, so these columns are not
interchangeable with ``t10y2y_change_20``. The issue gives no window for the rolling
std. It is set to 21 as well: one window for every windowed feature in this run, about
one trading month, the same span as the baseline's trailing realized variance, and
within one session of ``dgs10_vol_20`` so the two runs stay comparable. It was fixed
before any run and is not tuned.

Every feature at t uses values at t and earlier only; nothing is fit, so there is no
full-sample statistic. All three series start in 1990 and features are computed on the
full history, then trimmed to ``start_date``, so every window is full by then.

Holidays. A session where ``load`` carries the previous value forward (Columbus Day,
Veterans Day: NYSE open, bond market closed) shows a zero daily change followed by a
two-day change. As in ``YieldCurve`` this is what was knowable on those sessions, so
``dgs10_vol_21`` keeps it. For uncorrelated changes the pair (0, two-day change) has
the same expected sum of squares as two one-day changes, so the estimate is noisier
around those dates but not biased. Levels and 21-session changes on a carried session
use the carried value. A gap longer than the carry stays NaN and the harness drops the
row.

``t10y2y_level`` has the same definition as the ``YieldCurve`` column of that name, so
the two signals cannot be combined in one config without selecting features.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd

from macro.data.series import load
from macro.features.base import INDEX_NAME, Signal

COLUMNS = (
    "dgs10_change_21",
    "dgs10_vol_21",
    "t10y2y_level",
    "t10y2y_change_21",
    "t10y3m_level",
    "t10y3m_change_21",
)
CHANGE_WINDOW = 21
VOL_WINDOW = 21
# Same tolerance as YieldCurve (15 of 20): about three quarters of the window.
VOL_MIN_PERIODS = 16

Loader = Callable[[str, pd.Timestamp], pd.Series]


class Rates(Signal):
    name = "rates"
    source = "FRED (DGS10, T10Y2Y, T10Y3M)"
    start_date = pd.Timestamp("2000-01-03")
    release_lag = 1

    def __init__(self, loader: Loader = load):
        self.loader = loader

    def build(self, end_date: pd.Timestamp) -> pd.DataFrame:
        if end_date < self.start_date:
            index = pd.DatetimeIndex([], name=INDEX_NAME)
            return pd.DataFrame(index=index, columns=COLUMNS, dtype=np.float64)

        ten_year = self.loader("DGS10", end_date)
        slope_2y = self.loader("T10Y2Y", end_date)
        slope_3m = self.loader("T10Y3M", end_date)

        daily_change = ten_year.diff()
        out = pd.DataFrame(
            {
                "dgs10_change_21": ten_year - ten_year.shift(CHANGE_WINDOW),
                "dgs10_vol_21": daily_change.rolling(VOL_WINDOW, min_periods=VOL_MIN_PERIODS).std(),
                "t10y2y_level": slope_2y,
                "t10y2y_change_21": slope_2y - slope_2y.shift(CHANGE_WINDOW),
                "t10y3m_level": slope_3m,
                "t10y3m_change_21": slope_3m - slope_3m.shift(CHANGE_WINDOW),
            }
        ).astype(np.float64)
        out.index.name = INDEX_NAME
        return out.loc[self.start_date : end_date, list(COLUMNS)]
