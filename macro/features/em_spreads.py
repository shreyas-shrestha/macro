"""Emerging-market sovereign spread features (issue #17).

Inputs, read with ``macro.data.series.load`` (J.P. Morgan EMBIG spreads in basis points,
redistributed by BCRP; stamped by observation date and used two sessions later, with at
most three sessions carried over a gap; see data/README.md):
    EMBIG_EM     all emerging markets ("Economías emergentes", PD38580XD)
    EMBIG_LATAM  Latin America
    EMBIG_<country> for Peru, Argentina, Brazil, Ecuador, Mexico, Venezuela, Colombia, Chile

BCRP discontinued its original global series (EMBIG, PD04707XD) in January 2017, so the
all-EM series stands in for "EMBIG Global".

Features at decision date t:
    embig_em_level      EMBIG_EM spread, basis points
    embig_em_change_20  EMBIG_EM minus its value 20 sessions earlier
    embig_em_z_252      (level - mean) / std over the 252 sessions before t
    embig_latam_level   EMBIG_LATAM spread, basis points
    embig_dispersion    cross-country standard deviation of 20-session log changes in the
                        country spreads, needing at least ``MIN_COUNTRIES`` of them

Log changes keep countries in or near default (Argentina 2001–05, Venezuela 2017, spreads
in the thousands) from dominating the dispersion by their level alone. The z-score window
ends the session before t, so it is fit on past data only.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd

from macro.data.calendar import INDEX_NAME
from macro.data.series import load
from macro.features.base import Signal

COUNTRIES = ("PERU", "ARGENTINA", "BRAZIL", "ECUADOR", "MEXICO", "VENEZUELA", "COLOMBIA", "CHILE")
COLUMNS = (
    "embig_em_level",
    "embig_em_change_20",
    "embig_em_z_252",
    "embig_latam_level",
    "embig_dispersion",
)
CHANGE_WINDOW = 20
Z_WINDOW = 252
Z_MIN_PERIODS = 245
MIN_COUNTRIES = 5

Loader = Callable[[str, pd.Timestamp], pd.Series]


def dispersion(countries: pd.DataFrame, window: int = CHANGE_WINDOW) -> pd.Series:
    """Cross-sectional std of ``window``-session log changes, NaN under MIN_COUNTRIES."""
    logs = np.log(countries.where(countries > 0))
    changes = logs - logs.shift(window)
    out = changes.std(axis=1, ddof=1)
    return out.where(changes.notna().sum(axis=1) >= MIN_COUNTRIES)


class EmSpreads(Signal):
    name = "em_spreads"
    source = "BCRP (J.P. Morgan EMBIG spreads)"
    start_date = pd.Timestamp("2000-01-03")
    release_lag = 2  # observation to first use, in sessions

    def __init__(self, loader: Loader = load):
        self.loader = loader

    def build(self, end_date: pd.Timestamp) -> pd.DataFrame:
        em = self.loader("EMBIG_EM", end_date)
        if end_date < self.start_date or em.empty:
            index = pd.DatetimeIndex([], name=INDEX_NAME)
            return pd.DataFrame(index=index, columns=list(COLUMNS), dtype=float)

        sessions = em.index
        latam = self.loader("EMBIG_LATAM", end_date).reindex(sessions)
        countries = pd.DataFrame(
            {c: self.loader(f"EMBIG_{c}", end_date).reindex(sessions) for c in COUNTRIES}
        )
        past = em.shift(1).rolling(Z_WINDOW, min_periods=Z_MIN_PERIODS)
        std = past.std()
        out = pd.DataFrame(
            {
                "embig_em_level": em,
                "embig_em_change_20": em - em.shift(CHANGE_WINDOW),
                "embig_em_z_252": (em - past.mean()) / std.where(std > 0),
                "embig_latam_level": latam,
                "embig_dispersion": dispersion(countries),
            },
            index=sessions,
        ).astype(np.float64)
        return out.loc[self.start_date :]
