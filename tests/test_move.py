import numpy as np
import pandas as pd
import pytest

from macro.data import cache, series
from macro.data.calendar import nyse_sessions
from macro.features.move import Move
from macro.features.testing import assert_no_lookahead

END = pd.Timestamp("2017-12-29")
OBS = nyse_sessions("2002-11-12", END)
RAW = pd.Series(
    80 + np.cumsum(np.random.default_rng(13).normal(0, 1.5, len(OBS))), index=OBS, name="MOVE"
)
RAW.iloc[400:402] = np.nan  # a two-session gap, inside the carry limit
RAW.iloc[900:910] = np.nan  # a ten-session gap, longer than the carry limit


@pytest.fixture(autouse=True)
def fake_yahoo(tmp_path, monkeypatch):
    """Serve RAW through the real ``load``: lagged, carried and cached in tmp."""

    def fetch(source_id, start, end):
        return RAW.loc[start:end].rename(None)

    monkeypatch.setattr(cache, "CACHE_DIR", tmp_path)
    monkeypatch.setitem(series.FETCHERS, "yahoo", fetch)


def test_no_lookahead():
    assert_no_lookahead(Move(), cutoffs=["2005-06-30", "2008-09-15", "2014-12-31"])


def test_value_observed_on_s_enters_one_session_later():
    out = Move().run(END)
    s = OBS[1000]
    assert out.loc[OBS[1001], "move_level"] == RAW[s]
    assert out.loc[s, "move_level"] != RAW[s]


def test_change_and_zscore_use_only_past_values():
    out = Move().run(END)
    level = series.load("MOVE", END)
    t = pd.Timestamp("2009-06-01")
    pos = level.index.get_loc(t)
    assert out.loc[t, "move_change_20"] == pytest.approx(level.iloc[pos] - level.iloc[pos - 20])
    window = level.iloc[pos - 252 : pos]
    expected = (level.iloc[pos] - window.mean()) / window.std()
    assert out.loc[t, "move_z_252"] == pytest.approx(expected)


def test_zscore_tolerates_at_most_seven_missing_levels_in_the_window():
    level = series.load("MOVE", END)
    t = level.index[1500]

    def with_gap(n):
        gapped = level.copy()
        gapped.iloc[1500 - 252 : 1500 - 252 + n] = np.nan
        return Move(loader=lambda name, end: gapped.loc[:end]).run(END).loc[t, "move_z_252"]

    assert pd.notna(with_gap(0))
    assert pd.notna(with_gap(7))
    assert pd.isna(with_gap(8))


def test_gaps_carry_three_sessions_then_stay_missing():
    out = Move().run(END)["move_level"]
    last = RAW[OBS[899]]  # the last value before the ten-session gap, usable from OBS[900]
    assert out[OBS[903]] == last
    assert out[OBS[904:911]].isna().all()
    assert out[OBS[911]] == RAW[OBS[910]]
