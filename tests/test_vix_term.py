import numpy as np
import pandas as pd
import pytest

from macro.data.calendar import INDEX_NAME, nyse_sessions
from macro.features import vix_term
from macro.features.testing import assert_no_lookahead
from macro.features.vix_term import VixTerm

VIX_SESSIONS = nyse_sessions("2005-01-03", "2017-12-29").rename(INDEX_NAME)
VIX3M_SESSIONS = VIX_SESSIONS[VIX_SESSIONS >= "2006-07-17"]

# fake data: VIX wiggles around 15, VIX3M sits at 16, so the curve inverts sometimes
rng = np.random.default_rng(0)
VIX = pd.Series(15 + 3 * rng.standard_normal(len(VIX_SESSIONS)), index=VIX_SESSIONS)
VIX3M = pd.Series(16.0, index=VIX3M_SESSIONS)


@pytest.fixture(autouse=True)
def synthetic_vix(monkeypatch):
    # no internet: load() hands back the fake series, cut at end_date
    def load(name, end_date):
        return {"VIX": VIX, "VIX3M": VIX3M}[name].loc[:end_date]

    monkeypatch.setattr(vix_term, "load", load)


def test_no_lookahead():
    cutoffs = ["2006-07-17", "2008-10-15", "2012-06-29"]
    assert_no_lookahead(VixTerm(), cutoffs=cutoffs)
    assert_no_lookahead(VixTerm(lag=1), cutoffs=cutoffs)


# features match a hand calculation on one day
def test_features_by_hand():
    out = VixTerm().run("2017-12-29")
    t = pd.Timestamp("2010-06-15")
    i = VIX_SESSIONS.get_loc(t)
    slope = np.log(VIX.iloc[i] / 16.0)
    slope_5_ago = np.log(VIX.iloc[i - 5] / 16.0)
    assert out.loc[t, "vix_slope"] == pytest.approx(slope)
    assert out.loc[t, "vix_slope_change_5d"] == pytest.approx(slope - slope_5_ago)
    assert out.loc[t, "vix_inverted"] == float(slope > 0)


# starts on VIX3M's first day, not VIX's
def test_starts_with_vix3m():
    out = VixTerm().run("2017-12-29")
    assert out.index[0] == pd.Timestamp("2006-07-17")
    assert not out["vix_slope"].iloc[:1].isna().any()


# lag=1 shifts every feature one session later
def test_lag_one_uses_yesterday():
    same_day = VixTerm().run("2017-12-29")
    lagged = VixTerm(lag=1).run("2017-12-29")
    t = pd.Timestamp("2012-03-15")
    yesterday = same_day.index[same_day.index.get_loc(t) - 1]
    pd.testing.assert_series_equal(lagged.loc[t], same_day.loc[yesterday], check_names=False)
