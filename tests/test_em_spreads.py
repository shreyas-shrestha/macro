import numpy as np
import pandas as pd
import pytest

from macro.data import cache, series
from macro.data.calendar import nyse_sessions
from macro.features.em_spreads import COUNTRIES, MIN_COUNTRIES, EmSpreads, dispersion
from macro.features.testing import assert_no_lookahead

END = pd.Timestamp("2017-12-29")
# BCRP dates values on every weekday, US and Peruvian holidays included.
OBS = pd.bdate_range("1998-01-02", END)
RNG = np.random.default_rng(17)
NAMES = ("EM", "LATAM", *COUNTRIES)
RAW = {
    name: pd.Series(
        np.exp(np.log(300 + 40 * i) + np.cumsum(RNG.normal(0, 0.01, len(OBS)))), index=OBS
    )
    for i, name in enumerate(NAMES)
}
HOLIDAY = pd.Timestamp("2008-07-04")  # NYSE closed, BCRP has a value
RAW["EM"][HOLIDAY] = 9999.0
GAP_SHORT = pd.bdate_range("2010-03-01", "2010-03-02")  # 2 sessions: carried
GAP_LONG = pd.bdate_range("2011-05-02", "2011-05-13")  # 10 sessions: not carried
RAW["EM"][GAP_SHORT] = np.nan
RAW["EM"][GAP_LONG] = np.nan
CODES = {series.SERIES[f"EMBIG_{name}"].source_id: name for name in NAMES}


@pytest.fixture(autouse=True)
def fake_bcrp(tmp_path, monkeypatch):
    """Serve RAW through the real ``load``: stamped by observation date, lagged, cached."""

    def fetch(code, start, end):
        return RAW[CODES[code]].loc[start:end]

    monkeypatch.setattr(cache, "CACHE_DIR", tmp_path)
    monkeypatch.setitem(series.FETCHERS, "bcrp", fetch)


def test_no_lookahead():
    assert_no_lookahead(EmSpreads(), cutoffs=["2001-12-31", "2008-09-15", "2014-12-31"])


def test_value_observed_on_s_enters_two_sessions_later():
    out = EmSpreads().run(END)
    sessions = nyse_sessions("2000-01-03", END)
    s = pd.Timestamp("2005-03-07")
    pos = sessions.get_loc(s)
    assert out.loc[sessions[pos + 2], "embig_em_level"] == RAW["EM"][s]
    assert out.loc[sessions[pos + 1], "embig_em_level"] != RAW["EM"][s]


def test_value_dated_on_a_nyse_holiday_is_never_used_early():
    out = EmSpreads().run(END)["embig_em_level"]
    # Thu 3 Jul -> Tue 8 Jul. Fri 4 Jul (closed) and Mon 7 Jul both -> Wed 9 Jul; latest wins.
    assert out[pd.Timestamp("2008-07-08")] == RAW["EM"][pd.Timestamp("2008-07-03")]
    assert out[pd.Timestamp("2008-07-09")] == RAW["EM"][pd.Timestamp("2008-07-07")]
    assert not (out == 9999.0).any()


def test_short_gaps_are_carried_long_gaps_are_not():
    out = EmSpreads().run(END)["embig_em_level"]
    sessions = out.index
    last_before_short = RAW["EM"][pd.Timestamp("2010-02-26")]
    first_gap = sessions[sessions.get_loc(pd.Timestamp("2010-03-01")) + 2]
    assert out[first_gap] == last_before_short
    long_mid = sessions[sessions.get_loc(pd.Timestamp("2011-05-09")) + 2]
    assert np.isnan(out[long_mid])


def test_change_and_zscore_use_only_past_values():
    out = EmSpreads().run(END)
    level = series.load("EMBIG_EM", END)
    t = pd.Timestamp("2009-06-01")
    pos = level.index.get_loc(t)
    assert out.loc[t, "embig_em_change_20"] == pytest.approx(level.iloc[pos] - level.iloc[pos - 20])
    window = level.iloc[pos - 252 : pos]
    expected = (level.iloc[pos] - window.mean()) / window.std()
    assert out.loc[t, "embig_em_z_252"] == pytest.approx(expected)


def test_latam_level_is_the_loaded_series():
    out = EmSpreads().run(END)
    t = pd.Timestamp("2009-06-01")
    assert out.loc[t, "embig_latam_level"] == series.load("EMBIG_LATAM", END)[t]


def test_dispersion_matches_hand_calculation():
    out = EmSpreads().run(END)
    t = pd.Timestamp("2009-06-01")
    loaded = pd.DataFrame({c: series.load(f"EMBIG_{c}", END) for c in COUNTRIES})
    pos = loaded.index.get_loc(t)
    changes = np.log(loaded.iloc[pos]) - np.log(loaded.iloc[pos - 20])
    assert out.loc[t, "embig_dispersion"] == pytest.approx(changes.std(ddof=1))


def test_dispersion_needs_enough_countries():
    index = pd.RangeIndex(25)
    frame = pd.DataFrame(
        {f"c{i}": np.linspace(100, 200 + 10 * i, 25) for i in range(MIN_COUNTRIES)}, index=index
    )
    assert dispersion(frame).iloc[-1] > 0
    frame.iloc[-1, 0] = np.nan
    assert np.isnan(dispersion(frame).iloc[-1])


def test_dispersion_ignores_spread_levels():
    index = pd.RangeIndex(25)
    base = pd.DataFrame({f"c{i}": np.linspace(100, 150, 25) for i in range(6)}, index=index)
    scaled = base.copy()
    scaled["c0"] *= 30  # a country near default: same moves, 30x the level
    assert dispersion(scaled).iloc[-1] == pytest.approx(dispersion(base).iloc[-1])


def test_features_start_populated_on_start_date():
    out = EmSpreads().run(END)
    assert out.index[0] == EmSpreads.start_date
    assert out.iloc[0].notna().all()
    assert 3 <= out.shape[1] <= 6


def test_holdout_is_locked():
    with pytest.raises(ValueError, match="holdout"):
        EmSpreads().run("2018-01-02")
