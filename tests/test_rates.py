import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from macro.config import DEV_END
from macro.data.calendar import nyse_sessions
from macro.data.pit import align
from macro.features.base import INDEX_NAME
from macro.features.rates import COLUMNS, Rates
from macro.features.testing import assert_no_lookahead

ROOT = Path(__file__).resolve().parents[1]
HISTORY_START = pd.Timestamp("1998-01-02")
CUTOFFS = ["2000-06-30", "2005-10-11", "2010-12-31"]
T = pd.Timestamp("2010-06-15")


def synthetic_raw(seed: int, start_level: float) -> pd.Series:
    """A random walk stamped on weekdays, with a few missing observations."""
    days = pd.bdate_range(HISTORY_START, DEV_END)
    rng = np.random.default_rng(seed)
    values = start_level + rng.normal(0.0, 0.05, len(days)).cumsum()
    values[rng.choice(len(days), 40, replace=False)] = np.nan
    return pd.Series(values, index=days)


RAW = {
    "DGS10": synthetic_raw(2, 5.0),
    "T10Y2Y": synthetic_raw(1, 1.0),
    "T10Y3M": synthetic_raw(3, 1.5),
}


def loader(name: str, end_date: pd.Timestamp) -> pd.Series:
    """Stand-in for ``macro.data.series.load``: same alignment, no network."""
    sessions = nyse_sessions(HISTORY_START, end_date).rename(INDEX_NAME)
    return align(RAW[name].loc[:end_date], sessions, 1, 3).rename(name)


@pytest.fixture(scope="module")
def full() -> pd.DataFrame:
    return Rates(loader).run(DEV_END)


def test_no_lookahead():
    assert_no_lookahead(Rates(loader), cutoffs=CUTOFFS)


def test_columns_and_range(full):
    assert tuple(full.columns) == COLUMNS
    assert len(COLUMNS) == 6
    assert full.index[0] == pd.Timestamp("2000-01-03")
    assert full.index[-1] <= DEV_END
    assert (full.dtypes == np.float64).all()


def test_windows_are_full_at_start(full):
    assert full.iloc[0].notna().all()


def test_levels_and_changes_match_definitions(full):
    for series_name, prefix in [("T10Y2Y", "t10y2y"), ("T10Y3M", "t10y3m")]:
        series = loader(series_name, DEV_END)
        pos = series.index.get_loc(T)
        assert full.at[T, f"{prefix}_level"] == series.iloc[pos]
        assert full.at[T, f"{prefix}_change_21"] == pytest.approx(
            series.iloc[pos] - series.iloc[pos - 21]
        )

    ten_year = loader("DGS10", DEV_END)
    pos = ten_year.index.get_loc(T)
    assert full.at[T, "dgs10_change_21"] == pytest.approx(
        ten_year.iloc[pos] - ten_year.iloc[pos - 21]
    )


def test_vol_matches_definition(full):
    """Sample std of the 21 daily changes ending at t, which span 22 levels."""
    ten_year = loader("DGS10", DEV_END)
    pos = ten_year.index.get_loc(T)
    levels = ten_year.iloc[pos - 21 : pos + 1].to_numpy()
    changes = levels[1:] - levels[:-1]
    assert len(changes) == 21
    expected = np.sqrt(((changes - changes.mean()) ** 2).sum() / 20)
    assert full.at[T, "dgs10_vol_21"] == pytest.approx(expected)


def test_each_feature_reads_only_its_own_series():
    """Shifting one input by a constant moves that input's level and nothing else."""
    base = Rates(loader).run(T)

    def shifted(name, end_date):
        return loader(name, end_date) + (1.0 if name == "T10Y3M" else 0.0)

    moved = Rates(shifted).run(T)
    assert moved["t10y3m_level"].sub(base["t10y3m_level"]).to_numpy() == pytest.approx(1.0)
    others = [c for c in COLUMNS if c != "t10y3m_level"]
    pd.testing.assert_frame_equal(moved[others], base[others])


def test_carried_value_gives_zero_then_two_day_change():
    """A missing day (bond holiday) is carried: change 0, then a two-day change, both kept."""
    levels = pd.Series(
        5.0 + 0.01 * np.arange(60.0) ** 1.5, pd.bdate_range("2010-03-01", periods=60)
    )
    missing = levels.index[40]
    raw = levels.drop(missing)
    sessions = nyse_sessions(levels.index[0], levels.index[-1]).rename(INDEX_NAME)

    def holiday(name, end_date):
        return align(raw.loc[:end_date], sessions[sessions <= end_date], 1, 3).rename(name)

    signal = Rates(holiday)
    signal.start_date = sessions[30]
    end = sessions[-1]
    out = signal.run(end)

    ten_year = holiday("DGS10", end)
    usable = sessions[sessions.get_loc(missing) + 1]  # lag 1: the session it would enter
    changes = ten_year.diff()
    assert changes.loc[usable] == 0.0
    two_day = levels.iloc[41] - levels.iloc[39]
    assert changes.shift(-1).loc[usable] == pytest.approx(two_day)
    assert out["dgs10_vol_21"].notna().all()
    after = sessions[sessions.get_loc(usable) + 1]
    window = changes.loc[:after].iloc[-21:]
    assert (window == 0.0).sum() == 1
    assert out.at[after, "dgs10_vol_21"] == pytest.approx(window.std())


def test_empty_before_start():
    frame = Rates(loader).run("1999-12-31")
    assert frame.empty
    assert tuple(frame.columns) == COLUMNS


def test_holdout_is_refused():
    with pytest.raises(ValueError, match="holdout"):
        Rates().run("2018-01-02")


def test_committed_config_passes_check_config():
    spec = importlib.util.spec_from_file_location(
        "run_signal", ROOT / "experiments" / "run_signal.py"
    )
    run_signal = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_signal)

    config = yaml.safe_load((ROOT / "configs" / "rates.yaml").read_text())
    entries = run_signal.check_config(config)

    assert config["signal"] == Rates.name
    assert entries == [
        {"module": "macro.features.rates", "class": "Rates", "features": list(COLUMNS)}
    ]
    assert getattr(importlib.import_module(entries[0]["module"]), entries[0]["class"]) is Rates
    assert config["horizons"] == [5, 21, 63]
    assert config["threshold"] == {"horizon": 21, "qlike_reduction": 0.05, "clark_west_p": 0.10}
