"""End-to-end runs of experiments/run_quantile.py on fake sources; no network."""

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from macro.config import DEV_END
from macro.data import cache, series
from macro.features.base import INDEX_NAME, Signal

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("run_quantile", ROOT / "experiments/run_quantile.py")
run_quantile = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(run_quantile)


class Fake(Signal):
    """Reads a fake series through ``load``, as real signals do."""

    name = "fake"
    source = "test"
    start_date = pd.Timestamp("2000-01-03")
    release_lag = 0

    def __init__(self, series_name: str = "SIG"):
        self.series_name = series_name

    def build(self, end_date):
        values = series.load(self.series_name, end_date).loc[self.start_date :]
        return values.to_frame("sig").rename_axis(INDEX_NAME)


@pytest.fixture
def sources(tmp_path, monkeypatch):
    """SPX and VIX from seeded data whose volatility follows a slow cycle the VIX sees only
    in part. SIG is noise with a gap in 2005; LEAK is the part of the cycle the VIX misses."""
    rng = np.random.default_rng(0)
    days = pd.bdate_range("1985-01-01", "2017-12-29")
    seen = 0.5 * np.sin(np.arange(len(days)) / 150)
    hidden = 0.4 * np.sin(np.arange(len(days)) / 37)
    vol = 0.01 * np.exp(seen + hidden)
    sig = pd.Series(rng.normal(size=len(days)), days)
    data = {
        "^GSPC": pd.Series(100 * np.exp(np.cumsum(rng.normal(size=len(days)) * vol)), days),
        "^VIX": pd.Series(100 * 0.01 * np.exp(seen) * np.sqrt(252), days),
        "SIG": sig.drop(sig.loc["2005-03":"2005-08"].index),
        "LEAK": pd.Series(hidden, days).shift(-10).ffill(),
    }

    def fetch(source_id, start, end):
        return data[source_id].loc[start:end].astype(float)

    monkeypatch.setattr(cache, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setitem(series.FETCHERS, "yahoo", fetch)
    monkeypatch.setitem(series.FETCHERS, "fake", fetch)
    for name in ("SIG", "LEAK"):
        spec = series.SeriesSpec("fake", name, pd.Timestamp("1999-01-04"), 1, 0)
        monkeypatch.setitem(series.SERIES, name, spec)
    module = types.ModuleType("fake_signal")
    module.Fake = Fake
    monkeypatch.setitem(sys.modules, "fake_signal", module)
    return tmp_path


THRESHOLD = {"horizon": 21, "pinball_reduction": 0.02, "p_value": 0.05}
CONFIG = {
    "signal": "fake_q90",
    "module": "fake_signal",
    "class": "Fake",
    "horizons": [21],
    "threshold": THRESHOLD,
}


@pytest.mark.filterwarnings("ignore:h=:UserWarning")
def test_noise_does_not_meet_the_threshold(sources):
    rows = run_quantile.run(CONFIG, root=sources)
    row = rows.iloc[0]
    assert not row["meets_threshold"]
    assert abs(row["pinball_reduction"]) < 0.03
    assert 0.8 <= row["coverage_baseline"] <= 0.97
    out = pd.read_csv(sources / "results/forecasts/fake_q90_h21.csv", index_col=0, parse_dates=True)
    assert list(out.columns) == ["target", "baseline", "model"]
    assert out.loc["2005-03":"2005-08"].empty  # the gap is dropped from both models
    assert out.index[-1] <= DEV_END
    assert row["n"] == len(out)
    assert (out[["baseline", "model"]] > 0).all().all()


@pytest.mark.filterwarnings("ignore:h=:UserWarning")
def test_a_signal_that_knows_what_the_vix_misses_meets_the_threshold(sources):
    """Sanity check on the scoring: real extra information must show up as a clear win."""
    config = CONFIG | {"signal": "leak_q90", "kwargs": {"series_name": "LEAK"}}
    row = run_quantile.run(config, root=sources).iloc[0]
    assert row["meets_threshold"]
    assert row["pinball_reduction"] > 0.05
    assert row["pinball_model"] < row["pinball_baseline"]


@pytest.mark.filterwarnings("ignore:h=:UserWarning")
def test_rerun_replaces_the_signal_rows_and_keeps_other_signals(sources):
    run_quantile.run(CONFIG, root=sources)
    run_quantile.run(CONFIG | {"signal": "second_q90"}, root=sources)
    run_quantile.run(CONFIG, root=sources)
    table = pd.read_csv(sources / "results/quantile_scorecard.csv")
    assert sorted(table["signal"]) == ["fake_q90", "second_q90"]
    assert not (sources / "results/scorecard.csv").exists()  # the main scorecard is untouched


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"horizon": 21}, "unknown config keys"),
        ({"quantile": 1.5}, "quantile must be"),
        ({"quantile": 1}, "quantile must be"),
        ({"threshold": {"horizon": 21, "qlike_reduction": 0.05, "p_value": 0.05}}, "threshold"),
        ({"threshold": THRESHOLD | {"horizon": 63}}, "not in horizons"),
    ],
)
def test_a_malformed_config_fails_before_any_data_is_read(change, message):
    with pytest.raises(ValueError, match=message):
        run_quantile.check_config(CONFIG | change)
    with pytest.raises(ValueError, match="config needs"):
        run_quantile.check_config({"signal": "x"})


def test_the_committed_config_is_valid():
    config = yaml.safe_load((ROOT / "configs/yield_curve_q90.yaml").read_text())
    run_quantile.check_config(config)
    assert config["quantile"] == 0.9
