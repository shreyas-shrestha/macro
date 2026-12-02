"""End-to-end runs of experiments/run_strategy.py on fake SPY and DTB3 sources; no network."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from macro.config import DEV_END
from macro.data import cache, series
from macro.data.calendar import nyse_sessions

SPEC = importlib.util.spec_from_file_location(
    "run_strategy", Path(__file__).resolve().parents[1] / "experiments" / "run_strategy.py"
)
run_strategy = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(run_strategy)

DAYS = nyse_sessions(pd.Timestamp("1993-01-29"), pd.Timestamp("2017-12-29"))
MONTH_ENDS = pd.DatetimeIndex(DAYS.to_series().groupby(DAYS.to_period("M")).max())
# Last month-end whose h-session target ends by 2017-12-31, as forecast_grid gives.
GRID_END = {
    5: "2017-11-30",
    21: "2017-10-31",
    63: "2017-09-29",
    126: "2017-06-30",
    252: "2016-11-30",
}


def grid(h, start="2000-01-01"):
    return MONTH_ENDS[(MONTH_ENDS >= start) & (MONTH_ENDS <= GRID_END[h])]


@pytest.fixture
def sources(tmp_path, monkeypatch, no_network):
    """Fake SPY adjusted closes, DTB3 and a baselines file; records requested end dates."""
    rng = np.random.default_rng(0)
    spy = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, len(DAYS)))), DAYS)
    bill = pd.Series(2.0 + np.sin(np.arange(len(DAYS)) / 500), DAYS)
    requests = []

    def fetch(source_id, start, end):
        requests.append(end)
        return {"SPY": spy, "DTB3": bill}[source_id].loc[start:end].astype(float)

    monkeypatch.setattr(cache, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setitem(series.FETCHERS, "yahoo_adjusted", fetch)
    monkeypatch.setitem(series.FETCHERS, "fred", fetch)
    rows = [
        {"decision_date": d, "horizon": h, "model": m, "forecast": f * (1 + h / 100), "target": 0}
        for h in (5, 21, 63)
        for d in grid(h)
        for m, f in (("garch", 0.02), ("vix", 0.03))
    ]
    (tmp_path / "results" / "forecasts").mkdir(parents=True)
    pd.DataFrame(rows).to_csv(tmp_path / "results" / "baselines.csv", index=False)
    return tmp_path, requests


def signal_file(root, h, start="2009-01-01"):
    """A run_signal-style file starting later than the baselines, as real signals do."""
    dates = grid(h, start)
    rng = np.random.default_rng(h)
    frame = pd.DataFrame(
        {
            "target": rng.uniform(0.01, 0.1, len(dates)),
            "baseline_log": -3.0,
            "baseline_variance": rng.uniform(0.01, 0.05, len(dates)),
            "model_log": -3.0,
            "model_variance": rng.uniform(0.01, 0.05, len(dates)),
        },
        index=dates,
    )
    path = root / "results" / "forecasts" / f"sig_h{h}.csv"
    frame.rename_axis("decision_date").to_csv(path)
    return path


def test_baselines_run_writes_every_strategy_at_every_cost_and_stays_in_development(sources):
    root, requests = sources
    table = run_strategy.run(root / "results" / "baselines.csv", horizon=21, root=root)
    assert set(table["strategy"]) == {"vol_target:garch", "vol_target:vix", "buy_and_hold"}
    assert sorted(set(table["cost_bps"])) == [0.0, 5.0, 10.0]
    assert all(end <= DEV_END for end in requests)
    assert table["end"].max() <= DEV_END.date()
    assert len(table[run_strategy.SAMPLE].drop_duplicates()) == 1
    garch = table.query("strategy == 'vol_target:garch' and cost_bps == 0").iloc[0]
    assert garch["avg_weight"] == pytest.approx(0.1 / np.sqrt(0.02 * 1.21))
    written = pd.read_csv(root / "results" / "strategy.csv")
    assert len(written) == 9 and set(written["forecast_file"]) == {"results/baselines.csv"}


@pytest.mark.parametrize("h", [5, 21, 63])
def test_signal_file_baseline_model_benchmarks_and_buy_and_hold_share_one_sample(sources, h):
    root, requests = sources
    table = run_strategy.run(signal_file(root, h), root=root)
    assert set(table["strategy"]) == {
        "vol_target:baseline",
        "vol_target:model",
        "vol_target:garch",
        "vol_target:vix",
        "buy_and_hold",
    }
    sample = table[run_strategy.SAMPLE].drop_duplicates()
    assert len(sample) == 1  # identical decision dates, rebalances and holding window
    first, last = grid(h, "2009-01-01")[[0, -1]]
    assert sample["first_decision"].item() == first.date()  # benchmarks cut to the signal
    expected_last = last if h != 5 else grid(h)[-2]  # h=5's 2017-11-30 is held into 2018
    assert sample["last_decision"].item() == expected_last.date()
    assert (table["dropped_trailing"] == ("2017-11-30" if h == 5 else "")).all() or (
        h != 5 and table["dropped_trailing"].isna().all()
    )
    assert set(table["horizon"]) == {h}
    bench = table[table["strategy"].isin(["vol_target:garch", "vol_target:vix"])]
    assert set(bench["forecast_source"]) == {f"results/baselines.csv (h={h})"}
    assert all(end <= DEV_END for end in requests)
    delta = run_strategy.differences(table)
    assert set(delta["strategy"]) == {
        f"{s} - vol_target:baseline"
        for s in ("vol_target:model", "vol_target:garch", "vol_target:vix", "buy_and_hold")
    }


def test_benchmarks_missing_any_signal_month_is_an_error(sources):
    root, _ = sources
    bench = pd.read_csv(root / "results" / "baselines.csv", parse_dates=["decision_date"])
    short = bench[bench["decision_date"] <= "2015-12-31"]
    short.to_csv(root / "results" / "short.csv", index=False)
    with pytest.raises(ValueError, match="same months"):
        run_strategy.run(
            signal_file(root, 21), benchmarks=root / "results" / "short.csv", root=root
        )


def test_benchmarks_can_be_skipped(sources):
    root, _ = sources
    table = run_strategy.run(signal_file(root, 21), benchmarks=None, root=root)
    assert set(table["strategy"]) == {"vol_target:baseline", "vol_target:model", "buy_and_hold"}


def test_rerun_replaces_only_that_file_and_horizons_rows(sources):
    root, _ = sources
    (root / "results" / "strategy.csv").write_text(
        "forecast_file,horizon,strategy\nother.csv,21,x\nresults/baselines.csv,5,y\n"
    )
    for _ in range(2):
        run_strategy.run(root / "results" / "baselines.csv", horizon=21, root=root)
    written = pd.read_csv(root / "results" / "strategy.csv")
    assert (written["forecast_file"] == "other.csv").sum() == 1
    assert (
        (written["forecast_file"] == "results/baselines.csv") & (written["horizon"] == 5)
    ).sum() == 1
    assert (
        (written["forecast_file"] == "results/baselines.csv") & (written["horizon"] == 21)
    ).sum() == 9


@pytest.mark.parametrize("h", [126, 252])
def test_long_horizon_files_need_benchmarks_at_their_own_horizon(sources, h):
    root, requests = sources
    path = signal_file(root, h)
    # results/baselines.csv has h = 5, 21, 63 only: no silent substitution of another horizon.
    with pytest.raises(ValueError, match=f"h = {h}"):
        run_strategy.run(path, root=root)
    table = run_strategy.run(path, benchmarks=None, root=root)
    sample = table[run_strategy.SAMPLE].drop_duplicates()
    assert len(sample) == 1 and set(table["horizon"]) == {h}
    assert sample["last_decision"].item() == pd.Timestamp(GRID_END[h]).date()
    assert all(end <= DEV_END for end in requests)

    # With benchmarks at the same horizon, they join the aligned sample.
    bench = pd.read_csv(root / "results" / "baselines.csv")
    extra = pd.DataFrame(
        [
            {"decision_date": d.date(), "horizon": h, "model": m, "forecast": 0.03, "target": 0}
            for d in grid(h)
            for m in ("garch", "vix")
        ]
    )
    pd.concat([bench, extra]).to_csv(root / "results" / "long.csv", index=False)
    aligned = run_strategy.run(path, benchmarks=root / "results" / "long.csv", root=root)
    assert {"vol_target:garch", "vol_target:vix"} <= set(aligned["strategy"])
    assert len(aligned[run_strategy.SAMPLE].drop_duplicates()) == 1
