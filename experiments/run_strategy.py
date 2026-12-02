"""Vol-targeting strategy on a variance forecast file, on one aligned sample (#19).

    uv run python experiments/run_strategy.py --forecast results/baselines.csv --horizon 21
    uv run python experiments/run_strategy.py --forecast results/forecasts/<name>_h<h>.csv

Every forecast column in the file (a signal file's baseline, model and baseline+<refs>
forecasts; or, for the baselines file, rv, har, garch and vix at --horizon), the GARCH and
VIX benchmarks from --benchmarks at the same horizon, and buy-and-hold SPY all run on
exactly the same decision dates: the month-ends where the file has every forecast, less
any trailing month-end whose holding period would run past 2017. A benchmark missing on
any of those dates is an error, never a shorter sample.

The rule is fixed (research/strategy.md): SPY weight = 10% / forecast vol, capped at 1.5x,
decided at each month-end, executed one session later, cash or borrowing at lagged DTB3,
SPY total returns, costs at 0, 5 and 10 bps per unit turnover. Forecast files are
accepted at any horizon the repo writes (5, 21, 63, 126, 252); the rebalance is monthly
whatever the forecast horizon. Benchmarks must exist at the file's horizon
(results/baselines.csv has 5, 21 and 63); otherwise the run stops, or pass
--benchmarks none.

Writes the file's rows of results/strategy.csv (replaced on rerun) and prints them, with
each strategy's difference from the file's own baseline forecast when it has one.
"""

import argparse
from pathlib import Path

import pandas as pd

from macro.data.series import load
from macro.strategy.costs import DEFAULT_BPS, SENSITIVITY_BPS
from macro.strategy.forecasts import read_forecasts, restrict
from macro.strategy.metrics import summary_table
from macro.strategy.vol_target import (
    EXECUTION_LAG,
    MAX_LEVERAGE,
    TARGET_VOL,
    cash_returns,
    holdable,
    simulate,
    target_weights,
)

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_MODELS = ("garch", "vix")
SAMPLE = ["first_decision", "last_decision", "rebalances", "start", "end"]
COMPARED = ["ann_return", "ann_vol", "sharpe", "max_drawdown", "worst_month", "turnover"]


def market_data() -> tuple[pd.Series, pd.Series]:
    """SPY total returns and cash returns per NYSE session, development period only."""
    asset = load("SPY_TR").pct_change(fill_method=None).rename("spy")
    cash = cash_returns(load("DTB3")).reindex(asset.index)
    return asset, cash


def _key(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path)


def run(
    forecast_path: str | Path,
    horizon: int | None = None,
    benchmarks: str | Path | None = "default",
    root: Path = ROOT,
) -> pd.DataFrame:
    """Backtest the file's forecasts, the aligned benchmarks and buy-and-hold.

    ``benchmarks`` is a baselines file (``"default"``: ``root/results/baselines.csv``) or
    None. It is skipped when the forecast file already holds the GARCH and VIX forecasts.
    """
    forecast_path = Path(forecast_path)
    source = read_forecasts(forecast_path, horizon)
    asset, cash = market_data()
    dates = holdable(source.values.index, asset.index)
    dropped = source.values.index.difference(dates)
    forecasts = {
        (label, _key(forecast_path, root)): source.values.loc[dates, label]
        for label in source.values.columns
    }

    if benchmarks == "default":
        benchmarks = root / "results" / "baselines.csv"
    clash = set(BENCHMARK_MODELS) & set(source.values.columns)
    if benchmarks is not None and clash != set(BENCHMARK_MODELS):
        if clash:
            raise ValueError(f"forecast labels {sorted(clash)} clash with the benchmarks")
        try:
            bench = read_forecasts(benchmarks, source.horizon).values[list(BENCHMARK_MODELS)]
        except ValueError as err:
            raise ValueError(
                f"benchmarks need GARCH and VIX forecasts at h = {source.horizon} to match "
                f"{forecast_path.name} ({err}); pass benchmarks=None (--benchmarks none) to "
                "run without them"
            ) from err
        bench_key = f"{_key(Path(benchmarks), root)} (h={source.horizon})"
        bench = restrict(bench, dates, bench_key)
        for label in BENCHMARK_MODELS:
            forecasts[(label, bench_key)] = bench[label]

    results, origin = {}, {}
    for (label, where), variance in forecasts.items():
        weights = target_weights(variance)
        for bps in SENSITIVITY_BPS:
            results[(f"vol_target:{label}", bps)] = simulate(weights, asset, cash, bps)
        origin[f"vol_target:{label}"] = where
    hold = pd.Series(1.0, index=dates)
    for bps in SENSITIVITY_BPS:
        results[("buy_and_hold", bps)] = simulate(hold, asset, cash, bps)
    origin["buy_and_hold"] = "SPY_TR"

    key = _key(forecast_path, root)
    table = summary_table(results)
    if len(table[SAMPLE].drop_duplicates()) != 1:  # every row on the same months
        raise RuntimeError("strategies ended up on different samples")
    table.insert(0, "forecast_file", key)
    table.insert(1, "horizon", source.horizon)
    table.insert(2, "forecast_source", table["strategy"].map(origin))
    table = table.assign(
        dropped_trailing=";".join(str(d.date()) for d in dropped),
        target_vol=TARGET_VOL,
        max_leverage=MAX_LEVERAGE,
        execution_lag=EXECUTION_LAG,
    )

    path = root / "results" / "strategy.csv"
    if path.exists():
        old = pd.read_csv(path)
        mine = old["forecast_file"].eq(key)
        if "horizon" in old:
            mine &= old["horizon"].eq(source.horizon)
        table_all = pd.concat([old[~mine], table], ignore_index=True)
    else:
        table_all = table
    path.parent.mkdir(parents=True, exist_ok=True)
    table_all.to_csv(path, index=False, float_format="%.6g")
    return table


def differences(table: pd.DataFrame, reference: str = "vol_target:baseline") -> pd.DataFrame:
    """Each strategy minus ``reference`` at the same cost; empty if there is no reference."""
    if reference not in set(table["strategy"]):
        return pd.DataFrame()
    ref = table[table["strategy"] == reference].set_index("cost_bps")[COMPARED]
    rows = []
    for name, group in table[table["strategy"] != reference].groupby("strategy", sort=False):
        delta = group.set_index("cost_bps")[COMPARED] - ref
        rows.append(delta.assign(strategy=f"{name} - {reference}").reset_index())
    return pd.concat(rows, ignore_index=True)[["strategy", "cost_bps", *COMPARED]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--forecast", required=True, help="a run_signal *_h<h>.csv or baselines")
    parser.add_argument("--horizon", type=int, help="horizon to read from the baselines file")
    parser.add_argument(
        "--benchmarks",
        default="default",
        help="baselines file for the aligned GARCH and VIX benchmarks (default "
        "results/baselines.csv); 'none' to skip",
    )
    args = parser.parse_args()
    benchmarks = None if args.benchmarks.lower() == "none" else args.benchmarks
    table = run(args.forecast, args.horizon, benchmarks)

    first = table.iloc[0]
    print(
        f"Aligned sample (every row): decisions {first['first_decision']} .. "
        f"{first['last_decision']}, {first['rebalances']} rebalances, held "
        f"{first['start']} .. {first['end']}; forecast horizon h = {first['horizon']}"
    )
    if first["dropped_trailing"]:
        print(f"Dropped trailing decision(s) held past 2017: {first['dropped_trailing']}")
    shown = [
        "strategy",
        "forecast_source",
        "cost_bps",
        "ann_return",
        "ann_vol",
        "sharpe",
        "max_drawdown",
        "worst_month",
        "turnover",
        "avg_weight",
        "share_capped",
    ]
    print(table[shown].round(4).to_string(index=False))
    delta = differences(table)
    if not delta.empty:
        print(
            f"\nDifferences from vol_target:baseline on the same months ({DEFAULT_BPS:g} bps "
            "is the default cost):"
        )
        print(delta.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
