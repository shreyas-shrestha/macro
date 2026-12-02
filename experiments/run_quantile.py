"""Score a signal's upper-quantile volatility forecast against the no-signal baseline.

    uv run python experiments/run_quantile.py --config configs/yield_curve_q90.yaml

The optional extension on #12. For each horizon, fits two linear quantile regressions
walk-forward on the same rows: the baseline (log trailing RV, log VIX squared) and the
baseline plus the signal's features. Each forecasts the ``quantile`` (default 0.9) of
annualized realized volatility over the next ``h`` sessions. Development sample only.
Writes

    results/forecasts/<signal>_h<h>.csv   target and both forecasts, in annualized volatility
    results/quantile_scorecard.csv        the run's rows, replaced on rerun

and prints pinball loss and coverage by year.

Scores: pinball loss (lower is better), coverage (share of outcomes at or below the
forecast; the quantile itself is the target) and a Diebold–Mariano test on the pinball
loss difference, which is conservative for nested models.

Config (yaml):
    signal: yield_curve_q90           # name for output files and the scorecard
    module: macro.features.yield_curve
    class: YieldCurve
    features: [t10y2y_level, ...]     # optional; default every column
    horizons: [5, 21, 63]             # optional; default 5, 21, 63
    quantile: 0.9                     # optional; default 0.9
    threshold:                        # posted on the signal's issue before running
      horizon: 21
      pinball_reduction: 0.02
      p_value: 0.05

Unknown or misspelled keys raise before anything runs.
"""

import argparse
import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from macro.backtest.quantile import (
    coverage,
    loss_difference_test,
    pinball_losses,
    walk_forward_quantile,
)
from macro.backtest.report import nw_lag
from macro.backtest.walkforward import BASELINE_COLUMNS, baseline_features
from macro.config import DEV_END, DEV_START, ESTIMATION_START
from macro.data.series import load
from macro.models.target import HORIZONS, forecast_grid, log_returns, realized_variance

ROOT = Path(__file__).resolve().parents[1]
CONFIG_KEYS = {"signal", "module", "class", "kwargs", "features", "horizons", "quantile"}
THRESHOLD_KEYS = {"horizon", "pinball_reduction", "p_value"}
DEFAULT_QUANTILE = 0.9


def check_config(config: dict) -> None:
    """Raise ``ValueError`` on a malformed config, before any data is read."""
    unknown = config.keys() - CONFIG_KEYS - {"threshold"}
    if unknown:
        raise ValueError(f"unknown config keys {sorted(unknown)}")
    missing = {"signal", "module", "class"} - config.keys()
    if missing:
        raise ValueError(f"config needs {sorted(missing)}")
    tau = config.get("quantile", DEFAULT_QUANTILE)
    if not isinstance(tau, float) or not 0 < tau < 1:
        raise ValueError(f"quantile must be a number strictly between 0 and 1, got {tau!r}")
    horizons = config.get("horizons", list(HORIZONS))
    threshold = config.get("threshold")
    if threshold is not None:
        if not isinstance(threshold, dict) or threshold.keys() != THRESHOLD_KEYS:
            raise ValueError(f"threshold needs exactly {sorted(THRESHOLD_KEYS)}")
        if threshold["horizon"] not in horizons:
            raise ValueError(
                f"threshold horizon {threshold['horizon']} is not in horizons {horizons}"
            )


def by_year(out: pd.DataFrame, tau: float) -> pd.DataFrame:
    """Mean pinball loss and coverage of both forecasts for each calendar year."""
    losses = pd.DataFrame(
        {
            "baseline": pinball_losses(out["baseline"], out["target"], tau),
            "model": pinball_losses(out["model"], out["target"], tau),
            "cover_baseline": out["target"] <= out["baseline"],
            "cover_model": out["target"] <= out["model"],
        },
        index=out.index,
    )
    table = losses.groupby(losses.index.year).mean()
    table.insert(0, "n", losses.groupby(losses.index.year).size())
    table.insert(3, "reduction", 1 - table["model"] / table["baseline"])
    return table


def update_scorecard(path: Path, signal: str, rows: list[dict]) -> pd.DataFrame:
    """Replace ``signal``'s rows in the quantile scorecard at ``path`` and return the table."""
    new = pd.DataFrame(rows)
    new.insert(0, "signal", signal)
    if path.exists():
        old = pd.read_csv(path)
        new = pd.concat([old[old["signal"] != signal], new], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(path, index=False, float_format="%.6g")
    return new


def run(config: dict, root: Path = ROOT) -> pd.DataFrame:
    """Score the signal in ``config``; return the run's scorecard rows."""
    check_config(config)
    name = config["signal"]
    tau = config.get("quantile", DEFAULT_QUANTILE)
    horizons = config.get("horizons", list(HORIZONS))
    threshold = config.get("threshold")

    cls = getattr(importlib.import_module(config["module"]), config["class"])
    frame = cls(**config.get("kwargs", {})).run(DEV_END)
    signal = frame[config.get("features", list(frame.columns))]
    clashes = sorted(set(signal.columns) & set(BASELINE_COLUMNS))
    if clashes:
        raise ValueError(f"feature names clash with the baseline: {clashes}")
    returns = log_returns(load("SPX", DEV_END)).loc[ESTIMATION_START:]
    features = baseline_features(returns, load("VIX", DEV_END)).join(signal, how="left")
    # Both models train and forecast on the same rows: those where every feature exists.
    shared_rows = features.notna().all(axis=1)
    baseline = features[BASELINE_COLUMNS].where(shared_rows)

    # Fit every horizon before writing anything, so a failure leaves no partial output.
    fitted = {}
    for h in horizons:
        grid = forecast_grid(returns, h, DEV_START, DEV_END)
        out = pd.DataFrame(
            {
                "target": np.sqrt(realized_variance(returns, h).loc[grid]),
                "baseline": walk_forward_quantile(baseline, returns, grid, h, tau),
                "model": walk_forward_quantile(features, returns, grid, h, tau),
            }
        ).dropna()
        if out.empty:
            raise ValueError(f"{name}, h = {h}: no decision date has forecasts from both models")
        fitted[h] = out

    rows = []
    for h, out in fitted.items():
        path = root / "results" / "forecasts" / f"{name}_h{h}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        out.rename_axis("decision_date").to_csv(path, float_format="%.8g")

        base_loss = pinball_losses(out["baseline"], out["target"], tau)
        model_loss = pinball_losses(out["model"], out["target"], tau)
        t_stat, p_value = loss_difference_test(base_loss, model_loss, nw_lag(h))
        row = {
            "quantile": tau,
            "horizon": h,
            "n": len(out),
            "start": out.index[0].date(),
            "end": out.index[-1].date(),
            "pinball_baseline": base_loss.mean(),
            "pinball_model": model_loss.mean(),
            # Share of the baseline's pinball loss removed: 0.05 is 5% lower.
            "pinball_reduction": 1 - model_loss.mean() / base_loss.mean(),
            "coverage_baseline": coverage(out["baseline"], out["target"]),
            "coverage_model": coverage(out["model"], out["target"]),
            "dm_t": t_stat,
            "dm_p": p_value,
            "nw_lag": nw_lag(h),
        }
        if threshold is not None and h == threshold["horizon"]:
            row["meets_threshold"] = bool(
                row["pinball_reduction"] >= threshold["pinball_reduction"]
                and row["dm_p"] < threshold["p_value"]
            )
        rows.append(row)
        print(f"\n=== {name} vs baseline, h = {h}: pinball loss and coverage by year ===")
        print(by_year(out, tau).round(4).to_string())

    table = update_scorecard(root / "results" / "quantile_scorecard.csv", name, rows)
    return table[table["signal"] == name]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", required=True, help="path to configs/<signal>_q90.yaml")
    args = parser.parse_args()
    rows = run(yaml.safe_load(Path(args.config).read_text()))
    print("\n=== quantile scorecard ===")
    print(rows.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
