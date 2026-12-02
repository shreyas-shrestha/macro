"""Variance forecasts for the strategy, read from the project's forecast files (#19).

Two layouts are accepted:

- ``results/forecasts/<name>_h<h>.csv`` written by ``experiments/run_signal.py`` at any
  horizon it produces (5, 21, 63, 126, 252, ...): one column ``<label>_variance`` per
  model (``baseline``, ``model``, ``baseline+<refs>``); the horizon comes from the name;
- ``results/baselines.csv`` written by ``experiments/run_baselines.py``: long format with
  ``horizon``, ``model`` and ``forecast``; the caller picks the horizon.

The forecast horizon is what the forecast measures; the strategy still decides and
rebalances monthly and uses whichever forecast the file holds at each month-end.

Only forecast columns are returned. The realized ``target`` (future variance) and the
``*_log`` columns are never read into the strategy.
"""

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from macro.config import DEV_END

SIGNAL_FILE = re.compile(r"^.+_h(?P<horizon>\d+)(?P<holdout>_holdout)?\.csv$")
LONG_COLUMNS = {"horizon", "model", "forecast"}


@dataclass(frozen=True)
class Forecasts:
    path: Path
    horizon: int
    values: pd.DataFrame  # annualized variance; index decision_date, one column per label


def read_forecasts(path: str | Path, horizon: int | None = None) -> Forecasts:
    """Read a forecast file; for the long baselines layout ``horizon`` selects the rows.

    Raises ``ValueError`` for an unrecognized layout, a horizon that is not a positive
    integer or is absent from a long-format file, holdout
    files or dates, duplicate or missing decision dates, and gaps inside the dates every
    forecast covers. Leading and trailing dates where some forecast is missing are dropped,
    so every column covers the same decision dates.
    """
    path = Path(path)
    try:
        frame = pd.read_csv(path, parse_dates=["decision_date"]).set_index("decision_date")
    except ValueError as err:
        raise ValueError(f"{path.name}: not a forecast file ({err})") from err
    if frame.index.isna().any():
        raise ValueError(f"{path.name}: missing decision dates")

    if horizon is not None and (
        isinstance(horizon, bool) or int(horizon) != horizon or horizon < 1
    ):
        raise ValueError(f"{path.name}: horizon must be a positive integer, got {horizon!r}")

    if LONG_COLUMNS <= set(frame.columns):
        if horizon is None:
            raise ValueError(f"{path.name}: long-format file; choose a horizon")
        rows = frame.loc[frame["horizon"] == horizon]
        if rows.empty:
            raise ValueError(f"{path.name}: no {horizon}-session forecasts")
        if rows.reset_index().duplicated(["decision_date", "model"]).any():
            raise ValueError(f"{path.name}: duplicate (decision_date, model) rows")
        out = rows.pivot(columns="model", values="forecast")
    else:
        match = SIGNAL_FILE.match(path.name)
        if match is None:
            raise ValueError(f"{path.name}: expected <name>_h<horizon>.csv or the baselines file")
        if match["holdout"]:
            raise ValueError(f"{path.name}: holdout forecasts are not used here")
        file_horizon = int(match["horizon"])
        if file_horizon < 1:
            raise ValueError(f"{path.name}: horizon must be a positive integer")
        if horizon is not None and horizon != file_horizon:
            raise ValueError(f"{path.name}: file horizon {file_horizon}, asked for {horizon}")
        horizon = file_horizon
        if frame.index.has_duplicates:
            raise ValueError(f"{path.name}: duplicate decision dates")
        columns = [c for c in frame.columns if c.endswith("_variance")]
        if not columns:
            raise ValueError(f"{path.name}: no *_variance columns")
        out = frame[columns].rename(columns=lambda c: c.removesuffix("_variance"))

    out = out.sort_index().astype(float)
    out.columns.name = None
    out.index.name = "decision_date"
    if out.index.max() > DEV_END:
        raise ValueError(f"{path.name}: decision dates after {DEV_END.date()} (holdout)")
    complete = out.notna().all(axis=1)
    if not complete.any():
        raise ValueError(f"{path.name}: no decision date has every forecast")
    first, last = complete.idxmax(), complete[::-1].idxmax()
    out = out.loc[first:last]
    if out.isna().any().any():
        raise ValueError(f"{path.name}: missing forecasts inside {first.date()}..{last.date()}")
    return Forecasts(path=path, horizon=horizon, values=out)


def restrict(forecasts: pd.DataFrame, dates: pd.DatetimeIndex, name: str) -> pd.DataFrame:
    """``forecasts`` on exactly ``dates``; raises if any date or value is missing."""
    missing = dates.difference(forecasts.index)
    if len(missing):
        raise ValueError(
            f"{name} has no forecast on {len(missing)} of the {len(dates)} decision dates "
            f"(first {missing[0].date()}); the comparison needs the same months"
        )
    out = forecasts.loc[dates]
    if out.isna().any().any():
        raise ValueError(f"{name} has missing forecasts on the comparison dates")
    return out
