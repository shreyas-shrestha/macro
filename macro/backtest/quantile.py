"""Walk-forward quantile forecasts of realized volatility, with pinball loss and coverage.

The optional extension on #12: a model for an upper quantile (by default the 90th
percentile) of realized volatility over the next ``h`` sessions. Where the main harness
asks whether a signal improves the forecast of typical volatility, this asks whether it
improves the forecast of how high volatility could plausibly go.

Models are linear quantile regressions of log realized variance, refit yearly on an
expanding window with the refit dates and embargo of ``macro.models.schedule``, the same
as ``macro.backtest.walkforward``. A quantile passes through any increasing transform, so
the quantile of log variance maps exactly to the quantile of volatility and needs no bias
correction.
"""

import math
import warnings

import numpy as np
import pandas as pd

from macro.backtest.scoring import newey_west_se
from macro.backtest.walkforward import MIN_TRAIN_ROWS
from macro.models.schedule import refit_schedule, training_end
from macro.models.target import realized_variance

# Residuals smaller than this are treated as this size when reweighting.
RESIDUAL_FLOOR = 1e-6
MAX_ITERATIONS = 500
TOLERANCE = 1e-9


def _check_tau(tau: float) -> None:
    if not 0 < tau < 1:
        raise ValueError(f"tau must be strictly between 0 and 1, got {tau}")


def _clean(forecast, realized):
    forecast = np.asarray(forecast, dtype=float)
    realized = np.asarray(realized, dtype=float)
    if forecast.shape != realized.shape:
        raise ValueError("forecast and realized must be the same length")
    if np.any(np.isnan(forecast)) or np.any(np.isnan(realized)):
        raise ValueError("forecast and realized must not contain NaN")
    return forecast, realized


def pinball_losses(forecast, realized, tau: float) -> np.ndarray:
    """Per-row pinball (quantile) loss; 0 when the forecast equals the outcome.

    An outcome above the forecast costs ``tau`` per unit and one below costs ``1 - tau``,
    so at tau = 0.9 an outcome above the forecast costs nine times as much.
    """
    _check_tau(tau)
    forecast, realized = _clean(forecast, realized)
    error = realized - forecast
    return np.where(error >= 0, tau * error, (tau - 1) * error)


def coverage(forecast, realized) -> float:
    """Share of outcomes at or below the forecast; a good tau-quantile forecast gives tau."""
    forecast, realized = _clean(forecast, realized)
    return float(np.mean(realized <= forecast))


def fit_quantile(x: np.ndarray, y: np.ndarray, tau: float):
    """Linear quantile regression by iteratively reweighted least squares.

    Features are standardized with the training rows, as in ``walkforward.fit_ridge``.
    Returns a predict function.
    """
    _check_tau(tau)
    mean, std = x.mean(axis=0), x.std(axis=0)
    std[std == 0] = 1.0  # a constant column standardizes to zero and gets no weight

    def design(values: np.ndarray) -> np.ndarray:
        return np.column_stack([np.ones(len(values)), (values - mean) / std])

    z = design(x)
    # A tiny ridge keeps the solve defined when a column is constant.
    penalty = 1e-10 * np.eye(z.shape[1])
    beta = np.linalg.solve(z.T @ z + penalty, z.T @ y)
    for _ in range(MAX_ITERATIONS):
        residual = y - z @ beta
        weight = np.where(residual >= 0, tau, 1 - tau) / np.maximum(
            np.abs(residual), RESIDUAL_FLOOR
        )
        weighted = z * weight[:, None]
        new = np.linalg.solve(z.T @ weighted + penalty, weighted.T @ y)
        converged = np.max(np.abs(new - beta)) < TOLERANCE
        beta = new
        if converged:
            break

    def predict(x_new: np.ndarray) -> np.ndarray:
        return design(x_new) @ beta

    return predict


def walk_forward_quantile(
    features: pd.DataFrame,
    returns: pd.Series,
    dates: pd.DatetimeIndex,
    h: int,
    tau: float,
) -> pd.Series:
    """The tau-quantile forecast of annualized volatility over the next ``h`` sessions.

    One value per date in ``dates`` with every feature present. Years with fewer than
    ``MIN_TRAIN_ROWS`` training rows are skipped with a warning, as in the main harness.
    """
    target = np.log(realized_variance(returns, h)).rename("y")
    data = pd.concat([features, target], axis=1, sort=True)
    cols = list(features.columns)
    forecasts = []
    for refit, year_dates in refit_schedule(returns.index, dates):
        train = data.loc[: training_end(returns.index, refit, h)].dropna()
        if len(train) < MIN_TRAIN_ROWS:
            warnings.warn(
                f"h={h}: skipping {year_dates[0].year}, {len(train)} training rows "
                f"through {refit.date()} (minimum {MIN_TRAIN_ROWS})",
                stacklevel=2,
            )
            continue
        predict = fit_quantile(train[cols].to_numpy(), train["y"].to_numpy(), tau)
        x_now = features.reindex(year_dates).dropna()
        if x_now.empty:
            continue
        log_variance = predict(x_now.to_numpy())
        forecasts.append(pd.Series(np.exp(log_variance / 2), index=x_now.index))
    if not forecasts:
        return pd.Series(index=dates[:0], dtype=float)
    return pd.concat(forecasts)


def loss_difference_test(baseline_losses, model_losses, lag: int) -> tuple[float, float]:
    """Diebold–Mariano test that the model's mean loss is below the baseline's.

    Returns the t-statistic of the mean loss difference (baseline minus model) with a
    Newey–West standard error, and its one-sided normal p-value. For nested models this
    test is conservative: it tends to understate a real improvement.
    """
    difference = np.asarray(baseline_losses, dtype=float) - np.asarray(model_losses, dtype=float)
    se = newey_west_se(difference, lag)
    if se == 0:
        raise ValueError("losses are identical, nothing to test")
    t_stat = difference.mean() / se
    return float(t_stat), float(0.5 * math.erfc(t_stat / math.sqrt(2)))
