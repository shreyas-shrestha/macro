"""Volatility targeting on a variance forecast (#19).

Rule: at each month-end decision date t, SPY weight = TARGET_VOL / sqrt(forecast variance
at t), capped at MAX_LEVERAGE; the rest (negative when levered) is cash at the 3-month
T-bill rate. Positions are held unchanged in value terms (they drift) until the next
rebalance.

Timing (see research/strategy.md):

- The forecast row dated t uses data through the close of t (the VIX close at 16:15 ET),
  so the trade cannot happen at t's close. It is executed at the close of the session
  ``lag`` sessions later (EXECUTION_LAG = 1: the next session).
- The position then earns the returns of the following sessions up to and including the
  execution session of the next month-end, where the next trade happens. Session t+1's
  return (t's close to t+1's close) is still earned by the previous position.
- Cash accrues each session at the DTB3 rate usable at the previous session's close.

All inputs are on NYSE sessions. Nothing reads data after the last holding period.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from macro.strategy.costs import cost_fraction

TARGET_VOL = 0.10
MAX_LEVERAGE = 1.5
EXECUTION_LAG = 1
# DTB3 is quoted on a discount basis for a 91-day bill, actual/360.
BILL_DAYS = 91


def target_weights(
    forecast_variance: pd.Series,
    target_vol: float = TARGET_VOL,
    max_leverage: float = MAX_LEVERAGE,
) -> pd.Series:
    """SPY weight = target_vol / forecast vol, capped at ``max_leverage``.

    ``forecast_variance`` is annualized variance (the forecast files' ``*_variance``).
    Raises on missing or non-positive forecasts rather than guessing a position.
    """
    variance = forecast_variance.astype(float)
    if variance.isna().any() or (variance <= 0).any() or np.isinf(variance).any():
        raise ValueError("forecast variance must be finite and positive at every decision date")
    if target_vol <= 0 or max_leverage <= 0:
        raise ValueError("target_vol and max_leverage must be positive")
    return np.minimum(target_vol / np.sqrt(variance), max_leverage).rename("weight")


def holding_schedule(
    decision_dates: pd.DatetimeIndex, sessions: pd.DatetimeIndex, lag: int = EXECUTION_LAG
) -> pd.DataFrame:
    """For each decision date: the execution session and the end of its holding period.

    Decision dates must be consecutive month-end sessions (monthly rebalancing). The
    holding period of decision t runs over the sessions after ``execute`` up to and
    including ``end``, the execution session of the next month-end (also for the last
    decision, whose next month-end need not be a decision date).
    """
    if lag < 1:
        raise ValueError("lag must be at least 1: the forecast uses the close of t")
    dates = pd.DatetimeIndex(decision_dates)
    if dates.empty or not dates.is_monotonic_increasing or dates.has_duplicates:
        raise ValueError("decision dates must be non-empty, sorted and unique")
    sessions = pd.DatetimeIndex(sessions)
    month_ends = pd.DatetimeIndex(sessions.to_series().groupby(sessions.to_period("M")).max())
    if not dates.isin(month_ends).all():
        raise ValueError(f"not month-end sessions: {list(dates[~dates.isin(month_ends)][:3])}")
    position = month_ends.get_indexer(dates)
    if (np.diff(position) != 1).any():
        raise ValueError("decision dates must be consecutive month-ends (monthly rebalance)")
    if position[-1] + 1 >= len(month_ends):
        raise ValueError("no session data after the last decision's next month-end")
    following = month_ends[position + 1]

    def shift(days: pd.DatetimeIndex) -> pd.DatetimeIndex:
        at = sessions.get_indexer(days) + lag
        if (at >= len(sessions)).any():
            raise ValueError("session data end before the last holding period does")
        return sessions[at]

    return pd.DataFrame({"execute": shift(dates), "end": shift(following)}, index=dates)


def holdable(
    decision_dates: pd.DatetimeIndex, sessions: pd.DatetimeIndex, lag: int = EXECUTION_LAG
) -> pd.DatetimeIndex:
    """The decision dates whose holding period ends within ``sessions``.

    A month-end's position is held until the execution session after the next month-end,
    so the last decision of a forecast file can need sessions the data do not have (an
    h = 5 file's 2017-11-30 decision would be held to 2018-01-02). Only such trailing
    dates are dropped; the caller reports them.
    """
    dates = pd.DatetimeIndex(decision_dates)
    sessions = pd.DatetimeIndex(sessions)
    month_ends = pd.DatetimeIndex(sessions.to_series().groupby(sessions.to_period("M")).max())
    position = month_ends.get_indexer(dates)
    if (position < 0).any():
        raise ValueError(f"not month-end sessions: {list(dates[position < 0][:3])}")
    following = position + 1
    ok = following < len(month_ends)
    ok[ok] = sessions.get_indexer(month_ends[following[ok]]) + lag < len(sessions)
    if not ok.any():
        raise ValueError("no decision date can be held within the available sessions")
    kept = dates[ok]
    if not ok[: len(kept)].all():  # the holdable dates must be a leading block
        raise ValueError("only trailing decision dates can fall outside the data")
    return kept


def cash_returns(dtb3_percent: pd.Series) -> pd.Series:
    """Per-session cash return from DTB3 (percent, discount basis) on NYSE sessions.

    Session d earns the money-market yield of the rate usable at d-1, for the calendar
    days from d-1 to d, actual/360: y = d / (1 - d * 91/360) with d = DTB3 / 100.
    The first session has no previous rate and is NaN.
    """
    rate = dtb3_percent.astype(float) / 100
    yield_mm = rate / (1 - rate * BILL_DAYS / 360)
    days = pd.Series(dtb3_percent.index, index=dtb3_percent.index).diff().dt.days
    return (yield_mm.shift(1) * days / 360).rename("cash_return")


@dataclass
class Backtest:
    nav: pd.Series  # pre-trade value at each session close, 1.0 at the first execution
    periods: pd.DataFrame  # one row per decision date: dates, weights, turnover, returns


def simulate(
    weights: pd.Series,
    asset_returns: pd.Series,
    cash: pd.Series,
    cost_bps: float,
    lag: int = EXECUTION_LAG,
) -> Backtest:
    """Run the monthly-rebalanced strategy for target ``weights`` indexed by decision date.

    ``asset_returns`` (SPY total return) and ``cash`` are simple per-session returns on
    NYSE sessions. Starting in cash with value 1.0 at the first execution session, each
    rebalance trades from the drifted weight to the target weight at that session's close
    and pays ``cost_bps`` per unit of turnover out of the portfolio. A period's return
    runs from its execution close (before the trade) to the next execution close (before
    that trade), so it includes the cost of the trade that opened it.
    """
    weights = weights.astype(float)
    if weights.isna().any():
        raise ValueError("weights must be defined at every decision date")
    schedule = holding_schedule(weights.index, asset_returns.index, lag)
    first, last = schedule["execute"].iloc[0], schedule["end"].iloc[-1]
    window = pd.DataFrame({"asset": asset_returns, "cash": cash}).loc[first:last]
    if window.iloc[1:].isna().any().any():
        raise ValueError("asset or cash returns missing inside the holding periods")

    value, asset_value = 1.0, 0.0  # start fully in cash
    nav = {first: 1.0}
    rows = []
    for decision, (execute, end) in schedule.iterrows():
        before = asset_value / value
        target = weights.loc[decision]
        turnover = abs(target - before)
        start_value = value
        value *= 1 - cost_fraction(turnover, cost_bps)
        asset_value, cash_value = target * value, (1 - target) * value
        held = window.loc[execute:end].iloc[1:]
        asset_path = asset_value * np.cumprod(1 + held["asset"].to_numpy())
        cash_path = cash_value * np.cumprod(1 + held["cash"].to_numpy())
        path = asset_path + cash_path
        nav.update(zip(held.index, path, strict=True))
        asset_value, value = asset_path[-1], path[-1]
        rows.append(
            {
                "decision": decision,
                "execute": execute,
                "end": end,
                "weight_before": before,
                "weight": target,
                "turnover": turnover,
                "period_return": value / start_value - 1,
                "cash_return": float(np.prod(1 + held["cash"].to_numpy()) - 1),
            }
        )
    return Backtest(nav=pd.Series(nav, name="nav"), periods=pd.DataFrame(rows))
