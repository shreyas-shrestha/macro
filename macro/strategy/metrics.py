"""Performance summary of a strategy backtest (#19).

Months are the strategy's holding periods (execution close to the next execution close),
so every month is a whole rebalancing period. Calendar-time quantities use actual days.
``first_decision``, ``last_decision`` and ``rebalances`` (decision dates, including the
initial purchase) identify the sample; ``start`` and ``end`` are the first execution and
the end of the last holding period.
"""

import numpy as np
import pandas as pd

from macro.strategy.vol_target import MAX_LEVERAGE, Backtest

DAYS_PER_YEAR = 365.25


def summarize(backtest: Backtest, max_leverage: float = MAX_LEVERAGE) -> dict:
    """Annualized return and volatility, Sharpe, max drawdown, worst month and turnover.

    - ann_return: compound annual growth of the NAV (includes every trading cost).
    - ann_vol: standard deviation of monthly returns times sqrt(12).
    - sharpe: mean / standard deviation of monthly returns in excess of the cash return
      over the same period, times sqrt(12).
    - max_drawdown: largest peak-to-trough fall of the daily NAV.
    - worst_month: lowest monthly return.
    - turnover: sum of |weight change| over rebalances after the first, per year (one
      way; the initial purchase is reported as initial_turnover).
    """
    nav, periods = backtest.nav, backtest.periods
    years = (nav.index[-1] - nav.index[0]).days / DAYS_PER_YEAR
    monthly = periods["period_return"]
    excess = monthly - periods["cash_return"]
    return {
        "first_decision": periods["decision"].iloc[0].date(),
        "last_decision": periods["decision"].iloc[-1].date(),
        "rebalances": len(periods),
        "start": nav.index[0].date(),
        "end": nav.index[-1].date(),
        "ann_return": nav.iloc[-1] ** (1 / years) - 1,
        "ann_vol": monthly.std() * np.sqrt(12),
        "sharpe": excess.mean() / excess.std() * np.sqrt(12),
        "max_drawdown": float((nav / nav.cummax() - 1).min()),
        "worst_month": float(monthly.min()),
        "worst_month_end": periods.loc[monthly.idxmin(), "end"].date(),
        "turnover": periods["turnover"].iloc[1:].sum() / years,
        "initial_turnover": float(periods["turnover"].iloc[0]),
        "avg_weight": float(periods["weight"].mean()),
        "share_capped": float(np.isclose(periods["weight"], max_leverage).mean()),
    }


def summary_table(results: dict[tuple, Backtest]) -> pd.DataFrame:
    """One row per (strategy, cost_bps) key."""
    rows = [{"strategy": k[0], "cost_bps": k[1], **summarize(bt)} for k, bt in results.items()]
    return pd.DataFrame(rows)
