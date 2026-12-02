"""Vol-targeting strategy (#19): weights, timing, lookahead, leverage, cash, turnover, costs."""

import numpy as np
import pandas as pd
import pytest

from macro.data.calendar import nyse_sessions
from macro.strategy import costs
from macro.strategy.forecasts import read_forecasts, restrict
from macro.strategy.metrics import summarize
from macro.strategy.vol_target import (
    Backtest,
    cash_returns,
    holdable,
    holding_schedule,
    simulate,
    target_weights,
)

SESSIONS = nyse_sessions(pd.Timestamp("2009-12-01"), pd.Timestamp("2011-03-31"))


def month_ends(start, end):
    s = SESSIONS
    ends = pd.DatetimeIndex(s.to_series().groupby(s.to_period("M")).max())
    return ends[(ends >= pd.Timestamp(start)) & (ends <= pd.Timestamp(end))]


def flat(value=0.0):
    return pd.Series(value, index=SESSIONS, dtype=float)


def nxt(day, k=1):
    return SESSIONS[SESSIONS.get_loc(pd.Timestamp(day)) + k]


# ---------------------------------------------------------------- weights


def test_weight_is_target_vol_over_forecast_vol_capped_at_1_5():
    var = pd.Series([0.04, 0.01, 0.0025, 0.0001])  # vols 20%, 10%, 5%, 1%
    w = target_weights(var, target_vol=0.10, max_leverage=1.5)
    assert np.allclose(w, [0.5, 1.0, 1.5, 1.5])


@pytest.mark.parametrize("bad", [np.nan, 0.0, -0.01, np.inf])
def test_missing_or_nonpositive_forecasts_raise(bad):
    with pytest.raises(ValueError, match="finite and positive"):
        target_weights(pd.Series([0.04, bad]))


# ---------------------------------------------------------------- timing


def test_trade_executes_the_session_after_the_decision_and_holds_to_the_next_execution():
    dates = month_ends("2010-01-01", "2010-03-31")
    sched = holding_schedule(dates, SESSIONS)
    assert list(sched["execute"]) == [nxt(d) for d in dates]
    # Each period ends where the next one starts; the last ends after the next month-end.
    assert list(sched["end"][:-1]) == list(sched["execute"][1:])
    assert sched["end"].iloc[-1] == nxt(month_ends("2010-04-01", "2010-04-30")[0])


def test_schedule_rejects_same_close_trading_gaps_and_non_month_ends():
    dates = month_ends("2010-01-01", "2010-06-30")
    with pytest.raises(ValueError, match="at least 1"):
        holding_schedule(dates, SESSIONS, lag=0)
    with pytest.raises(ValueError, match="consecutive"):
        holding_schedule(dates.delete(2), SESSIONS)
    with pytest.raises(ValueError, match="month-end"):
        holding_schedule(pd.DatetimeIndex([pd.Timestamp("2010-01-15")]), SESSIONS)
    with pytest.raises(ValueError, match="after the last"):
        holding_schedule(month_ends("2011-03-01", "2011-03-31"), SESSIONS)


def test_returns_begin_only_after_the_trade_is_executed():
    d0, d1, d2 = month_ends("2010-01-01", "2010-03-31")
    asset = flat()
    asset[d1] = 0.10  # decision-day return: earned by the old position
    asset[nxt(d1)] = 0.10  # execution-day return (close d1 -> close d1+1): still old position
    asset[nxt(d1, 2)] = 0.10  # first return of the new position
    weights = pd.Series([0.0, 1.0, 0.0], index=[d0, d1, d2])
    bt = simulate(weights, asset, flat(), cost_bps=0)
    assert bt.nav.iloc[-1] == pytest.approx(1.10)
    assert bt.nav.index[0] == nxt(d0)


def test_future_inputs_do_not_change_past_positions_or_nav():
    dates = month_ends("2010-01-01", "2010-12-31")
    rng = np.random.default_rng(1)
    asset = pd.Series(rng.normal(0, 0.01, len(SESSIONS)), SESSIONS)
    var = pd.Series(rng.uniform(0.005, 0.05, len(dates)), dates)
    base = simulate(target_weights(var), asset, flat(1e-4), cost_bps=5)

    cut = dates[6]
    var2, asset2 = var.copy(), asset.copy()
    var2[dates > cut] *= 3  # different future forecasts
    asset2[asset2.index > nxt(cut)] += 0.05  # different returns after the trade at cut
    alt = simulate(target_weights(var2), asset2, flat(1e-4), cost_bps=5)
    upto = nxt(cut)
    pd.testing.assert_series_equal(base.nav.loc[:upto], alt.nav.loc[:upto])
    assert (base.periods["weight"][:7] == alt.periods["weight"][:7]).all()

    # Changing only the forecast at decision k leaves the NAV unchanged through its execution.
    var3 = var.copy()
    var3[cut] *= 4
    alt3 = simulate(target_weights(var3), asset, flat(1e-4), cost_bps=5)
    pd.testing.assert_series_equal(base.nav.loc[:upto], alt3.nav.loc[:upto])
    assert not np.isclose(base.nav.iloc[-1], alt3.nav.iloc[-1])


# ---------------------------------------------------------------- leverage and cash


def test_leverage_borrows_the_excess_at_the_cash_rate():
    d0, d1 = month_ends("2010-01-01", "2010-02-28")
    asset, cash = flat(0.002), flat(0.0001)
    bt = simulate(pd.Series([1.5, 1.5], index=[d0, d1]), asset, cash, cost_bps=0)
    n = len(SESSIONS[(SESSIONS > nxt(d0)) & (SESSIONS <= nxt(d1))])
    expected = 1.5 * 1.002**n - 0.5 * 1.0001**n - 1
    assert bt.periods["period_return"].iloc[0] == pytest.approx(expected, rel=1e-12)


def test_zero_weight_earns_exactly_the_cash_return():
    dates = month_ends("2010-01-01", "2010-06-30")
    rng = np.random.default_rng(2)
    cash = pd.Series(rng.uniform(0, 2e-4, len(SESSIONS)), SESSIONS)
    bt = simulate(pd.Series(0.0, index=dates), flat(0.01), cash, cost_bps=10)
    held = cash.loc[nxt(dates[0]) :].iloc[1:].loc[: bt.nav.index[-1]]
    assert bt.nav.iloc[-1] == pytest.approx(np.prod(1 + held))
    assert np.allclose(bt.periods["period_return"], bt.periods["cash_return"])


def test_cash_accrues_the_previous_sessions_dtb3_over_calendar_days():
    days = pd.DatetimeIndex(["2010-01-07", "2010-01-08", "2010-01-11"])  # Thu, Fri, Mon
    r = cash_returns(pd.Series([4.0, 5.0, 6.0], index=days))
    assert np.isnan(r.iloc[0])
    mm = lambda d: d / (1 - d * 91 / 360)  # noqa: E731
    assert r.iloc[1] == pytest.approx(mm(0.04) * 1 / 360)  # Thursday's rate, one day
    assert r.iloc[2] == pytest.approx(mm(0.05) * 3 / 360)  # Friday's rate, over the weekend


# ---------------------------------------------------------------- turnover and costs


def test_turnover_is_measured_against_the_drifted_weight():
    d0, d1, d2 = month_ends("2010-01-01", "2010-03-31")
    asset = flat()
    asset[nxt(d0, 2)] = 0.20  # SPY +20% during the first holding period, cash 0
    bt = simulate(pd.Series([0.5, 0.5, 0.5], index=[d0, d1, d2]), asset, flat(), cost_bps=0)
    drifted = 0.6 / 1.1
    assert bt.periods["weight_before"].iloc[1] == pytest.approx(drifted)
    assert bt.periods["turnover"].tolist() == pytest.approx([0.5, drifted - 0.5, 0.0])


def test_costs_are_bps_per_unit_turnover_at_0_5_and_10_bps():
    assert costs.SENSITIVITY_BPS == (0.0, 5.0, 10.0) and costs.DEFAULT_BPS == 5.0
    dates = month_ends("2010-01-01", "2010-12-31")
    rng = np.random.default_rng(3)
    asset = pd.Series(rng.normal(0, 0.01, len(SESSIONS)), SESSIONS)
    weights = target_weights(pd.Series(rng.uniform(0.005, 0.05, len(dates)), dates))
    free = simulate(weights, asset, flat(1e-4), cost_bps=0)
    turnover = free.periods["turnover"]
    for bps in (5.0, 10.0):
        paid = simulate(weights, asset, flat(1e-4), cost_bps=bps)
        assert np.allclose(paid.periods["turnover"], turnover)  # costs scale, weights don't
        expected = free.nav.iloc[-1] * np.prod(1 - turnover * bps / 1e4)
        assert paid.nav.iloc[-1] == pytest.approx(expected, rel=1e-12)


def test_buy_and_hold_pays_only_for_the_initial_purchase_and_tracks_spy():
    dates = month_ends("2010-01-01", "2010-12-31")
    rng = np.random.default_rng(4)
    asset = pd.Series(rng.normal(0, 0.01, len(SESSIONS)), SESSIONS)
    bt = simulate(pd.Series(1.0, index=dates), asset, flat(1e-4), cost_bps=10)
    assert bt.periods["turnover"].tolist() == pytest.approx([1.0] + [0.0] * (len(dates) - 1))
    held = asset.loc[bt.nav.index[0] : bt.nav.index[-1]].iloc[1:]
    assert bt.nav.iloc[-1] == pytest.approx((1 - 10 / 1e4) * np.prod(1 + held), rel=1e-12)


# ---------------------------------------------------------------- metrics


def test_summary_metrics_on_a_known_path():
    days = pd.DatetimeIndex(["2010-01-04", "2010-02-01", "2010-03-01", "2011-01-04"])
    nav = pd.Series([1.0, 1.2, 0.9, 1.1], index=days)
    periods = pd.DataFrame(
        {
            "decision": pd.DatetimeIndex(["2009-12-31", "2010-01-29", "2010-02-26"]),
            "end": days[1:],
            "weight": [1.0, 1.5, 0.5],
            "turnover": [1.0, 0.5, 1.0],
            "period_return": [0.2, -0.25, 1.1 / 0.9 - 1],
            "cash_return": [0.0, 0.0, 0.0],
        }
    )
    m = summarize(Backtest(nav=nav, periods=periods), max_leverage=1.5)
    years = (days[-1] - days[0]).days / 365.25
    assert (m["first_decision"], m["last_decision"], m["rebalances"]) == (
        pd.Timestamp("2009-12-31").date(),
        pd.Timestamp("2010-02-26").date(),
        3,
    )
    assert m["ann_return"] == pytest.approx(1.1 ** (1 / years) - 1)
    assert m["max_drawdown"] == pytest.approx(0.9 / 1.2 - 1)
    assert m["worst_month"] == pytest.approx(-0.25)
    excess = periods["period_return"]
    assert m["sharpe"] == pytest.approx(excess.mean() / excess.std() * np.sqrt(12))
    assert m["turnover"] == pytest.approx(1.5 / years)  # the initial purchase is excluded
    assert m["share_capped"] == pytest.approx(1 / 3)


# ---------------------------------------------------------------- forecast files


def write_signal(path, dates, **columns):
    frame = pd.DataFrame(columns, index=pd.DatetimeIndex(dates))
    frame.rename_axis("decision_date").to_csv(path)
    return path


def test_baselines_file_gives_one_column_per_model_at_the_chosen_horizon(tmp_path):
    dates = month_ends("2010-01-01", "2010-03-31")
    rows = [
        {"decision_date": d, "horizon": h, "model": m, "forecast": 0.01 * h, "target": 9.0}
        for d in dates
        for h in (5, 21, 63)
        for m in ("garch", "vix")
    ]
    pd.DataFrame(rows).to_csv(tmp_path / "baselines.csv", index=False)
    for h in (5, 21, 63):
        out = read_forecasts(tmp_path / "baselines.csv", horizon=h)
        assert out.horizon == h and list(out.values.columns) == ["garch", "vix"]
        assert (out.values == 0.01 * h).all().all()
    with pytest.raises(ValueError, match="choose a horizon"):
        read_forecasts(tmp_path / "baselines.csv")
    with pytest.raises(ValueError, match="no 126-session"):
        read_forecasts(tmp_path / "baselines.csv", horizon=126)
    for bad in (0, -21, 2.5):
        with pytest.raises(ValueError, match="positive integer"):
            read_forecasts(tmp_path / "baselines.csv", horizon=bad)


@pytest.mark.parametrize("h", [5, 21, 63, 126, 252])
def test_signal_files_at_every_repo_horizon_parse_without_target_or_log_columns(tmp_path, h):
    dates = month_ends("2010-01-01", "2010-03-31")
    path = write_signal(
        tmp_path / f"sig_h{h}.csv",
        dates,
        target=1.0,
        baseline_log=-3.0,
        baseline_variance=0.04,
        model_log=-3.1,
        model_variance=0.03,
    )
    out = read_forecasts(path)
    assert out.horizon == h and list(out.values.columns) == ["baseline", "model"]
    with pytest.raises(ValueError, match="asked for"):
        read_forecasts(path, horizon=10 if h != 10 else 5)


@pytest.mark.parametrize(
    "name, columns, match",
    [
        ("sig_h0.csv", {"model_variance": 0.01}, "positive integer"),
        ("sig_h21_holdout.csv", {"model_variance": 0.01}, "holdout forecasts"),
        ("sig.csv", {"model_variance": 0.01}, "expected <name>_h<horizon>"),
        ("sig_h21.csv", {"target": 0.01}, "no \\*_variance"),
        ("sig_h21.csv", {"model_variance": "abc"}, "could not convert"),
    ],
)
def test_unsupported_or_malformed_files_are_rejected(tmp_path, name, columns, match):
    path = write_signal(tmp_path / name, month_ends("2010-01-01", "2010-02-28"), **columns)
    with pytest.raises(ValueError, match=match):
        read_forecasts(path)


def test_files_without_decision_dates_or_with_duplicates_are_rejected(tmp_path):
    (tmp_path / "a_h21.csv").write_text("date,model_variance\n2010-01-29,0.01\n")
    with pytest.raises(ValueError, match="not a forecast file"):
        read_forecasts(tmp_path / "a_h21.csv")
    path = write_signal(tmp_path / "b_h21.csv", ["2010-01-29", "2010-01-29"], model_variance=0.01)
    with pytest.raises(ValueError, match="duplicate"):
        read_forecasts(path)


def test_the_realized_target_cannot_affect_the_strategy(tmp_path):
    dates = month_ends("2010-01-01", "2010-12-31")
    rng = np.random.default_rng(5)
    target = rng.uniform(0, 1, len(dates))
    variance = rng.uniform(0.005, 0.05, len(dates))
    a = write_signal(tmp_path / "a_h21.csv", dates, target=target, model_variance=variance)
    b = write_signal(tmp_path / "b_h21.csv", dates, target=target[::-1], model_variance=variance)
    asset = pd.Series(rng.normal(0, 0.01, len(SESSIONS)), SESSIONS)
    navs = [
        simulate(target_weights(read_forecasts(f).values["model"]), asset, flat(), 5).nav
        for f in (a, b)
    ]
    pd.testing.assert_series_equal(*navs)


def test_holdout_dates_and_inner_gaps_are_rejected_leading_gaps_trimmed(tmp_path):
    late = ["2017-11-30", "2017-12-29", "2018-01-31"]
    with pytest.raises(ValueError, match="holdout"):
        read_forecasts(write_signal(tmp_path / "late_h21.csv", late, model_variance=0.01))
    dates = month_ends("2010-01-01", "2010-05-31")
    gap = write_signal(
        tmp_path / "gap_h21.csv",
        dates,
        a_variance=[np.nan, 0.01, 0.01, 0.01, 0.01],
        b_variance=[0.01, 0.01, np.nan, 0.01, 0.01],
    )
    with pytest.raises(ValueError, match="missing forecasts inside"):
        read_forecasts(gap)
    lead = write_signal(
        tmp_path / "lead_h21.csv",
        dates,
        a_variance=[np.nan, 0.01, 0.01, 0.01, 0.01],
        b_variance=0.01,
    )
    assert read_forecasts(lead).values.index[0] == dates[1]


# ---------------------------------------------------------------- aligned samples


def test_holdable_drops_only_trailing_decisions_held_past_the_data():
    dates = month_ends("2010-10-01", "2011-03-31")  # data end 2011-03-31
    kept = holdable(dates, SESSIONS)
    # 2011-02-28 is held to the session after 2011-03-31 and 2011-03-31 to April: both go.
    assert list(kept) == list(dates[:-2])
    holding_schedule(kept, SESSIONS)  # the kept dates are fully holdable


def test_restrict_needs_every_comparison_date():
    dates = month_ends("2010-01-01", "2010-06-30")
    bench = pd.DataFrame({"garch": 0.02}, index=dates[1:])
    assert list(restrict(bench, dates[2:], "b").index) == list(dates[2:])
    with pytest.raises(ValueError, match="same months"):
        restrict(bench, dates, "b")
