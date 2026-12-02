import numpy as np
import pandas as pd
import pytest

from macro.backtest.quantile import (
    coverage,
    fit_quantile,
    loss_difference_test,
    pinball_losses,
    walk_forward_quantile,
)
from macro.data.calendar import nyse_sessions
from macro.models.target import forecast_grid, realized_variance


def test_pinball_loss_by_hand():
    # Outcome 3 above the forecast costs 0.9 * 3; outcome 2 below costs 0.1 * 2.
    losses = pinball_losses([10.0, 10.0, 10.0], [13.0, 8.0, 10.0], 0.9)
    assert losses == pytest.approx([2.7, 0.2, 0.0])


def test_pinball_loss_is_smallest_at_the_true_quantile():
    outcomes = np.random.default_rng(0).standard_normal(20_000)
    candidates = np.linspace(0.5, 2.0, 31)
    mean_loss = [
        pinball_losses(np.full_like(outcomes, c), outcomes, 0.9).mean() for c in candidates
    ]
    assert candidates[int(np.argmin(mean_loss))] == pytest.approx(
        np.quantile(outcomes, 0.9), abs=0.05
    )


def test_pinball_and_coverage_reject_bad_input():
    with pytest.raises(ValueError, match="tau"):
        pinball_losses([1.0], [1.0], 1.0)
    with pytest.raises(ValueError, match="same length"):
        pinball_losses([1.0, 2.0], [1.0], 0.9)
    with pytest.raises(ValueError, match="NaN"):
        coverage([np.nan], [1.0])


def test_coverage_counts_outcomes_at_or_below_the_forecast():
    assert coverage([10.0, 10.0, 10.0, 10.0], [9.0, 10.0, 11.0, 12.0]) == 0.5


def test_fit_quantile_with_no_slope_gives_the_sample_quantile():
    rng = np.random.default_rng(0)
    y = rng.standard_normal(2_001)
    predict = fit_quantile(np.zeros((len(y), 1)), y, 0.9)
    assert predict(np.zeros((1, 1)))[0] == pytest.approx(np.quantile(y, 0.9), abs=1e-3)


def test_fit_quantile_recovers_a_spread_that_widens_with_a_feature():
    """y = x0 + (1 + 0.5 * x1) * noise: the 90th percentile loads on x1, the median does not."""
    rng = np.random.default_rng(1)
    x = np.column_stack([rng.standard_normal(20_000), rng.uniform(0, 2, 20_000)])
    y = x[:, 0] + (1 + 0.5 * x[:, 1]) * rng.standard_normal(20_000)
    z90 = 1.2816  # 90th percentile of a standard normal
    upper = fit_quantile(x, y, 0.9)
    middle = fit_quantile(x, y, 0.5)
    low_spread, high_spread = np.array([[0.0, 0.0]]), np.array([[0.0, 2.0]])
    assert upper(low_spread)[0] == pytest.approx(z90, abs=0.08)
    assert upper(high_spread)[0] == pytest.approx(2 * z90, abs=0.12)
    assert middle(high_spread)[0] == pytest.approx(0.0, abs=0.08)
    assert coverage(upper(x), y) == pytest.approx(0.9, abs=0.005)


def simulated_returns(seed=0):
    """GARCH(1,1) returns and each session's next-day variance, 1996-2012."""
    sessions = nyse_sessions("1996-01-02", "2012-12-31")
    rng = np.random.default_rng(seed)
    omega, alpha, beta = 2e-6, 0.08, 0.9
    var = omega / (1 - alpha - beta)
    returns, next_var = np.empty(len(sessions)), np.empty(len(sessions))
    for i in range(len(sessions)):
        returns[i] = np.sqrt(var) * rng.standard_normal()
        var = omega + alpha * returns[i] ** 2 + beta * var
        next_var[i] = var
    return pd.Series(returns, index=sessions), pd.Series(next_var, index=sessions)


RETURNS, NEXT_VAR = simulated_returns()
FEATURES = np.log(NEXT_VAR).to_frame("log_var")


def test_walk_forward_quantile_covers_about_the_right_share():
    grid = forecast_grid(RETURNS, 21, "2000-01-03", "2012-12-31")
    forecast = walk_forward_quantile(FEATURES, RETURNS, grid, 21, 0.9)
    realized = np.sqrt(realized_variance(RETURNS, 21)).loc[forecast.index]
    assert len(forecast) == len(grid)
    assert (forecast > 0).all()
    assert 0.8 <= coverage(forecast, realized) <= 0.97
    median = walk_forward_quantile(FEATURES, RETURNS, grid, 21, 0.5)
    assert (forecast > median).all()


def test_walk_forward_quantile_uses_no_data_after_the_decision_date():
    grid = forecast_grid(RETURNS, 21, "2000-01-03", "2012-12-31")
    full = walk_forward_quantile(FEATURES, RETURNS, grid, 21, 0.9)
    cut = pd.Timestamp("2006-12-29")
    end = RETURNS.index[RETURNS.index.get_loc(cut) + 21]
    early = walk_forward_quantile(FEATURES[:end], RETURNS[:end], grid[grid <= cut], 21, 0.9)
    pd.testing.assert_series_equal(early, full.loc[:cut])


def test_walk_forward_quantile_skips_years_without_enough_training_rows():
    late = FEATURES.loc["2003-06-02":]
    grid = forecast_grid(RETURNS, 21, "2000-01-03", "2012-12-31")
    with pytest.warns(UserWarning, match="skipping"):
        forecast = walk_forward_quantile(late, RETURNS, grid, 21, 0.9)
    assert forecast.index[0].year == 2006


def test_loss_difference_test_favors_the_model_with_smaller_losses():
    rng = np.random.default_rng(0)
    base = rng.random(300) + 0.2
    t_stat, p_value = loss_difference_test(base, base - 0.1 * rng.random(300), 1)
    assert t_stat > 3 and p_value < 0.01
    worse_t, worse_p = loss_difference_test(base, base + 0.1 * rng.random(300), 1)
    assert worse_t < -3 and worse_p > 0.99
    with pytest.raises(ValueError, match="identical"):
        loss_difference_test(base, base, 1)
