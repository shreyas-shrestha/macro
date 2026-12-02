"""Transaction costs for the vol-targeting strategy (#19).

A cost is charged on every trade as ``bps`` basis points of portfolio value per unit of
turnover, where turnover is the absolute change in the SPY weight at a rebalance
(|new weight - weight just before the trade|).
"""

DEFAULT_BPS = 5.0
SENSITIVITY_BPS = (0.0, 5.0, 10.0)


def cost_fraction(turnover: float, bps: float) -> float:
    """Cost as a fraction of portfolio value for one trade of size ``turnover``."""
    if turnover < 0 or bps < 0:
        raise ValueError("turnover and bps must be non-negative")
    return turnover * bps / 1e4
