"""Signal combination and vol-targeting strategy.

Contract: combines signals that passed their pre-registered thresholds into one
forecast and sizes an S&P 500 position to a volatility target, compared against the
same rule on GARCH and VIX forecasts. Filled by #18 and #19.

#19 (research/strategy.md): ``vol_target`` (rule, timing, simulation), ``costs``,
``forecasts`` (reads forecast files) and ``metrics``; run with
``experiments/run_strategy.py --forecast <file>``. The vol-selling proxy (``vrp_proxy``)
is not implemented: #19 leaves its method open (research/strategy.md).
"""
