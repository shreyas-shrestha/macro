"""Daily closes from Yahoo Finance."""

import pandas as pd
import yfinance as yf


def fetch(ticker: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    """Closes for ``ticker`` dated ``start`` through ``end`` inclusive."""
    return _download(ticker, start, end, "Close")


def fetch_adjusted(ticker: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    """Dividend- and split-adjusted closes ("Adj Close") dated ``start`` through ``end``.

    A total-return index: day-over-day ratios include dividends. Yahoo rescales the
    history whenever a new dividend is paid, so levels change between downloads while
    returns do not. For strategy P&L only, never as a signal input.
    """
    return _download(ticker, start, end, "Adj Close")


def _download(ticker: str, start: pd.Timestamp, end: pd.Timestamp, column: str) -> pd.Series:
    # Yahoo's end date is exclusive.
    frame = yf.download(
        ticker,
        start=start,
        end=end + pd.Timedelta(days=1),
        auto_adjust=False,
        progress=False,
        multi_level_index=False,
    )
    if frame.empty:
        raise RuntimeError(f"Yahoo returned no data for {ticker}")
    return frame[column].astype(float).loc[start:end]
