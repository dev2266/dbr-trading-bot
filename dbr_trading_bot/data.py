"""Market-data access via yfinance.

There is deliberately **no mock/sample fallback**: if Yahoo Finance
returns nothing for a symbol, :class:`DataFetchError` is raised and the
caller shows an honest error instead of invented prices.
"""

from __future__ import annotations

import pandas as pd

__all__ = ["DataFetchError", "fetch_ohlcv", "normalize_ohlcv", "latest_close"]

_REQUIRED_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


class DataFetchError(RuntimeError):
    """Raised when market data cannot be retrieved for a symbol."""


def normalize_ohlcv(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalise a raw yfinance frame to clean OHLCV columns.

    Handles MultiIndex columns (newer yfinance returns
    ``(field, ticker)`` pairs), drops rows without a close, sorts by
    date and strips timezone info so frames from different symbols can
    be combined safely. Pure function — unit-testable offline.
    """
    if frame is None or frame.empty:
        raise DataFetchError("No price data returned (empty frame).")
    df = frame.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [str(col[0]) for col in df.columns]
    df.columns = [str(col).strip().title() for col in df.columns]
    missing = [col for col in _REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise DataFetchError(f"Price data is missing columns: {', '.join(missing)}")
    df = df[_REQUIRED_COLUMNS].apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=["Close"]).sort_index()
    if isinstance(df.index, pd.DatetimeIndex) and df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    if df.empty:
        raise DataFetchError("No usable price rows after cleaning.")
    return df


def fetch_ohlcv(ticker: str, period: str = "6mo", interval: str = "1d") -> pd.DataFrame:
    """Fetch OHLCV history for ``ticker`` (e.g. ``RELIANCE.NS``, ``AAPL``).

    Raises :class:`DataFetchError` with a clear message for unknown
    symbols, empty responses or network failures.
    """
    symbol = ticker.strip().upper()
    if not symbol:
        raise DataFetchError("Ticker must not be empty.")
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise DataFetchError("yfinance is not installed; run pip install -r requirements.txt") from exc
    try:
        raw = yf.download(
            symbol, period=period, interval=interval,
            auto_adjust=False, progress=False, threads=False,
        )
    except Exception as exc:  # yfinance raises a variety of error types
        raise DataFetchError(f"Failed to fetch {symbol}: {exc}") from exc
    if raw is None or raw.empty:
        raise DataFetchError(
            f"No data for {symbol!r}. Check the symbol "
            "(Indian listings need a suffix, e.g. RELIANCE.NS, TCS.NS)."
        )
    return normalize_ohlcv(raw)


def latest_close(ticker: str) -> float:
    """Most recent closing price for ``ticker``."""
    frame = fetch_ohlcv(ticker, period="5d", interval="1d")
    return float(frame["Close"].iloc[-1])
