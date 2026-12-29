"""Technical indicators implemented with pandas/numpy only.

Every function returns values aligned to the input index and uses NaN
for the warm-up period where an indicator is not yet defined — values
are never back-filled or invented for short series.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["sma", "ema", "rsi", "macd", "bollinger_bands", "atr", "vwap"]


def _validate_series(series: pd.Series, name: str) -> pd.Series:
    if not isinstance(series, pd.Series):
        raise TypeError(f"{name} must be a pandas Series")
    return pd.to_numeric(series, errors="coerce")


def _validate_period(period: int, name: str = "period") -> None:
    if not isinstance(period, int) or period < 1:
        raise ValueError(f"{name} must be a positive integer, got {period!r}")


def sma(close: pd.Series, period: int = 20) -> pd.Series:
    """Simple moving average. First ``period - 1`` values are NaN."""
    _validate_period(period)
    close = _validate_series(close, "close")
    return close.rolling(window=period, min_periods=period).mean().rename(f"SMA{period}")


def ema(close: pd.Series, period: int = 20) -> pd.Series:
    """Exponential moving average (adjust=False, seeded at first value).

    Values before ``period`` observations are NaN so the warm-up is
    explicit rather than silently unreliable.
    """
    _validate_period(period)
    close = _validate_series(close, "close")
    result = close.ewm(span=period, adjust=False, min_periods=period).mean()
    return result.rename(f"EMA{period}")


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Relative Strength Index using Wilder's smoothing.

    A series that only rises gives RSI 100; a perfectly flat series
    gives 50 (no gains, no losses). Warm-up values are NaN.
    """
    _validate_period(period)
    close = _validate_series(close, "close")
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()

    result = pd.Series(np.nan, index=close.index, dtype=float)
    valid = avg_gain.notna() & avg_loss.notna()
    both_zero = valid & (avg_gain == 0.0) & (avg_loss == 0.0)
    no_loss = valid & (avg_loss == 0.0) & (avg_gain > 0.0)
    normal = valid & (avg_loss > 0.0)
    result.loc[both_zero] = 50.0
    result.loc[no_loss] = 100.0
    rs = avg_gain.loc[normal] / avg_loss.loc[normal]
    result.loc[normal] = 100.0 - (100.0 / (1.0 + rs))
    return result.rename(f"RSI{period}")


def macd(
    close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
) -> pd.DataFrame:
    """MACD line, signal line and histogram.

    Columns: ``macd``, ``signal``, ``histogram``. The MACD line is NaN
    until ``slow`` observations exist; the signal line needs ``signal``
    MACD values on top of that.
    """
    _validate_period(fast, "fast")
    _validate_period(slow, "slow")
    _validate_period(signal, "signal")
    if fast >= slow:
        raise ValueError("fast period must be smaller than slow period")
    close = _validate_series(close, "close")
    ema_fast = close.ewm(span=fast, adjust=False, min_periods=fast).mean()
    ema_slow = close.ewm(span=slow, adjust=False, min_periods=slow).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return pd.DataFrame(
        {"macd": macd_line, "signal": signal_line,
         "histogram": macd_line - signal_line},
        index=close.index,
    )


def bollinger_bands(
    close: pd.Series, period: int = 20, num_std: float = 2.0
) -> pd.DataFrame:
    """Bollinger Bands. Columns: ``upper``, ``middle``, ``lower``."""
    _validate_period(period)
    if num_std <= 0:
        raise ValueError("num_std must be positive")
    close = _validate_series(close, "close")
    middle = close.rolling(window=period, min_periods=period).mean()
    std = close.rolling(window=period, min_periods=period).std(ddof=1)
    return pd.DataFrame(
        {"upper": middle + num_std * std, "middle": middle,
         "lower": middle - num_std * std},
        index=close.index,
    )


def atr(
    high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14
) -> pd.Series:
    """Average True Range with Wilder's smoothing."""
    _validate_period(period)
    high = _validate_series(high, "high")
    low = _validate_series(low, "low")
    close = _validate_series(close, "close")
    prev_close = close.shift(1)
    true_range = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    result = true_range.ewm(alpha=1.0 / period, adjust=False,
                             min_periods=period).mean()
    return result.rename(f"ATR{period}")


def vwap(
    high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series
) -> pd.Series:
    """Cumulative volume-weighted average price over the given window.

    This is a window VWAP (it does not reset per session); pass a single
    session's intraday bars for the classic session VWAP. Zero-volume
    bars contribute nothing; if total volume is zero the result is NaN.
    """
    high = _validate_series(high, "high")
    low = _validate_series(low, "low")
    close = _validate_series(close, "close")
    volume = _validate_series(volume, "volume").fillna(0.0)
    typical_price = (high + low + close) / 3.0
    cumulative_volume = volume.cumsum()
    cumulative_value = (typical_price * volume).cumsum()
    result = cumulative_value / cumulative_volume.replace(0.0, np.nan)
    return result.rename("VWAP")
