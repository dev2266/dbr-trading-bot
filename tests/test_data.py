"""Offline tests for OHLCV normalisation (no network)."""

import pandas as pd
import pytest

from dbr_trading_bot.data import DataFetchError, normalize_ohlcv


def raw_frame() -> pd.DataFrame:
    index = pd.date_range("2026-01-01", periods=3, freq="D", tz="Asia/Kolkata")
    return pd.DataFrame(
        {"Open": [10, 11, 12], "High": [11, 12, 13], "Low": [9, 10, 11],
         "Close": [10.5, 11.5, 12.5], "Volume": [1000, 1100, 1200],
         "Dividends": [0, 0, 0]},
        index=index,
    )


def test_normalize_keeps_ohlcv_and_strips_timezone():
    result = normalize_ohlcv(raw_frame())
    assert list(result.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert result.index.tz is None
    assert len(result) == 3


def test_normalize_flattens_multiindex_columns():
    frame = raw_frame()
    frame.columns = pd.MultiIndex.from_tuples(
        [(col, "RELIANCE.NS") for col in frame.columns]
    )
    result = normalize_ohlcv(frame)
    assert list(result.columns) == ["Open", "High", "Low", "Close", "Volume"]


def test_normalize_drops_rows_without_close():
    frame = raw_frame()
    frame.loc[frame.index[1], "Close"] = None
    assert len(normalize_ohlcv(frame)) == 2


def test_normalize_empty_frame_raises():
    with pytest.raises(DataFetchError):
        normalize_ohlcv(pd.DataFrame())
