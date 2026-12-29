"""Indicator tests against hand-computed known values."""

import numpy as np
import pandas as pd
import pytest

from dbr_trading_bot.indicators import atr, bollinger_bands, ema, macd, rsi, sma, vwap


def series(values) -> pd.Series:
    return pd.Series([float(v) for v in values],
                     index=pd.date_range("2026-01-01", periods=len(values), freq="D"))


def test_sma_known_values_and_warmup_nan():
    result = sma(series([1, 2, 3, 4, 5]), period=3)
    assert np.isnan(result.iloc[0]) and np.isnan(result.iloc[1])
    assert result.iloc[2] == pytest.approx(2.0)
    assert result.iloc[4] == pytest.approx(4.0)


def test_ema_seeded_recurrence():
    # span=3 -> alpha=0.5; seeded at 10, then 0.5*20+0.5*10=15, 0.5*30+0.5*15=22.5
    result = ema(series([10, 20, 30, 40]), period=3)
    assert np.isnan(result.iloc[1])  # warm-up is explicit
    assert result.iloc[2] == pytest.approx(22.5)


def test_rsi_all_gains_is_100():
    result = rsi(series(range(1, 30)), period=14)
    assert result.iloc[-1] == pytest.approx(100.0)


def test_rsi_flat_series_is_50():
    result = rsi(series([100] * 30), period=14)
    assert result.iloc[-1] == pytest.approx(50.0)


def test_rsi_all_losses_is_0():
    result = rsi(series(range(30, 1, -1)), period=14)
    assert result.iloc[-1] == pytest.approx(0.0)


def test_rsi_short_series_is_all_nan():
    result = rsi(series([1, 2, 3]), period=14)
    assert result.isna().all()


def test_macd_of_constant_series_is_zero():
    frame = macd(series([50] * 60))
    tail = frame.dropna()
    assert not tail.empty
    assert np.allclose(tail["macd"], 0.0)
    assert np.allclose(tail["histogram"], 0.0)


def test_macd_rejects_fast_not_below_slow():
    with pytest.raises(ValueError):
        macd(series([1, 2, 3]), fast=26, slow=12)


def test_bollinger_middle_is_sma_and_bands_bracket_it():
    close = series([10, 11, 9, 12, 13, 11, 14, 15, 13, 16] * 3)
    bands = bollinger_bands(close, period=20, num_std=2.0)
    assert bands["middle"].iloc[-1] == pytest.approx(sma(close, 20).iloc[-1])
    valid = bands.dropna()
    assert (valid["upper"] >= valid["middle"]).all()
    assert (valid["lower"] <= valid["middle"]).all()


def test_atr_constant_range():
    # High-low always 2 and close constant -> true range always 2.
    close = series([100] * 30)
    result = atr(close + 1, close - 1, close, period=14)
    assert result.iloc[-1] == pytest.approx(2.0)


def test_vwap_known_value():
    high = series([12, 22])
    low = series([8, 18])
    close = series([10, 20])
    volume = series([100, 300])
    # typical prices 10 and 20 -> (10*100 + 20*300) / 400 = 17.5
    result = vwap(high, low, close, volume)
    assert result.iloc[0] == pytest.approx(10.0)
    assert result.iloc[1] == pytest.approx(17.5)


def test_invalid_period_rejected():
    with pytest.raises(ValueError):
        sma(series([1, 2, 3]), period=0)
