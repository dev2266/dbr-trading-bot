"""Backtest tests on deterministic synthetic price paths."""

import numpy as np
import pandas as pd
import pytest

from dbr_trading_bot.backtest import run_sma_crossover


def price_series(values) -> pd.Series:
    return pd.Series([float(v) for v in values],
                     index=pd.date_range("2025-01-01", periods=len(values), freq="B"))


def trending_series() -> pd.Series:
    """Flat, then a steady uptrend, then a steady downtrend."""
    flat = [100.0] * 60
    up = list(np.linspace(100, 160, 80))
    down = list(np.linspace(160, 110, 60))
    return price_series(flat + up + down)


def test_uptrend_produces_profit_and_trades():
    result = run_sma_crossover(trending_series(), fast_period=10, slow_period=30)
    assert result.metrics["trade_count"] >= 1
    assert result.metrics["total_return_pct"] > 0
    assert result.metrics["final_equity"] > 100_000


def test_fees_and_slippage_reduce_equity():
    prices = trending_series()
    free = run_sma_crossover(prices, 10, 30, fee_bps=0, slippage_bps=0)
    costly = run_sma_crossover(prices, 10, 30, fee_bps=50, slippage_bps=50)
    assert costly.metrics["final_equity"] < free.metrics["final_equity"]


def test_flat_market_never_trades():
    result = run_sma_crossover(price_series([100] * 120), 10, 30)
    assert result.metrics["trade_count"] == 0
    assert result.metrics["total_return_pct"] == pytest.approx(0.0)
    assert result.metrics["max_drawdown_pct"] == pytest.approx(0.0)
    assert result.metrics["sharpe_ratio"] == 0.0


def test_metrics_are_complete_and_sane():
    result = run_sma_crossover(trending_series(), 10, 30, rsi_filter=True)
    for key in ("total_return_pct", "buy_and_hold_return_pct", "sharpe_ratio",
                "max_drawdown_pct", "win_rate_pct", "trade_count",
                "final_equity", "exposure_pct"):
        assert key in result.metrics
    assert result.metrics["max_drawdown_pct"] <= 0
    assert 0 <= result.metrics["win_rate_pct"] <= 100
    assert 0 <= result.metrics["exposure_pct"] <= 100
    assert list(result.equity.columns) == [
        "close", "position", "strategy_return", "equity", "drawdown"]


def test_no_lookahead_position_lags_signal():
    # A single-day spike at the very end cannot be captured: the position
    # for that day was decided from the previous day's signal.
    prices = price_series([100] * 80 + [200])
    result = run_sma_crossover(prices, fast_period=5, slow_period=20)
    assert result.equity["position"].iloc[-1] == 0.0
    assert result.metrics["total_return_pct"] == pytest.approx(0.0)


def test_too_short_series_raises():
    with pytest.raises(ValueError):
        run_sma_crossover(price_series([100] * 20), fast_period=10, slow_period=30)


def test_invalid_periods_raise():
    with pytest.raises(ValueError):
        run_sma_crossover(trending_series(), fast_period=30, slow_period=10)
