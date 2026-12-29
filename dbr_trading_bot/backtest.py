"""Vectorised backtest of a long-only SMA-crossover strategy.

Methodology (stated plainly so results can be reproduced and challenged):

* Signal: long (fully invested) while fast SMA > slow SMA, else in cash.
* No look-ahead: the position held on day *t* is decided from data up to
  day *t-1* (signal shifted by one bar).
* Optional RSI filter: the strategy also stays in cash while RSI is at
  or above ``rsi_max`` (overbought), evaluated on the same lagged basis.
* Costs: every position change pays ``fee_bps + slippage_bps`` on the
  traded fraction, deducted from that day's return.
* Metrics are computed from the resulting daily strategy returns;
  Sharpe is annualised with 252 trading days and a 0% risk-free rate.

Past simulated performance does not predict future returns.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .indicators import rsi as _rsi
from .indicators import sma as _sma

__all__ = ["Trade", "BacktestResult", "run_sma_crossover"]

_TRADING_DAYS = 252


@dataclass(frozen=True)
class Trade:
    """One round-trip (entry to exit) in the backtest."""

    entry_date: pd.Timestamp
    entry_price: float
    exit_date: pd.Timestamp | None  # None while the position is still open
    exit_price: float | None
    return_pct: float | None  # net of entry+exit costs; None while open


@dataclass
class BacktestResult:
    """Equity curve, trades and summary metrics for one run."""

    equity: pd.DataFrame  # columns: close, position, strategy_return, equity, drawdown
    trades: list[Trade] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)


def run_sma_crossover(
    close: pd.Series,
    fast_period: int = 20,
    slow_period: int = 50,
    rsi_filter: bool = False,
    rsi_period: int = 14,
    rsi_max: float = 75.0,
    fee_bps: float = 10.0,
    slippage_bps: float = 5.0,
    initial_capital: float = 100_000.0,
) -> BacktestResult:
    """Backtest SMA crossover on a close-price series.

    Raises ``ValueError`` for invalid parameters or a series too short
    to ever produce a signal (fewer bars than ``slow_period + 2``).
    """
    if fast_period < 1 or slow_period < 2:
        raise ValueError("fast_period must be >= 1 and slow_period >= 2")
    if fast_period >= slow_period:
        raise ValueError("fast_period must be smaller than slow_period")
    if fee_bps < 0 or slippage_bps < 0:
        raise ValueError("fee_bps and slippage_bps must be non-negative")
    if initial_capital <= 0:
        raise ValueError("initial_capital must be positive")
    prices = pd.to_numeric(close, errors="coerce").dropna()
    if len(prices) < slow_period + 2:
        raise ValueError(
            f"Need at least {slow_period + 2} bars for a {slow_period}-day "
            f"SMA crossover, got {len(prices)}. Use a longer period."
        )

    fast = _sma(prices, fast_period)
    slow = _sma(prices, slow_period)
    signal = (fast > slow).astype(float)
    signal[slow.isna()] = 0.0
    if rsi_filter:
        rsi_values = _rsi(prices, rsi_period)
        signal[rsi_values.isna() | (rsi_values >= rsi_max)] = 0.0

    # Position held during day t comes from the signal at t-1.
    position = signal.shift(1).fillna(0.0)
    daily_return = prices.pct_change().fillna(0.0)
    turnover = position.diff().abs().fillna(position.abs())
    cost_rate = (fee_bps + slippage_bps) / 10_000.0
    strategy_return = position * daily_return - turnover * cost_rate
    equity_curve = initial_capital * (1.0 + strategy_return).cumprod()
    running_max = equity_curve.cummax()
    drawdown = equity_curve / running_max - 1.0

    equity = pd.DataFrame(
        {
            "close": prices,
            "position": position,
            "strategy_return": strategy_return,
            "equity": equity_curve,
            "drawdown": drawdown,
        }
    )

    trades = _extract_trades(prices, position, cost_rate)
    closed = [t for t in trades if t.return_pct is not None]
    wins = sum(1 for t in closed if t.return_pct > 0)

    std = float(strategy_return.std(ddof=1)) if len(strategy_return) > 1 else 0.0
    sharpe = (
        float(strategy_return.mean()) / std * math.sqrt(_TRADING_DAYS)
        if std > 0
        else 0.0
    )
    metrics = {
        "total_return_pct": float(equity_curve.iloc[-1] / initial_capital - 1.0) * 100.0,
        "buy_and_hold_return_pct": float(prices.iloc[-1] / prices.iloc[0] - 1.0) * 100.0,
        "sharpe_ratio": sharpe,
        "max_drawdown_pct": float(drawdown.min()) * 100.0,
        "win_rate_pct": (wins / len(closed) * 100.0) if closed else 0.0,
        "trade_count": float(len(closed)),
        "final_equity": float(equity_curve.iloc[-1]),
        "exposure_pct": float(position.mean()) * 100.0,
    }
    return BacktestResult(equity=equity, trades=trades, metrics=metrics)


def _extract_trades(
    prices: pd.Series, position: pd.Series, cost_rate: float
) -> list[Trade]:
    """Turn position changes into round-trip trades with net returns."""
    trades: list[Trade] = []
    entry_date: pd.Timestamp | None = None
    entry_price: float | None = None
    previous = 0.0
    for date, held in position.items():
        if held == 1.0 and previous == 0.0:
            entry_date, entry_price = date, float(prices.loc[date])
        elif held == 0.0 and previous == 1.0 and entry_date is not None:
            exit_price = float(prices.loc[date])
            gross = exit_price / entry_price
            # Entry and exit each pay the cost rate once.
            net_return = gross * (1.0 - cost_rate) ** 2 - 1.0
            trades.append(
                Trade(entry_date=entry_date, entry_price=entry_price,
                      exit_date=date, exit_price=exit_price,
                      return_pct=net_return * 100.0)
            )
            entry_date, entry_price = None, None
        previous = held
    if entry_date is not None:
        trades.append(
            Trade(entry_date=entry_date, entry_price=float(entry_price),
                  exit_date=None, exit_price=None, return_pct=None)
        )
    return trades
