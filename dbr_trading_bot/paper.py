"""SQLite-backed paper-trading portfolio.

Simulated money only — no broker is contacted and no real orders are
placed. Cash, positions (with average cost), realised P&L and a full
trade journal are persisted in a local SQLite database so the portfolio
survives restarts. The database file is git-ignored and must never be
committed.
"""

from __future__ import annotations

import csv
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

__all__ = ["PaperPortfolio", "PaperTradingError"]


class PaperTradingError(RuntimeError):
    """Raised for invalid paper trades (insufficient cash/shares, ...)."""


_SCHEMA = """
CREATE TABLE IF NOT EXISTS account (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    cash REAL NOT NULL,
    realised_pnl REAL NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS positions (
    ticker TEXT PRIMARY KEY,
    quantity REAL NOT NULL,
    avg_cost REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    executed_at TEXT NOT NULL,
    ticker TEXT NOT NULL,
    side TEXT NOT NULL CHECK (side IN ('BUY', 'SELL')),
    quantity REAL NOT NULL,
    price REAL NOT NULL,
    realised_pnl REAL
);
"""


class PaperPortfolio:
    """A persistent simulated portfolio stored in SQLite."""

    def __init__(self, db_path: str | Path, starting_cash: float = 100_000.0):
        if starting_cash <= 0:
            raise ValueError("starting_cash must be positive")
        self.db_path = Path(db_path)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        row = self._conn.execute("SELECT cash FROM account WHERE id = 1").fetchone()
        if row is None:
            self._conn.execute(
                "INSERT INTO account (id, cash, realised_pnl) VALUES (1, ?, 0)",
                (float(starting_cash),),
            )
            self._conn.commit()

    # -- lifecycle ------------------------------------------------------
    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "PaperPortfolio":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- state ----------------------------------------------------------
    def cash(self) -> float:
        row = self._conn.execute("SELECT cash FROM account WHERE id = 1").fetchone()
        return float(row["cash"])

    def realised_pnl(self) -> float:
        row = self._conn.execute(
            "SELECT realised_pnl FROM account WHERE id = 1"
        ).fetchone()
        return float(row["realised_pnl"])

    def positions(self) -> list[dict]:
        """Open positions: ticker, quantity, avg_cost."""
        rows = self._conn.execute(
            "SELECT ticker, quantity, avg_cost FROM positions "
            "WHERE quantity > 0 ORDER BY ticker"
        ).fetchall()
        return [
            {"ticker": r["ticker"], "quantity": float(r["quantity"]),
             "avg_cost": float(r["avg_cost"])}
            for r in rows
        ]

    def journal(self) -> list[dict]:
        """All executed paper trades, oldest first."""
        rows = self._conn.execute(
            "SELECT executed_at, ticker, side, quantity, price, realised_pnl "
            "FROM trades ORDER BY id"
        ).fetchall()
        return [dict(r) for r in rows]

    # -- trading --------------------------------------------------------
    @staticmethod
    def _validate(ticker: str, quantity: float, price: float) -> str:
        symbol = ticker.strip().upper()
        if not symbol:
            raise PaperTradingError("Ticker must not be empty.")
        if quantity <= 0:
            raise PaperTradingError("Quantity must be positive.")
        if price <= 0:
            raise PaperTradingError("Price must be positive.")
        return symbol

    def buy(self, ticker: str, quantity: float, price: float) -> dict:
        """Buy ``quantity`` shares at ``price`` if cash covers the cost."""
        symbol = self._validate(ticker, quantity, price)
        cost = quantity * price
        if cost > self.cash() + 1e-9:
            raise PaperTradingError(
                f"Insufficient cash: need {cost:,.2f}, have {self.cash():,.2f}."
            )
        row = self._conn.execute(
            "SELECT quantity, avg_cost FROM positions WHERE ticker = ?", (symbol,)
        ).fetchone()
        if row is None:
            new_qty, new_avg = float(quantity), float(price)
            self._conn.execute(
                "INSERT INTO positions (ticker, quantity, avg_cost) VALUES (?, ?, ?)",
                (symbol, new_qty, new_avg),
            )
        else:
            new_qty = float(row["quantity"]) + quantity
            new_avg = (float(row["quantity"]) * float(row["avg_cost"]) + cost) / new_qty
            self._conn.execute(
                "UPDATE positions SET quantity = ?, avg_cost = ? WHERE ticker = ?",
                (new_qty, new_avg, symbol),
            )
        self._conn.execute(
            "UPDATE account SET cash = cash - ? WHERE id = 1", (cost,)
        )
        self._record(symbol, "BUY", quantity, price, None)
        self._conn.commit()
        return {"ticker": symbol, "quantity": new_qty, "avg_cost": new_avg,
                "cash": self.cash()}

    def sell(self, ticker: str, quantity: float, price: float) -> dict:
        """Sell ``quantity`` shares at ``price``; returns realised P&L."""
        symbol = self._validate(ticker, quantity, price)
        row = self._conn.execute(
            "SELECT quantity, avg_cost FROM positions WHERE ticker = ?", (symbol,)
        ).fetchone()
        held = float(row["quantity"]) if row is not None else 0.0
        if quantity > held + 1e-9:
            raise PaperTradingError(
                f"Cannot sell {quantity:g} of {symbol}; only {held:g} held."
            )
        avg_cost = float(row["avg_cost"])
        realised = (price - avg_cost) * quantity
        remaining = held - quantity
        if remaining <= 1e-9:
            self._conn.execute("DELETE FROM positions WHERE ticker = ?", (symbol,))
        else:
            self._conn.execute(
                "UPDATE positions SET quantity = ? WHERE ticker = ?",
                (remaining, symbol),
            )
        self._conn.execute(
            "UPDATE account SET cash = cash + ?, realised_pnl = realised_pnl + ? "
            "WHERE id = 1",
            (quantity * price, realised),
        )
        self._record(symbol, "SELL", quantity, price, realised)
        self._conn.commit()
        return {"ticker": symbol, "quantity": remaining,
                "realised_pnl": realised, "cash": self.cash()}

    def _record(self, ticker: str, side: str, quantity: float,
                price: float, realised_pnl: float | None) -> None:
        self._conn.execute(
            "INSERT INTO trades (executed_at, ticker, side, quantity, price, "
            "realised_pnl) VALUES (?, ?, ?, ?, ?, ?)",
            (datetime.now(timezone.utc).isoformat(timespec="seconds"),
             ticker, side, float(quantity), float(price), realised_pnl),
        )

    # -- reporting ------------------------------------------------------
    def summary(self, current_prices: dict[str, float]) -> dict:
        """Portfolio value and P&L marked to ``current_prices``.

        Positions missing from ``current_prices`` are marked at average
        cost and flagged ``priced=False`` — their unrealised P&L is
        reported as 0 rather than guessed.
        """
        enriched: list[dict] = []
        holdings_value = 0.0
        unrealised_total = 0.0
        for pos in self.positions():
            price = current_prices.get(pos["ticker"])
            priced = price is not None
            mark = float(price) if priced else pos["avg_cost"]
            market_value = mark * pos["quantity"]
            unrealised = (mark - pos["avg_cost"]) * pos["quantity"] if priced else 0.0
            holdings_value += market_value
            unrealised_total += unrealised
            enriched.append(
                {**pos, "current_price": mark, "priced": priced,
                 "market_value": market_value, "unrealised_pnl": unrealised}
            )
        cash = self.cash()
        return {
            "cash": cash,
            "holdings_value": holdings_value,
            "equity": cash + holdings_value,
            "realised_pnl": self.realised_pnl(),
            "unrealised_pnl": unrealised_total,
            "positions": enriched,
        }

    def export_journal_csv(self, path: str | Path) -> int:
        """Write the trade journal to ``path``; returns the row count."""
        rows = self.journal()
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["executed_at", "ticker", "side", "quantity",
                            "price", "realised_pnl"],
            )
            writer.writeheader()
            writer.writerows(rows)
        return len(rows)
