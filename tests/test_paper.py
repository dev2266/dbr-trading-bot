"""Paper-portfolio tests against a temporary SQLite database."""

import pytest

from dbr_trading_bot.paper import PaperPortfolio, PaperTradingError


@pytest.fixture()
def portfolio(tmp_path):
    with PaperPortfolio(tmp_path / "paper.db", starting_cash=100_000) as pf:
        yield pf


def test_buy_reduces_cash_and_records_position(portfolio):
    portfolio.buy("RELIANCE.NS", 10, 2_500)
    assert portfolio.cash() == pytest.approx(75_000)
    positions = portfolio.positions()
    assert positions == [{"ticker": "RELIANCE.NS", "quantity": 10.0,
                          "avg_cost": 2_500.0}]


def test_buy_averages_cost(portfolio):
    portfolio.buy("AAPL", 10, 100)
    portfolio.buy("AAPL", 10, 200)
    assert portfolio.positions()[0]["avg_cost"] == pytest.approx(150.0)


def test_buy_beyond_cash_is_rejected(portfolio):
    with pytest.raises(PaperTradingError):
        portfolio.buy("AAPL", 10_000, 100)
    assert portfolio.cash() == pytest.approx(100_000)
    assert portfolio.positions() == []


def test_sell_realises_pnl_and_closes_position(portfolio):
    portfolio.buy("TCS.NS", 10, 3_000)
    outcome = portfolio.sell("TCS.NS", 10, 3_300)
    assert outcome["realised_pnl"] == pytest.approx(3_000)
    assert portfolio.realised_pnl() == pytest.approx(3_000)
    assert portfolio.cash() == pytest.approx(103_000)
    assert portfolio.positions() == []


def test_sell_more_than_held_is_rejected(portfolio):
    portfolio.buy("AAPL", 5, 100)
    with pytest.raises(PaperTradingError):
        portfolio.sell("AAPL", 6, 100)


def test_summary_marks_to_market(portfolio):
    portfolio.buy("AAPL", 10, 100)
    summary = portfolio.summary({"AAPL": 120})
    assert summary["unrealised_pnl"] == pytest.approx(200)
    assert summary["equity"] == pytest.approx(100_200)
    assert summary["positions"][0]["priced"] is True


def test_summary_without_price_marks_at_cost_and_flags(portfolio):
    portfolio.buy("AAPL", 10, 100)
    summary = portfolio.summary({})
    assert summary["unrealised_pnl"] == 0.0
    assert summary["positions"][0]["priced"] is False
    assert summary["equity"] == pytest.approx(100_000)


def test_journal_csv_export(portfolio, tmp_path):
    portfolio.buy("AAPL", 10, 100)
    portfolio.sell("AAPL", 4, 110)
    out = tmp_path / "journal.csv"
    assert portfolio.export_journal_csv(out) == 2
    lines = out.read_text(encoding="utf-8").strip().splitlines()
    assert lines[0] == "executed_at,ticker,side,quantity,price,realised_pnl"
    assert ",BUY," in lines[1] and ",SELL," in lines[2]


def test_state_persists_across_reopen(tmp_path):
    db = tmp_path / "paper.db"
    with PaperPortfolio(db, starting_cash=50_000) as pf:
        pf.buy("AAPL", 10, 100)
    with PaperPortfolio(db, starting_cash=999_999) as pf:  # ignored: db exists
        assert pf.cash() == pytest.approx(49_000)
        assert pf.positions()[0]["quantity"] == 10.0
