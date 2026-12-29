"""DBR Trading Bot — analytics dashboard.

Run with:  streamlit run streamlit_app.py

Shows real price history (Yahoo Finance via yfinance), technical
indicators, live news-headline sentiment (Google News RSS), an
SMA-crossover backtest with fees/slippage, and a SQLite paper-trading
portfolio. Every panel shows an honest error or empty state when data
is unavailable — nothing on this page is simulated except the paper
portfolio's money, which is labelled as such.

Educational project only. Not financial advice.
"""

from __future__ import annotations

import io
import csv
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from dbr_trading_bot.backtest import run_sma_crossover
from dbr_trading_bot.data import DataFetchError, fetch_ohlcv
from dbr_trading_bot.indicators import bollinger_bands, macd, rsi, sma
from dbr_trading_bot.paper import PaperPortfolio, PaperTradingError
from dbr_trading_bot.sentiment import SentimentFetchError, analyze_ticker

st.set_page_config(page_title="DBR Trading Bot", page_icon="📈", layout="wide")

PERIODS = ["1mo", "3mo", "6mo", "1y", "2y", "5y"]
PAPER_DB = Path("paper_portfolio.db")


@st.cache_data(ttl=900, show_spinner=False)
def load_prices(ticker: str, period: str) -> pd.DataFrame:
    return fetch_ohlcv(ticker, period=period, interval="1d")


@st.cache_data(ttl=900, show_spinner=False)
def load_sentiment(ticker: str):
    return analyze_ticker(ticker, limit=20)


def price_chart(frame: pd.DataFrame, ticker: str) -> go.Figure:
    """Candlesticks + SMA/Bollinger, RSI and MACD in stacked subplots."""
    close = frame["Close"]
    bands = bollinger_bands(close, 20, 2.0)
    rsi_values = rsi(close, 14)
    macd_frame = macd(close)

    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.04,
        row_heights=[0.55, 0.2, 0.25],
        subplot_titles=[f"{ticker} price", "RSI (14)", "MACD (12, 26, 9)"],
    )
    fig.add_trace(
        go.Candlestick(x=frame.index, open=frame["Open"], high=frame["High"],
                       low=frame["Low"], close=close, name="OHLC"),
        row=1, col=1,
    )
    for series, name, color in [
        (sma(close, 20), "SMA 20", "#f59e0b"),
        (sma(close, 50), "SMA 50", "#38bdf8"),
        (bands["upper"], "Bollinger upper", "rgba(148,163,184,0.6)"),
        (bands["lower"], "Bollinger lower", "rgba(148,163,184,0.6)"),
    ]:
        fig.add_trace(
            go.Scatter(x=frame.index, y=series, name=name,
                       line=dict(color=color, width=1.2)),
            row=1, col=1,
        )
    fig.add_trace(
        go.Scatter(x=frame.index, y=rsi_values, name="RSI",
                   line=dict(color="#a78bfa", width=1.4)),
        row=2, col=1,
    )
    for level in (30, 70):
        fig.add_hline(y=level, line_dash="dot", line_color="gray", row=2, col=1)
    fig.add_trace(
        go.Scatter(x=frame.index, y=macd_frame["macd"], name="MACD",
                   line=dict(color="#38bdf8", width=1.4)),
        row=3, col=1,
    )
    fig.add_trace(
        go.Scatter(x=frame.index, y=macd_frame["signal"], name="Signal",
                   line=dict(color="#f59e0b", width=1.4)),
        row=3, col=1,
    )
    fig.add_trace(
        go.Bar(x=frame.index, y=macd_frame["histogram"], name="Histogram",
               marker_color="rgba(148,163,184,0.5)"),
        row=3, col=1,
    )
    fig.update_layout(height=720, xaxis_rangeslider_visible=False,
                      legend=dict(orientation="h", y=1.02), margin=dict(t=60))
    return fig


def sentiment_panel(ticker: str) -> None:
    st.subheader("News sentiment")
    st.caption(
        "Live headlines from Google News RSS, scored per headline and "
        "recency-weighted (48-hour half-life). Headline sentiment is a "
        "weak, noisy signal — see README for methodology and limits."
    )
    try:
        with st.spinner("Fetching headlines…"):
            result = load_sentiment(ticker)
    except SentimentFetchError as exc:
        st.error(f"Could not fetch news for {ticker}: {exc}")
        return
    if result.headline_count == 0:
        st.warning(f"No recent headlines found for {ticker}. No score is shown "
                   "rather than inventing one.")
        return

    gauge = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=result.aggregate_score,
            number=dict(valueformat=".2f"),
            title=dict(text=f"{result.label} · confidence {result.confidence:.0%} · "
                            f"{result.headline_count} headlines ({result.method})"),
            gauge=dict(
                axis=dict(range=[-1, 1]),
                bar=dict(color="#38bdf8"),
                steps=[
                    dict(range=[-1, -0.05], color="rgba(239,68,68,0.35)"),
                    dict(range=[-0.05, 0.05], color="rgba(148,163,184,0.35)"),
                    dict(range=[0.05, 1], color="rgba(34,197,94,0.35)"),
                ],
            ),
        )
    )
    gauge.update_layout(height=260, margin=dict(t=60, b=10))
    st.plotly_chart(gauge, use_container_width=True)

    table = pd.DataFrame(
        [
            {
                "Published": h.published.strftime("%Y-%m-%d %H:%M UTC")
                if h.published else "—",
                "Headline": h.title,
                "Source": h.source,
                "Score": h.score,
                "Label": h.label,
                "Link": h.link,
            }
            for h in result.headlines
        ]
    )
    st.dataframe(
        table, use_container_width=True, hide_index=True,
        column_config={"Link": st.column_config.LinkColumn("Link", display_text="open")},
    )


def backtest_tab(frame: pd.DataFrame, ticker: str) -> None:
    st.subheader(f"SMA-crossover backtest — {ticker}")
    st.caption(
        "Long while fast SMA > slow SMA, otherwise cash. Signals lag one "
        "bar (no look-ahead); every trade pays fees + slippage."
    )
    col1, col2, col3, col4 = st.columns(4)
    fast = col1.slider("Fast SMA", 5, 50, 20)
    slow = col2.slider("Slow SMA", 20, 200, 50)
    fee_bps = col3.number_input("Fees (bps/trade)", 0.0, 100.0, 10.0, step=1.0)
    slippage_bps = col4.number_input("Slippage (bps/trade)", 0.0, 100.0, 5.0, step=1.0)
    use_rsi = st.checkbox("RSI filter: stay in cash while RSI ≥ 75 (overbought)")

    if fast >= slow:
        st.warning("Fast SMA period must be smaller than slow SMA period.")
        return
    try:
        result = run_sma_crossover(
            frame["Close"], fast_period=fast, slow_period=slow,
            rsi_filter=use_rsi, fee_bps=fee_bps, slippage_bps=slippage_bps,
        )
    except ValueError as exc:
        st.warning(str(exc))
        return

    m = result.metrics
    cols = st.columns(5)
    cols[0].metric("Strategy return", f"{m['total_return_pct']:.1f}%")
    cols[1].metric("Buy & hold", f"{m['buy_and_hold_return_pct']:.1f}%")
    cols[2].metric("Sharpe (ann.)", f"{m['sharpe_ratio']:.2f}")
    cols[3].metric("Max drawdown", f"{m['max_drawdown_pct']:.1f}%")
    cols[4].metric("Win rate / trades",
                   f"{m['win_rate_pct']:.0f}% / {int(m['trade_count'])}")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=result.equity.index, y=result.equity["equity"],
                             name="Strategy equity", line=dict(color="#38bdf8")))
    fig.update_layout(height=360, title="Equity curve (starting capital 100,000)",
                      yaxis_title="Equity", margin=dict(t=50))
    st.plotly_chart(fig, use_container_width=True)

    if result.trades:
        trades = pd.DataFrame(
            [
                {
                    "Entry": t.entry_date.date(), "Entry price": round(t.entry_price, 2),
                    "Exit": t.exit_date.date() if t.exit_date is not None else "open",
                    "Exit price": round(t.exit_price, 2) if t.exit_price else None,
                    "Net return %": round(t.return_pct, 2)
                    if t.return_pct is not None else None,
                }
                for t in result.trades
            ]
        )
        st.dataframe(trades, use_container_width=True, hide_index=True)
    else:
        st.info("No trades were triggered in this period with these parameters.")


def paper_tab(ticker: str, frame: pd.DataFrame) -> None:
    st.subheader("Paper trading (simulated money)")
    st.caption(
        "Persisted in a local SQLite file. No broker is contacted and no "
        "real orders are placed."
    )
    portfolio = PaperPortfolio(PAPER_DB)
    try:
        last_close = float(frame["Close"].iloc[-1])
        with st.form("paper_trade"):
            col1, col2, col3 = st.columns(3)
            side = col1.selectbox("Side", ["BUY", "SELL"])
            quantity = col2.number_input("Quantity", min_value=1.0, value=10.0, step=1.0)
            price = col3.number_input("Price", min_value=0.01, value=last_close, step=0.05)
            submitted = st.form_submit_button(f"{side} {ticker}")
        if submitted:
            try:
                if side == "BUY":
                    outcome = portfolio.buy(ticker, quantity, price)
                    st.success(f"Bought {quantity:g} × {ticker} @ {price:,.2f}. "
                               f"Cash left: {outcome['cash']:,.2f}")
                else:
                    outcome = portfolio.sell(ticker, quantity, price)
                    st.success(f"Sold {quantity:g} × {ticker} @ {price:,.2f}. "
                               f"Realised P&L: {outcome['realised_pnl']:,.2f}")
            except PaperTradingError as exc:
                st.error(str(exc))

        prices: dict[str, float] = {}
        for pos in portfolio.positions():
            try:
                prices[pos["ticker"]] = float(
                    load_prices(pos["ticker"], "1mo")["Close"].iloc[-1]
                )
            except DataFetchError:
                pass  # summary() marks it at cost and flags priced=False
        summary = portfolio.summary(prices)
        cols = st.columns(4)
        cols[0].metric("Equity", f"{summary['equity']:,.2f}")
        cols[1].metric("Cash", f"{summary['cash']:,.2f}")
        cols[2].metric("Realised P&L", f"{summary['realised_pnl']:,.2f}")
        cols[3].metric("Unrealised P&L", f"{summary['unrealised_pnl']:,.2f}")

        if summary["positions"]:
            st.dataframe(pd.DataFrame(summary["positions"]),
                         use_container_width=True, hide_index=True)
        else:
            st.info("No open paper positions yet.")

        journal = portfolio.journal()
        if journal:
            buffer = io.StringIO()
            writer = csv.DictWriter(buffer, fieldnames=list(journal[0].keys()))
            writer.writeheader()
            writer.writerows(journal)
            st.download_button("Download trade journal (CSV)",
                               buffer.getvalue(), "paper_journal.csv", "text/csv")
    finally:
        portfolio.close()


def main() -> None:
    st.title("📈 DBR Trading Bot")
    st.caption("Price analytics, news sentiment, backtesting and paper trading "
               "for Indian and US equities.")

    if "watchlist" not in st.session_state:
        st.session_state.watchlist = ["RELIANCE.NS", "TCS.NS", "AAPL"]
    if "ticker" not in st.session_state:
        st.session_state.ticker = "RELIANCE.NS"

    with st.sidebar:
        st.header("Symbol")
        ticker = st.text_input(
            "Ticker (NSE symbols need .NS, e.g. RELIANCE.NS)",
            value=st.session_state.ticker,
        ).strip().upper()
        period = st.selectbox("History", PERIODS, index=2)
        if st.button("Add to watchlist") and ticker:
            if ticker not in st.session_state.watchlist:
                st.session_state.watchlist.append(ticker)
        st.subheader("Watchlist")
        for symbol in list(st.session_state.watchlist):
            cols = st.columns([3, 1])
            if cols[0].button(symbol, key=f"watch_{symbol}"):
                st.session_state.ticker = symbol
                st.rerun()
            if cols[1].button("✕", key=f"remove_{symbol}"):
                st.session_state.watchlist.remove(symbol)
                st.rerun()
        st.divider()
        st.caption("Educational project. Not financial advice. "
                   "Paper trading uses simulated money only.")

    if not ticker:
        st.warning("Enter a ticker symbol to begin.")
        return
    st.session_state.ticker = ticker

    try:
        with st.spinner(f"Loading {ticker} price history…"):
            frame = load_prices(ticker, period)
    except DataFetchError as exc:
        st.error(str(exc))
        return

    last = frame.iloc[-1]
    previous_close = float(frame["Close"].iloc[-2]) if len(frame) > 1 else float(last["Close"])
    change_pct = (float(last["Close"]) / previous_close - 1.0) * 100.0
    cols = st.columns(4)
    cols[0].metric(ticker, f"{float(last['Close']):,.2f}", f"{change_pct:+.2f}%")
    cols[1].metric("Period high", f"{float(frame['High'].max()):,.2f}")
    cols[2].metric("Period low", f"{float(frame['Low'].min()):,.2f}")
    cols[3].metric("Bars loaded", f"{len(frame)}")

    tab_chart, tab_sentiment, tab_backtest, tab_paper = st.tabs(
        ["Chart & indicators", "News sentiment", "Backtest", "Paper trading"]
    )
    with tab_chart:
        st.plotly_chart(price_chart(frame, ticker), use_container_width=True)
    with tab_sentiment:
        sentiment_panel(ticker)
    with tab_backtest:
        backtest_tab(frame, ticker)
    with tab_paper:
        paper_tab(ticker, frame)

    st.divider()
    st.caption(
        "Data: Yahoo Finance (prices) and Google News RSS (headlines). "
        "Sentiment and backtest outputs are research tools, not "
        "recommendations. Educational project — not financial advice."
    )


if __name__ == "__main__":
    main()
