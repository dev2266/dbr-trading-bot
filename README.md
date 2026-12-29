# DBR Trading Bot

**Live demo:** [dbr-trading-bot.streamlit.app](https://dbr-trading-bot.streamlit.app/)


A market-analytics toolkit for Indian (NSE) and US equities: live price
history with technical indicators, news-headline sentiment analysis, a
cost-aware strategy backtester, and a persistent paper-trading portfolio —
presented in a Streamlit dashboard, with a legacy Telegram bot interface.

> **Educational project. Not financial advice.** Sentiment scores and
> backtest results are research tools; they do not predict future returns.
> Paper trading uses simulated money only — no real orders are ever placed.

## Features

- **Price analytics dashboard** (Streamlit + Plotly): candlestick chart with
  SMA 20/50 and Bollinger Band overlays, RSI and MACD subplots, period
  selector (1mo–5y) and a session watchlist. NSE symbols use the `.NS`
  suffix (e.g. `RELIANCE.NS`, `TCS.NS`); US symbols work as-is (`AAPL`).
- **News sentiment analysis**: fetches current headlines per ticker from
  Google News RSS (no API key), scores each headline with VADER (with a
  built-in finance-lexicon fallback that handles negation), and aggregates
  them with recency weighting (48-hour half-life) into a
  Bullish / Bearish / Neutral label with a confidence value. Every headline
  is shown with its source, timestamp, score and link, so the aggregate can
  be audited. When no headlines are found the panel says so — it never
  fabricates a score.
- **Technical indicators** (pandas/numpy, no TA-Lib dependency): SMA, EMA,
  RSI (Wilder smoothing), MACD, Bollinger Bands, ATR and VWAP. Warm-up
  periods return NaN rather than invented values.
- **Backtester**: vectorised long-only SMA-crossover strategy with an
  optional RSI overbought filter, configurable transaction fees and
  slippage (bps per trade), one-bar signal lag to prevent look-ahead, and
  reporting of total return vs buy-and-hold, annualised Sharpe ratio, max
  drawdown, win rate, exposure and a per-trade list with net returns.
- **Paper trading**: SQLite-backed simulated portfolio with cash checks,
  average-cost positions, realised/unrealised P&L marked to live prices,
  and a downloadable CSV trade journal. State persists across restarts;
  the database file is git-ignored.
- **Telegram bot (legacy module)**: the original bot interface for
  analysis commands and alerts. It shares the indicator/sentiment code
  above; tokens are read from environment variables (`.env`), never
  hardcoded.
- **Tests + CI**: pytest suite covering sentiment scoring (offline),
  indicators against hand-computed values, backtest behaviour (including
  fee impact and no-look-ahead) and the paper portfolio; GitHub Actions
  runs it on Python 3.11 and 3.12 for every push and pull request.

## Architecture

```mermaid
flowchart LR
    subgraph Sources["External data (no API keys)"]
        YF["Yahoo Finance<br/>(yfinance)"]
        GN["Google News RSS"]
    end

    subgraph Core["dbr_trading_bot package"]
        DATA["data.py<br/>OHLCV fetch + normalise"]
        IND["indicators.py<br/>SMA · EMA · RSI · MACD<br/>Bollinger · ATR · VWAP"]
        SENT["sentiment.py<br/>headline fetch + VADER/lexicon<br/>recency-weighted aggregate"]
        BT["backtest.py<br/>SMA crossover, fees,<br/>Sharpe / drawdown / win rate"]
        PAPER["paper.py<br/>SQLite paper portfolio"]
    end

    UI["streamlit_app.py<br/>dashboard"]
    TG["Telegram bot<br/>(legacy interface)"]
    DB[("paper_portfolio.db<br/>local, git-ignored")]

    YF --> DATA
    GN --> SENT
    DATA --> IND
    DATA --> BT
    IND --> BT
    DATA --> UI
    IND --> UI
    SENT --> UI
    BT --> UI
    PAPER --> UI
    PAPER --> DB
    IND --> TG
    SENT --> TG
```

## Tech stack

| Layer | Technology |
|---|---|
| Language | Python 3.11+ |
| Dashboard | Streamlit, Plotly |
| Data | yfinance (Yahoo Finance), Google News RSS (stdlib `urllib` + XML) |
| Analysis | pandas, numpy |
| Sentiment | vaderSentiment, built-in finance lexicon fallback |
| Storage | SQLite (paper portfolio, trade journal) |
| Bot | python-telegram-bot (legacy interface) |
| Testing / CI | pytest, GitHub Actions |

## Quickstart

```bash
git clone https://github.com/dev2266/dbr-trading-bot.git
cd dbr-trading-bot
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Then open the local URL Streamlit prints, enter a ticker such as
`RELIANCE.NS` or `AAPL`, and use the Chart / News sentiment / Backtest /
Paper trading tabs.

Run the tests:

```bash
pip install pytest
python -m pytest tests/ -q
```

## Sentiment methodology

1. **Fetch** — Google News RSS search for `"<query> stock"` (company name
   preferred over bare symbol when available), up to 20 headlines, cached
   in memory for 15 minutes. Network failures raise an error that the UI
   displays; they are never masked with sample data.
2. **Score** — each headline title is scored in [-1, 1] with VADER's
   compound score. If `vaderSentiment` is not installed, a finance lexicon
   (bullish/bearish terms with weights, negation flipping within a
   3-token window, intensifiers) produces the score instead. The method
   used is reported with the result.
3. **Aggregate** — recency-weighted mean with a 48-hour half-life, so
   stale headlines fade. Labels: score > 0.05 Bullish, < -0.05 Bearish,
   otherwise Neutral.
4. **Confidence** — combines sample size (saturating at 10 headlines) with
   directional agreement, so two agreeing headlines never look as certain
   as twenty. Zero headlines → Neutral with 0% confidence.

**Limitations:** headline-only scoring misses article body context,
sarcasm and much financial nuance; VADER is a general-purpose lexicon, not
finance-trained; Google News coverage varies by ticker and language;
sentiment is at best a weak, noisy signal and is not a trading
recommendation.

## Backtest methodology

- Long-only SMA crossover: fully invested while fast SMA > slow SMA,
  otherwise in cash. Optional filter: stay in cash while RSI ≥ 75.
- The position held on day *t* is decided from data up to day *t−1*
  (one-bar lag) — no look-ahead bias.
- Every position change pays `fee_bps + slippage_bps` on the traded
  fraction (defaults: 10 + 5 bps), deducted from that day's return.
- Sharpe ratio is annualised (252 trading days, 0% risk-free rate) from
  daily strategy returns; max drawdown is measured on the equity curve;
  win rate counts closed round-trip trades net of costs.
- Results depend heavily on the chosen period and parameters, ignore
  taxes and corporate-action nuances beyond the price series used, and do
  not predict future performance.

## Project structure

```
dbr-trading-bot/
├── dbr_trading_bot/
│   ├── __init__.py
│   ├── data.py          # yfinance OHLCV fetch + normalisation, honest errors
│   ├── indicators.py    # SMA, EMA, RSI, MACD, Bollinger, ATR, VWAP
│   ├── sentiment.py     # Google News RSS + VADER/lexicon scoring + aggregation
│   ├── backtest.py      # SMA-crossover backtest with fees/slippage and metrics
│   └── paper.py         # SQLite paper-trading portfolio + CSV journal
├── streamlit_app.py     # analytics dashboard (chart, sentiment, backtest, paper)
├── tests/               # pytest suite (offline; no network needed)
├── .github/workflows/ci.yml
├── requirements.txt
└── README.md
```

## Roadmap

- Finance-tuned sentiment model (e.g. FinBERT) as an optional scorer
  alongside VADER, with a labelled-headline evaluation set.
- Sentiment-vs-next-day-return correlation study to measure whether the
  signal has any predictive value before trusting it.
- Additional backtest strategies (RSI mean-reversion, breakout) behind the
  same cost/metrics engine.
- Watchlist persistence and price/sentiment alerts.
- Reconnect the Telegram bot commands to the current package API.

## Disclaimer

This project is for education and research only. It is not financial
advice, not a recommendation to buy or sell any security, and it places no
real trades. Market data and news are provided by third parties (Yahoo
Finance, Google News) and may be delayed or inaccurate. Do your own
research and consider consulting a licensed financial adviser before
investing.
