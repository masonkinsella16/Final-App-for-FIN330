# Meridian — Stock Analytics & Portfolio Performance Dashboard

A dark-mode, brokerage-style web application built with **Python + Streamlit** for the *Data Analytics in Finance* final project. It analyzes individual stocks with technical indicators, generates an educational Buy / Sell / Hold signal, and tracks a five-stock portfolio against the SPY benchmark — all using Yahoo Finance data through `yfinance`.

> **Educational project only — not investment advice.** Meridian is an independent student project and is not affiliated with Robinhood or any brokerage.

---

## 1. Project overview

| Part | What it does | Data |
|---|---|---|
| **Part One – Stock Analysis** | Current price, 20/50-day SMA, 14-day RSI, 20-day annualized volatility, daily returns, trend classification, rules-based Buy/Sell/Hold signal | 6 months of daily **closing** prices |
| **Part Two – Portfolio** | Five editable holdings, weights validated to 100%, daily portfolio returns, total return vs. SPY, volatility, Sharpe ratio, holdings table, charts | 1 year of daily **adjusted** closes |

## 2. Features

- **Overview** – account-style home page: portfolio value, total and latest-session return, range tabs (1M/3M/6M/YTD/1Y), large value chart with optional SPY overlay, holdings, watchlist, allocation and benchmark comparison.
- **Stock Analysis** – any ticker (with quick picks), price chart with 20/50-day SMAs, RSI chart with 30/70 bands, daily-return and rolling-volatility chart, metric cards, RSI gauge, educational signal with score breakdown, reasons, conflicting signals and a written interpretation. Signal weights/thresholds are configurable.
- **Portfolio** – edit 5 tickers, weights, initial investment, risk-free rate and benchmark; live weight total; *Apply* is disabled until inputs are valid; equal-weight and reset helpers; holdings table and allocation/normalized-performance charts.
- **Performance** – total value, total %/$ return, SPY return, out/under-performance, annualized volatility vs. SPY, Sharpe ratio, CAGR, max drawdown, beta; portfolio vs. SPY (normalized to 100), cumulative returns, risk bars, individual holdings, drawdown chart, an auto-generated **Performance Interpretation**, a **daily returns** table for all five stocks, the portfolio and SPY (with CSV download), and methodology notes.
- **Market Watch** – customizable watchlist (up to 20) with company name, latest price, daily $ and % change, 1-month sparkline, a clear **DELAYED** data label and an *Analyze* shortcut.
- **Robustness** – ticker format validation, invalid/delisted detection, missing-data and short-history checks, retry with back-off for throttling, cached downloads (15 min), a *Refresh data* button, and friendly error messages instead of crashes.
- **Session state** – the selected ticker, portfolio, watchlist, signal settings and chart range persist while you move between pages.

## 3. Technology stack

| Library | Purpose |
|---|---|
| Python 3.10+ | Language |
| Streamlit | Web app framework, layout, session state, caching |
| yfinance | Yahoo Finance market data |
| pandas | Time-series manipulation |
| NumPy | Numerical calculations |
| Plotly | Interactive dark-theme charts |
| datetime / zoneinfo (stdlib) | Timestamps and market-hours labels |

## 4. Project structure

```text
stock-analytics-dashboard/
│
├── app.py            # Entire application: data layer, calculations, charts, pages
├── README.md         # This file
├── requirements.txt  # Third-party dependencies
└── .gitignore        # Python / Streamlit ignores
```

`app.py` is organized into numbered sections: configuration → styling → formatting helpers → data access (yfinance, caching, errors) → Part One calculations and signal model → Part Two portfolio calculations → market watch → charts → session state → sidebar → pages → `main()`.

## 5. Installation

You need **Python 3.10 or newer** and an internet connection (to reach Yahoo Finance).

### 5.1 Get the project

Unzip the project, then open a terminal in the project folder:

```bash
cd stock-analytics-dashboard
```

### 5.2 Create and activate a virtual environment

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell)**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Windows (Command Prompt)**

```bat
python -m venv .venv
.venv\Scripts\activate.bat
```

### 5.3 Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 5.4 Launch the application

```bash
streamlit run app.py
```

Streamlit prints a local URL (normally <http://localhost:8501>) and opens it in your browser. Stop the server with `Ctrl + C`.

## 6. Using the app

### Stock Analysis page

1. Click **Stock Analysis** in the sidebar.
2. Type a ticker (e.g. `AAPL`, `NVDA`, `BRK-B`) in **Ticker symbol** and press Enter, or click a **Popular** chip.
3. Read the price header, metric cards (SMAs, trend, RSI gauge, volatility) and the **Educational signal** panel.
4. Open **Signal methodology & settings** to change the point weights and Buy/Sell thresholds — the signal updates immediately.
5. Scroll down for the RSI and returns/volatility charts; **Calculation details** shows the formulas and the last 15 rows of data.

### Creating a five-stock portfolio

1. Click **Portfolio**.
2. Enter five **different** tickers and a weight (%) for each. The **Total weight** bar must reach exactly **100.00%** (green).
3. Set the **Initial investment**, the **Annual risk-free rate** (default 4.00%) and the **Benchmark ETF** (default SPY).
4. Press **Apply portfolio**. The button stays disabled while any input is invalid, and calculations keep using your last valid portfolio.
5. Use **Equal weight** (5 × 20%) or **Reset default** as shortcuts.
6. Review the summary, holdings table and charts, then open **Performance** for the full analytics.

The default portfolio is AAPL 25%, MSFT 20%, NVDA 20%, AMZN 20%, GOOGL 15% with $10,000.

### Market Watch

Open **Edit watchlist**, type comma-separated tickers, then press **Save watchlist**. Click **Analyze** on any row to jump to its stock analysis.

## 7. Financial calculations (Part One)

All Part One indicators use **unadjusted daily closing prices** for the last six months.

| Metric | Formula |
|---|---|
| Current price | Latest available daily close (during market hours this may be the delayed intraday price of today's bar) |
| Daily return | rₜ = Pₜ / Pₜ₋₁ − 1 |
| 20-day SMA | Mean of the last 20 closes |
| 50-day SMA | Mean of the last 50 closes |
| 14-day RSI | Wilder's method: gains/losses from daily price changes; first averages = 14-day simple mean; then avg = (prev × 13 + today) / 14; RS = avg gain / avg loss; **RSI = 100 − 100 / (1 + RS)** |
| 20-day annualized volatility | Sample std. dev. of the last 20 daily returns **× √252** |

**Trend rules (exact):** Strong Uptrend if Price > 20-day MA > 50-day MA · Strong Downtrend if Price < 20-day MA < 50-day MA · otherwise Mixed Trend.

**RSI rules:** Overbought > 70 · Oversold < 30 · otherwise Neutral.

**Volatility rules:** High > 40% · Medium > 25% · otherwise Low.

## 8. Trading-signal methodology

The assignment requires Buy, Sell or Hold but not specific thresholds, so Meridian uses a transparent additive score (all values editable in the app):

| Factor | Rule | Default points |
|---|---|---|
| Price vs 20-day SMA | above → +, below → − | ±1 |
| Price vs 50-day SMA | above → +, below → − | ±1 |
| Trend | Strong Uptrend → +, Strong Downtrend → −, Mixed → 0 | ±2 |
| RSI | Oversold → + (rebound potential), Overbought → − (stretched), Neutral → 0 | ±1 |
| Volatility | High volatility pulls the score **toward zero** by 1 point (lower conviction; never flips the sign) | 1 |

**Decision:** Buy if score ≥ +3 · Sell if score ≤ −3 · otherwise Hold. The maximum possible score with defaults is ±5.

The app also lists **conflicting signals** (e.g. uptrend but overbought; price between the two averages; high volatility) and writes a short interpretation. The signal is a mechanical summary of historical indicators — not a prediction and not personalized advice.

## 9. Portfolio metrics (Part Two)

Portfolio data are **split- and dividend-adjusted closes** (`auto_adjust=True`) for one year. Only dates where every holding and the benchmark have a price are used; nothing is forward- or back-filled.

| Metric | Formula |
|---|---|
| Stock daily return | rᵢ,ₜ = Pᵢ,ₜ / Pᵢ,ₜ₋₁ − 1 |
| Buy-and-hold positions | Each stock is bought once: sharesᵢ = investment × wᵢ / Pᵢ,₀; position value Vᵢ,ₜ = sharesᵢ × Pᵢ,ₜ; **no rebalancing** |
| Portfolio daily return | r_p,ₜ = Vₜ / Vₜ₋₁ − 1 = Σ wᵢ,ₜ₋₁ · rᵢ,ₜ, with weights that drift as prices move |
| Benchmark daily return | SPY adjusted close return |
| Total return | V_T / initial investment − 1 (benchmark compounded from its daily returns) |
| Out/under-performance | Portfolio total return − benchmark total return |
| Annualized volatility | std(r_p) × √252 |
| Annualized return | mean(r_p) × 252 (CAGR also shown) |
| Sharpe ratio | (Annualized return − annual risk-free rate) / annualized volatility; risk-free rate defaults to **4.00% per year** — an analytical assumption approximating short-term U.S. Treasury bill yields, not a live rate. It is defined once (`DEFAULT_RISK_FREE_RATE` in `app.py`), applied to both the portfolio and SPY, subtracted from the *annualized* return (never from daily returns), and configurable |
| Portfolio value | Initial investment × (1 + total return) |
| Contribution of stock i | (Vᵢ,T − Vᵢ,₀) / initial investment = wᵢ × stock return — sums exactly to the portfolio total return |
| Beta, max drawdown | cov(r_p, r_SPY)/var(r_SPY); largest peak-to-trough fall |

Holdings table columns: ticker, current (latest adjusted) price, initial weight, the stock's own 1-year return, initial dollar allocation, current allocation (shares × current price), current weight, and contribution in % and $. Because positions are not rebalanced, a stock's current allocation rises only if its own price rose, and the five current allocations add up exactly to the portfolio value.

## 10. Data source

- **Yahoo Finance**, accessed through the open-source [`yfinance`](https://github.com/ranaroussi/yfinance) library.
- Data are **not real-time**. Outside market hours you see the last close; during market hours the latest bar is a delayed quote. Every page labels the data date and fetch time.
- Downloads are cached for 15 minutes (company names for 24 hours). Use **Refresh data** in the sidebar to clear the cache.

## 11. Known limitations

- Yahoo Finance is an unofficial source: it can be delayed, change format, or **rate-limit** requests. If that happens, wait a minute and press *Refresh data*.
- The portfolio is modelled as **buy-and-hold** (bought once, never rebalanced); transaction costs, taxes, and cash drag are ignored.
- The 4.00% risk-free rate is a fixed assumption, not a live Treasury yield.
- The Performance Interpretation is generated by fixed rules from the calculated statistics; it is a summary, not advice.
- Six months of data (~125 trading days) is enough for a 50-day SMA, but the first 49 days of the SMA-50 line are blank by design.
- If a holding listed less than a year ago, all portfolio statistics use the shorter common window (a warning is shown).
- Company names come from Yahoo metadata and fall back to the ticker if unavailable.
- The interface uses custom CSS on top of Streamlit; future Streamlit releases may change some widget styling.
- Requires an internet connection; no data is stored locally.

## 12. Financial disclaimer

This application is for **educational purposes only**. Nothing in it — including Buy/Sell/Hold signals, scores, or portfolio metrics — is investment, financial, tax, or legal advice, a recommendation to buy or sell any security, or a prediction of future performance. Past performance does not guarantee future results. Market data may be delayed, incomplete, or inaccurate. Consult a licensed financial professional before making investment decisions.
