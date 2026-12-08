"""
Meridian — Stock Analytics & Portfolio Performance Dashboard
=============================================================

A Streamlit application for the Data Analytics in Finance final project.

Part One  - Individual stock analysis (6 months of daily closes):
            current price, 20/50-day SMA, 14-day RSI, 20-day annualized
            volatility, daily returns, trend classification and an
            educational Buy / Sell / Hold signal with a transparent,
            configurable scoring model.

Part Two  - Five-stock portfolio (1 year of adjusted closes):
            buy-and-hold portfolio (bought once, no rebalancing),
            total return vs. SPY, out/under-performance, annualized
            volatility and Sharpe ratio, holdings table and charts.

Data source: Yahoo Finance via the `yfinance` library. Quotes may be delayed.
Nothing in this application is investment advice.

Run with:
    pip install -r requirements.txt
    streamlit run app.py
"""

from __future__ import annotations

import html
import math
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots

try:  # zoneinfo is standard library; tzdata (a pandas dependency) supplies the database on Windows
    from zoneinfo import ZoneInfo

    NEW_YORK_TZ = ZoneInfo("America/New_York")
except Exception:  # pragma: no cover - fallback if the tz database is unavailable
    NEW_YORK_TZ = timezone(timedelta(hours=-5))


# =============================================================================
# 1. CONFIGURATION & CONSTANTS
# =============================================================================

APP_NAME = "Meridian"
TRADING_DAYS_PER_YEAR = 252          # convention used to annualize daily statistics
STOCK_HISTORY_PERIOD = "6mo"         # Part One: last six months of daily data
PORTFOLIO_HISTORY_PERIOD = "1y"      # Part Two: one year of adjusted data
DEFAULT_BENCHMARK = "SPY"
SMA_SHORT_WINDOW = 20
SMA_LONG_WINDOW = 50
RSI_WINDOW = 14
VOLATILITY_WINDOW = 20
RSI_OVERBOUGHT = 70.0
RSI_OVERSOLD = 30.0
VOL_HIGH = 0.40                      # > 40% annualized = High
VOL_MEDIUM = 0.25                    # > 25% annualized = Medium
MIN_PORTFOLIO_OBSERVATIONS = 30      # minimum aligned trading days for portfolio stats
CACHE_TTL_SECONDS = 15 * 60          # price data cache lifetime
NAME_CACHE_TTL_SECONDS = 24 * 60 * 60
MAX_WATCHLIST = 20

DEFAULT_PORTFOLIO: list[tuple[str, float]] = [
    ("AAPL", 25.0),
    ("MSFT", 20.0),
    ("NVDA", 20.0),
    ("AMZN", 20.0),
    ("GOOGL", 15.0),
]
DEFAULT_INVESTMENT = 10_000.0
# Annual risk-free rate used in every Sharpe ratio (portfolio and benchmark). An analytical assumption
# approximating short-term U.S. Treasury bill yields, not a live market rate. Single source of truth.
DEFAULT_RISK_FREE_RATE = 0.04
RISK_FREE_NOTE = "used as an approximation of short-term U.S. Treasury bill yields"
DEFAULT_WATCHLIST = ["AAPL", "NVDA", "MSFT", "GOOGL", "AMZN", "META", "TSLA", "SPY"]
QUICK_PICK_TICKERS = ["AAPL", "NVDA", "MSFT", "GOOGL", "AMZN", "META", "TSLA"]

# Colour palette (dark brokerage aesthetic)
COLORS = {
    "bg": "#0A0B0D",
    "surface": "#14161A",
    "surface_2": "#1B1E23",
    "border": "#24272E",
    "text": "#F5F6F7",
    "muted": "#8A9099",
    "green": "#00C46A",
    "red": "#FF5A4E",
    "amber": "#F5B544",
    "blue": "#5B8DEF",
    "benchmark": "#A3A9B3",
}
SERIES_COLORS = ["#00C46A", "#5B8DEF", "#F5B544", "#C77DFF", "#FF7AA2", "#4FD1C5"]

PAGES = ["Overview", "Stock Analysis", "Portfolio", "Performance", "Market Watch"]
PAGE_ICONS = {
    "Overview": ":material/space_dashboard:",
    "Stock Analysis": ":material/query_stats:",
    "Portfolio": ":material/pie_chart:",
    "Performance": ":material/trending_up:",
    "Market Watch": ":material/visibility:",
}

TICKER_PATTERN = re.compile(r"^\^?[A-Z0-9][A-Z0-9.\-=]{0,14}$")


class DataError(Exception):
    """A user-facing data problem (invalid ticker, missing data, download failure)."""


# =============================================================================
# 2. PAGE SETUP & STYLING
# =============================================================================

st.set_page_config(
    page_title=f"{APP_NAME} · Stock Analytics",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_css() -> None:
    """Custom dark brokerage theme layered over Streamlit's components."""
    c = COLORS
    st.markdown(
        f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp, .stMarkdown, button, input, textarea, select {{
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}}
.stApp {{ background: {c['bg']}; color: {c['text']}; }}
header[data-testid="stHeader"] {{ background: transparent; }}
#MainMenu, footer, [data-testid="stDecoration"], .stDeployButton, [data-testid="stAppDeployButton"] {{ display: none !important; }}
.block-container {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1320px; }}
h1, h2, h3, h4, h5, h6, p, label, span, li {{ color: {c['text']}; }}
h1 {{ font-weight: 800; letter-spacing: -0.02em; }}
h2, h3 {{ font-weight: 700; letter-spacing: -0.01em; }}
hr {{ border-color: {c['border']} !important; }}
a {{ color: {c['green']} !important; }}

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] {{ background: #0E1013; border-right: 1px solid {c['border']}; }}
section[data-testid="stSidebar"] * {{ color: {c['text']}; }}
section[data-testid="stSidebar"] [role="radiogroup"] {{ gap: 2px; }}
section[data-testid="stSidebar"] [role="radiogroup"] label {{
  padding: 10px 12px; border-radius: 10px; margin: 0; width: 100%;
  transition: background .15s ease;
}}
section[data-testid="stSidebar"] [role="radiogroup"] label:hover {{ background: {c['surface_2']}; }}
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked),
section[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] {{ background: {c['surface_2']}; }}
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p,
section[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] p {{ color: {c['green']}; font-weight: 700; }}
section[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child {{ display: none; }}
/* Accent colour for toggles, segmented controls, pills and sliders (overrides Streamlit's default red) */
[data-testid="stCheckbox"] label[data-selected="true"] > div:nth-child(2) {{ background-color: {c['green']} !important; }}
[data-testid="stButtonGroup"] button[aria-checked="true"] {{ color: {c['green']} !important; border-color: {c['green']} !important; background: rgba(0,196,106,.10) !important; }}
[data-testid="stButtonGroup"] button {{ background: transparent; border-color: {c['border']}; }}
[data-baseweb="slider"] [role="slider"] {{ background-color: {c['green']} !important; box-shadow: none !important; }}
[data-testid="stSliderThumbValue"] {{ color: {c['green']} !important; }}
*:focus-visible {{ outline-color: {c['green']} !important; }}
section[data-testid="stSidebar"] [role="radiogroup"] p {{ font-size: 0.98rem; font-weight: 500; }}
.brand {{ display:flex; align-items:center; gap:10px; padding: 4px 4px 18px 4px; }}
.brand-mark {{ width:30px; height:30px; border-radius:9px; background: linear-gradient(135deg, {c['green']}, #00895A);
  display:flex; align-items:center; justify-content:center; font-weight:800; color:#04140C; font-size:16px; }}
.brand-name {{ font-weight: 800; font-size: 1.25rem; letter-spacing: -0.02em; }}
.side-note {{ color: {c['muted']} !important; font-size: 0.78rem; line-height: 1.45; }}

/* ---------- Inputs (forced dark regardless of OS theme) ---------- */
[data-baseweb="input"], [data-baseweb="base-input"], [data-baseweb="select"] > div, [data-baseweb="textarea"],
.stNumberInput div[data-baseweb="input"], .stTextInput div[data-baseweb="input"] {{
  background: {c['surface']} !important; border-color: {c['border']} !important; border-radius: 10px !important;
}}
input, textarea {{ background: {c['surface']} !important; color: {c['text']} !important; caret-color: {c['green']}; }}
.stNumberInput button {{ background: {c['surface_2']} !important; color: {c['text']} !important; border-color: {c['border']} !important; }}
[data-baseweb="popover"] ul, [data-baseweb="menu"] {{ background: {c['surface']} !important; }}
[data-baseweb="popover"] li {{ color: {c['text']} !important; }}
[data-testid="stWidgetLabel"] p, .stSlider label p {{ color: {c['muted']} !important; font-size: 0.82rem; font-weight: 500; }}
[data-testid="stExpander"] details {{ background: {c['surface']}; border: 1px solid {c['border']}; border-radius: 14px; }}
[data-testid="stExpander"] summary p {{ font-weight: 600; }}

/* ---------- Buttons ---------- */
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {{
  border-radius: 999px; border: 1px solid {c['border']}; background: {c['surface_2']}; color: {c['text']};
  font-weight: 600; padding: 0.45rem 1.1rem; transition: all .15s ease;
}}
.stButton > button:hover {{ border-color: {c['green']}; color: {c['green']}; }}
.stButton > button[kind="primary"], [data-testid="stFormSubmitButton"] > button[kind="primary"] {{
  background: {c['green']}; color: #04140C; border: none;
}}
.stButton > button[kind="primary"]:hover {{ background: #00DB78; color: #04140C; }}
.stButton > button:disabled {{ opacity: 0.45; }}

/* ---------- Alerts ---------- */
[data-testid="stAlert"] {{ border-radius: 12px; }}

/* ---------- Cards ---------- */
.card {{ background: {c['surface']}; border: 1px solid {c['border']}; border-radius: 16px; padding: 18px 20px; height: 100%; }}
.metric-label {{ color: {c['muted']}; font-size: 0.78rem; font-weight: 600; text-transform: uppercase; letter-spacing: .06em; }}
.metric-value {{ color: {c['text']}; font-size: 1.55rem; font-weight: 700; margin-top: 6px; letter-spacing: -0.01em; }}
.metric-sub {{ color: {c['muted']}; font-size: 0.82rem; margin-top: 4px; }}
.pos {{ color: {c['green']} !important; }}
.neg {{ color: {c['red']} !important; }}
.neu {{ color: {c['muted']} !important; }}
.hero-label {{ color: {c['muted']}; font-size: 0.9rem; font-weight: 600; }}
.hero-value {{ font-size: 3rem; font-weight: 800; letter-spacing: -0.03em; line-height: 1.1; margin: 4px 0 6px 0; }}
.hero-delta {{ font-size: 1rem; font-weight: 600; }}
.hero-delta .period {{ color: {c['muted']}; font-weight: 500; margin-left: 6px; }}
.section-title {{ font-size: 1.15rem; font-weight: 700; margin: 26px 0 12px 0; }}
.badge {{ display:inline-block; padding: 4px 12px; border-radius: 999px; font-size: 0.8rem; font-weight: 700; letter-spacing: .02em; }}
.badge-pos {{ background: rgba(0,196,106,.14); color: {c['green']}; }}
.badge-neg {{ background: rgba(255,90,78,.14); color: {c['red']}; }}
.badge-neu {{ background: rgba(163,169,179,.14); color: #C9CDD3; }}
.badge-amb {{ background: rgba(245,181,68,.14); color: {c['amber']}; }}
.signal-card {{ background: {c['surface']}; border: 1px solid {c['border']}; border-radius: 18px; padding: 22px 24px; }}
.signal-word {{ font-size: 2.4rem; font-weight: 800; letter-spacing: -0.02em; }}
.rsi-track {{ position: relative; height: 10px; border-radius: 999px; margin: 14px 0 6px 0;
  background: linear-gradient(90deg, rgba(0,196,106,.55) 0%, rgba(0,196,106,.55) 30%, #2A2E36 30%, #2A2E36 70%, rgba(255,90,78,.55) 70%, rgba(255,90,78,.55) 100%); }}
.rsi-dot {{ position: absolute; top: -5px; width: 20px; height: 20px; border-radius: 50%; background: {c['text']};
  border: 3px solid {c['bg']}; transform: translateX(-50%); }}
.rsi-scale {{ display:flex; justify-content: space-between; color: {c['muted']}; font-size: 0.72rem; }}

/* ---------- Tables ---------- */
.tbl {{ width: 100%; border-collapse: collapse; font-size: 0.92rem; border: none !important; margin: 0; }}
.tbl th, .tbl td {{ border-left: none !important; border-right: none !important; border-top: none !important; background: transparent; }}
.tbl th {{ color: {c['muted']}; font-weight: 600; font-size: 0.75rem; text-transform: uppercase; letter-spacing: .06em;
  text-align: right; padding: 10px 12px; border-bottom: 1px solid {c['border']}; }}
.tbl th:first-child, .tbl td:first-child {{ text-align: left; }}
.tbl td {{ padding: 13px 12px; border-bottom: 1px solid {c['border']}; text-align: right; color: {c['text']}; }}
.tbl tr:last-child td {{ border-bottom: none; }}
.tbl tr:hover td {{ background: {c['surface_2']}; }}
.tkr {{ font-weight: 700; }}
.tkr-sub {{ color: {c['muted']}; font-size: 0.78rem; font-weight: 500; }}
.tbl-wrap {{ background: {c['surface']}; border: 1px solid {c['border']}; border-radius: 16px; padding: 6px 8px; overflow-x: auto; }}
.list-row {{ display:flex; justify-content: space-between; align-items:center; padding: 12px 4px; border-bottom: 1px solid {c['border']}; }}
.list-row:last-child {{ border-bottom: none; }}
.pill-chg {{ min-width: 84px; text-align:center; padding: 6px 10px; border-radius: 8px; font-weight: 700; font-size: 0.85rem; }}
.pill-pos {{ background: rgba(0,196,106,.14); color: {c['green']}; }}
.pill-neg {{ background: rgba(255,90,78,.14); color: {c['red']}; }}
.pill-neu {{ background: rgba(163,169,179,.14); color: #C9CDD3; }}
.disclaimer {{ color: {c['muted']}; font-size: 0.78rem; line-height: 1.5; border-top: 1px solid {c['border']}; padding-top: 14px; margin-top: 30px; }}
.weight-bar {{ height: 8px; border-radius: 999px; background: #2A2E36; overflow: hidden; margin: 8px 0 4px 0; }}
.weight-fill {{ height: 100%; border-radius: 999px; }}
.score-row {{ display:grid; grid-template-columns: 1.3fr 2fr 0.6fr; gap: 10px; padding: 10px 2px; border-bottom: 1px solid {c['border']}; font-size: 0.9rem; }}
.score-row:last-child {{ border-bottom: none; }}
.score-pts {{ text-align: right; font-weight: 700; }}
@media (max-width: 768px) {{
  .hero-value {{ font-size: 2.2rem; }}
  .metric-value {{ font-size: 1.25rem; }}
  .block-container {{ padding-left: 1rem; padding-right: 1rem; }}
}}
</style>
""",
        unsafe_allow_html=True,
    )


# =============================================================================
# 3. FORMATTING HELPERS
# =============================================================================


def is_number(value: object) -> bool:
    """True for finite real numbers (guards against None / NaN / inf)."""
    try:
        return value is not None and math.isfinite(float(value))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False


def fmt_money(value: float | None, decimals: int = 2) -> str:
    if not is_number(value):
        return "—"
    sign = "-" if value < 0 else ""
    return f"{sign}${abs(value):,.{decimals}f}"


def fmt_signed_money(value: float | None) -> str:
    if not is_number(value):
        return "—"
    sign = "+" if value >= 0 else "-"
    return f"{sign}${abs(value):,.2f}"


def fmt_pct(value: float | None, signed: bool = True, decimals: int = 2) -> str:
    """Format a decimal fraction (0.1234) as a percentage string (+12.34%)."""
    if not is_number(value):
        return "—"
    return f"{value * 100:+.{decimals}f}%" if signed else f"{value * 100:.{decimals}f}%"


def fmt_num(value: float | None, decimals: int = 2) -> str:
    return f"{value:,.{decimals}f}" if is_number(value) else "—"


def tone(value: float | None) -> str:
    """CSS class for a signed value: pos / neg / neu."""
    if not is_number(value) or value == 0:
        return "neu"
    return "pos" if value > 0 else "neg"


def esc(text: object) -> str:
    return html.escape(str(text))


def render_html(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def metric_card(label: str, value: str, sub: str = "", value_class: str = "", sub_class: str = "") -> str:
    sub_html = f'<div class="metric-sub {sub_class}">{sub}</div>' if sub else ""
    return (
        f'<div class="card"><div class="metric-label">{esc(label)}</div>'
        f'<div class="metric-value {value_class}">{value}</div>{sub_html}</div>'
    )


def render_metric_row(cards: list[str]) -> None:
    cols = st.columns(len(cards))
    for col, card in zip(cols, cards):
        with col:
            render_html(card)


def section_title(text: str) -> None:
    render_html(f'<div class="section-title">{esc(text)}</div>')


def badge(text: str, kind: str = "neu") -> str:
    return f'<span class="badge badge-{kind}">{esc(text)}</span>'


# =============================================================================
# 4. DATA ACCESS LAYER (yfinance + caching + error handling)
# =============================================================================


def normalize_ticker(raw: str) -> str:
    return (raw or "").strip().upper()


def ticker_format_error(ticker: str) -> str | None:
    """Return an error message if the ticker string is not a plausible symbol."""
    if not ticker:
        return "Please enter a ticker symbol."
    if not TICKER_PATTERN.match(ticker):
        return (
            f"'{ticker}' is not a valid ticker format. Use letters/numbers, optionally with "
            "'.', '-' or '=' (e.g. AAPL, BRK-B, ^GSPC)."
        )
    return None


def _looks_like_rate_limit(exc: Exception) -> bool:
    text = f"{type(exc).__name__} {exc}".lower()
    return "ratelimit" in text or "rate limit" in text or "too many requests" in text or "429" in text


def _yfinance_error_for(ticker: str) -> str | None:
    """yfinance records per-ticker failures in a private dict; read it defensively."""
    try:
        errors = getattr(yf.shared, "_ERRORS", {}) or {}
        message = errors.get(ticker)
        return str(message) if message else None
    except Exception:
        return None


def _download_with_retry(tickers: list[str], period: str, auto_adjust: bool, retries: int = 3) -> pd.DataFrame:
    """Call yf.download with exponential back-off for throttling / transient network errors."""
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            return yf.download(
                tickers,
                period=period,
                interval="1d",
                auto_adjust=auto_adjust,
                progress=False,
                group_by="column",
                threads=True,
            )
        except Exception as exc:  # yfinance raises a variety of exception types
            last_exc = exc
            if attempt < retries - 1:
                time.sleep(1.5 * (2**attempt))  # 1.5s, 3s back-off (throttling awareness)
    if last_exc is not None and _looks_like_rate_limit(last_exc):
        raise DataError(
            "Yahoo Finance is rate-limiting requests right now. Wait a minute, then use "
            "'Refresh data' in the sidebar."
        ) from last_exc
    raise DataError(f"Could not download data from Yahoo Finance ({type(last_exc).__name__}: {last_exc}).") from last_exc


def _extract_field(raw: pd.DataFrame, field_name: str, tickers: list[str]) -> pd.DataFrame:
    """Return a Date x Ticker frame for one price field, handling yfinance's column layouts."""
    if raw is None or raw.empty:
        return pd.DataFrame(columns=tickers, dtype=float)
    if isinstance(raw.columns, pd.MultiIndex):
        level0 = raw.columns.get_level_values(0)
        if field_name in level0:
            out = raw[field_name]
        elif field_name in raw.columns.get_level_values(1):
            out = raw.xs(field_name, axis=1, level=1)
        else:
            return pd.DataFrame(index=raw.index, columns=tickers, dtype=float)
    else:
        if field_name not in raw.columns:
            return pd.DataFrame(index=raw.index, columns=tickers, dtype=float)
        out = raw[[field_name]].rename(columns={field_name: tickers[0]})
    if isinstance(out, pd.Series):
        out = out.to_frame(tickers[0])
    out = out.reindex(columns=tickers).apply(pd.to_numeric, errors="coerce")
    index = pd.DatetimeIndex(out.index)
    if index.tz is not None:
        index = index.tz_localize(None)
    out.index = index.normalize()
    out = out[~out.index.duplicated(keep="last")].sort_index()
    # Non-positive prices are data errors; treat them as missing rather than computing returns on them.
    return out.where(out > 0)


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def load_prices(tickers: tuple[str, ...], period: str, adjusted: bool) -> tuple[pd.DataFrame, str]:
    """
    Download daily closing prices for several tickers in ONE request.

    adjusted=True  -> split- and dividend-adjusted closes (auto_adjust=True), used for portfolio returns.
    adjusted=False -> raw closing prices, used for single-stock indicators (the assignment's "closing price").

    Returns (prices, fetched_at_utc_iso). Tickers with no data are returned as all-NaN columns so
    callers can report them explicitly instead of silently dropping them.
    """
    ticker_list = list(dict.fromkeys(tickers))
    raw = _download_with_retry(ticker_list, period=period, auto_adjust=adjusted)
    closes = _extract_field(raw, "Close", ticker_list)
    if closes.dropna(how="all").empty:
        reasons = [r for r in (_yfinance_error_for(t) for t in ticker_list) if r]
        reason_text = f" Details: {reasons[0]}" if reasons else ""
        if any("rate" in r.lower() for r in reasons):
            raise DataError("Yahoo Finance is rate-limiting requests. Wait a minute and press 'Refresh data'.")
        raise DataError(
            f"No price data returned for {', '.join(ticker_list)}. The symbol(s) may be invalid or delisted, "
            f"or Yahoo Finance may be unreachable (check your internet connection) or rate-limiting. "
            f"Try 'Refresh data' in a minute.{reason_text}"
        )
    fetched_at = datetime.now(timezone.utc).isoformat()
    return closes, fetched_at


@st.cache_data(ttl=NAME_CACHE_TTL_SECONDS, show_spinner=False)
def load_company_name(ticker: str) -> str:
    """Company short name from Yahoo Finance metadata; falls back to the ticker on any failure."""
    try:
        info = yf.Ticker(ticker).info or {}
        name = info.get("shortName") or info.get("longName")
        return str(name) if name else ticker
    except Exception:
        return ticker


def load_single_close(ticker: str, period: str = STOCK_HISTORY_PERIOD) -> tuple[pd.Series, str]:
    """Validated closing-price series for one ticker (raw closes, NaNs removed)."""
    error = ticker_format_error(ticker)
    if error:
        raise DataError(error)
    prices, fetched_at = load_prices((ticker,), period, False)
    close = prices[ticker].dropna() if ticker in prices else pd.Series(dtype=float)
    if close.empty:
        raise DataError(f"No price history found for '{ticker}'. Check that the symbol is correct and still listed.")
    return close, fetched_at


def describe_freshness(last_bar: pd.Timestamp) -> str:
    """Honest label describing what the latest daily bar represents."""
    now_et = datetime.now(NEW_YORK_TZ)
    bar_date = pd.Timestamp(last_bar).date()
    market_open = now_et.replace(hour=9, minute=30, second=0, microsecond=0)
    market_close = now_et.replace(hour=16, minute=0, second=0, microsecond=0)
    if bar_date == now_et.date() and now_et.weekday() < 5 and market_open <= now_et < market_close:
        return f"Intraday · delayed Yahoo Finance quote for {bar_date:%b %d, %Y} (not real-time)"
    if bar_date == now_et.date():
        return f"Latest available · {bar_date:%b %d, %Y} (may be delayed)"
    return f"Last close · {bar_date:%b %d, %Y}"


def fmt_fetched(fetched_iso: str) -> str:
    try:
        ts = datetime.fromisoformat(fetched_iso).astimezone(NEW_YORK_TZ)
        return ts.strftime("%b %d, %I:%M %p ET")
    except Exception:
        return fetched_iso


# =============================================================================
# 5. FINANCIAL CALCULATIONS — PART ONE (single stock)
# =============================================================================


def simple_moving_average(close: pd.Series, window: int) -> pd.Series:
    """SMA_t = mean(P_{t-window+1} ... P_t). NaN until a full window exists."""
    return close.rolling(window=window, min_periods=window).mean()


def daily_returns(close: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    """Simple daily return r_t = P_t / P_{t-1} - 1."""
    return close.pct_change(fill_method=None)


def _rsi_from_averages(avg_gain: float, avg_loss: float) -> float:
    if avg_loss == 0:
        return 100.0 if avg_gain > 0 else 50.0  # no losses -> RSI 100; flat prices -> neutral 50
    relative_strength = avg_gain / avg_loss
    return 100.0 - 100.0 / (1.0 + relative_strength)


def relative_strength_index(close: pd.Series, period: int = RSI_WINDOW) -> pd.Series:
    """
    14-day RSI using Wilder's smoothing.

        change_t   = P_t - P_{t-1}
        gain_t     = max(change_t, 0),  loss_t = max(-change_t, 0)
        first avg  = simple mean of the first `period` gains / losses
        next avg   = (prev_avg * (period - 1) + current) / period
        RS         = avg_gain / avg_loss
        RSI        = 100 - 100 / (1 + RS)
    """
    values = close.to_numpy(dtype=float)
    rsi = np.full(len(values), np.nan)
    if len(values) <= period:
        return pd.Series(rsi, index=close.index, name="RSI")
    changes = np.diff(values, prepend=np.nan)
    gains = np.where(changes > 0, changes, 0.0)
    losses = np.where(changes < 0, -changes, 0.0)
    avg_gain = gains[1 : period + 1].mean()
    avg_loss = losses[1 : period + 1].mean()
    rsi[period] = _rsi_from_averages(avg_gain, avg_loss)
    for i in range(period + 1, len(values)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
        rsi[i] = _rsi_from_averages(avg_gain, avg_loss)
    return pd.Series(rsi, index=close.index, name="RSI")


def rolling_annualized_volatility(returns: pd.Series, window: int = VOLATILITY_WINDOW) -> pd.Series:
    """Annualized volatility = sample std. dev. of the last `window` daily returns × √252."""
    return returns.rolling(window=window, min_periods=window).std(ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR)


def classify_trend(price: float, sma20: float, sma50: float) -> str:
    """Assignment rule: Price > 20MA > 50MA = Strong Uptrend; Price < 20MA < 50MA = Strong Downtrend."""
    if price > sma20 > sma50:
        return "Strong Uptrend"
    if price < sma20 < sma50:
        return "Strong Downtrend"
    return "Mixed Trend"


def classify_rsi(rsi_value: float) -> str:
    if rsi_value > RSI_OVERBOUGHT:
        return "Overbought"
    if rsi_value < RSI_OVERSOLD:
        return "Oversold"
    return "Neutral"


def classify_volatility(volatility: float) -> str:
    if volatility > VOL_HIGH:
        return "High"
    if volatility > VOL_MEDIUM:
        return "Medium"
    return "Low"


@dataclass
class StockSnapshot:
    ticker: str
    frame: pd.DataFrame          # Close, SMA20, SMA50, RSI, Return, Vol20
    price: float
    previous_close: float
    sma20: float
    sma50: float
    rsi: float
    volatility: float
    trend: str
    rsi_state: str
    volatility_state: str
    as_of: pd.Timestamp
    fetched_at: str

    @property
    def change(self) -> float:
        return self.price - self.previous_close

    @property
    def change_pct(self) -> float:
        return self.price / self.previous_close - 1 if self.previous_close else float("nan")

    @property
    def period_return(self) -> float:
        first = self.frame["Close"].iloc[0]
        return self.price / first - 1 if first else float("nan")


def build_stock_snapshot(ticker: str) -> StockSnapshot:
    """Download 6 months of closes and compute every Part One indicator."""
    close, fetched_at = load_single_close(ticker)
    if len(close) < SMA_LONG_WINDOW:
        raise DataError(
            f"Insufficient history for {ticker}: {len(close)} trading days available, but the "
            f"{SMA_LONG_WINDOW}-day moving average needs at least {SMA_LONG_WINDOW}."
        )
    frame = pd.DataFrame({"Close": close})
    frame["SMA20"] = simple_moving_average(close, SMA_SHORT_WINDOW)
    frame["SMA50"] = simple_moving_average(close, SMA_LONG_WINDOW)
    frame["RSI"] = relative_strength_index(close, RSI_WINDOW)
    frame["Return"] = daily_returns(close)
    frame["Vol20"] = rolling_annualized_volatility(frame["Return"], VOLATILITY_WINDOW)

    latest = frame.iloc[-1]
    for column in ("SMA20", "SMA50", "RSI", "Vol20"):
        if not is_number(latest[column]):
            raise DataError(f"Could not compute {column} for {ticker} — the latest data point is incomplete.")

    return StockSnapshot(
        ticker=ticker,
        frame=frame,
        price=float(latest["Close"]),
        previous_close=float(frame["Close"].iloc[-2]),
        sma20=float(latest["SMA20"]),
        sma50=float(latest["SMA50"]),
        rsi=float(latest["RSI"]),
        volatility=float(latest["Vol20"]),
        trend=classify_trend(latest["Close"], latest["SMA20"], latest["SMA50"]),
        rsi_state=classify_rsi(latest["RSI"]),
        volatility_state=classify_volatility(latest["Vol20"]),
        as_of=frame.index[-1],
        fetched_at=fetched_at,
    )


# ---------------------------------------------------------------- Signal model


@dataclass
class SignalConfig:
    """Configurable, transparent scoring weights and thresholds for the educational signal."""

    weight_price_vs_sma20: float = 1.0
    weight_price_vs_sma50: float = 1.0
    weight_trend: float = 2.0
    weight_rsi: float = 1.0
    high_volatility_penalty: float = 1.0
    buy_threshold: float = 3.0
    sell_threshold: float = -3.0


@dataclass
class SignalResult:
    recommendation: str
    score: float
    max_score: float
    breakdown: list[tuple[str, str, float]] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)
    interpretation: str = ""


def generate_signal(snap: StockSnapshot, cfg: SignalConfig) -> SignalResult:
    """
    Additive score model:
      + Price vs 20-day SMA : +w if above, -w if below
      + Price vs 50-day SMA : +w if above, -w if below
      + Trend               : +w Strong Uptrend, -w Strong Downtrend, 0 Mixed
      + RSI                 : +w Oversold (rebound potential), -w Overbought (stretched), 0 Neutral
      + Volatility          : High volatility pulls the score toward 0 by `penalty` (never flips its sign)
    Buy if score >= buy_threshold, Sell if score <= sell_threshold, otherwise Hold.
    """
    breakdown: list[tuple[str, str, float]] = []
    reasons: list[str] = []

    def above_below(level: float, name: str, weight: float) -> float:
        if snap.price > level:
            pts = weight
            obs = f"Price {fmt_money(snap.price)} above {name} {fmt_money(level)}"
        elif snap.price < level:
            pts = -weight
            obs = f"Price {fmt_money(snap.price)} below {name} {fmt_money(level)}"
        else:
            pts = 0.0
            obs = f"Price equal to {name}"
        breakdown.append((f"Price vs {name}", obs, pts))
        return pts

    score = 0.0
    score += above_below(snap.sma20, "20-day SMA", cfg.weight_price_vs_sma20)
    score += above_below(snap.sma50, "50-day SMA", cfg.weight_price_vs_sma50)

    trend_pts = {"Strong Uptrend": cfg.weight_trend, "Strong Downtrend": -cfg.weight_trend}.get(snap.trend, 0.0)
    breakdown.append(("Trend", snap.trend, trend_pts))
    score += trend_pts

    rsi_pts = {"Oversold": cfg.weight_rsi, "Overbought": -cfg.weight_rsi}.get(snap.rsi_state, 0.0)
    breakdown.append(("RSI (14)", f"{snap.rsi:.1f} · {snap.rsi_state}", rsi_pts))
    score += rsi_pts

    vol_adjustment = 0.0
    if snap.volatility_state == "High" and score != 0:
        dampened = math.copysign(max(abs(score) - cfg.high_volatility_penalty, 0.0), score)
        vol_adjustment = dampened - score
        score = dampened
    breakdown.append(
        ("Volatility (20d)", f"{fmt_pct(snap.volatility, signed=False, decimals=1)} · {snap.volatility_state}", vol_adjustment)
    )

    if score >= cfg.buy_threshold:
        recommendation = "Buy"
    elif score <= cfg.sell_threshold:
        recommendation = "Sell"
    else:
        recommendation = "Hold"

    max_score = cfg.weight_price_vs_sma20 + cfg.weight_price_vs_sma50 + cfg.weight_trend + cfg.weight_rsi

    # Reasons (supporting evidence for the call)
    if snap.trend == "Strong Uptrend":
        reasons.append("Price is above a rising short-term average that is itself above the long-term average — a clean uptrend.")
    elif snap.trend == "Strong Downtrend":
        reasons.append("Price is below the 20-day SMA, which is below the 50-day SMA — a clean downtrend.")
    else:
        reasons.append("Moving averages are not aligned in either direction, so the trend is mixed.")
    if snap.rsi_state == "Overbought":
        reasons.append(f"RSI of {snap.rsi:.1f} is above {RSI_OVERBOUGHT:.0f}: recent gains are large relative to losses.")
    elif snap.rsi_state == "Oversold":
        reasons.append(f"RSI of {snap.rsi:.1f} is below {RSI_OVERSOLD:.0f}: recent selling has been heavy.")
    else:
        reasons.append(f"RSI of {snap.rsi:.1f} is in the neutral 30–70 band — momentum is not extreme.")
    reasons.append(
        f"20-day annualized volatility is {fmt_pct(snap.volatility, signed=False, decimals=1)} ({snap.volatility_state.lower()})."
    )

    # Conflicting signals
    conflicts: list[str] = []
    if snap.trend == "Strong Uptrend" and snap.rsi_state == "Overbought":
        conflicts.append("Trend is up but RSI is overbought — momentum may be stretched and a pullback is possible.")
    if snap.trend == "Strong Downtrend" and snap.rsi_state == "Oversold":
        conflicts.append("Trend is down but RSI is oversold — a short-term bounce is possible against the trend.")
    if (snap.price > snap.sma20) != (snap.price > snap.sma50):
        conflicts.append("Price sits between the 20- and 50-day averages — short- and medium-term signals disagree.")
    if snap.sma20 > snap.sma50 and snap.price < snap.sma20:
        conflicts.append("The 20-day SMA is above the 50-day, but price has slipped below the 20-day — a possible pullback.")
    if snap.sma20 < snap.sma50 and snap.price > snap.sma20:
        conflicts.append("The 20-day SMA is below the 50-day, but price has climbed above the 20-day — a possible recovery attempt.")
    if snap.volatility_state == "High":
        conflicts.append("High volatility widens the range of likely outcomes, so every signal here is less reliable.")

    direction = {"Buy": "constructive", "Sell": "weak", "Hold": "inconclusive"}[recommendation]
    interpretation = (
        f"{snap.ticker} scores {score:+.1f} on a scale of ±{max_score:.0f}. The technical picture is {direction}: "
        f"the stock is in a {snap.trend.lower()}, RSI reads {snap.rsi_state.lower()} at {snap.rsi:.1f}, and "
        f"volatility is {snap.volatility_state.lower()}. "
    )
    if recommendation == "Hold":
        interpretation += (
            f"The score sits between the Sell threshold ({cfg.sell_threshold:+.1f}) and the Buy threshold "
            f"({cfg.buy_threshold:+.1f}), so the rules do not produce a directional call."
        )
    else:
        threshold = cfg.buy_threshold if recommendation == "Buy" else cfg.sell_threshold
        interpretation += f"The score crosses the {recommendation} threshold of {threshold:+.1f}."
    if conflicts:
        interpretation += " Note the conflicting signals listed before drawing conclusions."

    return SignalResult(recommendation, score, max_score, breakdown, reasons, conflicts, interpretation)


# =============================================================================
# 6. FINANCIAL CALCULATIONS — PART TWO (portfolio)
# =============================================================================


def validate_portfolio_inputs(tickers: list[str], weights_pct: list[float], investment: float) -> list[str]:
    """Return a list of human-readable validation errors (empty list = valid)."""
    errors: list[str] = []
    if len(tickers) != 5:
        errors.append("The portfolio must contain exactly five holdings.")
    for i, ticker in enumerate(tickers, start=1):
        problem = ticker_format_error(ticker)
        if problem:
            errors.append(f"Holding {i}: {problem}")
    seen = [t for t in tickers if t]
    if len(set(seen)) != len(seen):
        errors.append("Each ticker can only appear once.")
    if any((not is_number(w)) or w < 0 for w in weights_pct):
        errors.append("Weights must be zero or positive numbers.")
    total = sum(w for w in weights_pct if is_number(w))
    if abs(total - 100.0) > 0.005:
        errors.append(f"Weights must sum to exactly 100% (currently {total:.2f}%).")
    if not is_number(investment) or investment <= 0:
        errors.append("Initial investment must be greater than $0.")
    return errors


@dataclass
class PortfolioResult:
    tickers: list[str]
    weights: np.ndarray              # decimals, sum to 1
    benchmark: str
    investment: float
    risk_free_rate: float
    prices: pd.DataFrame             # aligned adjusted closes (holdings + benchmark)
    stock_returns: pd.DataFrame      # daily returns of each holding
    portfolio_returns: pd.Series
    benchmark_returns: pd.Series
    portfolio_growth: pd.Series      # growth of $1 (starts at 1.0)
    benchmark_growth: pd.Series
    portfolio_value: pd.Series       # dollars
    total_return: float
    benchmark_total_return: float
    excess_return: float
    annualized_return: float         # arithmetic: mean daily return × 252 (used in Sharpe)
    cagr: float
    annualized_volatility: float
    benchmark_annualized_volatility: float
    sharpe_ratio: float
    benchmark_sharpe_ratio: float
    max_drawdown: float
    benchmark_max_drawdown: float
    beta: float
    holdings: pd.DataFrame
    warnings: list[str]
    fetched_at: str

    @property
    def start_date(self) -> pd.Timestamp:
        return self.prices.index[0]

    @property
    def end_date(self) -> pd.Timestamp:
        return self.prices.index[-1]

    @property
    def current_value(self) -> float:
        return float(self.portfolio_value.iloc[-1])

    @property
    def latest_session_return(self) -> float:
        return float(self.portfolio_returns.iloc[-1])

    @property
    def latest_session_dollar(self) -> float:
        return float(self.portfolio_value.iloc[-1] - self.portfolio_value.iloc[-2])


def annualized_volatility(returns: pd.Series) -> float:
    """σ_annual = σ_daily × √252 (sample standard deviation)."""
    if len(returns) < 2:
        return float("nan")
    return float(returns.std(ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR))


def sharpe_ratio(annual_return: float, annual_vol: float, risk_free: float) -> float:
    """Sharpe = (annualized return − annual risk-free rate) / annualized volatility (NaN if σ = 0)."""
    if not is_number(annual_vol) or annual_vol <= 0:
        return float("nan")
    return (annual_return - risk_free) / annual_vol


def max_drawdown(growth: pd.Series) -> float:
    """Largest peak-to-trough decline of a growth curve (negative number)."""
    running_peak = growth.cummax()
    return float((growth / running_peak - 1).min())


def compute_portfolio(
    prices: pd.DataFrame,
    tickers: list[str],
    weights_pct: list[float],
    benchmark: str,
    investment: float,
    risk_free_rate: float,
    fetched_at: str,
) -> PortfolioResult:
    """
    Buy-and-hold portfolio on adjusted closes (no rebalancing after the initial purchase).

        Shares_i   = Investment · w_i / P_i,0             (bought once on the first day)
        V_i,t      = Shares_i · P_i,t                     (position value, drifts with its own price)
        V_t        = Σ_i V_i,t                            (portfolio value = sum of holdings)
        r_p,t      = V_t / V_{t−1} − 1 = Σ_i w_i,t−1 · r_i,t   (w_i,t−1 = drifting weight V_i,t−1 / V_t−1)
        Growth_t   = V_t / Investment                     (growth of $1)
        Total ret  = Growth_T − 1
        σ_annual   = std(r_p) × √252
        R_annual   = mean(r_p) × 252
        Sharpe     = (R_annual − r_f) / σ_annual
    """
    errors = validate_portfolio_inputs(tickers, weights_pct, investment)
    if errors:
        raise DataError(" ".join(errors))
    weights = np.array(weights_pct, dtype=float) / 100.0
    columns = tickers + [benchmark]
    warnings: list[str] = []

    frame = prices.reindex(columns=columns)
    missing = [c for c in columns if frame[c].dropna().empty]
    if missing:
        raise DataError(
            f"No price data for {', '.join(missing)}. Fix or replace these tickers — the portfolio is not "
            "calculated with missing holdings because that would misstate returns."
        )

    # Common window: start when every series has data (no back-filling of prices that did not exist).
    first_valid = {c: frame[c].first_valid_index() for c in columns}
    common_start = max(first_valid.values())
    late_starters = [c for c, d in first_valid.items() if d == common_start and d > frame.index[0] + pd.Timedelta(days=7)]
    if late_starters:
        warnings.append(
            f"{', '.join(late_starters)} has price history only from {common_start:%b %d, %Y}; "
            "all calculations use that shorter common window."
        )
    frame = frame.loc[common_start:]

    # Dates where any series is missing are dropped (not forward-filled), so a return is never invented.
    incomplete_rows = int(frame.isna().any(axis=1).sum())
    if incomplete_rows:
        warnings.append(
            f"{incomplete_rows} trading day(s) had a missing price for at least one holding and were excluded; "
            "returns across those gaps are measured from the previous complete day."
        )
    frame = frame.dropna(how="any")

    if len(frame) < MIN_PORTFOLIO_OBSERVATIONS + 1:
        raise DataError(
            f"Only {len(frame)} complete trading days are available for this portfolio; at least "
            f"{MIN_PORTFOLIO_OBSERVATIONS + 1} are needed for meaningful statistics."
        )

    returns = frame.pct_change(fill_method=None).iloc[1:]
    stock_returns = returns[tickers]
    # Buy-and-hold: each position is bought once and then moves with its own price.
    initial_allocations = investment * weights
    position_values = frame[tickers] / frame[tickers].iloc[0] * initial_allocations  # V_i,t in dollars
    total_values = position_values.sum(axis=1)
    portfolio_returns = (total_values / total_values.shift(1) - 1).iloc[1:].rename("Portfolio")
    benchmark_returns = returns[benchmark].rename(benchmark)

    def growth_curve(daily: pd.Series) -> pd.Series:
        curve = (1 + daily).cumprod()
        return pd.concat([pd.Series([1.0], index=[frame.index[0]]), curve])

    portfolio_growth = growth_curve(portfolio_returns)
    benchmark_growth = growth_curve(benchmark_returns)
    portfolio_value = portfolio_growth * investment

    total_return = float(portfolio_growth.iloc[-1] - 1)
    benchmark_total_return = float(benchmark_growth.iloc[-1] - 1)
    n_days = len(portfolio_returns)
    ann_return = float(portfolio_returns.mean() * TRADING_DAYS_PER_YEAR)
    bench_ann_return = float(benchmark_returns.mean() * TRADING_DAYS_PER_YEAR)
    cagr = float(portfolio_growth.iloc[-1] ** (TRADING_DAYS_PER_YEAR / n_days) - 1)
    ann_vol = annualized_volatility(portfolio_returns)
    bench_vol = annualized_volatility(benchmark_returns)

    bench_var = float(benchmark_returns.var(ddof=1))
    beta = float(portfolio_returns.cov(benchmark_returns) / bench_var) if bench_var > 0 else float("nan")

    # Exact return attribution for a buy-and-hold portfolio:
    #   contribution_i = (V_i,T − V_i,0) / Investment = w_i · R_i     and   Σ_i contribution_i = Growth_T − 1
    current_allocations = position_values.iloc[-1].to_numpy()
    contributions = (current_allocations - initial_allocations) / investment

    last_prices = frame[tickers].iloc[-1]
    first_prices = frame[tickers].iloc[0]
    holdings = pd.DataFrame(
        {
            "Ticker": tickers,
            "Price": last_prices.to_numpy(),
            "Weight": weights,
            "Return": (last_prices / first_prices - 1).to_numpy(),
            "Volatility": [annualized_volatility(stock_returns[t]) for t in tickers],
            "Initial Allocation": investment * weights,
            "Current Allocation": current_allocations,
            "Current Weight": current_allocations / current_allocations.sum(),
            "Contribution": contributions,
            "Contribution $": contributions * investment,
        }
    )

    return PortfolioResult(
        tickers=tickers,
        weights=weights,
        benchmark=benchmark,
        investment=investment,
        risk_free_rate=risk_free_rate,
        prices=frame,
        stock_returns=stock_returns,
        portfolio_returns=portfolio_returns,
        benchmark_returns=benchmark_returns,
        portfolio_growth=portfolio_growth,
        benchmark_growth=benchmark_growth,
        portfolio_value=portfolio_value,
        total_return=total_return,
        benchmark_total_return=benchmark_total_return,
        excess_return=total_return - benchmark_total_return,
        annualized_return=ann_return,
        cagr=cagr,
        annualized_volatility=ann_vol,
        benchmark_annualized_volatility=bench_vol,
        sharpe_ratio=sharpe_ratio(ann_return, ann_vol, risk_free_rate),
        benchmark_sharpe_ratio=sharpe_ratio(bench_ann_return, bench_vol, risk_free_rate),
        max_drawdown=max_drawdown(portfolio_growth),
        benchmark_max_drawdown=max_drawdown(benchmark_growth),
        beta=beta,
        holdings=holdings,
        warnings=warnings,
        fetched_at=fetched_at,
    )


def get_portfolio_result() -> PortfolioResult | None:
    """Load data for the active (validated) portfolio and compute it; render errors instead of crashing."""
    pf = st.session_state.portfolio
    tickers = list(pf["tickers"])
    try:
        with st.spinner("Loading one year of adjusted prices…"):
            prices, fetched_at = load_prices(tuple(tickers + [pf["benchmark"]]), PORTFOLIO_HISTORY_PERIOD, True)
        return compute_portfolio(
            prices, tickers, list(pf["weights"]), pf["benchmark"], pf["investment"], pf["risk_free"], fetched_at
        )
    except DataError as exc:
        st.error(f"Portfolio could not be calculated. {exc}")
    except Exception as exc:  # last-resort guard so the UI never crashes
        st.error(f"Unexpected error while calculating the portfolio: {type(exc).__name__}: {exc}")
    return None


def _pct_text(value: float, decimals: int = 1) -> str:
    """Plain-language percentage (−12.3%) for interpretation text."""
    return f"{value * 100:.{decimals}f}%".replace("-", "−")


def _num_text(value: float, fmt: str = ".2f") -> str:
    """Number for interpretation text with a true minus sign and no '−0.00'."""
    text = format(value, fmt)
    if float(text.replace("+", "").replace("pp", "") or 0) == 0:
        text = format(0.0, fmt)
    return text.replace("-", "−")


def generate_performance_interpretation(result: PortfolioResult) -> str:
    """
    Plain-language performance summary built only from the calculated statistics in `result`.
    Each sentence is skipped or softened when the statistic it relies on is missing (NaN).
    """
    bench = result.benchmark
    sentences: list[str] = []

    # 1) Total return vs benchmark
    if is_number(result.total_return) and is_number(result.benchmark_total_return):
        if result.excess_return > 0:
            relation = f"outperforming by {abs(result.excess_return) * 100:.1f} percentage points"
        elif result.excess_return < 0:
            relation = f"underperforming by {abs(result.excess_return) * 100:.1f} percentage points"
        else:
            relation = "matching the benchmark"
        sentences.append(
            f"From {result.start_date:%b %d, %Y} to {result.end_date:%b %d, %Y}, the portfolio returned "
            f"{_pct_text(result.total_return)} against {bench}'s {_pct_text(result.benchmark_total_return)}, {relation}."
        )

    # 2) Risk: volatility, beta, maximum drawdown
    risk_parts: list[str] = []
    port_vol, bench_vol = result.annualized_volatility, result.benchmark_annualized_volatility
    if is_number(port_vol) and is_number(bench_vol) and bench_vol > 0:
        vol_gap = port_vol / bench_vol - 1
        if abs(vol_gap) < 0.05:
            vol_phrase = "roughly the same as"
        else:
            vol_phrase = f"about {abs(vol_gap) * 100:.0f}% {'more' if vol_gap > 0 else 'less'} than"
        risk_parts.append(
            f"annualized volatility of {_pct_text(port_vol)}, {vol_phrase} {bench}'s {_pct_text(bench_vol)}"
        )
    if is_number(result.beta):
        if result.beta > 1.1:
            beta_phrase = "more sensitive to market moves than the benchmark"
        elif result.beta < 0.9:
            beta_phrase = "less sensitive to market moves than the benchmark"
        else:
            beta_phrase = "moving broadly in line with the market"
        risk_parts.append(f"a beta of {_num_text(result.beta)} ({beta_phrase})")
    if is_number(result.max_drawdown) and is_number(result.benchmark_max_drawdown):
        if result.max_drawdown < result.benchmark_max_drawdown:
            depth = "deeper than"
        elif result.max_drawdown > result.benchmark_max_drawdown:
            depth = "shallower than"
        else:
            depth = "equal to"
        risk_parts.append(
            f"a maximum drawdown of {_pct_text(result.max_drawdown)}, {depth} {bench}'s "
            f"{_pct_text(result.benchmark_max_drawdown)}"
        )
    if risk_parts:
        joined = ", ".join(risk_parts[:-1]) + (", and " if len(risk_parts) > 1 else "") + risk_parts[-1]
        sentences.append(f"It carried {joined}.")

    # 3) Sharpe ratio vs benchmark
    ps, bs = result.sharpe_ratio, result.benchmark_sharpe_ratio
    if is_number(ps) and is_number(bs):
        if ps > 0 and bs > 0:
            ratio = ps / bs
            if ratio < 0.5:
                compare = f"less than half of {bench}'s {_num_text(bs)}"
            elif ratio > 2:
                compare = f"more than double {bench}'s {_num_text(bs)}"
            elif abs(ps - bs) < 0.05:
                compare = f"roughly equal to {bench}'s {_num_text(bs)}"
            else:
                compare = f"{'above' if ps > bs else 'below'} {bench}'s {_num_text(bs)}"
        else:
            compare = f"{'above' if ps > bs else 'below' if ps < bs else 'equal to'} {bench}'s {_num_text(bs)}"
        quality = "stronger" if ps - bs >= 0.05 else "weaker" if bs - ps >= 0.05 else "similar"
        sentences.append(
            f"Using a {result.risk_free_rate:.2%} annual risk-free rate, its Sharpe ratio of {_num_text(ps)} is {compare}, "
            f"indicating {quality} risk-adjusted performance."
        )
    else:
        sentences.append("A Sharpe ratio comparison is not available because volatility could not be measured.")

    # 4) Largest positive / negative contributors
    contributions = result.holdings.set_index("Ticker")["Contribution"].dropna().sort_values(ascending=False)
    if not contributions.empty:
        top_ticker, top_value = contributions.index[0], contributions.iloc[0]
        negatives = contributions[contributions < 0].sort_values()
        if top_value > 0 and not negatives.empty:
            drags = " and ".join(f"{t} ({_num_text(v * 100, '+.1f')} pp)" for t, v in negatives.iloc[:2].items())
            sentences.append(
                f"{top_ticker} was the largest positive contributor ({_num_text(top_value * 100, '+.1f')} percentage points of return), "
                f"while {drags} {'was the largest drag' if len(negatives) == 1 else 'were the largest drags'}."
            )
        elif top_value > 0:
            low_ticker, low_value = contributions.index[-1], contributions.iloc[-1]
            sentences.append(
                f"Every holding added to the return; {top_ticker} contributed most ({_num_text(top_value * 100, '+.1f')} pp) and "
                f"{low_ticker} least ({_num_text(low_value * 100, '+.1f')} pp)."
            )
        elif negatives.empty:
            sentences.append("No holding changed in value over the period.")
        else:
            worst_ticker, worst_value = negatives.index[0], negatives.iloc[0]
            sentences.append(
                f"No holding finished with a gain; {worst_ticker} was the largest drag ({_num_text(worst_value * 100, '+.1f')} pp)."
            )

    # 5) Was the return sufficient for the risk taken?
    excess = result.excess_return
    if is_number(ps) and is_number(bs):
        if ps < 0:
            sentences.append(
                f"Its annualized return of {_pct_text(result.annualized_return)} fell short of the "
                f"{result.risk_free_rate:.2%} risk-free rate, so the portfolio did not compensate investors for its risk."
            )
        elif ps - bs >= 0.05 and excess >= 0:
            sentences.append("The additional return more than compensated for the risk taken.")
        elif ps - bs >= 0.05:
            sentences.append(f"Although it trailed {bench} in total return, it earned more return per unit of risk.")
        elif bs - ps >= 0.05 and excess > 0:
            sentences.append("Its higher return required disproportionately more risk, so the outperformance was not efficient on a risk-adjusted basis.")
        elif bs - ps >= 0.05:
            sentences.append(f"Returns were not sufficient relative to the risk taken compared with simply holding {bench}.")
        else:
            sentences.append(f"Return per unit of risk was broadly comparable to {bench}.")

    # 6) Conclusion
    volatile = result.holdings[result.holdings["Volatility"] > bench_vol].sort_values("Volatility", ascending=False)["Ticker"].tolist() \
        if is_number(bench_vol) else []
    volatile_text = f" ({', '.join(volatile[:2])})" if volatile else ""
    if is_number(ps) and is_number(bs):
        if excess > 0 and (ps < 0 or result.total_return < 0):
            sentences.append(
                f"Overall, the portfolio held up better than {bench}, but with a total return of "
                f"{_pct_text(result.total_return)} and a negative or below-risk-free excess return, it did not deliver "
                "an adequate absolute result; relative outperformance in a weak market is not the same as a gain."
            )
        elif excess > 0 and ps >= bs:
            sentences.append(
                f"Overall, the portfolio performed well over this period, beating {bench} on both an absolute and a risk-adjusted basis."
            )
        elif excess > 0:
            sentences.append(
                f"Overall, the portfolio beat {bench} but needed more risk to do so; the position sizes of its most "
                f"volatile holdings{volatile_text} are worth reviewing."
            )
        elif ps >= bs:
            sentences.append(
                f"Overall, the portfolio delivered a comparable or better risk-adjusted result than {bench} but a lower total return."
            )
        else:
            sentences.append(
                f"Overall, the portfolio lagged a simple {bench} investment; investors may want to reconsider concentration "
                f"in its most volatile holdings{volatile_text} or consider broader index exposure."
            )

    if len(result.portfolio_returns) < 200:
        sentences.append(
            f"These conclusions rest on only {len(result.portfolio_returns)} daily returns and are therefore less reliable."
        )
    return " ".join(sentences)


def build_daily_returns_table(result: PortfolioResult) -> pd.DataFrame:
    """Daily % returns (×100) for the five holdings, the portfolio and the benchmark, oldest date first."""
    table = pd.concat(
        [result.stock_returns, result.portfolio_returns.rename("Portfolio"), result.benchmark_returns.rename(result.benchmark)],
        axis=1,
    ).sort_index() * 100
    table.index.name = "Date"
    return table


# =============================================================================
# 7. MARKET WATCH DATA
# =============================================================================


def build_watchlist_table(tickers: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Latest price, daily change and % change for each watchlist ticker from one batched download."""
    prices, fetched_at = load_prices(tuple(tickers), "1mo", False)
    rows = []
    for ticker in tickers:
        series = prices[ticker].dropna() if ticker in prices else pd.Series(dtype=float)
        if series.empty:
            rows.append({"Ticker": ticker, "Price": np.nan, "Change": np.nan, "Change %": np.nan, "As of": None, "Available": False})
            continue
        last = float(series.iloc[-1])
        prev = float(series.iloc[-2]) if len(series) >= 2 else np.nan
        change = last - prev if is_number(prev) else np.nan
        change_pct = (last / prev - 1) if is_number(prev) and prev != 0 else np.nan
        rows.append(
            {"Ticker": ticker, "Price": last, "Change": change, "Change %": change_pct, "As of": series.index[-1], "Available": True}
        )
    return pd.DataFrame(rows), prices, fetched_at


# =============================================================================
# 8. CHARTS (Plotly, dark theme)
# =============================================================================

PLOTLY_CONFIG = {"displayModeBar": False, "responsive": True}


def base_layout(fig: go.Figure, height: int = 380, show_legend: bool = True, y_title: str = "", y_format: str = "") -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, -apple-system, Segoe UI, sans-serif", color=COLORS["text"], size=12),
        margin=dict(l=10, r=10, t=30, b=10),
        hovermode="x unified",
        hoverlabel=dict(bgcolor=COLORS["surface_2"], bordercolor=COLORS["border"], font=dict(color=COLORS["text"])),
        showlegend=show_legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, bgcolor="rgba(0,0,0,0)",
                    font=dict(color=COLORS["text"], size=12)),
    )
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor=COLORS["border"], tickfont=dict(color=COLORS["muted"]))
    fig.update_yaxes(
        gridcolor="#1C1F25", zeroline=False, tickfont=dict(color=COLORS["muted"]),
        title=dict(text=y_title, font=dict(color=COLORS["muted"])), tickformat=y_format, side="right",
    )
    return fig


def show_chart(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG)


def chart_value_line(values: pd.Series, benchmark: pd.Series | None = None, height: int = 360) -> go.Figure:
    """Large brokerage-style account chart: line coloured by the period's gain/loss."""
    up = values.iloc[-1] >= values.iloc[0]
    color = COLORS["green"] if up else COLORS["red"]
    fig = go.Figure()
    if benchmark is not None:
        fig.add_trace(
            go.Scatter(x=benchmark.index, y=benchmark, name="SPY (same $)", mode="lines",
                       line=dict(color=COLORS["benchmark"], width=1.4, dash="dot"),
                       hovertemplate="%{y:$,.2f}<extra>SPY</extra>")
        )
    fig.add_trace(
        go.Scatter(x=values.index, y=values, name="Portfolio", mode="lines", line=dict(color=color, width=2.4),
                   hovertemplate="%{y:$,.2f}<extra>Portfolio</extra>")
    )
    fig.add_hline(y=float(values.iloc[0]), line=dict(color="#3A3F48", width=1, dash="dot"))
    base_layout(fig, height=height, show_legend=benchmark is not None, y_format="$,.0f")
    fig.update_yaxes(showgrid=False)
    return fig


def chart_price_with_mas(frame: pd.DataFrame, ticker: str) -> go.Figure:
    up = frame["Close"].iloc[-1] >= frame["Close"].iloc[0]
    color = COLORS["green"] if up else COLORS["red"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=frame.index, y=frame["Close"], name=f"{ticker} Close", mode="lines",
                             line=dict(color=color, width=2.3), hovertemplate="%{y:$,.2f}"))
    fig.add_trace(go.Scatter(x=frame.index, y=frame["SMA20"], name="20-day SMA", mode="lines",
                             line=dict(color=COLORS["blue"], width=1.6), hovertemplate="%{y:$,.2f}"))
    fig.add_trace(go.Scatter(x=frame.index, y=frame["SMA50"], name="50-day SMA", mode="lines",
                             line=dict(color=COLORS["amber"], width=1.6), hovertemplate="%{y:$,.2f}"))
    base_layout(fig, height=420, y_title="Price (USD)", y_format="$,.2f")
    fig.update_xaxes(title=dict(text="Date", font=dict(color=COLORS["muted"])))
    return fig


def chart_rsi(frame: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_hrect(y0=RSI_OVERSOLD, y1=RSI_OVERBOUGHT, fillcolor="rgba(163,169,179,0.07)", line_width=0,
                  annotation_text="Neutral 30–70", annotation_position="top left",
                  annotation_font=dict(color=COLORS["muted"], size=11))
    fig.add_hrect(y0=RSI_OVERBOUGHT, y1=100, fillcolor="rgba(255,90,78,0.07)", line_width=0)
    fig.add_hrect(y0=0, y1=RSI_OVERSOLD, fillcolor="rgba(0,196,106,0.07)", line_width=0)
    fig.add_hline(y=RSI_OVERBOUGHT, line=dict(color=COLORS["red"], width=1, dash="dash"),
                  annotation_text="Overbought 70", annotation_position="bottom right",
                  annotation_font=dict(color=COLORS["red"], size=11))
    fig.add_hline(y=RSI_OVERSOLD, line=dict(color=COLORS["green"], width=1, dash="dash"),
                  annotation_text="Oversold 30", annotation_position="top right",
                  annotation_font=dict(color=COLORS["green"], size=11))
    fig.add_trace(go.Scatter(x=frame.index, y=frame["RSI"], name="RSI (14)", mode="lines",
                             line=dict(color="#C77DFF", width=2), hovertemplate="RSI %{y:.1f}<extra></extra>"))
    base_layout(fig, height=300, show_legend=False, y_title="RSI")
    fig.update_yaxes(range=[0, 100], tickvals=[0, 30, 50, 70, 100])
    return fig


def chart_returns_and_volatility(frame: pd.DataFrame) -> go.Figure:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.5, 0.5],
                        subplot_titles=("Daily returns", "Rolling 20-day annualized volatility"))
    returns = frame["Return"].dropna()
    fig.add_trace(go.Bar(x=returns.index, y=returns, name="Daily return",
                         marker_color=np.where(returns >= 0, COLORS["green"], COLORS["red"]),
                         hovertemplate="%{y:+.2%}<extra>Daily return</extra>"), row=1, col=1)
    vol = frame["Vol20"].dropna()
    fig.add_trace(go.Scatter(x=vol.index, y=vol, name="20d volatility", mode="lines", fill="tozeroy",
                             line=dict(color=COLORS["amber"], width=2), fillcolor="rgba(245,181,68,0.10)",
                             hovertemplate="%{y:.1%}<extra>20d vol</extra>"), row=2, col=1)
    fig.add_hline(y=VOL_HIGH, line=dict(color=COLORS["red"], width=1, dash="dash"), row=2, col=1,
                  annotation_text="High > 40%", annotation_font=dict(color=COLORS["red"], size=10))
    fig.add_hline(y=VOL_MEDIUM, line=dict(color=COLORS["muted"], width=1, dash="dash"), row=2, col=1,
                  annotation_text="Medium > 25%", annotation_font=dict(color=COLORS["muted"], size=10))
    base_layout(fig, height=520, show_legend=False)
    fig.update_yaxes(tickformat=".1%", row=1, col=1)
    fig.update_yaxes(tickformat=".0%", row=2, col=1)
    fig.update_annotations(font=dict(color=COLORS["muted"]))
    return fig


def chart_portfolio_vs_benchmark(result: PortfolioResult) -> go.Figure:
    """Both series normalized to 100 at the start of the window."""
    port = result.portfolio_growth * 100
    bench = result.benchmark_growth * 100
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=bench.index, y=bench, name=f"{result.benchmark} (benchmark)", mode="lines",
                             line=dict(color=COLORS["benchmark"], width=2, dash="dot"),
                             hovertemplate="%{y:.2f}<extra>" + result.benchmark + "</extra>"))
    fig.add_trace(go.Scatter(x=port.index, y=port, name="Portfolio", mode="lines",
                             line=dict(color=COLORS["green"], width=2.6),
                             hovertemplate="%{y:.2f}<extra>Portfolio</extra>"))
    fig.add_hline(y=100, line=dict(color="#3A3F48", width=1, dash="dot"))
    return base_layout(fig, height=420, y_title="Growth of 100")


def chart_allocation(tickers: list[str], weights: np.ndarray | list[float], height: int = 340) -> go.Figure:
    fig = go.Figure(
        go.Pie(labels=tickers, values=list(weights), hole=0.68, sort=False,
               marker=dict(colors=SERIES_COLORS[: len(tickers)], line=dict(color=COLORS["bg"], width=3)),
               textinfo="label+percent", textposition="outside", textfont=dict(color=COLORS["text"], size=12),
               hovertemplate="%{label}: %{percent}<extra></extra>")
    )
    base_layout(fig, height=height, show_legend=False)
    fig.update_layout(margin=dict(l=30, r=30, t=30, b=30),
                      annotations=[dict(text="Allocation", showarrow=False, font=dict(size=14, color=COLORS["muted"]))])
    return fig


def chart_individual_performance(result: PortfolioResult) -> go.Figure:
    normalized = result.prices[result.tickers] / result.prices[result.tickers].iloc[0] * 100
    fig = go.Figure()
    for i, ticker in enumerate(result.tickers):
        fig.add_trace(go.Scatter(x=normalized.index, y=normalized[ticker], name=ticker, mode="lines",
                                 line=dict(color=SERIES_COLORS[i % len(SERIES_COLORS)], width=2),
                                 hovertemplate="%{y:.2f}<extra>" + ticker + "</extra>"))
    fig.add_hline(y=100, line=dict(color="#3A3F48", width=1, dash="dot"))
    return base_layout(fig, height=400, y_title="Growth of 100")


def chart_risk(result: PortfolioResult) -> go.Figure:
    labels = ["Portfolio", result.benchmark] + result.tickers
    values = [result.annualized_volatility, result.benchmark_annualized_volatility] + list(result.holdings["Volatility"])
    colors = [COLORS["green"], COLORS["benchmark"]] + ["#3A4150"] * len(result.tickers)
    fig = go.Figure(go.Bar(x=labels, y=values, marker_color=colors, text=[fmt_pct(v, signed=False, decimals=1) for v in values],
                           textposition="outside", textfont=dict(color=COLORS["text"]),
                           hovertemplate="%{x}: %{y:.2%}<extra>Annualized volatility</extra>"))
    base_layout(fig, height=360, show_legend=False, y_title="Annualized volatility", y_format=".0%")
    fig.update_yaxes(range=[0, max(v for v in values if is_number(v)) * 1.25])
    return fig


def chart_cumulative_returns(result: PortfolioResult) -> go.Figure:
    port = result.portfolio_growth - 1
    bench = result.benchmark_growth - 1
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=port.index, y=port, name="Portfolio", mode="lines", fill="tozeroy",
                             line=dict(color=COLORS["green"], width=2.2), fillcolor="rgba(0,196,106,0.10)",
                             hovertemplate="%{y:+.2%}<extra>Portfolio</extra>"))
    fig.add_trace(go.Scatter(x=bench.index, y=bench, name=result.benchmark, mode="lines",
                             line=dict(color=COLORS["benchmark"], width=1.8, dash="dot"),
                             hovertemplate="%{y:+.2%}<extra>" + result.benchmark + "</extra>"))
    fig.add_hline(y=0, line=dict(color="#3A3F48", width=1))
    return base_layout(fig, height=360, y_title="Cumulative return", y_format=".0%")


def chart_drawdown(result: PortfolioResult) -> go.Figure:
    dd_port = result.portfolio_growth / result.portfolio_growth.cummax() - 1
    dd_bench = result.benchmark_growth / result.benchmark_growth.cummax() - 1
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dd_port.index, y=dd_port, name="Portfolio", mode="lines", fill="tozeroy",
                             line=dict(color=COLORS["red"], width=1.8), fillcolor="rgba(255,90,78,0.12)",
                             hovertemplate="%{y:.2%}<extra>Portfolio</extra>"))
    fig.add_trace(go.Scatter(x=dd_bench.index, y=dd_bench, name=result.benchmark, mode="lines",
                             line=dict(color=COLORS["benchmark"], width=1.4, dash="dot"),
                             hovertemplate="%{y:.2%}<extra>" + result.benchmark + "</extra>"))
    return base_layout(fig, height=300, y_title="Drawdown", y_format=".0%")


def chart_sparkline(series: pd.Series) -> go.Figure:
    color = COLORS["green"] if series.iloc[-1] >= series.iloc[0] else COLORS["red"]
    fig = go.Figure(go.Scatter(x=series.index, y=series, mode="lines", line=dict(color=color, width=1.8), hoverinfo="skip"))
    fig.update_layout(height=60, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", showlegend=False)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig


# =============================================================================
# 9. SESSION STATE
# =============================================================================


def init_session_state() -> None:
    defaults = {
        "nav_page": "Overview",
        "stock_ticker": "AAPL",
        "portfolio": {
            "tickers": [t for t, _ in DEFAULT_PORTFOLIO],
            "weights": [w for _, w in DEFAULT_PORTFOLIO],
            "investment": DEFAULT_INVESTMENT,
            "risk_free": DEFAULT_RISK_FREE_RATE,  # decimal annual rate
            "benchmark": DEFAULT_BENCHMARK,
        },
        "watchlist": list(DEFAULT_WATCHLIST),
        "signal_config": SignalConfig(),
        "home_range": "1Y",
        "show_benchmark_overlay": True,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def go_to(page: str, ticker: str | None = None) -> None:
    """Callback for cross-page navigation buttons."""
    st.session_state.nav_page = page
    if ticker:
        st.session_state.stock_ticker = ticker
        st.session_state.stock_ticker_input = ticker


def refresh_data() -> None:
    st.cache_data.clear()
    st.toast("Market data cache cleared — fetching fresh data.", icon=":material/refresh:")


# =============================================================================
# 10. SIDEBAR
# =============================================================================


def render_sidebar() -> str:
    with st.sidebar:
        render_html(f'<div class="brand"><div class="brand-mark">M</div><div class="brand-name">{APP_NAME}</div></div>')
        page = st.radio(
            "Navigation",
            PAGES,
            key="nav_page",
            format_func=lambda p: f"{PAGE_ICONS[p]}  {p}",
            label_visibility="collapsed",
        )
        st.divider()
        st.button("Refresh data", icon=":material/refresh:", on_click=refresh_data, width="stretch")
        render_html(
            '<p class="side-note">Data: Yahoo Finance via yfinance. Prices are end-of-day or delayed — never '
            f"real-time. Cached for {CACHE_TTL_SECONDS // 60} minutes.</p>"
            '<p class="side-note">Educational project. Not investment advice. Not affiliated with any brokerage.</p>'
        )
    return page


# =============================================================================
# 11. PAGES
# =============================================================================


def page_header(title: str, subtitle: str = "") -> None:
    sub = f'<div class="metric-sub" style="font-size:0.95rem">{esc(subtitle)}</div>' if subtitle else ""
    render_html(f'<h1 style="margin-bottom:2px">{esc(title)}</h1>{sub}')


def render_holdings_list(result: PortfolioResult) -> None:
    rows = []
    for _, h in result.holdings.iterrows():
        pill = "pill-pos" if h["Return"] > 0 else "pill-neg" if h["Return"] < 0 else "pill-neu"
        rows.append(
            f'<div class="list-row"><div><div class="tkr">{esc(h["Ticker"])}</div>'
            f'<div class="tkr-sub">{h["Current Weight"] * 100:.1f}% · {fmt_money(h["Current Allocation"])}</div></div>'
            f'<div style="display:flex;align-items:center;gap:14px"><div>{fmt_money(h["Price"])}</div>'
            f'<div class="pill-chg {pill}">{fmt_pct(h["Return"])}</div></div></div>'
        )
    render_html('<div class="card">' + "".join(rows) + "</div>")


def render_watchlist_compact(tickers: list[str]) -> None:
    try:
        table, _, _ = build_watchlist_table(tickers)
    except DataError as exc:
        st.warning(f"Watchlist unavailable: {exc}")
        return
    rows = []
    for _, r in table.iterrows():
        pill = "pill-pos" if is_number(r["Change %"]) and r["Change %"] > 0 else "pill-neg" if is_number(r["Change %"]) and r["Change %"] < 0 else "pill-neu"
        price = fmt_money(r["Price"]) if r["Available"] else "No data"
        rows.append(
            f'<div class="list-row"><div class="tkr">{esc(r["Ticker"])}</div>'
            f'<div style="display:flex;align-items:center;gap:14px"><div>{price}</div>'
            f'<div class="pill-chg {pill}">{fmt_pct(r["Change %"])}</div></div></div>'
        )
    render_html('<div class="card">' + "".join(rows) + "</div>")
    st.caption("Daily change vs. previous close · delayed data")


RANGE_DAYS = {"1M": 21, "3M": 63, "6M": 126, "YTD": None, "1Y": None}


def slice_range(series: pd.Series, label: str) -> pd.Series:
    if label == "YTD":
        start = pd.Timestamp(year=series.index[-1].year, month=1, day=1)
        sliced = series[series.index >= start]
        return sliced if len(sliced) >= 2 else series.iloc[-2:]
    days = RANGE_DAYS.get(label)
    return series if days is None else series.iloc[-(days + 1):]


def page_overview() -> None:
    result = get_portfolio_result()
    if result is None:
        st.info("Open the **Portfolio** page to review or fix your holdings.")
        st.button("Go to Portfolio", on_click=go_to, args=("Portfolio",), type="primary")
        return

    for warning in result.warnings:
        st.warning(warning, icon=":material/warning:")

    # Range selector (Robinhood-style period tabs)
    range_label = st.session_state.home_range
    value_slice = slice_range(result.portfolio_value, range_label)
    bench_value = result.benchmark_growth / result.benchmark_growth.loc[value_slice.index[0]] * value_slice.iloc[0]
    bench_slice = bench_value.loc[value_slice.index]
    range_change = float(value_slice.iloc[-1] - value_slice.iloc[0])
    range_pct = float(value_slice.iloc[-1] / value_slice.iloc[0] - 1)
    period_text = {"1M": "Past month", "3M": "Past 3 months", "6M": "Past 6 months", "YTD": "Year to date", "1Y": "Past year"}[range_label]

    left, right = st.columns([2.15, 1], gap="large")
    with left:
        render_html(
            f'<div class="hero-label">Portfolio value</div>'
            f'<div class="hero-value">{fmt_money(result.current_value)}</div>'
            f'<div class="hero-delta {tone(range_change)}">{fmt_signed_money(range_change)} ({fmt_pct(range_pct)})'
            f'<span class="period">{period_text}</span></div>'
            f'<div class="hero-delta {tone(result.latest_session_return)}" style="font-size:0.9rem;margin-top:4px">'
            f"{fmt_signed_money(result.latest_session_dollar)} ({fmt_pct(result.latest_session_return)})"
            f'<span class="period">Latest session · {result.end_date:%b %d}</span></div>'
        )
        show_chart(chart_value_line(value_slice, bench_slice if st.session_state.show_benchmark_overlay else None, height=380))
        c1, c2 = st.columns([3, 2])
        with c1:
            chosen = st.segmented_control("Range", list(RANGE_DAYS.keys()), default=range_label,
                                          label_visibility="collapsed", key="home_range_control")
            if chosen and chosen != range_label:
                st.session_state.home_range = chosen
                st.rerun()
        with c2:
            overlay = st.toggle(f"Compare with {result.benchmark}", value=st.session_state.show_benchmark_overlay)
            if overlay != st.session_state.show_benchmark_overlay:
                st.session_state.show_benchmark_overlay = overlay
                st.rerun()

    with right:
        section_title("Holdings")
        render_holdings_list(result)
        section_title("Watchlist")
        render_watchlist_compact(st.session_state.watchlist[:6])
        st.button("Open Market Watch", on_click=go_to, args=("Market Watch",), width="stretch")

    section_title("Account summary")
    total_gain = result.current_value - result.investment
    render_metric_row([
        metric_card("Total return", fmt_pct(result.total_return), fmt_signed_money(total_gain), tone(result.total_return), tone(total_gain)),
        metric_card(f"{result.benchmark} return", fmt_pct(result.benchmark_total_return), "Same window, adjusted", tone(result.benchmark_total_return)),
        metric_card("vs. benchmark", fmt_pct(result.excess_return),
                    "Outperforming" if result.excess_return > 0 else "Underperforming" if result.excess_return < 0 else "In line",
                    tone(result.excess_return), tone(result.excess_return)),
        metric_card("Sharpe ratio", fmt_num(result.sharpe_ratio), f"Risk-free {fmt_pct(result.risk_free_rate, signed=False)}"),
    ])

    section_title("Allocation")
    a1, a2 = st.columns([1, 1.3], gap="large")
    with a1:
        show_chart(chart_allocation(result.tickers, result.weights, height=320))
    with a2:
        bars = []
        for i, (ticker, weight, value) in enumerate(
            zip(result.tickers, result.holdings["Current Weight"], result.holdings["Current Allocation"])
        ):
            color = SERIES_COLORS[i % len(SERIES_COLORS)]
            bars.append(
                f'<div style="margin-bottom:14px"><div style="display:flex;justify-content:space-between">'
                f'<span class="tkr">{esc(ticker)}</span><span>{weight * 100:.1f}% · {fmt_money(value)}</span></div>'
                f'<div class="weight-bar"><div class="weight-fill" style="width:{weight * 100:.2f}%;background:{color}"></div></div></div>'
            )
        render_html('<div class="card">' + "".join(bars) + "</div>")

    st.caption(
        f"Window {result.start_date:%b %d, %Y} – {result.end_date:%b %d, %Y} · adjusted closes · buy-and-hold "
        f"(no rebalancing; donut = initial weights, bars = current weights) · data fetched {fmt_fetched(result.fetched_at)} · {describe_freshness(result.end_date)}"
    )


def render_signal_settings() -> SignalConfig:
    cfg: SignalConfig = st.session_state.signal_config
    with st.expander("Signal methodology & settings", icon=":material/tune:"):
        st.markdown(
            "Each indicator adds or subtracts points. **High volatility** then pulls the score toward zero "
            "(it reduces conviction but never flips direction). The final score is compared with the thresholds."
        )
        c1, c2, c3 = st.columns(3)
        with c1:
            w20 = st.slider("Price vs 20-day SMA (±pts)", 0.0, 3.0, cfg.weight_price_vs_sma20, 0.5)
            w50 = st.slider("Price vs 50-day SMA (±pts)", 0.0, 3.0, cfg.weight_price_vs_sma50, 0.5)
        with c2:
            wt = st.slider("Trend (±pts)", 0.0, 4.0, cfg.weight_trend, 0.5)
            wr = st.slider("RSI extreme (±pts)", 0.0, 3.0, cfg.weight_rsi, 0.5)
        with c3:
            vp = st.slider("High-volatility dampening (pts)", 0.0, 3.0, cfg.high_volatility_penalty, 0.5)
            bt = st.slider("Buy threshold (score ≥)", 0.5, 8.0, cfg.buy_threshold, 0.5)
            stv = st.slider("Sell threshold (score ≤)", -8.0, -0.5, cfg.sell_threshold, 0.5)
        new_cfg = SignalConfig(w20, w50, wt, wr, vp, bt, stv)
        if st.button("Reset to defaults", key="reset_signal"):
            new_cfg = SignalConfig()
            st.session_state.signal_config = new_cfg
            st.rerun()
        st.session_state.signal_config = new_cfg
        st.markdown(
            "| Factor | Rule | Default points |\n|---|---|---|\n"
            "| Price vs 20-day SMA | above = +, below = − | ±1 |\n"
            "| Price vs 50-day SMA | above = +, below = − | ±1 |\n"
            "| Trend | Strong Uptrend = +, Strong Downtrend = −, Mixed = 0 | ±2 |\n"
            "| RSI (14) | Oversold (<30) = +, Overbought (>70) = −, Neutral = 0 | ±1 |\n"
            "| Volatility (20d) | High (>40%) moves score toward 0 | 1 |\n"
            "| **Decision** | Buy if score ≥ +3 · Sell if score ≤ −3 · otherwise Hold | |"
        )
    return st.session_state.signal_config


def page_stock_analysis() -> None:
    page_header("Stock Analysis", "Six months of daily closes · moving averages · RSI · volatility · educational signal")

    def pick_quick() -> None:
        choice = st.session_state.get("quick_pick")
        if choice:
            st.session_state.stock_ticker = choice
            st.session_state.stock_ticker_input = choice
        st.session_state.quick_pick = None

    if "stock_ticker_input" not in st.session_state:
        st.session_state.stock_ticker_input = st.session_state.stock_ticker

    c1, c2 = st.columns([1, 2.2], gap="medium")
    with c1:
        raw = st.text_input("Ticker symbol", key="stock_ticker_input", placeholder="e.g. AAPL", max_chars=16)
    with c2:
        st.pills("Popular", QUICK_PICK_TICKERS, key="quick_pick", on_change=pick_quick)

    ticker = normalize_ticker(raw)
    st.session_state.stock_ticker = ticker
    cfg = render_signal_settings()

    try:
        with st.spinner(f"Loading {ticker}…"):
            snap = build_stock_snapshot(ticker)
    except DataError as exc:
        st.error(str(exc), icon=":material/error:")
        return
    except Exception as exc:
        st.error(f"Unexpected error while analysing {ticker}: {type(exc).__name__}: {exc}")
        return

    name = load_company_name(ticker)
    signal = generate_signal(snap, cfg)

    # Header block
    render_html(
        f'<div style="margin-top:18px" class="hero-label">{esc(name)} · {esc(ticker)}</div>'
        f'<div class="hero-value">{fmt_money(snap.price)}</div>'
        f'<div class="hero-delta {tone(snap.change)}">{fmt_signed_money(snap.change)} ({fmt_pct(snap.change_pct)})'
        f'<span class="period">vs. previous close</span></div>'
        f'<div class="hero-delta {tone(snap.period_return)}" style="font-size:0.9rem;margin-top:4px">{fmt_pct(snap.period_return)}'
        f'<span class="period">over 6 months</span></div>'
    )
    st.caption(f"{describe_freshness(snap.as_of)} · fetched {fmt_fetched(snap.fetched_at)} · unadjusted daily closes")

    show_chart(chart_price_with_mas(snap.frame, ticker))

    trend_kind = {"Strong Uptrend": "pos", "Strong Downtrend": "neg"}.get(snap.trend, "amb")
    rsi_kind = {"Overbought": "neg", "Oversold": "pos"}.get(snap.rsi_state, "neu")
    vol_kind = {"High": "neg", "Medium": "amb"}.get(snap.volatility_state, "pos")
    render_metric_row([
        metric_card("Current price", fmt_money(snap.price), f"As of {snap.as_of:%b %d, %Y}"),
        metric_card("20-day SMA", fmt_money(snap.sma20), f"Price {fmt_pct(snap.price / snap.sma20 - 1)} vs SMA", "", tone(snap.price - snap.sma20)),
        metric_card("50-day SMA", fmt_money(snap.sma50), f"Price {fmt_pct(snap.price / snap.sma50 - 1)} vs SMA", "", tone(snap.price - snap.sma50)),
        metric_card("Trend", badge(snap.trend, trend_kind), "Price vs 20 & 50-day SMA"),
    ])
    st.write("")
    rsi_pos = min(max(snap.rsi, 0), 100)
    rsi_card = (
        f'<div class="card"><div class="metric-label">RSI (14)</div>'
        f'<div class="metric-value">{snap.rsi:.1f} &nbsp;{badge(snap.rsi_state, rsi_kind)}</div>'
        f'<div class="rsi-track"><div class="rsi-dot" style="left:{rsi_pos:.1f}%"></div></div>'
        f'<div class="rsi-scale"><span>0 · Oversold</span><span>30</span><span>Neutral</span><span>70</span><span>Overbought · 100</span></div></div>'
    )
    last_return = snap.frame["Return"].iloc[-1]
    render_metric_row([
        rsi_card,
        metric_card("20-day volatility", fmt_pct(snap.volatility, signed=False, decimals=1),
                    badge(snap.volatility_state, vol_kind) + " &nbsp;annualized"),
        metric_card("Latest daily return", fmt_pct(last_return), f"Avg daily (6M): {fmt_pct(snap.frame['Return'].mean(), decimals=3)}",
                    tone(last_return)),
    ])

    # Signal
    section_title("Educational signal")
    rec_kind = {"Buy": "pos", "Sell": "neg"}.get(signal.recommendation, "neu")
    s1, s2 = st.columns([1, 1.6], gap="large")
    with s1:
        reasons_html = "".join(f"<li style='margin-bottom:6px'>{esc(r)}</li>" for r in signal.reasons)
        render_html(
            f'<div class="signal-card"><div class="metric-label">Rules-based signal</div>'
            f'<div class="signal-word {rec_kind}">{signal.recommendation}</div>'
            f'<div class="metric-sub">Score {signal.score:+.1f} · Buy ≥ {cfg.buy_threshold:+.1f} · Sell ≤ {cfg.sell_threshold:+.1f}</div>'
            f'<div class="metric-label" style="margin-top:18px">Why</div><ul style="padding-left:18px;margin-top:8px">{reasons_html}</ul></div>'
        )
    with s2:
        rows = "".join(
            f'<div class="score-row"><div class="tkr">{esc(f)}</div><div class="neu">{esc(o)}</div>'
            f'<div class="score-pts {tone(p)}">{p:+.1f}</div></div>'
            for f, o, p in signal.breakdown
        )
        rows += (f'<div class="score-row"><div class="tkr">Total score</div><div></div>'
                 f'<div class="score-pts {tone(signal.score)}">{signal.score:+.1f}</div></div>')
        render_html(f'<div class="signal-card"><div class="metric-label">Score breakdown</div>{rows}</div>')

    conflicts = signal.conflicts or ["No major conflicts — the indicators broadly agree."]
    conflict_html = "".join(f"<li style='margin-bottom:6px'>{esc(c)}</li>" for c in conflicts)
    render_html(
        f'<div class="card" style="margin-top:16px"><div class="metric-label">Conflicting signals</div>'
        f'<ul style="padding-left:18px;margin-top:8px">{conflict_html}</ul>'
        f'<div class="metric-label" style="margin-top:14px">Interpretation</div>'
        f'<p style="margin-top:8px;line-height:1.6">{esc(signal.interpretation)}</p>'
        f'<p class="metric-sub">This signal is a mechanical summary of technical indicators for learning purposes. It is not '
        f"a prediction and not personalized investment advice.</p></div>"
    )

    section_title("Momentum · RSI (14)")
    show_chart(chart_rsi(snap.frame))
    section_title("Returns & volatility")
    show_chart(chart_returns_and_volatility(snap.frame))

    with st.expander("Calculation details", icon=":material/functions:"):
        st.markdown(
            f"""
- **Data**: {len(snap.frame)} daily closing prices from {snap.frame.index[0]:%b %d, %Y} to {snap.as_of:%b %d, %Y}.
- **SMA(n)** = average of the last *n* closes.
- **Daily return** rₜ = Pₜ / Pₜ₋₁ − 1.
- **RSI(14)** uses Wilder's smoothing: average gain and loss are seeded with a 14-day simple mean, then
  updated as (previous × 13 + today) / 14. RSI = 100 − 100 / (1 + avg gain / avg loss).
- **20-day annualized volatility** = sample standard deviation of the last 20 daily returns × √252.
- **Trend**: Strong Uptrend if Price > SMA20 > SMA50; Strong Downtrend if Price < SMA20 < SMA50; otherwise Mixed.
"""
        )
        display = snap.frame.tail(15).copy()
        display.index = display.index.strftime("%Y-%m-%d")
        st.dataframe(
            display.style.format({"Close": "${:,.2f}", "SMA20": "${:,.2f}", "SMA50": "${:,.2f}", "RSI": "{:.1f}",
                                  "Return": "{:+.2%}", "Vol20": "{:.1%}"}, na_rep="—"),
            width="stretch",
        )


def page_portfolio() -> None:
    page_header("Portfolio", "Build a five-stock portfolio · weights must total exactly 100%")
    active = st.session_state.portfolio

    # Draft widgets are initialised from the active portfolio (persisted across page changes).
    for i in range(5):
        st.session_state.setdefault(f"pf_t{i}", active["tickers"][i])
        st.session_state.setdefault(f"pf_w{i}", float(active["weights"][i]))
    st.session_state.setdefault("pf_amount", float(active["investment"]))
    st.session_state.setdefault("pf_rf", float(active["risk_free"] * 100))
    st.session_state.setdefault("pf_bench", active["benchmark"])

    def equal_weight() -> None:
        for i in range(5):
            st.session_state[f"pf_w{i}"] = 20.0

    def reset_default() -> None:
        for i, (t, w) in enumerate(DEFAULT_PORTFOLIO):
            st.session_state[f"pf_t{i}"] = t
            st.session_state[f"pf_w{i}"] = w
        st.session_state.pf_amount = DEFAULT_INVESTMENT
        st.session_state.pf_rf = DEFAULT_RISK_FREE_RATE * 100
        st.session_state.pf_bench = DEFAULT_BENCHMARK

    with st.container(border=True):
        render_html('<div class="metric-label" style="margin-bottom:8px">Holdings</div>')
        cols = st.columns(5)
        for i, col in enumerate(cols):
            with col:
                st.text_input(f"Stock {i + 1}", key=f"pf_t{i}", max_chars=16)
                st.number_input("Weight (%)", key=f"pf_w{i}", min_value=0.0, max_value=100.0, step=0.5, format="%.2f")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.number_input("Initial investment ($)", key="pf_amount", min_value=0.0, step=1000.0, format="%.2f")
        with c2:
            st.number_input("Annual risk-free rate (%)", key="pf_rf", min_value=0.0, max_value=20.0, step=0.25, format="%.2f",
                            help=f"Annual rate used in the Sharpe ratio. Defaults to {DEFAULT_RISK_FREE_RATE:.2%}, an assumption {RISK_FREE_NOTE}.")
        with c3:
            st.text_input("Benchmark ETF", key="pf_bench", max_chars=16)

        draft_tickers = [normalize_ticker(st.session_state[f"pf_t{i}"]) for i in range(5)]
        draft_weights = [float(st.session_state[f"pf_w{i}"] or 0.0) for i in range(5)]
        draft_amount = float(st.session_state.pf_amount or 0.0)
        draft_bench = normalize_ticker(st.session_state.pf_bench)
        total = sum(draft_weights)
        errors = validate_portfolio_inputs(draft_tickers, draft_weights, draft_amount)
        bench_error = ticker_format_error(draft_bench)
        if bench_error:
            errors.append(f"Benchmark: {bench_error}")
        elif draft_bench in draft_tickers:
            errors.append("The benchmark should not also be one of the five holdings.")

        ok = abs(total - 100) <= 0.005
        fill_color = COLORS["green"] if ok else (COLORS["red"] if total > 100 else COLORS["amber"])
        render_html(
            f'<div style="display:flex;justify-content:space-between;margin-top:8px"><span class="metric-label">Total weight</span>'
            f'<span style="font-weight:700;color:{fill_color}">{total:.2f}% / 100%</span></div>'
            f'<div class="weight-bar"><div class="weight-fill" style="width:{min(total, 100):.2f}%;background:{fill_color}"></div></div>'
        )

        draft = {
            "tickers": draft_tickers, "weights": draft_weights, "investment": draft_amount,
            "risk_free": float(st.session_state.pf_rf or 0.0) / 100, "benchmark": draft_bench,
        }
        has_changes = draft != active
        b1, b2, b3, _ = st.columns([1.3, 1, 1, 2])
        with b1:
            apply_clicked = st.button("Apply portfolio", type="primary", disabled=bool(errors) or not has_changes, width="stretch")
        with b2:
            st.button("Equal weight", on_click=equal_weight, width="stretch")
        with b3:
            st.button("Reset default", on_click=reset_default, width="stretch")

        if errors:
            for e in errors:
                st.error(e, icon=":material/block:")
            st.caption("Calculations below use your last valid, applied portfolio until these issues are fixed.")
        elif has_changes:
            st.info("You have unapplied changes. Press **Apply portfolio** to recalculate.", icon=":material/info:")

        if apply_clicked and not errors:
            st.session_state.portfolio = draft
            st.rerun()

    result = get_portfolio_result()
    if result is None:
        return
    for warning in result.warnings:
        st.warning(warning, icon=":material/warning:")

    section_title("Summary")
    total_gain = result.current_value - result.investment
    render_metric_row([
        metric_card("Portfolio value", fmt_money(result.current_value), f"Invested {fmt_money(result.investment)}"),
        metric_card("Total return", fmt_pct(result.total_return), fmt_signed_money(total_gain), tone(result.total_return), tone(total_gain)),
        metric_card(f"{result.benchmark} return", fmt_pct(result.benchmark_total_return), "Benchmark, same window", tone(result.benchmark_total_return)),
        metric_card("Relative performance", fmt_pct(result.excess_return),
                    "Outperformed" if result.excess_return > 0 else "Underperformed" if result.excess_return < 0 else "Matched",
                    tone(result.excess_return), tone(result.excess_return)),
    ])

    section_title("Holdings")
    header = "".join(f"<th>{h}</th>" for h in ["Ticker", "Current price", "Initial weight", "1Y return", "Initial allocation",
                                                 "Current allocation", "Current weight", "Contribution",
                                                 "Contribution $"])
    body = []
    for _, h in result.holdings.iterrows():
        body.append(
            f'<tr><td class="tkr">{esc(h["Ticker"])}</td><td>{fmt_money(h["Price"])}</td><td>{h["Weight"] * 100:.2f}%</td>'
            f'<td class="{tone(h["Return"])}">{fmt_pct(h["Return"])}</td><td>{fmt_money(h["Initial Allocation"])}</td>'
            f'<td>{fmt_money(h["Current Allocation"])}</td><td>{h["Current Weight"] * 100:.2f}%</td>'
            f'<td class="{tone(h["Contribution"])}">{fmt_pct(h["Contribution"])}</td>'
            f'<td class="{tone(h["Contribution $"])}">{fmt_signed_money(h["Contribution $"])}</td></tr>'
        )
    body.append(
        f'<tr><td class="tkr">Total</td><td></td><td>100.00%</td><td class="{tone(result.total_return)}">{fmt_pct(result.total_return)}</td>'
        f'<td>{fmt_money(result.investment)}</td><td>{fmt_money(result.current_value)}</td><td>100.00%</td>'
        f'<td class="{tone(result.total_return)}">{fmt_pct(result.holdings["Contribution"].sum())}</td>'
        f'<td class="{tone(total_gain)}">{fmt_signed_money(result.holdings["Contribution $"].sum())}</td></tr>'
    )
    render_html(f'<div class="tbl-wrap"><table class="tbl"><thead><tr>{header}</tr></thead><tbody>{"".join(body)}</tbody></table></div>')
    st.caption(
        "Methodology: buy-and-hold — each position is bought once at its initial weight and never rebalanced. "
        "Current price = latest adjusted close. 1Y return = each stock's own price return over the window. "
        "Current allocation = shares held × current price, so it rises or falls only with that stock's own return, "
        "and the five positions add up exactly to the portfolio value. Current weight = current allocation ÷ "
        "portfolio value. Contribution = (current − initial allocation) ÷ initial investment = initial weight × "
        "1Y return; contributions sum exactly to the portfolio's total return."
    )

    a1, a2 = st.columns([1, 1.4], gap="large")
    with a1:
        section_title("Allocation")
        show_chart(chart_allocation(result.tickers, result.weights))
    with a2:
        section_title("Individual stock performance (normalized to 100)")
        show_chart(chart_individual_performance(result))

    st.button("View full performance analytics", icon=":material/trending_up:", on_click=go_to, args=("Performance",), type="primary")


def page_performance() -> None:
    page_header("Performance", "Portfolio vs. benchmark · risk · risk-adjusted return")
    result = get_portfolio_result()
    if result is None:
        st.button("Go to Portfolio", on_click=go_to, args=("Portfolio",), type="primary")
        return
    for warning in result.warnings:
        st.warning(warning, icon=":material/warning:")

    total_gain = result.current_value - result.investment
    render_metric_row([
        metric_card("Total portfolio value", fmt_money(result.current_value), f"From {fmt_money(result.investment)}"),
        metric_card("Total return", fmt_pct(result.total_return), fmt_signed_money(total_gain), tone(result.total_return), tone(total_gain)),
        metric_card(f"{result.benchmark} return", fmt_pct(result.benchmark_total_return), "Benchmark", tone(result.benchmark_total_return)),
        metric_card("Out / under-performance", fmt_pct(result.excess_return), "Portfolio − benchmark", tone(result.excess_return)),
    ])
    st.write("")
    render_metric_row([
        metric_card("Annualized volatility", fmt_pct(result.annualized_volatility, signed=False),
                    f"{result.benchmark}: {fmt_pct(result.benchmark_annualized_volatility, signed=False)}"),
        metric_card("Sharpe ratio", fmt_num(result.sharpe_ratio),
                    f"{result.benchmark}: {fmt_num(result.benchmark_sharpe_ratio)} · r<sub>f</sub> {fmt_pct(result.risk_free_rate, signed=False)}"),
        metric_card("Annualized return", fmt_pct(result.annualized_return), f"CAGR {fmt_pct(result.cagr)}", tone(result.annualized_return)),
        metric_card("Max drawdown", fmt_pct(result.max_drawdown), f"{result.benchmark}: {fmt_pct(result.benchmark_max_drawdown)} · β {fmt_num(result.beta)}", "neg"),
    ])
    st.caption(
        f"Risk-free rate assumption: {result.risk_free_rate:.2%} annually, {RISK_FREE_NOTE}. "
        "Applied to both the portfolio and benchmark Sharpe ratios."
    )

    section_title("Performance Interpretation")
    render_html(
        f'<div class="card"><div class="metric-label">Interpretation</div>'
        f'<p style="margin-top:8px;line-height:1.6">{esc(generate_performance_interpretation(result))}</p>'
        f'<p class="metric-sub">Generated automatically from the statistics on this page for learning purposes. Past '
        f"performance does not predict future results, and this is not personalized investment advice.</p></div>"
    )

    section_title(f"Portfolio vs. {result.benchmark} (normalized to 100)")
    show_chart(chart_portfolio_vs_benchmark(result))

    c1, c2 = st.columns(2, gap="large")
    with c1:
        section_title("Cumulative returns")
        show_chart(chart_cumulative_returns(result))
    with c2:
        section_title("Risk · annualized volatility")
        show_chart(chart_risk(result))

    c3, c4 = st.columns(2, gap="large")
    with c3:
        section_title("Individual holdings (normalized to 100)")
        show_chart(chart_individual_performance(result))
    with c4:
        section_title("Drawdown from peak")
        show_chart(chart_drawdown(result))

    section_title("Daily returns")
    daily_table = build_daily_returns_table(result)
    sticky = f"position:sticky;top:0;background:{COLORS['surface']};z-index:1"
    head_cells = f'<th style="{sticky}">Date</th>' + "".join(f'<th style="{sticky}">{esc(c)}</th>' for c in daily_table.columns)
    body_rows = "".join(
        f'<tr><td class="tkr">{day:%Y-%m-%d}</td>'
        + "".join(f'<td class="{tone(v)}">{v:+.3f}%</td>' if is_number(v) else "<td>—</td>" for v in row)
        + "</tr>"
        for day, row in zip(daily_table.index, daily_table.to_numpy())
    )
    render_html(
        f'<div class="tbl-wrap" style="max-height:440px;overflow-y:auto"><table class="tbl"><thead><tr>{head_cells}</tr>'
        f"</thead><tbody>{body_rows}</tbody></table></div>"
    )
    csv_table = daily_table.copy()
    csv_table.index = csv_table.index.strftime("%Y-%m-%d")
    csv_table.columns = [f"{c} daily return (%)" for c in csv_table.columns]
    st.download_button(
        "Download daily returns (CSV)",
        data=csv_table.to_csv().encode("utf-8"),
        file_name=f"daily_returns_{result.start_date:%Y%m%d}_{result.end_date:%Y%m%d}.csv",
        mime="text/csv",
        icon=":material/download:",
    )
    st.caption(
        f"{len(daily_table)} trading days, oldest first. Stock and {result.benchmark} returns use adjusted closes "
        "(Pₜ / Pₜ₋₁ − 1); the portfolio return is the day's change in total buy-and-hold value. The table shows 3 "
        "decimals; the CSV keeps full precision."
    )

    with st.expander("Methodology & assumptions", icon=":material/functions:"):
        st.markdown(
            f"""
- **Data**: daily split- and dividend-adjusted closes (`auto_adjust=True`) for the five holdings and {result.benchmark},
  {result.start_date:%b %d, %Y} – {result.end_date:%b %d, %Y} ({len(result.portfolio_returns)} daily returns).
  Only dates where **every** series has a price are used — nothing is forward-filled.
- **Stock daily return** rᵢ,ₜ = Pᵢ,ₜ / Pᵢ,ₜ₋₁ − 1.
- **Buy-and-hold**: each stock is bought once with initial weight × investment and **never rebalanced**;
  position value Vᵢ,ₜ = sharesᵢ × Pᵢ,ₜ and portfolio value Vₜ = Σ Vᵢ,ₜ.
- **Portfolio daily return** r_p,ₜ = Vₜ / Vₜ₋₁ − 1 = Σ wᵢ,ₜ₋₁ · rᵢ,ₜ, where wᵢ,ₜ₋₁ are the **drifting** weights from the previous day.
- **Total return** = V_T / initial investment − 1; the benchmark is compounded from its daily returns.
- **Out/under-performance** = portfolio total return − benchmark total return.
- **Annualized volatility** = sample std. dev. of daily returns × √252.
- **Annualized return** (used for Sharpe) = mean daily return × 252. CAGR = (1 + total)^(252 / days) − 1 is shown for reference.
- **Sharpe ratio** = (annualized return − risk-free rate) / annualized volatility, risk-free rate = {fmt_pct(result.risk_free_rate, signed=False)} per year (configurable on the Portfolio page). The annual rate is subtracted from the **annualized** return, so it is never subtracted from daily returns; this equals using a daily rate of r_f / 252. The same rate is used for {result.benchmark}'s Sharpe ratio.
- **Beta** = cov(r_p, r_b) / var(r_b). **Max drawdown** = largest peak-to-trough fall of the growth curve.
- **Contribution** of stock i = (Vᵢ,T − Vᵢ,₀) / initial investment = initial weight × the stock's return, which sums exactly to the portfolio's total return.
- Transaction costs, taxes and dividends paid out in cash are not modelled (dividends are reflected via adjusted prices).
"""
        )


def page_market_watch() -> None:
    page_header("Market Watch", "Track popular stocks · latest available Yahoo Finance prices")

    with st.expander("Edit watchlist", icon=":material/edit:"):
        st.session_state.setdefault("watchlist_text", ", ".join(st.session_state.watchlist))
        text = st.text_area("Tickers (comma-separated, up to 20)", key="watchlist_text", height=80)
        c1, c2, _ = st.columns([1, 1, 3])
        with c1:
            save = st.button("Save watchlist", type="primary", width="stretch")
        with c2:
            def reset_watchlist() -> None:
                st.session_state.watchlist = list(DEFAULT_WATCHLIST)
                st.session_state.watchlist_text = ", ".join(DEFAULT_WATCHLIST)
            st.button("Reset", on_click=reset_watchlist, width="stretch")
        if save:
            candidates = [normalize_ticker(t) for t in re.split(r"[,\s]+", text) if t.strip()]
            candidates = list(dict.fromkeys(candidates))
            bad = [t for t in candidates if ticker_format_error(t)]
            if bad:
                st.error(f"Invalid ticker format: {', '.join(bad)}")
            elif not candidates:
                st.error("Add at least one ticker.")
            elif len(candidates) > MAX_WATCHLIST:
                st.error(f"Please keep the watchlist to {MAX_WATCHLIST} tickers or fewer (reduces rate-limiting).")
            else:
                st.session_state.watchlist = candidates
                st.success("Watchlist saved.")

    tickers = st.session_state.watchlist
    try:
        with st.spinner("Loading quotes…"):
            table, prices, fetched_at = build_watchlist_table(tickers)
    except DataError as exc:
        st.error(str(exc), icon=":material/error:")
        return

    available = table[table["Available"]]
    missing = table.loc[~table["Available"], "Ticker"].tolist()
    if missing:
        st.warning(f"No data returned for: {', '.join(missing)}. These symbols may be invalid or delisted.", icon=":material/warning:")
    if available.empty:
        return

    latest_bar = max(available["As of"])
    render_html(
        f'<div class="card" style="padding:12px 18px;margin:6px 0 16px 0"><span class="badge badge-amb">DELAYED</span>'
        f'&nbsp; {esc(describe_freshness(latest_bar))} · fetched {esc(fmt_fetched(fetched_at))}. '
        f'<span class="neu">Yahoo Finance data is not real-time; daily change compares the latest bar with the prior close.</span></div>'
    )

    advancers = int((available["Change %"] > 0).sum())
    decliners = int((available["Change %"] < 0).sum())
    best = available.loc[available["Change %"].idxmax()] if available["Change %"].notna().any() else None
    worst = available.loc[available["Change %"].idxmin()] if available["Change %"].notna().any() else None
    render_metric_row([
        metric_card("Advancers", str(advancers), f"of {len(available)} tickers", "pos" if advancers else ""),
        metric_card("Decliners", str(decliners), f"of {len(available)} tickers", "neg" if decliners else ""),
        metric_card("Top gainer", esc(best["Ticker"]) if best is not None else "—",
                    fmt_pct(best["Change %"]) if best is not None else "", "", tone(best["Change %"]) if best is not None else ""),
        metric_card("Top decliner", esc(worst["Ticker"]) if worst is not None else "—",
                    fmt_pct(worst["Change %"]) if worst is not None else "", "", tone(worst["Change %"]) if worst is not None else ""),
    ])

    section_title("Watchlist")
    head = st.columns([1.1, 2.4, 1.2, 1.2, 1.1, 1.8, 1.0])
    for col, label in zip(head, ["Symbol", "Company", "Price", "Change", "% Change", "1 month", ""]):
        col.markdown(f'<div class="metric-label">{label}</div>', unsafe_allow_html=True)
    for _, row in table.iterrows():
        cols = st.columns([1.1, 2.4, 1.2, 1.2, 1.1, 1.8, 1.0], vertical_alignment="center")
        ticker = row["Ticker"]
        cols[0].markdown(f'<span class="tkr">{esc(ticker)}</span>', unsafe_allow_html=True)
        cols[1].markdown(f'<span class="tkr-sub" style="font-size:0.9rem">{esc(load_company_name(ticker))}</span>', unsafe_allow_html=True)
        if not row["Available"]:
            cols[2].markdown('<span class="neu">No data</span>', unsafe_allow_html=True)
            continue
        cols[2].markdown(f"**{fmt_money(row['Price'])}**")
        cols[3].markdown(f'<span class="{tone(row["Change"])}">{fmt_signed_money(row["Change"])}</span>', unsafe_allow_html=True)
        pill = "pill-pos" if is_number(row["Change %"]) and row["Change %"] > 0 else "pill-neg" if is_number(row["Change %"]) and row["Change %"] < 0 else "pill-neu"
        cols[4].markdown(f'<div class="pill-chg {pill}">{fmt_pct(row["Change %"])}</div>', unsafe_allow_html=True)
        series = prices[ticker].dropna()
        if len(series) >= 2:
            with cols[5]:
                st.plotly_chart(chart_sparkline(series), width="stretch", config={"displayModeBar": False, "staticPlot": True},
                                key=f"spark_{ticker}")
        cols[6].button("Analyze", key=f"analyze_{ticker}", on_click=go_to, args=("Stock Analysis", ticker))


# =============================================================================
# 12. MAIN
# =============================================================================


def main() -> None:
    inject_css()
    init_session_state()
    page = render_sidebar()
    {
        "Overview": page_overview,
        "Stock Analysis": page_stock_analysis,
        "Portfolio": page_portfolio,
        "Performance": page_performance,
        "Market Watch": page_market_watch,
    }[page]()
    render_html(
        '<div class="disclaimer">For educational purposes only. Signals and metrics are mechanical calculations on historical '
        "data and are not investment advice, recommendations, or predictions. Market data from Yahoo Finance via yfinance "
        f"may be delayed, incomplete or inaccurate. {APP_NAME} is an independent student project and is not affiliated "
        "with any brokerage.</div>"
    )


if __name__ == "__main__":
    main()
