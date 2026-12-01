"""Signal engine: fetch daily forex prices, compute indicators, combine votes.

Each indicator casts a vote: +1 (bullish), -1 (bearish) or 0 (neutral).
  - Trend: 50-day SMA above the 200-day SMA -> +1, below -> -1
  - MACD:  MACD line above its signal line -> +1, below -> -1
  - RSI:   RSI(14) below 30 (oversold) -> +1, above 70 (overbought) -> -1, else 0
The overall signal is BUY when the votes sum to >= +2, SELL when <= -2,
otherwise WAIT. These are classic technical-analysis rules, not predictions.
"""

from __future__ import annotations

import pandas as pd
import yfinance as yf

PAIRS = {
    "EUR/USD": "EURUSD=X",
    "GBP/USD": "GBPUSD=X",
    "USD/JPY": "USDJPY=X",
    "AUD/USD": "AUDUSD=X",
    "USD/CAD": "USDCAD=X",
    "USD/CHF": "USDCHF=X",
    "NZD/USD": "NZDUSD=X",
    "EUR/GBP": "EURGBP=X",
}

SMA_FAST, SMA_SLOW = 50, 200
RSI_PERIOD, RSI_LOW, RSI_HIGH = 14, 30, 70
MACD_FAST, MACD_SLOW, MACD_SIGNAL = 12, 26, 9
BUY_THRESHOLD = 2
ATR_PERIOD = 14


def pip_size(pair: str) -> float:
    return 0.01 if "JPY" in pair else 0.0001


def fetch_prices(ticker: str, period: str = "5y") -> pd.DataFrame:
    """Daily OHLC prices from Yahoo Finance, with flat column names."""
    df = yf.download(ticker, period=period, interval="1d", progress=False, auto_adjust=False)
    if df.empty:
        raise ValueError(f"No data returned for {ticker}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close"]].dropna()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    return df


def rsi(close: pd.Series, period: int = RSI_PERIOD) -> pd.Series:
    """Wilder's RSI."""
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = gain / loss
    out = 100 - 100 / (1 + rs)
    return out.where(loss != 0, 100.0).where(close.notna())


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    close = out["Close"]
    out["SMA_fast"] = close.rolling(SMA_FAST).mean()
    out["SMA_slow"] = close.rolling(SMA_SLOW).mean()
    out["RSI"] = rsi(close)
    ema_fast = close.ewm(span=MACD_FAST, adjust=False).mean()
    ema_slow = close.ewm(span=MACD_SLOW, adjust=False).mean()
    out["MACD"] = ema_fast - ema_slow
    out["MACD_signal"] = out["MACD"].ewm(span=MACD_SIGNAL, adjust=False).mean()
    out["MACD_hist"] = out["MACD"] - out["MACD_signal"]
    prev_close = close.shift()
    true_range = pd.concat([
        out["High"] - out["Low"],
        (out["High"] - prev_close).abs(),
        (out["Low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    out["ATR"] = true_range.ewm(alpha=1 / ATR_PERIOD, min_periods=ATR_PERIOD, adjust=False).mean()
    return out


def add_votes(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    trend = (out["SMA_fast"] > out["SMA_slow"]).astype(int) - (out["SMA_fast"] < out["SMA_slow"]).astype(int)
    macd = (out["MACD"] > out["MACD_signal"]).astype(int) - (out["MACD"] < out["MACD_signal"]).astype(int)
    rsi_vote = (out["RSI"] < RSI_LOW).astype(int) - (out["RSI"] > RSI_HIGH).astype(int)

    ready = out["SMA_slow"].notna() & out["RSI"].notna()
    out["vote_trend"] = trend.where(ready, 0)
    out["vote_macd"] = macd.where(ready, 0)
    out["vote_rsi"] = rsi_vote.where(ready, 0)
    out["score"] = out["vote_trend"] + out["vote_macd"] + out["vote_rsi"]
    out["signal"] = "WAIT"
    out.loc[out["score"] >= BUY_THRESHOLD, "signal"] = "BUY"
    out.loc[out["score"] <= -BUY_THRESHOLD, "signal"] = "SELL"
    out["ready"] = ready
    return out


def analyse(ticker: str, period: str = "5y") -> pd.DataFrame:
    return add_votes(add_indicators(fetch_prices(ticker, period)))


def latest_signal(df: pd.DataFrame) -> dict:
    """Summary of the most recent day's signal and how long it has held."""
    last = df.iloc[-1]
    same = (df["signal"] == last["signal"])[::-1]
    held_days = int(same.cumprod().sum())
    return {
        "date": df.index[-1].date().isoformat(),
        "close": float(last["Close"]),
        "signal": last["signal"],
        "score": int(last["score"]),
        "trend": int(last["vote_trend"]),
        "macd": int(last["vote_macd"]),
        "rsi_vote": int(last["vote_rsi"]),
        "rsi": float(last["RSI"]),
        "held_days": held_days,
    }
