"""Backtest: what would following the signals have done on past data?

Rules:
  - Decide on day t's close, hold from day t+1 (no look-ahead).
  - BUY -> long, SELL -> short, WAIT -> flat (no position).
  - Each change of position pays a trading cost (spread), default 0.02%
    of the position (about 2 pips on EUR/USD).
No leverage, interest (swap) or slippage beyond the flat cost is modelled.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

POSITION = {"BUY": 1, "SELL": -1, "WAIT": 0}


def run_backtest(df: pd.DataFrame, cost: float = 0.0002) -> tuple[pd.DataFrame, dict]:
    data = df[df["ready"]].copy()
    if len(data) < 2:
        raise ValueError("Not enough data to backtest")

    data["position"] = data["signal"].map(POSITION).shift(1).fillna(0)
    data["market_ret"] = data["Close"].pct_change().fillna(0)
    turnover = data["position"].diff().abs().fillna(data["position"].abs())
    data["strategy_ret"] = data["position"] * data["market_ret"] - turnover * cost
    data["equity"] = (1 + data["strategy_ret"]).cumprod()
    data["buy_hold"] = (1 + data["market_ret"]).cumprod()

    trades = _trades(data)
    years = max((data.index[-1] - data.index[0]).days / 365.25, 1e-9)
    total = data["equity"].iloc[-1] - 1
    drawdown = data["equity"] / data["equity"].cummax() - 1
    daily = data["strategy_ret"]
    stats = {
        "start": data.index[0].date().isoformat(),
        "end": data.index[-1].date().isoformat(),
        "total_return": float(total),
        "annual_return": float((1 + total) ** (1 / years) - 1),
        "buy_hold_return": float(data["buy_hold"].iloc[-1] - 1),
        "max_drawdown": float(drawdown.min()),
        "sharpe": float(daily.mean() / daily.std() * np.sqrt(252)) if daily.std() > 0 else 0.0,
        "trades": len(trades),
        "win_rate": float((trades["return"] > 0).mean()) if len(trades) else 0.0,
        "time_in_market": float((data["position"] != 0).mean()),
    }
    return data, stats


def _trades(data: pd.DataFrame) -> pd.DataFrame:
    """Group consecutive days with the same non-zero position into trades."""
    pos = data["position"]
    block = (pos != pos.shift()).cumsum()
    rows = []
    for _, chunk in data[pos != 0].groupby(block[pos != 0]):
        rows.append({
            "entry": chunk.index[0],
            "exit": chunk.index[-1],
            "side": "LONG" if chunk["position"].iloc[0] > 0 else "SHORT",
            "days": len(chunk),
            "return": float((1 + chunk["strategy_ret"]).prod() - 1),
        })
    return pd.DataFrame(rows, columns=["entry", "exit", "side", "days", "return"])


def trade_list(data: pd.DataFrame) -> pd.DataFrame:
    return _trades(data)
