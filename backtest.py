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
    if "trades" in data.attrs:
        return data.attrs["trades"]
    return _trades(data)


def run_backtest_sltp(
    df: pd.DataFrame, sl_atr: float = 1.5, tp_atr: float = 3.0, cost: float = 0.0002
) -> tuple[pd.DataFrame, dict]:
    """Like run_backtest, but every trade gets a stop-loss and take-profit.

    - Enter at the next day's open when the signal says BUY/SELL.
    - Stop-loss = entry -/+ sl_atr x ATR, take-profit = entry +/- tp_atr x ATR
      (ATR from the day the signal formed).
    - Exit at the stop or target when the day's high/low reaches it. If both are
      reached on the same day, the stop is assumed first (daily bars cannot tell
      which came first, so this is the cautious choice). A gap past the level
      fills at the open.
    - Also exit at the open if the signal flips or turns WAIT.
    - After a stop or target, wait for a new signal before re-entering.
    """
    data = df[df["ready"] & df["ATR"].notna()].copy()
    if len(data) < 2:
        raise ValueError("Not enough data to backtest")

    want = data["signal"].map(POSITION).shift(1).fillna(0).astype(int).to_numpy()
    o, h, l, c = (data[k].to_numpy() for k in ("Open", "High", "Low", "Close"))
    atr_prev = data["ATR"].shift(1).to_numpy()

    rets = np.zeros(len(data))
    pos_arr = np.zeros(len(data))
    trades = []
    pos, entry, sl, tp, entry_i, blocked = 0, 0.0, 0.0, 0.0, 0, 0

    def close_trade(i, price, reason, ref):
        nonlocal pos
        rets[i] += pos * (price / ref - 1) - cost
        trades.append({
            "entry": data.index[entry_i], "exit": data.index[i],
            "side": "LONG" if pos > 0 else "SHORT", "days": i - entry_i + 1,
            "return": pos * (price / entry - 1) - 2 * cost, "exit_reason": reason,
        })
        pos = 0

    for i in range(1, len(data)):
        ref = c[i - 1]  # mark-to-market reference for today's P&L
        if want[i] != blocked:
            blocked = 0  # a new signal clears the "wait after stop/target" block

        if pos and want[i] != pos:
            close_trade(i, o[i], "signal", ref)
            ref = None

        if not pos and want[i] and want[i] != blocked and not np.isnan(atr_prev[i]):
            pos, entry, entry_i = want[i], o[i], i
            sl = entry - pos * sl_atr * atr_prev[i]
            tp = entry + pos * tp_atr * atr_prev[i]
            rets[i] -= cost
            ref = entry

        if pos:
            ref = entry if ref is None else ref
            hit_sl = l[i] <= sl if pos > 0 else h[i] >= sl
            hit_tp = h[i] >= tp if pos > 0 else l[i] <= tp
            if hit_sl:
                gap = (o[i] < sl) if pos > 0 else (o[i] > sl)
                close_trade(i, o[i] if gap and entry_i != i else sl, "stop-loss", ref)
                blocked = want[i]
            elif hit_tp:
                gap = (o[i] > tp) if pos > 0 else (o[i] < tp)
                close_trade(i, o[i] if gap and entry_i != i else tp, "take-profit", ref)
                blocked = want[i]
            else:
                rets[i] += pos * (c[i] / ref - 1)
        pos_arr[i] = pos

    data["position"] = pos_arr
    data["market_ret"] = data["Close"].pct_change().fillna(0)
    data["strategy_ret"] = rets
    data["equity"] = (1 + data["strategy_ret"]).cumprod()
    data["buy_hold"] = (1 + data["market_ret"]).cumprod()
    trade_df = pd.DataFrame(trades, columns=["entry", "exit", "side", "days", "return", "exit_reason"])
    data.attrs["trades"] = trade_df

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
        "trades": len(trade_df),
        "win_rate": float((trade_df["return"] > 0).mean()) if len(trade_df) else 0.0,
        "time_in_market": float((data["position"] != 0).mean()),
    }
    return data, stats
