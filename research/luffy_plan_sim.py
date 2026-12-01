"""Simulate the Luffy plan's rules on 5-minute bars.

Entry (from the plan):
  - LWMA 50 / LWMA 200 on Close, M5. Signal when the fast MA crosses the slow MA,
    judged on the two last CLOSED candles; act at the next candle's open.
  - Hours 01:00-22:00 GMT, Mon-Fri. Skip 23:55-00:15 rollover (outside hours anyway).
  - No duplicate: no new signal if one in the same direction is already open on the pair.
  - BUY and SELL may be open at the same time (plan default). "Close on opposite" is off.
  - H1 filter (optional): BUY only if last closed H1 close > SMA200(H1), SELL only if below.
Exits (variants):
  plan      : SL 200 pips, TP 400 pips, trailing stop locks 50% of open profit once that is
              >= 5 pips, moving in 5-pip steps
  plan_notrail: SL 200 / TP 400, no trailing
  atr       : SL 1.5 x H1 ATR(14), TP 2 x SL, no trailing
  atr_trail : ATR SL/TP plus the plan's trailing rule
Costs: a fixed spread per symbol in pips, charged once per trade.
Intrabar order is unknown on OHLC data; the stop is checked first (conservative).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).parent
PIP = {"USDJPY": 0.01, "GBPJPY": 0.01, "XAUUSD": 0.1}
SPREAD = {"EURUSD": 1.0, "GBPUSD": 1.5, "USDCAD": 2.0, "AUDUSD": 1.2, "NZDUSD": 1.8,
          "USDJPY": 1.2, "GBPJPY": 3.0, "GBPAUD": 3.5, "XAUUSD": 3.0}


def lwma(s: pd.Series, n: int) -> pd.Series:
    w = np.arange(1, n + 1, dtype=float)
    return s.rolling(n).apply(lambda x: np.dot(x, w) / w.sum(), raw=True)


def load(sym: str) -> pd.DataFrame:
    d = pd.read_csv(DATA / f"{sym}.csv", index_col=0, parse_dates=True)
    d.index = pd.to_datetime(d.index, utc=True)
    d["fast"], d["slow"] = lwma(d["Close"], 50), lwma(d["Close"], 200)
    h1 = d[["Open", "High", "Low", "Close"]].resample("1h").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
    h1["sma200"] = h1["Close"].rolling(200).mean()
    pc = h1["Close"].shift()
    tr = pd.concat([h1["High"] - h1["Low"], (h1["High"] - pc).abs(), (h1["Low"] - pc).abs()], axis=1).max(axis=1)
    h1["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    h1["trend"] = np.sign(h1["Close"] - h1["sma200"])
    # Value known at an M5 bar = from the last H1 candle that CLOSED before that bar opened.
    known = h1[["trend", "atr"]].shift(1)
    d = d.join(known.reindex(d.index, method="ffill"))
    return d


def simulate(sym: str, d: pd.DataFrame, exits: str, h1_filter: bool) -> list[dict]:
    pip = PIP.get(sym, 0.0001)
    o, h, l = d["Open"].to_numpy(), d["High"].to_numpy(), d["Low"].to_numpy()
    fast, slow = d["fast"].to_numpy(), d["slow"].to_numpy()
    trend, atr = d["trend"].to_numpy(), d["atr"].to_numpy()
    idx = d.index
    open_trades, done = [], []

    for i in range(2, len(d)):
        t = idx[i]
        # 1) manage open trades on this bar
        still = []
        for tr in open_trades:
            side = tr["side"]
            hit_sl = l[i] <= tr["sl"] if side > 0 else h[i] >= tr["sl"]
            hit_tp = h[i] >= tr["tp"] if side > 0 else l[i] <= tr["tp"]
            if hit_sl:
                px = tr["sl"]
                if (side > 0 and o[i] < tr["sl"]) or (side < 0 and o[i] > tr["sl"]):
                    px = o[i]  # gapped through the stop
                tr["exit"] = "trail" if tr["trailed"] else "SL"
                tr["pips"] = side * (px - tr["entry"]) / pip - SPREAD[sym]
                tr["bars"] = i - tr["i"]
                done.append(tr)
                continue
            if hit_tp:
                tr["exit"], tr["pips"], tr["bars"] = "TP", side * (tr["tp"] - tr["entry"]) / pip - SPREAD[sym], i - tr["i"]
                done.append(tr)
                continue
            if tr["trail"]:
                best = (h[i] - tr["entry"]) / pip if side > 0 else (tr["entry"] - l[i]) / pip
                tr["mfe"] = max(tr["mfe"], best)
                lock = np.floor(0.5 * tr["mfe"] / 5) * 5
                if lock >= 5:
                    new_sl = tr["entry"] + side * lock * pip
                    if (side > 0 and new_sl > tr["sl"]) or (side < 0 and new_sl < tr["sl"]):
                        tr["sl"], tr["trailed"] = new_sl, True
            still.append(tr)
        open_trades = still

        # 2) new signal from the two last CLOSED candles (i-2, i-1); enter at bar i open
        if np.isnan(slow[i - 2]) or np.isnan(slow[i - 1]):
            continue
        if not (t.weekday() < 5 and 1 <= t.hour < 22):
            continue
        up = fast[i - 2] <= slow[i - 2] and fast[i - 1] > slow[i - 1]
        down = fast[i - 2] >= slow[i - 2] and fast[i - 1] < slow[i - 1]
        side = 1 if up else -1 if down else 0
        if not side or any(tr["side"] == side for tr in open_trades):
            continue
        if h1_filter and (np.isnan(trend[i]) or trend[i] != side):
            continue
        entry = o[i]
        if exits.startswith("plan"):
            sl_p, tp_p = 200, 400
        else:
            if np.isnan(atr[i]):
                continue
            sl_p = 1.5 * atr[i] / pip
            tp_p = 2 * sl_p
        open_trades.append({
            "sym": sym, "i": i, "time": t, "side": side, "entry": entry,
            "sl": entry - side * sl_p * pip, "tp": entry + side * tp_p * pip,
            "sl_pips": sl_p, "trail": exits in ("plan", "atr_trail"), "trailed": False, "mfe": 0.0,
        })

    # trades still open at the end: mark to last close
    for tr in open_trades:
        tr["exit"] = "open"
        tr["pips"] = tr["side"] * (d["Close"].iloc[-1] - tr["entry"]) / pip - SPREAD[sym]
        tr["bars"] = len(d) - tr["i"]
        done.append(tr)
    return done


def summary(trades: pd.DataFrame) -> dict:
    closed = trades[trades["exit"] != "open"]
    wins, losses = closed[closed["pips"] > 0]["pips"], closed[closed["pips"] <= 0]["pips"]
    # risk-normalised: each trade's result in R (multiples of its stop distance), 1% risk per trade
    r = closed["pips"] / closed["sl_pips"]
    equity = (1 + 0.01 * r).cumprod()
    dd = (equity / equity.cummax() - 1).min() if len(equity) else 0
    return {
        "trades": len(closed),
        "open": int((trades["exit"] == "open").sum()),
        "win%": 100 * len(wins) / len(closed) if len(closed) else 0,
        "PF": wins.sum() / -losses.sum() if losses.sum() < 0 else np.inf,
        "pips": closed["pips"].sum(),
        "avg_win": wins.mean() if len(wins) else 0,
        "avg_loss": losses.mean() if len(losses) else 0,
        "acct%@1%risk": 100 * (equity.iloc[-1] - 1) if len(equity) else 0,
        "maxDD%": 100 * dd,
        "TP": int((closed["exit"] == "TP").sum()),
        "SL": int((closed["exit"] == "SL").sum()),
        "trail": int((closed["exit"] == "trail").sum()),
        "avg_hours": closed["bars"].mean() * 5 / 60 if len(closed) else 0,
    }


if __name__ == "__main__":
    syms = [s for s in SPREAD if (DATA / f"{s}.csv").exists()]
    frames = {s: load(s) for s in syms}
    pd.set_option("display.width", 220, "display.max_columns", 30)
    for exits in ("plan", "plan_notrail", "atr", "atr_trail"):
        for flt in (False, True):
            rows, allt = {}, []
            for s in syms:
                t = pd.DataFrame(simulate(s, frames[s], exits, flt))
                if len(t):
                    rows[s] = summary(t)
                    allt.append(t)
            allt = pd.concat(allt).sort_values("time")
            rows["ALL"] = summary(allt)
            print(f"\n=== exits={exits}  H1 filter={'ON' if flt else 'off'} ===")
            print(pd.DataFrame(rows).T.round(1).to_string())
            if exits == "plan" and not flt:
                allt.to_csv(DATA / "plan_trades.csv", index=False)
