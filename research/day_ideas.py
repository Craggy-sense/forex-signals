"""Three day-trading ideas, tested with rules fixed in advance (London time, hourly data).

A) Trend pullback : daily trend = yesterday's close vs 50-day average. Long bias: H1 RSI(14)
   dips below 40, then an hourly candle closes back above 40 -> BUY (mirror for SELL, 60).
   Window 08:00-15:00. SL 1 x ATR(14,H1), TP 2R, time exit 20:00.
B) Range fade     : Asian range 00:00-06:59. 07:00-12:00, a candle pokes above the range high
   but closes back inside -> SELL (mirror for BUY). SL = that candle's extreme,
   TP = range middle, time exit 17:00.
C) NY momentum    : the 14:00 hourly candle (holds the New York open). If its body is
   > 0.5 x ATR, trade in its direction. SL 1 x ATR, TP 2R, time exit 20:00.
All: enter at the next candle's open, one trade per symbol per day, costs = spread + 0.5 pip,
stop assumed first if stop and target share a candle. Gates as in london_breakout.py.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from dukascopy import SYMBOLS, load  # noqa: E402
from london_breakout import DESIGN_END, PIP, SLIPPAGE, SPREAD, passes, stats  # noqa: E402


def prep(df):
    d = df.tz_convert("Europe/London").copy()
    pc = d["Close"].shift()
    tr = pd.concat([d["High"] - d["Low"], (d["High"] - pc).abs(), (d["Low"] - pc).abs()], axis=1).max(axis=1)
    d["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean().shift(1)  # known before the bar
    delta = d["Close"].diff()
    up = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    d["rsi"] = 100 - 100 / (1 + up / dn)
    daily = d["Close"].groupby(d.index.date).last()
    trend = np.sign(daily - daily.rolling(50).mean()).shift(1)  # yesterday's state
    d["trend"] = pd.Series(d.index.date, index=d.index).map(trend)
    return d


def run(sym, bars, i, side, stop, target, exit_hour):
    """Enter at bars[i] open; return R or None."""
    pip, cost = PIP.get(sym, 0.0001), (SPREAD[sym] + SLIPPAGE) * PIP.get(sym, 0.0001)
    if i >= len(bars) or bars.index[i].hour >= exit_hour:
        return None
    entry = bars["Open"].iloc[i]
    risk = side * (entry - stop)
    if risk <= 0 or (target is not None and side * (target - entry) <= 0):
        return None
    for j in range(i, len(bars)):
        b = bars.iloc[j]
        if bars.index[j].hour >= exit_hour:
            px = b["Open"]
            break
        if (b["Low"] <= stop) if side > 0 else (b["High"] >= stop):
            px = stop
            break
        if target is not None and ((b["High"] >= target) if side > 0 else (b["Low"] <= target)):
            px = target
            break
    else:
        px = bars["Close"].iloc[-1]
    return (side * (px - entry) - cost) / risk


def pullback(sym, day):
    h = day.index.hour
    for k in range(1, len(day) - 1):
        if not (8 <= h[k] <= 15) or np.isnan(day["trend"].iloc[k]) or np.isnan(day["atr"].iloc[k]):
            continue
        t, r0, r1 = day["trend"].iloc[k], day["rsi"].iloc[k - 1], day["rsi"].iloc[k]
        if (t > 0 and r0 < 40 <= r1) or (t < 0 and r0 > 60 >= r1):
            e = day["Open"].iloc[k + 1]
            a = day["atr"].iloc[k + 1]
            return run(sym, day, k + 1, int(t), e - t * a, e + t * 2 * a, 20)
    return None


def fade(sym, day):
    h = day.index.hour
    asia = day[h < 7]
    if len(asia) < 5:
        return None
    hi, lo = asia["High"].max(), asia["Low"].min()
    for k in range(len(day) - 1):
        if not (7 <= h[k] <= 12):
            continue
        b = day.iloc[k]
        if b["High"] > hi and lo < b["Close"] < hi:
            return run(sym, day, k + 1, -1, b["High"], (hi + lo) / 2, 17)
        if b["Low"] < lo and lo < b["Close"] < hi:
            return run(sym, day, k + 1, 1, b["Low"], (hi + lo) / 2, 17)
    return None


def momentum(sym, day):
    idx = np.where(day.index.hour == 14)[0]
    if not len(idx) or idx[0] + 1 >= len(day):
        return None
    k = idx[0]
    b, a = day.iloc[k], day["atr"].iloc[k + 1]
    body = b["Close"] - b["Open"]
    if np.isnan(a) or abs(body) <= 0.5 * a:
        return None
    s = 1 if body > 0 else -1
    e = day["Open"].iloc[k + 1]
    return run(sym, day, k + 1, s, e - s * a, e + s * 2 * a, 20)


if __name__ == "__main__":
    ideas = {"A pullback": pullback, "B range fade": fade, "C NY momentum": momentum}
    data = {s: prep(load(s)) for s in SYMBOLS}
    rows = {}
    for name, fn in ideas.items():
        trades = []
        for s, d in data.items():
            for day, bars in d.groupby(d.index.date):
                r = fn(s, bars)
                if r is not None:
                    trades.append({"sym": s, "date": pd.Timestamp(day, tz="Europe/London"), "R": r, "exit": "", "risk_pips": 0})
        t = pd.DataFrame(trades)
        des, uns = t[t["date"] < DESIGN_END], t[t["date"] >= DESIGN_END]
        sd, su = stats(des), stats(uns)
        passing = [s for s in data if passes(stats(uns[uns["sym"] == s])) and stats(des[des["sym"] == s]).get("pf", 0) >= 1.0]
        rows[name] = {"trades": len(t), "PF 2019-23": round(sd["pf"], 2), "PF 2024-26": round(su["pf"], 2),
                      "avgR unseen": round(su["avgR"], 3), "symbols passing": ", ".join(passing) or "none"}
    print(pd.DataFrame(rows).T.to_string())
