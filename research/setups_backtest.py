"""Backtest of the live bot's own 4 setups (same rules as setups.py), Dukascopy H1 bid candles.

Fixed before seeing results:
  Setups, hours (bars 01:00-21:00 UTC, Mon-Fri), one alert per setup/symbol/direction/day: as live.
  Entry next candle open, SL 1 x ATR(14), TP 2R, exit at the close 24h after the signal candle.
  Costs: spread + 0.5 pip per trade. Stop assumed first if stop and target share a candle.
  Filters: all | with H1 trend | against trend | signal closes 07:00-16:00 UTC | with trend + active |
           confluence (2+ different setups, same direction, same candle).
  Design 2019-2023, unseen 2024-2026. PASS = both periods PF >= 1.3 and >= 100 trades,
  and unseen max drawdown <= 20% at 1% risk. News filter not testable (no historical calendar).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from dukascopy import SYMBOLS, load  # noqa: E402
from london_breakout import PIP, SLIPPAGE, SPREAD  # noqa: E402

ROUND = {"USDJPY": 1.0, "GBPJPY": 1.0, "XAUUSD": 50.0}
SPLIT = pd.Timestamp("2024-01-01", tz="UTC")


def lwma(x, n):
    w = np.arange(1, n + 1, dtype=float)
    out = np.full(len(x), np.nan)
    out[n - 1:] = np.convolve(x, w[::-1] / w.sum(), mode="valid")
    return out


def trades(sym):
    d = load(sym)
    c, pc = d["Close"], d["Close"].shift()
    tr = pd.concat([d["High"] - d["Low"], (d["High"] - pc).abs(), (d["Low"] - pc).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, adjust=False).mean().to_numpy()
    dl = c.diff()
    up = dl.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-dl.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rsi = 100 - 100 / (1 + up / dn)
    fast, slow = (pd.Series(lwma(c.to_numpy(), n), index=d.index) for n in (50, 200))
    trend = (np.sign(c - c.rolling(200).mean()) + np.sign(fast - slow)) / 2  # 1, 0 (mixed), -1
    day = pd.Series(d.index.date, index=d.index)
    dh, dlw = d["High"].groupby(day).max().shift(), d["Low"].groupby(day).min().shift()
    pdh, pdl = day.map(dh), day.map(dlw)
    lvl = np.floor(c / ROUND.get(sym, 0.01))
    sig = {
        ("PDH/PDL", 1): c > pdh, ("PDH/PDL", -1): c < pdl,
        ("MA cross", 1): (fast.shift() <= slow.shift()) & (fast > slow),
        ("MA cross", -1): (fast.shift() >= slow.shift()) & (fast < slow),
        ("RSI", -1): (rsi.shift() <= 70) & (rsi > 70), ("RSI", 1): (rsi.shift() >= 30) & (rsi < 30),
        ("Round", 1): lvl > lvl.shift(), ("Round", -1): lvl < lvl.shift(),
    }
    ok = (d.index.hour >= 1) & (d.index.hour < 22) & (d.index.dayofweek < 5) & slow.notna().to_numpy()
    o, h, l, cl, t = d["Open"].to_numpy(), d["High"].to_numpy(), d["Low"].to_numpy(), c.to_numpy(), d.index
    agree = {s: sum(v.astype(int) for (n, q), v in sig.items() if q == s).to_numpy() for s in (1, -1)}
    cost = (SPREAD[sym] + SLIPPAGE) * PIP.get(sym, 0.0001)
    rows = []
    for (name, side), v in sig.items():
        if name == "PDH/PDL":  # only the day's first close beyond the level counts
            v = v & (v.astype(int).groupby(day).cumsum() == 1)
        seen = set()
        for i in np.where(v.to_numpy() & ok)[0]:
            if i + 1 >= len(d) or t[i].date() in seen:
                continue
            seen.add(t[i].date())
            e, r, deadline = o[i + 1], atr[i], t[i] + pd.Timedelta(hours=24)
            sl, tp, res = e - side * r, e + side * 2 * r, None
            for j in range(i + 1, min(i + 80, len(d))):
                if (l[j] <= sl) if side > 0 else (h[j] >= sl):
                    res = min(-1.0, side * (o[j] - e) / r)  # gaps fill at the open
                elif (h[j] >= tp) if side > 0 else (l[j] <= tp):
                    res = 2.0
                elif t[j] >= deadline:
                    res = side * (cl[j] - e) / r
                if res is not None:
                    break
            if res is None:
                continue
            rows.append((sym, name, side, t[i], res, res - cost / r, int(side * trend.iloc[i]),
                         7 <= (t[i].hour + 1) < 16, agree[side][i] >= 2))
    return pd.DataFrame(rows, columns="sym setup side time gross R align active conf".split())


def pf(x):
    return x[x > 0].sum() / -x[x <= 0].sum() if (x <= 0).any() else np.nan


def dd(x):
    e = (1 + 0.01 * x).cumprod()
    return (e / e.cummax() - 1).min()


def row(g):
    a, b = g[g.time < SPLIT], g[g.time >= SPLIT].sort_values("time")
    good = len(a) >= 100 and len(b) >= 100 and pf(a.R) >= 1.3 and pf(b.R) >= 1.3 and dd(b.R) >= -0.2
    return {"n19-23": len(a), "PF19-23": pf(a.R), "n24-26": len(b), "PF24-26": pf(b.R),
            "PFgross24-26": pf(b.gross), "win%": 100 * (b.R > 0).mean(), "avgR": b.R.mean(), "PASS": good}


if __name__ == "__main__":
    T = pd.concat([trades(s) for s in SYMBOLS], ignore_index=True)
    T.to_csv(Path(__file__).parent / "setups_backtest_trades.csv", index=False)
    F = {"all": T.R.notna(), "with trend": T["align"] == 1, "counter": T["align"] == -1, "active": T.active,
         "trend+active": (T["align"] == 1) & T.active, "confluence": T.conf}
    out = {(s, f): row(T[m & (T.setup == s)]) for s in T.setup.unique() for f, m in F.items()}
    print(pd.DataFrame(out).T.infer_objects().round(2).to_string())
    per = pd.DataFrame({(s, y, f): row(T[m & (T.setup == s) & (T.sym == y)]) for s in T.setup.unique()
                        for y in SYMBOLS for f, m in F.items()}).T
    print("\nper-symbol cells:", len(per), "| passing:", int(per.PASS.sum()))
    print("best by the WEAKER of the two periods (100+ trades each):")
    q = per[(per["n19-23"] >= 100) & (per["n24-26"] >= 100)].copy()
    q["weak"] = q[["PF19-23", "PF24-26"]].astype(float).min(axis=1)
    print(q.sort_values("weak", ascending=False).head(5).drop(columns="weak").to_string())
    g = T[T.sym == "XAUUSD"]
    print("\nGOLD all alerts:"); print(pd.DataFrame({s: row(x) for s, x in g.groupby("setup")}).T.to_string())
