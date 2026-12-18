"""Five more day-trading ideas. Every trade closes the same day (London time, hourly Dukascopy data).

Rules fixed before seeing results. Stops use the DAILY ATR(14), known from yesterday, so they are wide enough
for the spread to be a small part of the risk. No target: trades run to the stop or the time exit.
  F Quiet-day breakout : yesterday had the smallest range of the last 7 days. From 07:00 to 15:00 the first hourly
                         close beyond yesterday's high/low is followed. Stop 0.5 ATR, exit 20:00.
  G Trend breakout     : first hourly close (07:00-10:00) outside the 00:00-06:59 range, only in the direction
                         of yesterday's close vs its 50-day average. Stop 0.5 ATR, exit 20:00.
  H Big-move follow    : at the 13:00 candle close, if price is over 0.5 ATR from the day's open, follow it.
                         Stop 0.5 ATR, exit 20:00.
  I Strong close       : yesterday closed in the top (bottom) 20% of its range -> BUY (SELL) at 08:00.
                         Stop 0.5 ATR, exit 20:00.
  J Home-hours drift   : currencies tend to weaken in their own business hours (a published effect).
                         SELL EURUSD and GBPUSD 08:00-16:00; BUY USDJPY and GBPJPY 00:00-08:00. Stop 1 ATR.
Costs: spread + 0.5 pip. Design 2019-2023, unseen 2024-2026. PASS: PF >= 1.3 and >= 100 trades in both
periods, unseen drawdown <= 20% at 1% risk.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from day_ideas import run  # noqa: E402
from dukascopy import SYMBOLS, load  # noqa: E402
from london_breakout import DESIGN_END, PIP, SLIPPAGE, SPREAD  # noqa: E402

NAMES = {"F": "Quiet-day breakout", "G": "Trend breakout", "H": "Big-move follow", "I": "Strong close", "J": "Home-hours drift"}


def pf(x):
    return x[x > 0].sum() / -x[x <= 0].sum() if (x <= 0).any() else np.nan


def dd(x):
    e = (1 + 0.01 * x).cumprod()
    return (e / e.cummax().clip(lower=1) - 1).min()


def test(sym):
    d = load(sym).tz_convert("Europe/London")
    d = d[d.index.dayofweek < 5]
    g = d.groupby(d.index.date)
    D = g.agg(O=("Open", "first"), H=("High", "max"), L=("Low", "min"), C=("Close", "last"), n=("Close", "size"))
    D = D[D.n >= 12]
    pc = D.C.shift()
    tr = pd.concat([D.H - D.L, (D.H - pc).abs(), (D.L - pc).abs()], axis=1).max(axis=1)
    atr, rng = tr.ewm(alpha=1 / 14, adjust=False).mean(), D.H - D.L
    P = pd.DataFrame({"atr": atr, "H": D.H, "L": D.L, "nr7": rng == rng.rolling(7).min(),
                      "trend": np.sign(D.C - D.C.rolling(50).mean()), "pos": (D.C - D.L) / rng}).shift(1).iloc[50:]
    cost, out = (SPREAD[sym] + SLIPPAGE) * PIP.get(sym, 0.0001), []
    for day, b in g:
        if day not in P.index:
            continue
        p, h, cl, op = P.loc[day], b.index.hour, b["Close"].to_numpy(), b["Open"].to_numpy()
        at = lambda hr: next(iter(np.where(h == hr)[0]), None)  # noqa: E731

        def add(idea, k, s, stop_atr, exit_hour):
            if k is None or k >= len(b) or not s:
                return
            risk = stop_atr * p.atr
            r = run(sym, b, k, int(s), op[k] - s * risk, None, exit_hour)
            if r is not None:
                out.append((sym, idea, pd.Timestamp(day, tz="Europe/London"), r, r + cost / risk))

        if p.nr7:
            for k in np.where((h >= 7) & (h <= 15))[0]:
                s = 1 if cl[k] > p.H else -1 if cl[k] < p.L else 0
                if s:
                    add("F", k + 1, s, 0.5, 20)
                    break
        asia = b[h < 7]
        if len(asia) >= 5:
            for k in np.where((h >= 7) & (h <= 10))[0]:
                s = 1 if cl[k] > asia["High"].max() else -1 if cl[k] < asia["Low"].min() else 0
                if s:
                    add("G", k + 1, s if s == p.trend else 0, 0.5, 20)
                    break
        k = at(13)
        if k is not None and abs(cl[k] - op[0]) > 0.5 * p.atr:
            add("H", k + 1, np.sign(cl[k] - op[0]), 0.5, 20)
        add("I", at(8), 1 if p.pos >= 0.8 else -1 if p.pos <= 0.2 else 0, 0.5, 20)
        if sym in ("EURUSD", "GBPUSD"):
            add("J", at(8), -1, 1.0, 16)
        if sym in ("USDJPY", "GBPJPY"):
            add("J", at(0), 1, 1.0, 8)
    return out


if __name__ == "__main__":
    T = pd.DataFrame([r for s in SYMBOLS for r in test(s)], columns="sym idea date R gross".split()).sort_values("date")
    rows, cells = {}, {}
    for i, name in NAMES.items():
        g = T[T.idea == i]
        a, b = g[g.date < DESIGN_END], g[g.date >= DESIGN_END]
        rows[name] = {"n 19-23": len(a), "PF 19-23": pf(a.R), "n 24-26": len(b), "PF 24-26": pf(b.R), "gross 19-23": pf(a.gross),
                      "gross 24-26": pf(b.gross), "win%": 100 * (b.R > 0).mean(), "avgR": b.R.mean(), "DD%": 100 * dd(b.R),
                      "PASS": len(a) >= 100 and len(b) >= 100 and pf(a.R) >= 1.3 and pf(b.R) >= 1.3 and dd(b.R) >= -.2}
        cells[name] = {s: f"{pf(x[x.date < DESIGN_END].R):.2f}/{pf(x[x.date >= DESIGN_END].R):.2f} ({len(x)})"
                       for s in SYMBOLS for x in [g[g.sym == s]] if len(x)}
    print(pd.DataFrame(rows).T.infer_objects().round(2).to_string())
    print("\nPer symbol: PF 19-23 / PF 24-26 (trades)\n" + pd.DataFrame(cells).to_string())
