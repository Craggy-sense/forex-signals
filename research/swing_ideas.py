"""Five slower strategies (trades last days to weeks) on daily candles.

Rules and gates fixed before seeing results. Standard textbook settings, no tuning.
  A Breakout 20   : close beyond the prior 20-day high/low. Stop 2 ATR(20). Exit: close beyond prior 10-day opposite extreme.
  B Breakout 55   : same with 55-day entry, 20-day exit.
  C Momentum 12m  : on each month's last day follow the sign of the 252-day return for one month. Stop 3 ATR.
  D Trend dip     : with the 200-day average, RSI(2) < 10 -> BUY (> 90 in a downtrend -> SELL).
                    Exit: close back beyond the 5-day average, or 10 days. Stop 2.5 ATR.
  E Band fade     : close returns inside the 20-day 2-sigma band -> trade to the 20-day average, or 20 days. Stop 2 ATR.
Enter and exit at the next day's open; stops fill intraday (at the open on a gap). One trade per symbol.
Costs: spread + 0.5 pip, plus overnight financing of 1.5%/yr on forex and 4%/yr on gold (a rough assumption;
real swaps depend on broker and direction, and can also be positive).
Main data: Yahoo daily, 2004 on. Design to 2016, unseen 2017 on. PASS: PF >= 1.3 and >= 100 trades in both
periods, unseen drawdown <= 20% at 1% risk (trades taken in closing order). Cross-check: Dukascopy 2019-2026.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

sys.path.insert(0, str(Path(__file__).parent))
from dukascopy import SYMBOLS, load  # noqa: E402
from london_breakout import PIP, SLIPPAGE, SPREAD  # noqa: E402

CACHE = Path(__file__).resolve().parent.parent / "data" / "daily"
SPLIT = pd.Timestamp("2017-01-01")


def yahoo(sym):
    f = CACHE / f"{sym}.csv"
    if not f.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        for k in range(4):
            d = yf.Ticker("GC=F" if sym == "XAUUSD" else f"{sym}=X").history(period="max", interval="1d", auto_adjust=False)
            if len(d) > 3000:
                break
            time.sleep(8 * (k + 1))
        if len(d) <= 3000:
            raise RuntimeError(f"Yahoo returned {len(d)} bars for {sym}")
        d.index = d.index.tz_localize(None).normalize()
        d[["Open", "High", "Low", "Close"]].dropna().to_csv(f)
    d = pd.read_csv(f, index_col=0, parse_dates=True)
    d = d[(d.index >= "2004-01-01") & (d.index.dayofweek < 5)]
    lim = 0.12 if sym == "XAUUSD" else 0.06  # drop obviously broken bars
    med = d["Close"].rolling(5, center=True, min_periods=1).median()
    bad = (d.sub(med, axis=0).abs().div(med, axis=0) > lim).any(axis=1)
    d = d[~bad].copy()
    d["High"], d["Low"] = d.max(axis=1), d.min(axis=1)
    return d, int(bad.sum())


def duka(sym):
    d = load(sym)
    day = (d.index + pd.Timedelta(hours=2)).tz_localize(None).normalize()  # day rolls at 22:00 UTC
    d = d.groupby(day).agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"})
    return d[d.index.dayofweek < 5]


def trades(sym, d, idea):
    o, h, l, c = (d[k] for k in ("Open", "High", "Low", "Close"))
    pc = c.shift()
    atr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1).rolling(20).mean()
    ent = pd.Series(0, index=d.index)
    xl = xs = pd.Series(False, index=d.index)
    maxd = 10 ** 6
    if idea in "AB":
        n, m, k = (20, 10, 2.0) if idea == "A" else (55, 20, 2.0)
        ent[c > h.rolling(n).max().shift()] = 1
        ent[c < l.rolling(n).min().shift()] = -1
        xl, xs = c < l.rolling(m).min().shift(), c > h.rolling(m).max().shift()
    elif idea == "C":
        k = 3.0
        last = pd.Series(d.index.month, index=d.index) != pd.Series(d.index.month, index=d.index).shift(-1)
        last.iloc[-1] = False
        ent = np.sign(c / c.shift(252) - 1).fillna(0).where(last, 0).astype(int)
        xl = xs = last
    elif idea == "D":
        k, maxd = 2.5, 10
        dl = c.diff()
        up, dn = dl.clip(lower=0).ewm(alpha=.5, adjust=False).mean(), (-dl.clip(upper=0)).ewm(alpha=.5, adjust=False).mean()
        rsi, ma, m5 = 100 * up / (up + dn), c.rolling(200).mean(), c.rolling(5).mean()
        ent[(c > ma) & (rsi < 10)], ent[(c < ma) & (rsi > 90)] = 1, -1
        xl, xs = c > m5, c < m5
    else:
        k, maxd = 2.0, 20
        m, sd = c.rolling(20).mean(), c.rolling(20).std()
        lo, hi = m - 2 * sd, m + 2 * sd
        ent[(pc < lo.shift()) & (c > lo)], ent[(pc > hi.shift()) & (c < hi)] = 1, -1
        xl, xs = c >= m, c <= m
    O, H, L, C, A, E, XL, XS, T = *(x.to_numpy() for x in (o, h, l, c, atr, ent, xl, xs)), d.index
    cost, fin = (SPREAD[sym] + SLIPPAGE) * PIP.get(sym, 0.0001), 0.04 if sym == "XAUUSD" else 0.015
    rows, i, n = [], 0, len(d)
    while i < n - 1:
        s = E[i]
        if not s or not A[i] > 0:
            i += 1
            continue
        e, risk = O[i + 1], k * A[i]
        stop, j, px = e - s * risk, i + 1, None
        while j < n:
            if (L[j] <= stop) if s > 0 else (H[j] >= stop):
                px = stop if j == i + 1 else (min(O[j], stop) if s > 0 else max(O[j], stop))
                out = j
                break
            if ((XL if s > 0 else XS)[j] or j - i >= maxd) and j + 1 < n:
                px, out = O[j + 1], j + 1
                break
            j += 1
        if px is None:
            break
        nights = (T[out] - T[i + 1]).days
        gross = s * (px - e) / risk
        rows.append((sym, idea, T[i + 1], T[out], nights, gross, gross - (cost + e * fin * nights / 365) / risk))
        i = j  # the exit day's close may give the next signal
    return pd.DataFrame(rows, columns="sym idea entry exit nights gross R".split())


def pf(x):
    return x[x > 0].sum() / -x[x <= 0].sum() if (x <= 0).any() else np.nan


def dd(g):
    e = (1 + 0.01 * g.sort_values("exit").R).cumprod()
    return (e / e.cummax().clip(lower=1) - 1).min()


NAMES = {"A": "Breakout 20", "B": "Breakout 55", "C": "Momentum 12m", "D": "Trend dip", "E": "Band fade"}
if __name__ == "__main__":
    Y, D = [], []
    for s in SYMBOLS:
        d, bad = yahoo(s)
        print(f"{s}: {len(d)} days from {d.index[0]:%Y-%m}, {bad} broken bars dropped")
        k = duka(s)
        for i in NAMES:
            Y.append(trades(s, d, i)); D.append(trades(s, k, i))
    Y, D = pd.concat(Y, ignore_index=True), pd.concat(D, ignore_index=True)
    rows = {}
    for i, name in NAMES.items():
        g, q = Y[Y.idea == i], D[D.idea == i]
        a, b = g[g.entry < SPLIT], g[g.entry >= SPLIT]
        rows[name] = {"n old": len(a), "PF old": pf(a.R), "n new": len(b), "PF new": pf(b.R), "gross new": pf(b.gross),
                      "win% new": 100 * (b.R > 0).mean(), "avgR new": b.R.mean(), "DD new%": 100 * dd(b), "days": b.nights.mean(),
                      "pairs PF>1 both": sum(pf(a.R[a.sym == s]) > 1 and pf(b.R[b.sym == s]) > 1 for s in SYMBOLS),
                      "n Duka": len(q), "PF Duka 19-26": pf(q.R),
                      "PASS": len(a) >= 100 and len(b) >= 100 and pf(a.R) >= 1.3 and pf(b.R) >= 1.3 and dd(b) >= -.2}
    print(pd.DataFrame(rows).T.infer_objects().round(2).to_string())
    print("\nPer symbol: PF old / PF new (trades)")
    print(pd.DataFrame({n: {s: f"{pf(x.R[x.entry < SPLIT]):.2f}/{pf(x.R[x.entry >= SPLIT]):.2f} ({len(x)})"
          for s in SYMBOLS for x in [Y[(Y.idea == i) & (Y.sym == s)]]} for i, n in NAMES.items()}).to_string())
