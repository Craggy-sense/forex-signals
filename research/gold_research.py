"""Gold (XAUUSD spot, Dukascopy hourly) day-trading ideas. Rules fixed before results.

Existing ideas (rules as in london_breakout.py / day_ideas.py), run on gold alone:
  London breakout, trend pullback, range fade, NY momentum.
New gold idea, "Trend day":
  At the close of the 12:00 London candle, if gold is more than 1 x daily ATR(14) above
  (below) the day's 00:00 open AND above (below) the Asian range high (low), follow the
  move: enter at 13:00 open, SL 1.5 x H1 ATR, TP 2R, time exit 20:00.
Design 2019-2023, unseen 2024-2026. Gates: >=100 trades, PF >= 1.3, max DD <= 20%.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from day_ideas import fade, momentum, prep, pullback, run  # noqa: E402
from dukascopy import load  # noqa: E402
from london_breakout import DESIGN_END, passes, stats, trades_for  # noqa: E402

SYM = "XAUUSD"


def trend_day(sym, day, daily_atr):
    h = day.index.hour
    asia = day[h < 7]
    k = np.where(h == 12)[0]
    if len(asia) < 5 or not len(k) or np.isnan(daily_atr):
        return None
    k = k[0]
    open_px, c = day["Open"].iloc[0], day["Close"].iloc[k]
    if c - open_px > daily_atr and c > asia["High"].max():
        s = 1
    elif open_px - c > daily_atr and c < asia["Low"].min():
        s = -1
    else:
        return None
    if k + 1 >= len(day):
        return None
    e, a = day["Open"].iloc[k + 1], day["atr"].iloc[k + 1]
    return run(sym, day, k + 1, s, e - s * 1.5 * a, e + s * 3 * a, 20)


if __name__ == "__main__":
    raw = load(SYM)
    d = prep(raw)
    daily = d.groupby(d.index.date).agg(High=("High", "max"), Low=("Low", "min"), Close=("Close", "last"))
    tr = pd.concat([daily["High"] - daily["Low"], (daily["High"] - daily["Close"].shift()).abs(),
                    (daily["Low"] - daily["Close"].shift()).abs()], axis=1).max(axis=1)
    datr = tr.ewm(alpha=1 / 14, adjust=False).mean().shift(1)  # yesterday's value

    results = {}
    lb = trades_for(SYM, raw, "edge", None)
    results["London breakout"] = lb[["date", "R"]]
    for name, fn in {"Trend pullback": pullback, "Range fade": fade, "NY momentum": momentum, "Trend day (new)": None}.items():
        rows = []
        for day, bars in d.groupby(d.index.date):
            r = trend_day(SYM, bars, datr.get(day, np.nan)) if fn is None else fn(SYM, bars)
            if r is not None:
                rows.append({"date": pd.Timestamp(day, tz="Europe/London"), "R": r})
        results[name] = pd.DataFrame(rows)

    out = {}
    for name, t in results.items():
        t = t.assign(exit="", risk_pips=0)
        de, un = stats(t[t["date"] < DESIGN_END]), stats(t[t["date"] >= DESIGN_END])
        out[name] = {"trades 19-23": de.get("trades", 0), "PF 19-23": round(de.get("pf", 0), 2),
                     "trades 24-26": un.get("trades", 0), "PF 24-26": round(un.get("pf", 0), 2),
                     "maxDD 24-26": f"{100 * un.get('max_dd', 0):.0f}%",
                     "PASS": "YES" if de.get("pf", 0) >= 1.0 and un.get("trades") and passes(un) else "no"}
    print(pd.DataFrame(out).T.to_string())
