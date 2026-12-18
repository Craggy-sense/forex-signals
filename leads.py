"""Watchlist: four day-trading leads, paper traded silently (no alerts), shown in /score.

Same rules as research/day_ideas2.py (London time, hourly candles, stop 0.5 x daily ATR, exit 20:00):
  USDJPY trend breakout, USDJPY big-move follow, gold big-move follow, gold quiet-day breakout.
They were picked after seeing the backtest, so only data from START on (never used in research) counts.
"""
from __future__ import annotations

import sys
from datetime import date

import numpy as np
import pandas as pd

START = date(2026, 12, 1)
EXIT_HOUR = 20
LEADS = {"USDJPY": ["trend breakout", "big-move follow"], "XAUUSD": ["big-move follow", "quiet-day breakout"]}


def _first_close_beyond(b, hours, high, low):
    for k in np.where((b.index.hour >= hours[0]) & (b.index.hour <= hours[1]))[0]:
        c = b["Close"].iloc[k]
        if c > high or c < low:
            return k, 1 if c > high else -1
    return None, 0


def lead_trades(sym: str, d: pd.DataFrame, cost: float, start: date = START) -> list[dict]:
    """Every finished lead trade from `start` on. `d`: closed hourly candles, UTC index. `cost` in price."""
    d = d.tz_convert("Europe/London")
    d = d[d.index.day_of_week < 5]
    groups = d.groupby(d.index.date)
    days = groups.agg(H=("High", "max"), L=("Low", "min"), C=("Close", "last"), n=("Close", "size"))
    full = days[days["n"] >= 12]  # short holiday sessions don't count as a "yesterday"
    pc = full["C"].shift()
    tr = pd.concat([full["H"] - full["L"], (full["H"] - pc).abs(), (full["L"] - pc).abs()], axis=1).max(axis=1)
    rng = full["H"] - full["L"]
    prior = pd.DataFrame({"atr": tr.ewm(alpha=1 / 14, adjust=False).mean(), "H": full["H"], "L": full["L"],
                          "quiet": rng == rng.rolling(7).min(),
                          "trend": np.sign(full["C"] - full["C"].rolling(50).mean())})
    out = []
    for day, b in groups:
        before = prior[prior.index < day]
        if day < start or len(before) < 14:
            continue
        p, entries = before.iloc[-1], []
        if "quiet-day breakout" in LEADS[sym] and p["quiet"]:
            entries.append(("quiet-day breakout", *_first_close_beyond(b, (7, 15), p["H"], p["L"])))
        if "trend breakout" in LEADS[sym]:
            asia = b[b.index.hour < 7]
            if len(asia) >= 5:
                k, s = _first_close_beyond(b, (7, 10), asia["High"].max(), asia["Low"].min())
                entries.append(("trend breakout", k, s if s == p["trend"] else 0))
        if "big-move follow" in LEADS[sym]:
            at = np.where(b.index.hour == 13)[0]
            if len(at):
                move = b["Close"].iloc[at[0]] - b["Open"].iloc[0]
                entries.append(("big-move follow", at[0], int(np.sign(move)) if abs(move) > 0.5 * p["atr"] else 0))
        for lead, k, side in entries:
            if k is None or not side or k + 1 >= len(b) or b.index[k + 1].hour >= EXIT_HOUR:
                continue
            entry, risk = b["Open"].iloc[k + 1], 0.5 * p["atr"]
            stop, px = entry - side * risk, None
            for t, c in b.iloc[k + 1:].iterrows():
                if t.hour >= EXIT_HOUR:
                    px = c["Open"]
                elif (c["Low"] <= stop) if side > 0 else (c["High"] >= stop):
                    px = stop
                if px is not None:
                    break
            if px is None:
                if day == d.index[-1].date():
                    continue  # still open
                px = b["Close"].iloc[-1]
            out.append({"id": f"{sym}-{day}-{lead}", "sym": sym, "lead": lead, "side": side, "day": str(day),
                        "entry": float(entry), "exit": float(px), "net": float((side * (px - entry) - cost) / risk)})
    return out


def update(state: dict) -> None:
    """Record newly finished lead trades. Already recorded trades are never changed."""
    import yfinance as yf
    from setups import PIP, SPREAD, twelvedata_hourly
    book = state.setdefault("leads", {})
    for sym in LEADS:
        try:
            if sym == "XAUUSD":
                d = twelvedata_hourly("XAU/USD", 2000)  # about 80 days; one request either way
            else:  # the 50-day trend needs more history than the alerts use
                d = yf.Ticker("USDJPY=X").history(period="6mo", interval="1h", auto_adjust=False)
                d = d[["Open", "High", "Low", "Close"]].dropna()
                d.index = d.index.tz_convert("UTC")
            d = d[d.index + pd.Timedelta(hours=1) <= pd.Timestamp.now(tz="UTC")]
            for t in lead_trades(sym, d, (SPREAD[sym] + 0.5) * PIP.get(sym, 0.0001)):
                book.setdefault(t.pop("id"), t)
        except Exception as exc:
            print(f"leads {sym}: {exc}", file=sys.stderr)


def summary(state: dict) -> str:
    lines = [f"👀 Watchlist since {START:%d %b} (silent, separate from the account above):"]
    for sym, names in LEADS.items():
        for lead in names:
            r = [t["net"] for t in state.get("leads", {}).values() if t["sym"] == sym and t["lead"] == lead]
            win, loss = sum(x for x in r if x > 0), -sum(x for x in r if x <= 0)
            lines.append(f"• {sym} {lead}: " + (f"{len(r)} trades, {sum(r):+.1f}R, PF {f'{win / loss:.2f}' if loss else '∞'}"
                                                if r else "no trades yet"))
    return "\n".join(lines)
