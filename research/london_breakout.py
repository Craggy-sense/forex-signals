"""London session breakout: a day-trading strategy test on hourly Dukascopy data.

RULES (fixed before looking at any results; all times are London local time, DST-aware):
  1. Asian range = highest high and lowest low of the hourly candles from 00:00 to 06:59.
  2. Entry window = hourly candles opening 07:00-10:00. BUY when a candle CLOSES above the
     range high, SELL when one closes below the range low. Enter at the next candle's open.
     Only the first breakout of the day per symbol; at most one trade per symbol per day.
  3. Stop loss (two variants):  "edge" = the opposite side of the range,
                                 "mid"  = the middle of the range.
  4. Take profit (three variants): 1R, 2R, or none (time exit only). R = stop distance.
  5. Time exit: any open trade closes at the open of the 17:00 candle (end of London session).
     Nothing is held overnight.
  6. Costs: typical spread per symbol + 0.5 pip slippage, charged on every trade.
  7. When stop and target are both inside one hourly candle, the stop is assumed hit first.

EVALUATION
  - Design period 2019-01-01 .. 2023-12-31: compare the 6 variants, pick ONE by profit factor.
  - Unseen period 2024-01-01 .. end: test that one variant once, per symbol, against the gates:
      >= 100 trades, profit factor >= 1.3, max drawdown <= 20% at 1% risk per trade.
    (All variants are also shown on the unseen period, labelled, for transparency only.)

  .venv/bin/python research/london_breakout.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from dukascopy import SYMBOLS, load  # noqa: E402

PIP = {"USDJPY": 0.01, "GBPJPY": 0.01, "XAUUSD": 0.1}
SPREAD = {"EURUSD": 1.0, "GBPUSD": 1.5, "USDCAD": 2.0, "AUDUSD": 1.2, "NZDUSD": 1.8,
          "USDJPY": 1.2, "GBPJPY": 3.0, "GBPAUD": 3.5, "XAUUSD": 3.0}
SLIPPAGE = 0.5
DESIGN_END = pd.Timestamp("2024-01-01", tz="Europe/London")
VARIANTS = [(sl, tp) for sl in ("edge", "mid") for tp in (1.0, 2.0, None)]
GATES = {"trades": 100, "pf": 1.3, "max_dd": -0.20}


def trades_for(sym: str, df: pd.DataFrame, sl_mode: str, tp_r: float | None) -> pd.DataFrame:
    pip = PIP.get(sym, 0.0001)
    cost = (SPREAD[sym] + SLIPPAGE) * pip
    local = df.tz_convert("Europe/London")
    rows = []
    for day, bars in local.groupby(local.index.date):
        hours = bars.index.hour
        asia = bars[hours < 7]
        if len(asia) < 5:  # need most of the Asian session (skips Mondays after gaps, holidays)
            continue
        hi, lo = asia["High"].max(), asia["Low"].min()
        if hi <= lo:
            continue
        window = bars[(hours >= 7) & (hours <= 10)]
        after = bars[hours >= 7]
        side = 0
        for ts, bar in window.iterrows():
            if bar["Close"] > hi:
                side = 1
            elif bar["Close"] < lo:
                side = -1
            if side:
                signal_ts = ts
                break
        if not side:
            continue
        rest = after[after.index > signal_ts]
        if rest.empty or rest.index[0].hour >= 17:
            continue
        entry = rest["Open"].iloc[0]
        stop = (lo if side > 0 else hi) if sl_mode == "edge" else (hi + lo) / 2
        risk = side * (entry - stop)
        if risk <= 0:  # entry gapped beyond the stop level; skip
            continue
        target = entry + side * tp_r * risk if tp_r else None

        exit_px, reason, exit_ts = None, None, None
        for ts, bar in rest.iterrows():
            if ts.hour >= 17:
                exit_px, reason, exit_ts = bar["Open"], "time", ts
                break
            hit_sl = bar["Low"] <= stop if side > 0 else bar["High"] >= stop
            hit_tp = target is not None and (bar["High"] >= target if side > 0 else bar["Low"] <= target)
            if hit_sl:
                exit_px, reason, exit_ts = stop, "SL", ts
                break
            if hit_tp:
                exit_px, reason, exit_ts = target, "TP", ts
                break
        if exit_px is None:  # data ended before 17:00 (e.g. early close): exit at last close
            exit_px, reason, exit_ts = rest["Close"].iloc[-1], "time", rest.index[-1]

        r = (side * (exit_px - entry) - cost) / risk
        rows.append({"sym": sym, "date": pd.Timestamp(day, tz="Europe/London"), "side": side,
                     "entry": entry, "stop": stop, "risk_pips": risk / pip,
                     "exit": reason, "R": r, "hours": (exit_ts - rest.index[0]).total_seconds() / 3600})
    return pd.DataFrame(rows)


def stats(t: pd.DataFrame) -> dict:
    if t.empty:
        return {"trades": 0}
    t = t.sort_values("date")
    wins, losses = t.loc[t["R"] > 0, "R"], t.loc[t["R"] <= 0, "R"]
    equity = (1 + 0.01 * t["R"]).cumprod()
    return {
        "trades": len(t),
        "win%": 100 * len(wins) / len(t),
        "pf": wins.sum() / -losses.sum() if losses.sum() < 0 else np.inf,
        "avgR": t["R"].mean(),
        "acct%": 100 * (equity.iloc[-1] - 1),
        "max_dd": (equity / equity.cummax() - 1).min(),
        "TP": int((t["exit"] == "TP").sum()), "SL": int((t["exit"] == "SL").sum()),
        "time": int((t["exit"] == "time").sum()),
        "stop_pips": t["risk_pips"].median(),
    }


def passes(s: dict) -> bool:
    return s.get("trades", 0) >= GATES["trades"] and s["pf"] >= GATES["pf"] and s["max_dd"] >= GATES["max_dd"]


def table(rows: dict) -> str:
    df = pd.DataFrame(rows).T
    if "max_dd" in df:
        df["max_dd%"] = 100 * df.pop("max_dd").astype(float)
    return df.round(2).to_string()


if __name__ == "__main__":
    data = {}
    for s in SYMBOLS:
        try:
            data[s] = load(s)
        except FileNotFoundError:
            print(f"(no data for {s})")
    print("Data:", ", ".join(f"{s} {d.index[0]:%Y-%m}..{d.index[-1]:%Y-%m}" for s, d in data.items()))

    all_trades = {}
    for v in VARIANTS:
        all_trades[v] = pd.concat([trades_for(s, d, *v) for s, d in data.items()], ignore_index=True)

    def name(v):
        return f"SL={v[0]}, TP={'none' if v[1] is None else f'{v[1]:g}R'}"

    # ---- 1. design period: choose one variant ----
    print("\n=== DESIGN PERIOD 2019-2023: all symbols combined ===")
    design = {name(v): stats(t[t["date"] < DESIGN_END]) for v, t in all_trades.items()}
    print(table(design))
    chosen = max(VARIANTS, key=lambda v: design[name(v)].get("pf", 0))
    print(f"\nChosen on design data only: {name(chosen)}")

    print(f"\n=== DESIGN PERIOD per symbol: {name(chosen)} ===")
    t = all_trades[chosen]
    print(table({s: stats(t[(t["sym"] == s) & (t["date"] < DESIGN_END)]) for s in data}))

    # ---- 2. unseen period: the real test ----
    print(f"\n=== UNSEEN PERIOD 2024-2026 per symbol: {name(chosen)} (the real test) ===")
    rows = {}
    for s in data:
        st = stats(t[(t["sym"] == s) & (t["date"] >= DESIGN_END)])
        st["PASS"] = "YES" if st.get("trades") and passes(st) else "no"
        rows[s] = st
    rows["ALL"] = stats(t[t["date"] >= DESIGN_END])
    print(table(rows))

    print("\n=== For transparency: every variant on the unseen period (not used to choose) ===")
    print(table({name(v): stats(tt[tt["date"] >= DESIGN_END]) for v, tt in all_trades.items()}))

    out = Path(__file__).parent / "london_breakout_trades.csv"
    t.to_csv(out, index=False)
    print(f"\nTrades for the chosen variant saved to {out}")
