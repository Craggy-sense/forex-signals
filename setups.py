"""Setup-alert bot: watches 4 setups on the hourly chart, sends Telegram alerts with
TAKE / SKIP buttons, tracks every alert to its outcome and sends a weekly scorecard.

Setups (on each newly closed H1 candle, 01:00-22:00 GMT, Mon-Fri):
  PDH/PDL : candle closes above yesterday's high (BUY) / below yesterday's low (SELL)
  MA      : LWMA 50 crosses LWMA 200 (BUY up / SELL down)
  RSI     : RSI(14) crosses above 70 (overbought -> SELL) / below 30 (oversold -> BUY)
  ROUND   : candle closes across a round level (100 pips; 1.00 on JPY; $50 on gold)
Each alert: reference entry = close, SL = 1 x ATR(14), TP = 2R. Scored as R on every alert;
tracked until SL, TP or 24 hours. One alert per setup/symbol/direction per day.

  python setups.py              # check buttons + new candles (run every 15 min)
  python setups.py --dry-run    # print what the latest candle would alert, send nothing
  python setups.py --scorecard  # send the weekly scorecard
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf

import leads
import learn
from telegram_alerts import load_env

HERE = Path(__file__).parent
STATE = HERE / "setups_state.json"
SYMBOLS = {"EURUSD": "EURUSD=X", "GBPUSD": "GBPUSD=X", "USDCAD": "USDCAD=X", "AUDUSD": "AUDUSD=X",
           "NZDUSD": "NZDUSD=X", "USDJPY": "USDJPY=X", "GBPJPY": "GBPJPY=X", "GBPAUD": "GBPAUD=X",
           "XAUUSD": "GC=F"}  # gold: Twelve Data spot XAU/USD when a key is set, else Yahoo futures
PIP = {"USDJPY": 0.01, "GBPJPY": 0.01, "XAUUSD": 0.1}
# Typical spreads in pips, same as the research backtests
SPREAD = {"EURUSD": 1.0, "GBPUSD": 1.5, "USDCAD": 2.0, "AUDUSD": 1.2, "NZDUSD": 1.8,
          "USDJPY": 1.2, "GBPJPY": 3.0, "GBPAUD": 3.5, "XAUUSD": 3.0}
ROUND_STEP = {"USDJPY": 1.0, "GBPJPY": 1.0, "XAUUSD": 50.0}
NAMES = {"PDH": "Previous-day high break", "PDL": "Previous-day low break", "MA": "LWMA 50/200 cross",
         "RSI": "RSI extreme", "ROUND": "Round-number cross"}
MAX_HOURS = 24


# ---------- telegram ----------
def api(method: str, **payload):
    token = os.environ["TELEGRAM_BOT_TOKEN"]
    for attempt in range(4):  # retry brief network errors
        try:
            return requests.post(f"https://api.telegram.org/bot{token}/{method}", json=payload, timeout=20).json()
        except requests.RequestException:
            if attempt == 3:
                raise
            import time
            time.sleep(3 * (attempt + 1))


def send(text: str, alert_id: str | None = None):
    payload = {"chat_id": os.environ["TELEGRAM_CHAT_ID"], "text": text}
    if alert_id:
        payload["reply_markup"] = {"inline_keyboard": [[
            {"text": "✅ TAKE", "callback_data": f"{alert_id}|T"},
            {"text": "⏭ SKIP", "callback_data": f"{alert_id}|S"}]]}
    return api("sendMessage", **payload)


def handle_buttons(state: dict) -> None:
    res = api("getUpdates", offset=state.get("offset", 0), timeout=0, allowed_updates=["callback_query", "message"])
    for u in res.get("result", []):
        state["offset"] = u["update_id"] + 1
        msg = u.get("message")
        if msg and msg.get("text") and str(msg["chat"]["id"]) == str(os.environ["TELEGRAM_CHAT_ID"]):
            from chat import reply
            try:
                answer = reply(msg["text"], state)
            except Exception as exc:  # never let one bad message stop the bot
                answer = f"Sorry, that failed: {exc}"
            api("sendMessage", chat_id=msg["chat"]["id"], text=answer[:4000])
            continue
        cq = u.get("callback_query")
        if not cq or str(cq["message"]["chat"]["id"]) != str(os.environ["TELEGRAM_CHAT_ID"]):
            continue
        aid, choice = cq["data"].rsplit("|", 1)
        alert = state["alerts"].get(aid)
        label = "TAKE" if choice == "T" else "SKIP"
        if alert:
            alert["decision"] = label
        api("answerCallbackQuery", callback_query_id=cq["id"], text=f"Marked {label}")
        api("editMessageReplyMarkup", chat_id=cq["message"]["chat"]["id"], message_id=cq["message"]["message_id"],
            reply_markup={"inline_keyboard": [[{"text": f"Marked: {label}", "callback_data": "noop|x"}]]})


def sync(state: dict, push: bool = False) -> None:
    """Exchange data with the Cloudflare Worker: get TAKE/SKIP decisions, optionally push summaries."""
    body = {}
    if push:
        from chat import cmd_open, cmd_signals
        body["snapshot"] = {"signals": cmd_signals(state), "open": cmd_open(state), "score": scorecard(state)}
    r = requests.post(os.environ["WORKER_URL"].rstrip("/") + "/sync", json=body, timeout=20,
                      headers={"Authorization": f"Bearer {os.environ['SYNC_SECRET']}"})
    r.raise_for_status()
    for aid, label in r.json().get("decisions", {}).items():
        if aid in state["alerts"]:
            state["alerts"][aid]["decision"] = label


# ---------- data and indicators ----------
def lwma(s: pd.Series, n: int) -> pd.Series:
    w = np.arange(1, n + 1, dtype=float)
    return s.rolling(n).apply(lambda x: x @ w / w.sum(), raw=True)


def twelvedata_hourly(symbol: str, bars: int = 600) -> pd.DataFrame:
    """Spot hourly candles from Twelve Data (free key). Raises if unavailable."""
    key = os.environ.get("TWELVEDATA_API_KEY")
    if not key:
        raise RuntimeError("no TWELVEDATA_API_KEY")
    r = requests.get("https://api.twelvedata.com/time_series", timeout=30, params={
        "symbol": symbol, "interval": "1h", "outputsize": bars, "timezone": "UTC", "apikey": key})
    js = r.json()
    if js.get("status") != "ok":
        raise RuntimeError(js.get("message", "Twelve Data error"))
    d = pd.DataFrame(js["values"]).astype({"open": float, "high": float, "low": float, "close": float})
    d.index = pd.to_datetime(d.pop("datetime")).dt.tz_localize("UTC")
    d = d.rename(columns=str.title)[["Open", "High", "Low", "Close"]].sort_index()
    return d


def hourly(ticker: str) -> pd.DataFrame:
    d = None
    if ticker == "GC=F":  # gold: prefer real spot XAU/USD (matches HFM) over Yahoo futures
        try:
            d = twelvedata_hourly("XAU/USD")
        except Exception as exc:
            print(f"Twelve Data unavailable ({exc}); using Yahoo gold futures", file=sys.stderr)
    if d is None:
        d = yf.Ticker(ticker).history(period="1mo", interval="1h", auto_adjust=False)
        d = d[["Open", "High", "Low", "Close"]].dropna()
        d.index = d.index.tz_convert("UTC")
    now = datetime.now(timezone.utc)
    d = d[d.index + timedelta(hours=1) <= now]  # closed candles only
    pc = d["Close"].shift()
    tr = pd.concat([d["High"] - d["Low"], (d["High"] - pc).abs(), (d["Low"] - pc).abs()], axis=1).max(axis=1)
    d["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    delta = d["Close"].diff()
    up = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    d["rsi"] = 100 - 100 / (1 + up / dn)
    d["fast"], d["slow"] = lwma(d["Close"], 50), lwma(d["Close"], 200)
    d["sma200"] = d["Close"].rolling(200).mean()
    return d


def trend_note(d: pd.DataFrame, side: int) -> tuple[str, int]:
    """H1 trend vs the alert direction. Returns (line, alignment: 1 with, -1 against, 0 mixed)."""
    c = d.iloc[-1]
    votes = np.sign(c["Close"] - c["sma200"]) + np.sign(c["fast"] - c["slow"])
    trend = 1 if votes == 2 else -1 if votes == -2 else 0
    if trend == 0:
        return "🟡 H1 trend mixed (price vs SMA200 and LWMA 50/200 disagree)", 0
    word = "up" if trend > 0 else "down"
    if trend == side:
        return f"✅ With the H1 trend ({word}: price {'above' if trend > 0 else 'below'} SMA200, LWMA50 {'>' if trend > 0 else '<'} LWMA200)", 1
    return f"⚠️ Counter-trend: H1 trend is {word}. Riskier; many traders skip these", -1


def setups_on_last(sym: str, d: pd.DataFrame) -> list[tuple[str, int, str]]:
    """(code, side, detail) for setups triggered by the last closed candle."""
    if len(d) < 205:
        return []
    c, p = d.iloc[-1], d.iloc[-2]
    out = []
    day = d.index[-1].date()
    prev = d[d.index.date < day]
    if len(prev):
        last_day = prev[prev.index.date == prev.index[-1].date()]
        pdh, pdl = last_day["High"].max(), last_day["Low"].min()
        today = d[d.index.date == day]
        before = today.iloc[:-1]
        if c["Close"] > pdh and (before.empty or before["Close"].max() <= pdh):
            out.append(("PDH", 1, f"closed above yesterday's high {pdh:.5g}"))
        if c["Close"] < pdl and (before.empty or before["Close"].min() >= pdl):
            out.append(("PDL", -1, f"closed below yesterday's low {pdl:.5g}"))
    if p["fast"] <= p["slow"] and c["fast"] > c["slow"]:
        out.append(("MA", 1, "LWMA 50 crossed above LWMA 200"))
    if p["fast"] >= p["slow"] and c["fast"] < c["slow"]:
        out.append(("MA", -1, "LWMA 50 crossed below LWMA 200"))
    if p["rsi"] <= 70 < c["rsi"]:
        out.append(("RSI", -1, f"RSI {c['rsi']:.0f}, overbought"))
    if p["rsi"] >= 30 > c["rsi"]:
        out.append(("RSI", 1, f"RSI {c['rsi']:.0f}, oversold"))
    step = ROUND_STEP.get(sym, 0.01)
    lo_lvl, hi_lvl = np.floor(p["Close"] / step), np.floor(c["Close"] / step)
    if hi_lvl > lo_lvl:
        out.append(("ROUND", 1, f"closed above round level {hi_lvl * step:.5g}"))
    elif hi_lvl < lo_lvl:
        out.append(("ROUND", -1, f"closed below round level {lo_lvl * step:.5g}"))
    return out


# ---------- timing ----------
LOCAL_TZ = "Africa/Nairobi"


def timing_note(sym: str, closed_at: pd.Timestamp) -> str:
    """Session quality, freshness, news risk and an entry window in the user's time."""
    now = pd.Timestamp.now(tz="UTC")
    h = now.hour
    if 12 <= h < 16:
        session = "🟢 London–New York overlap: most active, tight spreads"
    elif 7 <= h < 12:
        session = "🟢 London session: active"
    elif 16 <= h < 21:
        session = "🟡 New York afternoon: moves slowing"
    elif h >= 21 or h < 1:
        session = "🔴 Late session / rollover: wide spreads, best avoided"
    else:
        session = "🟡 Asian session: quieter, wider spreads"

    valid_until = closed_at + pd.Timedelta(hours=1)  # setup is fresh until the next candle closes
    news = ""
    try:
        from watcher import calendar, high_impact
        ccys = {"USD"} if sym == "XAUUSD" else {sym[:3], sym[3:]}
        for e in high_impact(calendar()):
            t = pd.Timestamp(e["when"]).tz_convert("UTC")
            if e["country"] in ccys and now <= t <= valid_until:
                mins = int((t - now).total_seconds() // 60)
                news = f"\n🔴 High-impact {e['country']} news in {mins} min ({e['title']}): consider waiting"
                valid_until = min(valid_until, t - pd.Timedelta(minutes=15))
                break
    except Exception:
        pass

    age = int((now - closed_at).total_seconds() // 60)
    local = valid_until.tz_convert(LOCAL_TZ)
    window = (f"⏱ Window: now until {local:%H:%M} (your time) · candle closed {age} min ago"
              if valid_until > now else "⏱ Window closed: skip or wait for the next setup")
    return f"{session}{news}\n{window}"


def gold_context(side: int) -> str:
    """What usually drives gold: US dollar and US yields (gold tends to move opposite both)."""
    try:
        lines = []
        for name, tk in (("US dollar index", "DX-Y.NYB"), ("US 10y yield", "^TNX")):
            d = yf.Ticker(tk).history(period="5d", interval="1d")["Close"].dropna()
            chg = d.iloc[-1] / d.iloc[-2] - 1
            helps = (chg < 0) == (side > 0)  # falling USD/yields help gold BUYs
            amount = f"{abs(d.iloc[-1] - d.iloc[-2]) * 100:.0f} bp" if "yield" in name else f"{abs(chg):.2%}"
            lines.append(f"{name} {'up' if chg > 0 else 'down'} {amount} today: "
                         f"{'tailwind ✅' if helps else 'headwind ⚠️'} for this {'BUY' if side > 0 else 'SELL'}")
        return "🥇 " + "\n🥇 ".join(lines)
    except Exception:
        return ""


# ---------- tracking ----------
def update_outcomes(state: dict, sym: str, d: pd.DataFrame, notify) -> None:
    for aid, a in state["alerts"].items():
        if a["sym"] != sym or a["result"] is not None:
            continue
        after = d[d.index > pd.Timestamp(a["bar"])]
        side, entry, sl, tp = a["side"], a["entry"], a["sl"], a["tp"]
        risk = abs(entry - sl)
        for ts, b in after.iterrows():
            hours = (ts - pd.Timestamp(a["bar"])).total_seconds() / 3600
            if (b["Low"] <= sl) if side > 0 else (b["High"] >= sl):
                a["result"], a["how"] = -1.0, "SL"
            elif (b["High"] >= tp) if side > 0 else (b["Low"] <= tp):
                a["result"], a["how"] = 2.0, "TP"
            elif hours >= MAX_HOURS:
                a["result"], a["how"] = side * (b["Close"] - entry) / risk, "24h"
            if a["result"] is not None:
                a["closed"] = ts.isoformat()
                if a.get("decision") == "TAKE":
                    icon = "✅" if a["result"] > 0 else "❌"
                    notify(f"{icon} {aid}: {a['how']} {a['result']:+.2f}R")
                break


def cost_r(a) -> float:
    """Spread + 0.5 pip slippage, as a fraction of the alert's stop distance (R)."""
    return (SPREAD[a["sym"]] + 0.5) * PIP.get(a["sym"], 0.0001) / abs(a["entry"] - a["sl"])


def finished(state: dict) -> pd.DataFrame:
    """Every finished alert, taken or not, with net R after costs, in closing order."""
    rows = [{**a, "net": a["result"] - cost_r(a), "closed": pd.Timestamp(a["closed"]) if "closed" in a
             else pd.Timestamp(a["bar"]) + timedelta(hours=MAX_HOURS)}  # older alerts: latest possible close
            for a in state["alerts"].values() if a["result"] is not None]
    return pd.DataFrame(rows).sort_values("closed", kind="stable") if rows else pd.DataFrame()


def paper_account(net: pd.Series, start: float = 1000.0) -> tuple[float, float]:
    """Balance and max drawdown if every alert risked 1% (exact sizing, ignores the 0.01-lot minimum)."""
    equity = pd.concat([pd.Series([start]), start * (1 + 0.01 * net).cumprod()])
    return float(equity.iloc[-1]), float((equity / equity.cummax() - 1).min())


def learning(state: dict) -> tuple[pd.Series, learn.Learner]:
    """Rating each finished alert had when it fired, and everything learned up to now."""
    df = finished(state)
    if df.empty:
        return pd.Series(dtype=float), learn.Learner()
    opened = pd.to_datetime(df["bar"], utc=True) + timedelta(hours=1)
    ratings, learner = learn.replay(list(zip(opened, df["closed"], df["code"], df["sym"], df["net"])))
    return pd.Series(ratings, index=df.index), learner


def scorecard(state: dict) -> str:
    df = finished(state)
    if df.empty:
        return "📊 Scorecard: no finished alerts yet."

    def line(g):
        w, l = g.loc[g["net"] > 0, "net"].sum(), -g.loc[g["net"] <= 0, "net"].sum()
        pf = f"{w / l:.2f}" if l else "∞"
        return f"{len(g)} alerts, win {100 * (g['net'] > 0).mean():.0f}%, {g['net'].sum():+.1f}R, PF {pf}"

    week = df[df["closed"] >= datetime.now(timezone.utc) - timedelta(days=7)]
    balance, drawdown = paper_account(df["net"])
    first = pd.to_datetime(df["bar"], utc=True).min()
    lines = ["📊 Scorecard (automatic paper trades, after spread)",
             f"Last 7 days: {line(week) if len(week) else 'nothing finished'}",
             f"Since {first:%d %b}: {line(df)}",
             f"💼 Paper account: $1,000 → ${balance:,.0f} at 1% risk (worst drop {100 * drawdown:.0f}%)"]
    if "decision" in df and (df["decision"] == "TAKE").any():
        lines.append(f"Your TAKEs: {line(df[df['decision'] == 'TAKE'])}")
    lines.append("\nAll-time by setup:")
    lines += [f"• {NAMES[code]}: {line(g)}" for code, g in df.groupby("code")]
    lines.append("\nAll-time by pair:")
    lines += [f"• {sym}: {line(g)}" for sym, g in df.groupby("sym")]
    if "trend" in df:
        lines.append("\nAll-time by trend:")
        lines += [f"• {label}: {line(df[df['trend'] == v])}" for v, label in
                  ((1, "With-trend"), (-1, "Counter-trend"), (0, "Mixed")) if (df["trend"] == v).any()]
    ratings, learner = learning(state)
    good = df[ratings > 0]
    lines.append("\n🧠 Learning (rates each alert from past results):")
    lines.append(f"• Only 👍 alerts: {line(good)}, $1,000 → ${paper_account(good['net'])[0]:,.0f}" if len(good)
                 else "• No alert has earned a 👍 yet")
    seen = sorted(((learner.rating(*k), k, learner.n[k]) for k in learner.n if isinstance(k, tuple) and learner.n[k] >= 5),
                  reverse=True)
    for title, picks in (("Doing best", seen[:2]), ("Biggest mistakes", seen[::-1][:2])):
        if len(seen) >= 4:
            lines.append(f"• {title}: " + "; ".join(f"{sym} {NAMES[code]} ({learner.total[(code, sym)]:+.1f}R in {n})"
                                                   for _, (code, sym), n in picks))
    lines.append("\n" + leads.summary(state))
    lines.append("\nUnder ~100 alerts per line is mostly luck. Demo practice, not advice.")
    return "\n".join(lines)


DAILY_HOUR = 18  # UTC = 21:00 in Nairobi


def daily_report(state: dict, now: datetime) -> tuple[str, list[dict]]:
    """Results of paper trades closed since the last report, and the records to mark as told."""
    first = "daily" not in state  # on the very first report, don't replay old history
    df = finished(state)
    alerts = [a for a in state["alerts"].values() if a["result"] is not None and not a.get("told")]
    watch = [t for t in state.get("leads", {}).values() if not t.get("told")]
    show = [a for a in alerts if not first or pd.Timestamp(a.get("closed", a["bar"])) >= now - timedelta(hours=24)]
    show_watch = [t for t in watch if not first or t["day"] >= (now - timedelta(days=1)).date().isoformat()]
    show.sort(key=lambda a: a.get("closed", a["bar"]))

    def row(sym, side, name, net):
        return f"{'✅' if net > 0 else '❌'} {sym} {'BUY' if side > 0 else 'SELL'} {name} {net:+.1f}R"

    nets = [a["result"] - cost_r(a) for a in show]
    lines = [f"📒 Paper trades, {now.astimezone(ZoneInfo(LOCAL_TZ)):%a %d %b}"]
    if show:
        won = sum(n > 0 for n in nets)
        after = paper_account(df["net"])[0]
        before = after / float(np.prod([1 + 0.01 * n for n in nets]))
        lines += [f"{len(show)} closed: {won} won, {len(show) - won} lost, {sum(nets):+.1f}R",
                  f"💼 Account: ${before:,.0f} → ${after:,.0f} (pretend money)", ""]
        lines += [row(a["sym"], a["side"], NAMES[a["code"]], n) for a, n in list(zip(show, nets))[-40:]]
        if len(show) > 40:
            lines.append(f"(latest 40 of {len(show)})")
    else:
        lines.append("No trades closed since the last report.")
    if show_watch:
        lines += ["", "👀 Watchlist:"] + [row(t["sym"], t["side"], t["lead"], t["net"]) for t in show_watch]
    running = sum(a["result"] is None for a in state["alerts"].values())
    lines += ["", f"{running} still running. 1R = the 1% risked on a trade. Totals: /score"]
    return "\n".join(lines), alerts + watch


# ---------- main ----------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--scorecard", action="store_true")
    args = ap.parse_args()
    load_env()
    state = json.loads(STATE.read_text()) if STATE.exists() else {"alerts": {}, "last_bar": None, "offset": 0}
    out = print if args.dry_run else send

    if args.scorecard:
        out(scorecard(state))
        return
    use_worker = bool(os.environ.get("WORKER_URL") and os.environ.get("SYNC_SECRET"))
    if not args.dry_run:
        try:
            sync(state) if use_worker else handle_buttons(state)
        except Exception as exc:
            print(f"sync/buttons failed: {exc}", file=sys.stderr)

    now = datetime.now(timezone.utc)
    bar = (now - timedelta(hours=1)).replace(minute=0, second=0, microsecond=0)
    trading = now.weekday() < 5 and 1 <= bar.hour < 22
    if args.dry_run or (trading and state.get("last_bar") != bar.isoformat()):
        learner = learning(state)[1]
        for sym, ticker in SYMBOLS.items():
            try:
                d = hourly(ticker)
            except Exception as exc:
                print(f"{sym}: data error {exc}", file=sys.stderr)
                continue
            if d.empty:
                continue
            update_outcomes(state, sym, d, out)
            last = d.index[-1]
            if not args.dry_run and last.isoformat() != bar.isoformat():
                continue  # this symbol's latest candle isn't the one that just closed
            for code, side, detail in setups_on_last(sym, d):
                aid = f"{sym}-{last:%m%d%H}-{code}-{'B' if side > 0 else 'S'}"
                key = f"{sym}-{last:%Y%m%d}-{code}-{side}"
                if key in state.setdefault("seen", []) and not args.dry_run:
                    continue
                c, atr, pip = d["Close"].iloc[-1], d["atr"].iloc[-1], PIP.get(sym, 0.0001)
                tnote, align = trend_note(d, side)
                sl, tp = c - side * atr, c + side * 2 * atr
                text = (f"{'🟢 BUY' if side > 0 else '🔴 SELL'} setup · {sym} H1 · {NAMES[code]}\n{detail}\n"
                        f"Ref entry {c:.5g} · SL {sl:.5g} ({atr / pip:.0f} pips) · TP {tp:.5g} (2R)\n"
                        f"{learn.label(learner.rating(code, sym))}\n{tnote}\n{timing_note(sym, last + timedelta(hours=1))}\n"
                        + (f"{gold_context(side)}\n🥇 Gold risk: 0.01 lot = ${atr:.0f} at this stop. Check /size before trading\n"
                           if sym == "XAUUSD" else "") +
                        f"ID {aid}\nYour call: TAKE or SKIP. Setup alert, not advice.")
                if args.dry_run:
                    print(text, "\n")
                    continue
                state["seen"].append(key)
                state["alerts"][aid] = {"sym": sym, "code": code, "side": side, "bar": last.isoformat(),
                                        "entry": c, "sl": sl, "tp": tp, "result": None, "trend": align}
                send(text, aid)
        if not args.dry_run:
            leads.update(state)
        state["last_bar"] = bar.isoformat()

    today = now.date().isoformat()
    if not args.dry_run and now.weekday() < 5 and now.hour >= DAILY_HOUR and state.get("daily") != today:
        text, told = daily_report(state, now)
        if send(text).get("ok"):  # if Telegram refuses it, try again on the next run
            state["daily"] = today
            for record in told:
                record["told"] = True

    if not args.dry_run:
        if use_worker:
            try:
                sync(state, push=True)
            except Exception as exc:
                print(f"sync push failed: {exc}", file=sys.stderr)
        state["seen"] = state.get("seen", [])[-2000:]
        STATE.write_text(json.dumps(state))


if __name__ == "__main__":
    main()
