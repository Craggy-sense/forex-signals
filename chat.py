"""Telegram commands and Groq-powered chat for the setup-alert bot.

Commands: /help /signals /open /score /levels SYMBOL. Anything else goes to Groq
(GROQ_API_KEY secret; optional GROQ_MODEL). Only the configured chat is answered.
"""
from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

GROQ_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODEL = "llama-3.3-70b-versatile"
HELP = ("Commands:\n/signals – today's setup alerts\n/open – alerts still being tracked\n"
        "/score – results of the last 7 days\n/levels EURUSD – key levels for a pair\n"
        "Or just ask a question in plain words.")
SYSTEM = (
    "You are the assistant inside a forex setup-alert Telegram bot used for DEMO-account practice "
    "by a day trader in Kenya. The bot watches 9 symbols (EURUSD GBPUSD USDCAD AUDUSD NZDUSD USDJPY "
    "GBPJPY GBPAUD XAUUSD) on H1 for 4 setups: previous-day high/low break, LWMA 50/200 cross, RSI "
    "70/30 extremes, round-number cross. Each alert gives a reference entry (candle close), SL = 1x ATR(14) "
    "and TP = 2R, and is tracked to SL, TP or 24h. Backtests of simple strategies (London breakout, "
    "pullbacks, range fades, NY momentum, MA votes) all FAILED to beat costs, so never claim any setup "
    "is profitable or guaranteed. Explain, teach and help the user think; use the bot data below when "
    "relevant; say when you don't know. Encourage 1% risk per trade and always using a stop loss. "
    "You are not a licensed advisor: don't tell the user what to do with real money. Keep answers "
    "short (under 150 words), plain English, suitable for Telegram."
)


def _alerts(state: dict) -> pd.DataFrame:
    df = pd.DataFrame.from_dict(state.get("alerts", {}), orient="index")
    if df.empty:
        return df
    df["bar"] = pd.to_datetime(df["bar"], utc=True)
    return df.sort_values("bar")


def _fmt(aid: str, a) -> str:
    side = "BUY" if a["side"] > 0 else "SELL"
    res = "open" if pd.isna(a["result"]) else f"{a['how']} {a['result']:+.2f}R"
    dec = a.get("decision") if isinstance(a.get("decision"), str) else "–"
    return f"{aid}: {side} {a['entry']:.5g} SL {a['sl']:.5g} TP {a['tp']:.5g} · {res} · {dec}"


def cmd_signals(state):
    df = _alerts(state)
    today = df[df["bar"].dt.date == datetime.now(timezone.utc).date()] if len(df) else df
    return "No setup alerts yet today." if today.empty else "Today's alerts:\n" + "\n".join(
        _fmt(i, a) for i, a in today.tail(15).iterrows())


def cmd_open(state):
    df = _alerts(state)
    op = df[df["result"].isna()] if len(df) else df
    return "Nothing open." if op.empty else "Being tracked:\n" + "\n".join(_fmt(i, a) for i, a in op.iterrows())


def cmd_levels(sym: str):
    from setups import PIP, ROUND_STEP, SYMBOLS, hourly
    sym = sym.upper().replace("/", "")
    if sym not in SYMBOLS:
        return f"Unknown symbol. Try one of: {' '.join(SYMBOLS)}"
    d = hourly(SYMBOLS[sym])
    c = d.iloc[-1]
    prev = d[d.index.date < d.index[-1].date()]
    yday = prev[prev.index.date == prev.index[-1].date()]
    step = ROUND_STEP.get(sym, 0.01)
    lo = (c["Close"] // step) * step
    return (f"{sym} (H1, {d.index[-1]:%d %b %H:%M} GMT)\nLast close {c['Close']:.5g}\n"
            f"Yesterday high {yday['High'].max():.5g} · low {yday['Low'].min():.5g}\n"
            f"Round levels {lo:.5g} / {lo + step:.5g}\nATR(14) {c['atr'] / PIP.get(sym, 0.0001):.0f} pips · "
            f"RSI {c['rsi']:.0f} · LWMA50 {'above' if c['fast'] > c['slow'] else 'below'} LWMA200")


def ask_groq(question: str, state: dict, history: list) -> str:
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        return "AI chat isn't set up yet (missing GROQ_API_KEY). Commands still work: /help"
    from setups import scorecard
    context = f"Bot data now ({datetime.now(timezone.utc):%d %b %H:%M} GMT):\n{cmd_signals(state)}\n{cmd_open(state)}\n{scorecard(state)}"
    messages = [{"role": "system", "content": SYSTEM + "\n\n" + context}, *history[-6:],
                {"role": "user", "content": question}]
    headers = {"Authorization": f"Bearer {key}"}
    model = os.environ.get("GROQ_MODEL") or DEFAULT_MODEL
    tried = []
    for attempt in range(3):
        tried.append(model)
        r = requests.post(f"{GROQ_URL}/chat/completions", headers=headers, timeout=60,
                          json={"model": model, "messages": messages, "max_tokens": 400, "temperature": 0.3})
        if r.ok:
            return r.json()["choices"][0]["message"]["content"].strip()
        print(f"Groq {r.status_code} with model {model}: {r.text[:300]}", file=sys.stderr)
        if r.status_code in (400, 404):  # retired or unsuitable model: pick a chat model that exists
            models = requests.get(f"{GROQ_URL}/models", headers=headers, timeout=20).json().get("data", [])
            ids = [m["id"] for m in models if m.get("active", True)]
            skip = ("guard", "whisper", "tts", "playai", "prompt", "distil", "orpheus", "compound")
            prefer = [i for i in ids if not any(k in i.lower() for k in skip) and i not in tried]
            prefer.sort(key=lambda i: (("gpt-oss-120b" not in i), ("70b" not in i and "versatile" not in i), i))
            if prefer:
                model = prefer[0]
                continue
        return f"AI chat error ({r.status_code}). Try again later."
    return "AI chat unavailable right now."


def reply(text: str, state: dict) -> str:
    from setups import scorecard
    t = text.strip()
    cmd = t.split()[0].lower().split("@")[0] if t.startswith("/") else ""
    if cmd in ("/start", "/help"):
        return HELP
    if cmd == "/signals":
        return cmd_signals(state)
    if cmd == "/open":
        return cmd_open(state)
    if cmd == "/score":
        return scorecard(state)
    if cmd == "/levels":
        parts = t.split()
        return cmd_levels(parts[1]) if len(parts) > 1 else "Usage: /levels EURUSD"
    history = state.setdefault("chat", [])
    answer = ask_groq(t, state, history)
    history += [{"role": "user", "content": t}, {"role": "assistant", "content": answer}]
    state["chat"] = history[-10:]
    return answer
