"""All-day watcher: big price moves, upcoming high-impact events, central-bank
announcements and important forex headlines. Sends Telegram alerts for anything new.

Run every 15 minutes (see schedule/). Usage:
  .venv/bin/python watcher.py            # check everything, alert on new items
  .venv/bin/python watcher.py --digest   # send today's high-impact calendar
  .venv/bin/python watcher.py --dry-run  # print instead of sending
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

from signals import PAIRS
from telegram_alerts import load_env, send

HERE = Path(__file__).parent
STATE_FILE = HERE / "watcher_state.json"
CALENDAR_CACHE = HERE / "calendar_cache.json"

MOVE_THRESHOLD = 0.01          # alert when a pair moves 1% from the previous close
MOVE_STEP = 0.005              # alert again for each further 0.5%
EVENT_LEAD_MINUTES = 30        # remind this long before a high-impact event
CALENDAR_REFRESH_SECONDS = 3600
MAX_HEADLINES = 5
UA = {"User-Agent": "Mozilla/5.0 (Macintosh) ForexSignals/1.0"}

CURRENCIES = {"USD", "EUR", "GBP", "JPY", "AUD", "CAD", "CHF", "NZD"}
CALENDAR_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
CENTRAL_BANK_FEEDS = {
    "Federal Reserve": "https://www.federalreserve.gov/feeds/press_monetary.xml",
    "ECB": "https://www.ecb.europa.eu/rss/press.html",
}
HEADLINE_FEEDS = {
    # FXStreet blocks some cloud servers (e.g. GitHub Actions); Google News is the backup.
    "FXStreet": "https://www.fxstreet.com/rss/news",
    "Google News": (
        "https://news.google.com/rss/search?q=(forex+OR+%22US+dollar%22+OR+%22central+bank%22+OR+"
        "%22rate+decision%22+OR+ECB+OR+%22Federal+Reserve%22+OR+%22Bank+of+England%22+OR+"
        "%22Bank+of+Japan%22)+when:1d&hl=en-US&gl=US&ceid=US:en"
    ),
}
IMPORTANT = re.compile(
    r"rate decision|raises? (interest )?rates?|cuts? (interest )?rates?|rate (hike|cut)|hikes?|"
    r"holds? rates|intervention|intervene|emergency|surprise|shock|non-?farm|nfp|payrolls|"
    r"\bcpi\b|inflation|\bgdp\b|recession|unemployment|crisis|default|tariff|sanction|"
    r"resign|war\b|plunge|plummet|soar|surge|crash|slump|tumble",
    re.I,
)
RELEVANT = re.compile(
    r"\b(usd|eur|gbp|jpy|aud|cad|chf|nzd|dollar|euro|pound|sterling|yen|franc|loonie|kiwi|aussie|"
    r"fed|fomc|powell|ecb|lagarde|boe|bank of england|boj|bank of japan|rba|boc|snb|rbnz)\b",
    re.I,
)
NOISE = re.compile(r"price forecast|price analysis|technical|forecast:|elliott wave|chart of the", re.I)


# ---------- state ----------

def load_state() -> dict:
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text())
    return {"seen_news": [], "alerted_events": [], "moves": {}, "initialised": False}


def save_state(state: dict) -> None:
    state["seen_news"] = state["seen_news"][-500:]
    state["alerted_events"] = state["alerted_events"][-300:]
    STATE_FILE.write_text(json.dumps(state, indent=2))


# ---------- price moves ----------

def check_moves(state: dict) -> list[str]:
    tickers = list(PAIRS.values())
    df = yf.download(tickers, period="5d", interval="1d", progress=False, auto_adjust=False)
    close = df["Close"] if isinstance(df.columns, pd.MultiIndex) else df[["Close"]]
    today = datetime.now(timezone.utc).date().isoformat()
    moves = state["moves"].setdefault(today, {})
    for key in list(state["moves"]):
        if key != today:
            del state["moves"][key]

    alerts = []
    for name, ticker in PAIRS.items():
        series = close[ticker].dropna() if ticker in close else pd.Series(dtype=float)
        if len(series) < 2:
            continue
        prev, last = float(series.iloc[-2]), float(series.iloc[-1])
        change = last / prev - 1
        level = 0 if abs(change) < MOVE_THRESHOLD else int((abs(change) - MOVE_THRESHOLD) // MOVE_STEP) + 1
        if level > moves.get(name, 0):
            moves[name] = level
            arrow = "📈" if change > 0 else "📉"
            alerts.append(f"{arrow} {name} {change:+.2%} today (now {last:.5f}, prev close {prev:.5f})")
    return alerts


# ---------- economic calendar ----------

def calendar() -> list[dict]:
    """Weekly calendar, fetched at most once an hour (the feed asks clients not to poll hard)."""
    if CALENDAR_CACHE.exists() and time.time() - CALENDAR_CACHE.stat().st_mtime < CALENDAR_REFRESH_SECONDS:
        return json.loads(CALENDAR_CACHE.read_text())
    r = requests.get(CALENDAR_URL, headers=UA, timeout=20)
    r.raise_for_status()
    CALENDAR_CACHE.write_text(r.text)
    return r.json()


def high_impact(events: list[dict]) -> list[dict]:
    out = []
    for e in events:
        if e.get("impact") == "High" and e.get("country") in CURRENCIES:
            try:
                e = {**e, "when": datetime.fromisoformat(e["date"])}
            except (KeyError, ValueError):
                continue
            out.append(e)
    return sorted(out, key=lambda e: e["when"])


def describe(e: dict) -> str:
    local = e["when"].astimezone()
    extra = ", ".join(f"{k} {e[k]}" for k in ("forecast", "previous") if e.get(k))
    return f"{local:%a %H:%M} {e['country']} {e['title']}" + (f" ({extra})" if extra else "")


def check_events(state: dict) -> list[str]:
    now = datetime.now(timezone.utc)
    alerts = []
    for e in high_impact(calendar()):
        key = f"{e['country']}|{e['title']}|{e['date']}"
        minutes = (e["when"] - now).total_seconds() / 60
        if 0 <= minutes <= EVENT_LEAD_MINUTES and key not in state["alerted_events"]:
            state["alerted_events"].append(key)
            alerts.append(f"⏰ In {int(minutes)} min: {describe(e)}. Expect volatility in {e['country']} pairs.")
    return alerts


def digest() -> str:
    today = datetime.now().astimezone().date()
    events = [e for e in high_impact(calendar()) if e["when"].astimezone().date() == today]
    if not events:
        return "📅 No high-impact events today for the major currencies."
    return "📅 High-impact events today (your time):\n" + "\n".join(f"• {describe(e)}" for e in events)


# ---------- news ----------

def feed_items(url: str) -> list[dict]:
    r = requests.get(url, headers=UA, timeout=20)
    r.raise_for_status()
    root = ET.fromstring(r.content)
    items = []
    for it in root.iter("item"):
        title = (it.findtext("title") or "").strip()
        link = (it.findtext("link") or "").strip()
        guid = (it.findtext("guid") or link or title).strip()
        try:
            published = parsedate_to_datetime(it.findtext("pubDate") or "")
        except (TypeError, ValueError):
            published = None
        items.append({"id": guid, "title": title, "link": link, "published": published})
    return items


def check_news(state: dict) -> list[str]:
    seen = set(state["seen_news"])
    first_run = not state["initialised"]
    cutoff = datetime.now(timezone.utc) - timedelta(hours=6)
    alerts = []

    def items(source: str, url: str) -> list[dict]:
        try:
            return feed_items(url)
        except Exception as exc:  # one blocked or broken feed must not stop the rest
            print(f"{source} feed failed: {exc}", file=sys.stderr)
            return []

    for bank, url in CENTRAL_BANK_FEEDS.items():
        for item in items(bank, url):
            if item["id"] in seen:
                continue
            seen.add(item["id"])
            state["seen_news"].append(item["id"])
            recent = item["published"] is None or item["published"] >= cutoff
            if not first_run and recent:
                alerts.append(f"🏦 {bank}: {item['title']}\n{item['link']}")

    headlines, titles = [], set()
    for source, url in HEADLINE_FEEDS.items():
        for item in items(source, url):
            if item["id"] in seen:
                continue
            seen.add(item["id"])
            state["seen_news"].append(item["id"])
            t = item["title"]
            key = re.sub(r"\W+", " ", t.lower())[:60]  # same story from two feeds
            recent = item["published"] is None or item["published"] >= cutoff
            if (first_run or not recent or key in titles or NOISE.search(t)
                    or not (IMPORTANT.search(t) and RELEVANT.search(t))):
                continue
            titles.add(key)
            link = "" if "news.google.com" in item["link"] else f"\n{item['link']}"
            headlines.append(f"📰 {t}{link}")
    alerts.extend(headlines[:MAX_HEADLINES])

    state["initialised"] = True
    return alerts


# ---------- main ----------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--digest", action="store_true", help="send today's high-impact events")
    args = parser.parse_args()
    load_env()
    out = print if args.dry_run else send

    if args.digest:
        out(digest())
        return

    state = load_state()
    alerts = []
    for check in (check_moves, check_events, check_news):
        try:
            alerts += check(state)
        except Exception as exc:  # one source failing must not stop the others
            print(f"{check.__name__} failed: {exc}", file=sys.stderr)

    if alerts:
        out("🔔 Forex update\n\n" + "\n\n".join(alerts))
    print(f"{datetime.now():%Y-%m-%d %H:%M} {len(alerts)} alert(s)")
    if not args.dry_run:
        save_state(state)


if __name__ == "__main__":
    main()
