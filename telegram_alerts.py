"""Send a Telegram message when a pair's signal changes.

Setup (once):
  1. In Telegram, message @BotFather, send /newbot, and copy the bot token.
  2. Send any message to your new bot, then open
     https://api.telegram.org/bot<TOKEN>/getUpdates and copy "chat":{"id": ...}.
  3. Copy .env.example to .env and fill in TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID.

Run:
  .venv/bin/python telegram_alerts.py            # send alerts for changed signals
  .venv/bin/python telegram_alerts.py --dry-run  # print instead of sending
  .venv/bin/python telegram_alerts.py --test     # send one test message
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import requests

from signals import PAIRS, analyse, latest_signal

HERE = Path(__file__).parent
STATE_FILE = HERE / "last_signals.json"
EMOJI = {"BUY": "🟢", "SELL": "🔴", "WAIT": "⚪"}


def load_env(path: Path = HERE / ".env") -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def find_chat() -> None:
    """Read the bot's recent messages and save the sender's chat id to .env."""
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not token:
        sys.exit("Put TELEGRAM_BOT_TOKEN in .env first.")
    r = requests.get(f"https://api.telegram.org/bot{token}/getUpdates", timeout=20)
    if not r.ok:
        sys.exit(f"Telegram error {r.status_code}: check the token. {r.text[:200]}")
    chats = {}
    for update in r.json().get("result", []):
        msg = update.get("message") or update.get("channel_post") or {}
        chat = msg.get("chat")
        if chat:
            chats[chat["id"]] = chat.get("first_name") or chat.get("title") or chat.get("username") or "?"
    if not chats:
        sys.exit("No messages found. Open your bot in Telegram, press Start or send 'hi', then run this again.")
    if len(chats) > 1:
        print("Several chats found; using the most recent. All:", chats)
    chat_id, name = list(chats.items())[-1]

    env = HERE / ".env"
    lines = [l for l in env.read_text().splitlines() if not l.startswith("TELEGRAM_CHAT_ID")]
    lines.append(f"TELEGRAM_CHAT_ID={chat_id}")
    env.write_text("\n".join(lines) + "\n")
    os.environ["TELEGRAM_CHAT_ID"] = str(chat_id)
    print(f"Saved chat id for '{name}' to .env.")


def send(text: str) -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        sys.exit("Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in .env (see .env.example).")
    for attempt in range(4):  # retry brief network errors (connection resets, timeouts)
        try:
            r = requests.post(
                f"https://api.telegram.org/bot{token}/sendMessage",
                json={"chat_id": chat_id, "text": text},
                timeout=20,
            )
            break
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(3 * (attempt + 1))
    if not r.ok:
        sys.exit(f"Telegram error {r.status_code}: {r.text}")


def format_change(name: str, old: str | None, s: dict) -> str:
    vote = {1: "▲", -1: "▼", 0: "–"}
    was = f" (was {old})" if old else ""
    return (
        f"{EMOJI[s['signal']]} {name}: {s['signal']}{was}\n"
        f"Close {s['close']:.5f} on {s['date']} · score {s['score']:+d}\n"
        f"Trend {vote[s['trend']]}  MACD {vote[s['macd']]}  RSI {s['rsi']:.1f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="print alerts instead of sending")
    parser.add_argument("--test", action="store_true", help="send a single test message")
    parser.add_argument("--find-chat", action="store_true", help="detect your chat id and save it to .env")
    args = parser.parse_args()
    load_env()

    if args.find_chat:
        find_chat()
        return

    if args.test:
        send("✅ Forex Signals bot is connected.")
        print("Test message sent.")
        return

    previous = json.loads(STATE_FILE.read_text()) if STATE_FILE.exists() else {}
    current, messages = {}, []
    for name, ticker in PAIRS.items():
        try:
            s = latest_signal(analyse(ticker))
        except Exception as exc:
            print(f"Skipping {name}: {exc}", file=sys.stderr)
            if name in previous:
                current[name] = previous[name]
            continue
        current[name] = s["signal"]
        if previous.get(name) != s["signal"]:
            messages.append(format_change(name, previous.get(name), s))

    if messages:
        text = "📈 Forex signal changes\n\n" + "\n\n".join(messages) + "\n\nEducational signals, not financial advice."
        if args.dry_run:
            print(text)
        else:
            send(text)
            print(f"Sent {len(messages)} change(s).")
    else:
        print("No signal changes.")

    if not args.dry_run:
        STATE_FILE.write_text(json.dumps(current, indent=2))


if __name__ == "__main__":
    main()
