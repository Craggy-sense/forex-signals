# 📈 Forex Signals: a setup-alert bot that tests itself honestly

A Telegram bot for forex and gold **day traders**. It watches 9 symbols on the hourly chart,
sends setup alerts with entry, stop loss, take profit and timing, lets you mark each one
**TAKE** or **SKIP**, tracks every alert to its outcome, and sends a weekly scorecard, so your
own results show what works.

It runs entirely on free services, with no server to maintain and nothing that needs your computer on.

> **Educational tool, not financial advice.** Built for demo-account practice. Forex and gold
> trading carry a high risk of loss.

---

## What it does

| Feature | Details |
|---|---|
| **Setup alerts** | Previous-day high/low break, LWMA 50/200 cross, RSI 70/30, round-number cross on EURUSD, GBPUSD, USDCAD, AUDUSD, NZDUSD, USDJPY, GBPJPY, GBPAUD and XAUUSD (H1) |
| **Trade plan per alert** | Reference entry, SL = 1× ATR(14), TP = 2R, session quality, a "valid until" entry window, and a warning if high-impact news is due |
| **Gold mode** | Spot XAU/USD prices, US dollar and 10-year yield context (tailwind or headwind), gold lot-risk warning |
| **TAKE / SKIP buttons** | Your decisions are recorded, and outcomes (SL, TP or 24h) are tracked automatically |
| **Weekly scorecard** | Win rate, total R and profit factor per setup, and for your TAKEs |
| **News & events** | 1%+ moves, 30-minute warnings before high-impact events, Fed/ECB announcements, filtered headlines |
| **Instant chat** | `/signals` `/open` `/score` `/levels EURUSD` `/size gold 15`, plus plain-English questions answered by an LLM (Groq) |
| **Dashboard** | Streamlit app with charts, backtests, risk calculator and session times |

## How it works

```
Telegram ──webhook──▶ Cloudflare Worker ── instant replies: commands, AI chat, TAKE/SKIP
                             ▲  │
                     /sync   │  ▼  decisions ⇄ summaries (KV storage)
                             │
cron-job.org ──every 5 min──▶ GitHub Actions ── setups.py (alerts + tracking)
                                             └─ watcher.py (news, events, big moves)
Data: Twelve Data (spot gold) · Yahoo Finance (forex) · ForexFactory calendar · Fed/ECB feeds · Google News
```

## Honest research: what didn't work

Before building the alert bot, I backtested common day-trading strategies on **8 years of
hourly data** (Dukascopy, 2019–2026, 9 symbols), with spreads and slippage included. Rules were
fixed in advance, designed on 2019–2023 and tested once on unseen 2024–2026 data. The gates were
≥100 trades, profit factor ≥1.3 and max drawdown ≤20% at 1% risk.

| Strategy | PF 2019–23 | PF 2024–26 (unseen) | Passed |
|---|---|---|---|
| London session breakout | 0.95 | 0.93 | ❌ |
| Trend pullback (H1 RSI) | 0.78 | 0.77 | ❌ |
| Asian range fade | 0.52 | 0.46 | ❌ |
| New York momentum | 0.87 | 0.78 | ❌ |
| Daily indicator vote (SMA/MACD/RSI) | n/a | n/a (lost on 6 of 8 pairs) | ❌ |

**None beat trading costs.** The London breakout showed a small edge *before* costs (PF 1.11)
that spreads wiped out. Gold-specific tests mostly broke even. That's why this project is a
**setup-alert and journaling tool**, not a "guaranteed signals" bot: the scorecard measures what
actually works for you. Scripts are in [`research/`](research/).

## Setup

**Requirements:** Python 3.12+, a Telegram bot (@BotFather), and free accounts on
[Groq](https://console.groq.com), [Twelve Data](https://twelvedata.com),
[Cloudflare](https://dash.cloudflare.com) and [cron-job.org](https://cron-job.org).

1. **Local**
   ```bash
   python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
   cp .env.example .env   # add TELEGRAM_BOT_TOKEN, then:
   .venv/bin/python telegram_alerts.py --find-chat
   ```
2. **GitHub secrets:** `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, `GROQ_API_KEY`,
   `TWELVEDATA_API_KEY`, `SYNC_SECRET`, plus a repo variable `WORKER_URL`.
3. **Cloudflare Worker** (`worker/`): `npx wrangler kv namespace create STATE`, put the id in
   `wrangler.toml`, `npx wrangler deploy`, add the same secrets with `wrangler secret put`,
   then `POST /setup` (with `Authorization: Bearer <SYNC_SECRET>`) to register the Telegram webhook.
4. **Scheduler:** GitHub's built-in cron can be unreliable for new repos, so cron-job.org calls
   `POST /repos/<you>/forex-signals/actions/workflows/alerts.yml/dispatches` with a fine-grained
   token (Actions: read and write) and body `{"ref":"main","inputs":{"job":"watcher"}}` every
   5 minutes (`morning` on weekdays at 07:00, `scorecard` weekly).

Dashboard: `.venv/bin/streamlit run app.py` · Tests: `.venv/bin/python -m pytest -q`

## Project layout

| Path | Purpose |
|---|---|
| `setups.py` | Setup detection, alerts, timing, gold context, outcome tracking, scorecard, Worker sync |
| `watcher.py` | News, calendar, central banks, big-move alerts |
| `chat.py` | Commands and LLM prompt (used locally; the Worker has the live copy) |
| `worker/` | Cloudflare Worker: Telegram webhook, commands, Groq chat, KV storage |
| `app.py`, `signals.py`, `backtest.py` | Streamlit dashboard and daily-signal backtests |
| `research/` | Dukascopy downloader and the strategy studies above |
| `.github/workflows/alerts.yml` | The scheduled job (watcher, morning summary, scorecard) |

## License & disclaimer

For education and demo practice. No warranty. Nothing here is investment advice. Past
performance, and backtests especially, do not predict future results.
