# Forex Signals

Educational BUY / SELL / WAIT signals for 8 major forex pairs, from daily Yahoo Finance data,
with a backtest so you can see how the rules would have performed. **Not financial advice.**

## How signals work
Three indicators vote each day:

| Indicator | +1 (bullish) | −1 (bearish) |
|---|---|---|
| Trend | 50-day average above 200-day | 50-day below 200-day |
| MACD | MACD line above its signal line | below |
| RSI (14) | below 30 (oversold) | above 70 (overbought) |

Score = sum of votes. **BUY** at +2 or more, **SELL** at −2 or less, otherwise **WAIT**.
Change the rules in `signals.py`.

## Run the dashboard
```bash
.venv/bin/streamlit run app.py
```
Opens at http://localhost:8501.

## Telegram alerts
1. In Telegram, message **@BotFather**, send `/newbot`, copy the token.
2. `cp .env.example .env` and paste the token after `TELEGRAM_BOT_TOKEN=`.
3. Send your bot any message, then run `.venv/bin/python telegram_alerts.py --find-chat` to save your chat id.
4. `.venv/bin/python telegram_alerts.py --test` sends a test message.
5. `.venv/bin/python telegram_alerts.py` sends alerts for signals that changed since the last run.

## Tests
```bash
.venv/bin/python -m pytest -q
```

## Files
- `signals.py`: data download, indicators, votes
- `backtest.py`: next-day execution, trading costs, stats
- `app.py`: Streamlit dashboard
- `telegram_alerts.py`: change alerts

## Automatic alerts (GitHub Actions, runs with your Mac off)
`.github/workflows/alerts.yml` runs in the cloud:
- every 15 minutes: `watcher.py` (1%+ moves, events within 30 minutes, Fed/ECB announcements, key headlines)
- weekdays 04:00 UTC (07:00 Nairobi): signal changes + today's high-impact events

Telegram details live in the repo's encrypted secrets (`gh secret set -f .env`).
Run by hand: `gh workflow run alerts.yml -f job=watcher` (or `job=morning`).
Scheduled runs can start a few minutes late. GitHub pauses schedules in repos with no
activity for 60 days; re-enable under the repo's Actions tab if alerts stop.

## Alternative: run on the Mac (launchd)
Not installed by default (the cloud workflow replaces it). Copy the plists from `schedule/` to `~/Library/LaunchAgents` to use them.

Two background jobs run while the Mac is awake:
- `com.forexsignals.morning`: weekdays 07:00, sends signal changes and today's high-impact events.
- `com.forexsignals.watcher`: every 15 minutes, alerts on 1%+ moves, events starting within 30 minutes,
  new Fed/ECB announcements and important FXStreet headlines (`watcher.py`).

Logs are in `logs/`. Stop or start them:
```bash
launchctl bootout gui/$(id -u)/com.forexsignals.watcher
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.forexsignals.watcher.plist
```
Remove completely: boot both out, then delete their plists from `~/Library/LaunchAgents`.
Keep this folder outside Documents/Desktop: macOS blocks background jobs from reading those.
