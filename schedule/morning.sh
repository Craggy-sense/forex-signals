#!/bin/sh
# Weekday morning: signal changes + today's high-impact events.
cd "$(dirname "$0")/.." || exit 1
.venv/bin/python telegram_alerts.py
.venv/bin/python watcher.py --digest
