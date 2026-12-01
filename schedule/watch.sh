#!/bin/sh
# Every 15 minutes: big moves, upcoming events, central-bank news, headlines.
cd "$(dirname "$0")/.." || exit 1
.venv/bin/python watcher.py
