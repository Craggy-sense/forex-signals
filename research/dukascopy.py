"""Download and load Dukascopy hourly BID candles (free, no account).

One file per symbol per month: datafeed/<SYM>/<YYYY>/<MM0>/BID_candles_hour_1.bi5
(month is zero-based). Each record is 24 bytes, big-endian:
  seconds from month start (uint32), open, close, low, high (uint32), volume (float32)
Prices are integers: divide by 1e5 (1e3 for JPY pairs and gold).
Times are UTC. Files are cached under data/dukascopy/ so each month downloads once.

  .venv/bin/python research/dukascopy.py 2019 2026   # download 2019-01 .. last full month
"""

from __future__ import annotations

import lzma
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "dukascopy"
SYMBOLS = ["EURUSD", "GBPUSD", "USDCAD", "AUDUSD", "NZDUSD", "USDJPY", "GBPJPY", "GBPAUD", "XAUUSD"]
DIVISOR = {"USDJPY": 1e3, "GBPJPY": 1e3, "XAUUSD": 1e3}
URL = "https://datafeed.dukascopy.com/datafeed/{sym}/{y}/{m0:02d}/BID_candles_hour_1.bi5"


def months(start_year: int, end_year: int) -> list[tuple[int, int]]:
    now = datetime.now(timezone.utc)
    out = []
    for y in range(start_year, end_year + 1):
        for m in range(1, 13):
            if (y, m) < (now.year, now.month):  # only completed months
                out.append((y, m))
    return out


def path(sym: str, y: int, m: int) -> Path:
    return CACHE / sym / f"{y}-{m:02d}.bi5"


def fetch(sym: str, y: int, m: int, tries: int = 6) -> str:
    p = path(sym, y, m)
    if p.exists() and p.stat().st_size > 0:
        return "cached"
    p.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(tries):
        try:
            r = requests.get(URL.format(sym=sym, y=y, m0=m - 1), timeout=60,
                             headers={"User-Agent": "Mozilla/5.0 (research script)"})
            if r.status_code == 200 and r.content:
                lzma.decompress(r.content)  # validate before saving
                p.write_bytes(r.content)
                return "ok"
            if r.status_code == 404:
                return "missing"
        except (requests.RequestException, lzma.LZMAError):
            pass
        time.sleep(5 * (attempt + 1))
    return "failed"


def download(start_year: int, end_year: int, workers: int = 6) -> None:
    jobs = [(s, y, m) for s in SYMBOLS for y, m in months(start_year, end_year)]
    done, counts = 0, {}
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(fetch, *j): j for j in jobs}
        for f in as_completed(futures):
            res = f.result()
            counts[res] = counts.get(res, 0) + 1
            done += 1
            if res == "failed":
                print("FAILED", futures[f], flush=True)
            if done % 50 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} {counts}", flush=True)


def load(sym: str) -> pd.DataFrame:
    """All cached months for a symbol as an hourly OHLC frame (UTC index), weekends removed."""
    frames = []
    div = DIVISOR.get(sym, 1e5)
    for p in sorted((CACHE / sym).glob("*.bi5")):
        y, m = map(int, p.stem.split("-"))
        raw = lzma.decompress(p.read_bytes())
        start = pd.Timestamp(year=y, month=m, day=1, tz="UTC")
        rows = [struct.unpack(">5If", raw[i:i + 24]) for i in range(0, len(raw) - 23, 24)]
        df = pd.DataFrame(rows, columns=["sec", "Open", "Close", "Low", "High", "Volume"])
        df.index = start + pd.to_timedelta(df.pop("sec"), unit="s")
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"No cached data for {sym}")
    df = pd.concat(frames).sort_index()
    df = df[~df.index.duplicated()]
    df[["Open", "High", "Low", "Close"]] /= div
    return df[df["Volume"] > 0][["Open", "High", "Low", "Close", "Volume"]]  # drop closed-market filler


if __name__ == "__main__":
    a, b = (int(x) for x in sys.argv[1:3]) if len(sys.argv) >= 3 else (2019, datetime.now().year)
    download(a, b)
