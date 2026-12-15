"""Minimal direct client for Yahoo Finance's public chart API (no yfinance needed)."""
from __future__ import annotations

import time

import pandas as pd
import requests

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) GoldForexTradingBot/1.0"}


def chart(ticker: str, interval: str = "1d", rng: str | None = None, start: str | None = None) -> pd.DataFrame:
    """OHLCV with a UTC tz-naive index. interval e.g. 1d, 1h, 15m; rng e.g. 30d, 60d, 2y, max."""
    params = {"interval": interval, "includePrePost": "false", "events": "div,splits"}
    if start:
        params["period1"] = int(pd.Timestamp(start).timestamp())
        params["period2"] = int(time.time())
    else:
        params["range"] = rng or "1mo"
    last = None
    for host in ("query1", "query2"):
        try:
            r = requests.get(f"https://{host}.finance.yahoo.com/v8/finance/chart/{ticker}", params=params,
                             headers=HEADERS, timeout=30)
            j = r.json()["chart"]
            if j.get("error"):
                raise RuntimeError(j["error"])
            res = j["result"][0]
            if not res.get("timestamp") or not res.get("indicators", {}).get("quote"):
                raise RuntimeError("Yahoo returned no price data (market closed or temporary outage)")
            q = res["indicators"]["quote"][0]
            df = pd.DataFrame({"open": q["open"], "high": q["high"], "low": q["low"], "close": q["close"],
                               "volume": q.get("volume")}, index=pd.to_datetime(res["timestamp"], unit="s"))
            return df.dropna(subset=["close"]).astype(float)
        except Exception as e:
            last = e
    raise RuntimeError(f"yahoo {ticker}: {last}")
