"""News + economic calendar + macro factor panel."""
from __future__ import annotations

import html
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone

import requests

import threading

_cache: dict = {}
_refreshing: set = set()
_lock = threading.Lock()
UA = {"User-Agent": "GoldForexTradingBot/1.0"}
BLOCKING = threading.local()   # prefetch() sets .ok=True to allow blocking fetches


def _refresh(key, fn):
    try:
        _cache[key] = (time.time(), fn())
    except Exception as e:
        print("news fetch failed", key, e)
    finally:
        _refreshing.discard(key)


def _cached(key: str, ttl: int, fn):
    """Never blocks the web server: stale values are served while a background thread refreshes.
    Only blocks when nothing is cached yet AND the caller allowed blocking (prefetch / worker threads)."""
    v = _cache.get(key)
    if v and time.time() - v[0] < ttl:
        return v[1]
    allow_block = getattr(BLOCKING, "ok", False) or threading.current_thread() is not threading.main_thread()
    if v is None and allow_block:
        _refresh(key, fn)
        v = _cache.get(key)
        return v[1] if v else []
    with _lock:
        if key not in _refreshing:
            _refreshing.add(key)
            threading.Thread(target=_refresh, args=(key, fn), daemon=True).start()
    return v[1] if v else []


def prefetch() -> None:
    """Called from a worker thread by the engine so caches are warm."""
    BLOCKING.ok = True
    calendar(), headlines(), factors()


# ---------------- economic calendar ----------------
def calendar() -> list[dict]:
    def f():
        r = requests.get("https://nfs.faireconomy.media/ff_calendar_thisweek.json", headers=UA, timeout=20).json()
        out = []
        for e in r:
            if e.get("country") != "USD" or e.get("impact") not in ("High", "Medium"):
                continue
            t = datetime.fromisoformat(e["date"]).astimezone(timezone.utc)
            out.append({"title": e.get("title"), "impact": e.get("impact"), "time_utc": t.strftime("%Y-%m-%d %H:%M"),
                        "ts": t.timestamp(), "forecast": e.get("forecast"), "previous": e.get("previous")})
        return sorted(out, key=lambda x: x["ts"])
    return _cached("calendar", 1800, f)


def upcoming_high_impact(within_min: int = 60, before_min: int = 30) -> list[dict]:
    now = time.time()
    return [e for e in calendar() if e["impact"] == "High" and -before_min * 60 <= e["ts"] - now <= within_min * 60]


def news_blackout_now() -> bool:
    """True from 30 min before to 30 min after a high-impact USD release."""
    now = time.time()
    return any(-30 * 60 <= e["ts"] - now <= 30 * 60 for e in calendar() if e["impact"] == "High")


# ---------------- headlines ----------------
FEEDS = [
    "https://news.google.com/rss/search?q=gold+price+OR+XAUUSD+when:1d&hl=en-US&gl=US&ceid=US:en",
    "https://www.fxstreet.com/rss/news",
]
BULL = ["rate cut", "dovish", "dollar falls", "dollar slips", "dollar weak", "weaker dollar", "safe haven", "safe-haven",
        "geopolitic", "war", "conflict", "tension", "inflation rises", "record high", "central bank buying", "yields fall",
        "soft jobs", "weak data", "recession", "gold rises", "gold climbs", "gold jumps", "gold rallies", "gold gains"]
BEAR = ["rate hike", "hawkish", "dollar rises", "dollar gains", "dollar strengthens", "stronger dollar", "yields rise",
        "yields climb", "strong jobs", "risk-on", "gold falls", "gold slips", "gold drops", "gold declines", "gold slides",
        "profit-taking", "ceasefire"]


def _tag(title: str) -> str:
    t = title.lower()
    b = sum(k in t for k in BULL)
    s = sum(k in t for k in BEAR)
    return "bullish" if b > s else "bearish" if s > b else "neutral"


def headlines(limit: int = 15) -> list[dict]:
    def f():
        items = []
        for url in FEEDS:
            try:
                root = ET.fromstring(requests.get(url, headers=UA, timeout=20).content)
            except Exception:
                continue
            for it in root.iter("item"):
                title = html.unescape((it.findtext("title") or "").strip())
                if "fxstreet" in url and not re.search(r"gold|xau|fed|dollar|usd|inflation|yield", title, re.I):
                    continue
                items.append({"title": title, "link": it.findtext("link"), "published": it.findtext("pubDate") or "",
                              "source": (it.findtext("source") or url.split("/")[2]), "sentiment": _tag(title)})
        seen, out = set(), []
        for i in items:
            k = i["title"][:60].lower()
            if k not in seen:
                seen.add(k)
                out.append(i)
        return out[:40]
    return _cached("headlines", 900, f)[:limit]


def sentiment_summary(items: list[dict] | None = None) -> dict:
    items = items if items is not None else headlines(25)
    b = sum(i["sentiment"] == "bullish" for i in items)
    s = sum(i["sentiment"] == "bearish" for i in items)
    score = 0 if not items else round((b - s) / max(len(items), 1) * 100)
    return {"bullish": b, "bearish": s, "neutral": len(items) - b - s, "score": score,
            "bias": "bullish" if score > 10 else "bearish" if score < -10 else "neutral"}


# ---------------- macro factors ----------------
def factors() -> dict:
    def f():
        from .yahoo import chart
        out = {}
        for name, tk in (("DXY (US Dollar Index)", "DX-Y.NYB"), ("US 10Y yield %", "^TNX"), ("Gold futures", "GC=F")):
            try:
                h = chart(tk, "1d", rng="10d")
            except Exception:
                continue
            c = h["close"].dropna()
            if len(c) >= 2:
                out[name] = {"last": round(float(c.iloc[-1]), 3), "change": round(float(c.iloc[-1] - c.iloc[-2]), 3),
                             "change_pct": round(float(c.iloc[-1] / c.iloc[-2] - 1) * 100, 2)}
        dx = out.get("DXY (US Dollar Index)")
        y = out.get("US 10Y yield %")
        notes = []
        if dx:
            notes.append(f"Dollar {'weaker' if dx['change'] < 0 else 'stronger'} ({dx['change_pct']:+.2f}%) -> "
                         f"{'supportive' if dx['change'] < 0 else 'negative'} for gold")
        if y:
            notes.append(f"US 10Y yield {'down' if y['change'] < 0 else 'up'} ({y['change']:+.3f}) -> "
                         f"{'supportive' if y['change'] < 0 else 'negative'} for gold")
        return {"values": out, "notes": notes}
    return _cached("factors", 3600, f) or {"values": {}, "notes": []}
