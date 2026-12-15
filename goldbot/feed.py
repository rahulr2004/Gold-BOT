"""Live 15-minute XAU/USD bars. Providers (DATA_PROVIDER in .env):
  mt5        - MetaTrader 5 terminal on this Windows PC (best: your broker's real prices)
  twelvedata - free API key (800 calls/day), works on any server
  yahoo      - no key needed; uses COMEX gold futures GC=F (a few $ above spot) as a fallback
  auto       - first one that works in the order above
Returned index = bar OPEN time in UTC (tz-naive), only fully CLOSED bars.

Speed: the first call downloads history once; later calls only fetch the newest
few candles and merge them into an in-memory cache (important on slow internet).
"""
from __future__ import annotations

import time
from datetime import datetime, timezone

import pandas as pd
import requests

from .config import DATA_PROVIDER, MT5_SYMBOL, PROC_DIR, TWELVEDATA_API_KEY

_last_ok: str | None = None
_cache: dict[str, pd.DataFrame] = {}
_full_at: dict[str, float] = {}
_mt5_symbol: str | None = None
FULL_REFRESH_S = 6 * 3600          # re-download full history every 6 h to heal any gaps
ARCHIVE_DIR = PROC_DIR / "live_archive"


def _closed(df: pd.DataFrame) -> pd.DataFrame:
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    return df[df.index + pd.Timedelta(minutes=15) <= now]


def normalize_15m(df: pd.DataFrame) -> pd.DataFrame:
    """Snap every row to its 15-minute slot and merge rows that fall in the same slot.

    Yahoo (and sometimes other feeds) return the still-forming candle stamped with the current time
    (e.g. 11:51:46). Without this, every 30-second poll became a separate 'candle' (fake candles that
    corrupted SMA/ATR and produced a bogus signal). Now those snapshots merge into the real 11:45 candle:
    open = first, high = max, low = min, close = last."""
    if df is None or df.empty:
        return df
    df = df.sort_index(kind="stable")
    slot = df.index.floor("15min")
    g = df.groupby(slot, sort=True)
    out = pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
                        "close": g["close"].last(),
                        "volume": g["volume"].sum() if "volume" in df else 0.0})
    out.index.name = df.index.name
    return out.dropna(subset=["open", "high", "low", "close"])


def _merge(name: str, new: pd.DataFrame, n: int) -> pd.DataFrame:
    old = _cache.get(name)
    new = normalize_15m(new)
    if old is not None:
        # a full, aligned candle from the feed replaces whatever was cached for that slot
        old = old[~old.index.isin(new.index)]
    df = new if old is None else pd.concat([old, new])
    df = normalize_15m(df).tail(max(n, 3000))
    _cache[name] = df
    return df


def _need_full(name: str) -> bool:
    return name not in _cache or time.time() - _full_at.get(name, 0) > FULL_REFRESH_S


# ------------------------------------------------------------------ MT5
def mt5_find_symbol(mt5) -> str:
    """Use MT5_SYMBOL if the broker has it, otherwise auto-detect the gold symbol (XAUUSD, XAUUSDm, GOLD, ...)."""
    global _mt5_symbol
    if _mt5_symbol:
        return _mt5_symbol
    if mt5.symbol_info(MT5_SYMBOL) is not None:
        _mt5_symbol = MT5_SYMBOL
    else:
        names = [s.name for s in (mt5.symbols_get() or [])]
        cands = [s for s in names if s.upper().startswith("XAUUSD")] or [s for s in names if "XAUUSD" in s.upper()] \
            or [s for s in names if s.upper().startswith("GOLD")]
        if not cands:
            raise RuntimeError(f"gold symbol not found in MT5 (tried {MT5_SYMBOL}); set MT5_SYMBOL in .env")
        _mt5_symbol = sorted(cands, key=len)[0]
    mt5.symbol_select(_mt5_symbol, True)
    return _mt5_symbol


def _mt5(n: int):
    import MetaTrader5 as mt5  # optional dependency (Windows only)

    if not mt5.initialize():
        raise RuntimeError("MT5 terminal not running / not logged in")
    sym = mt5_find_symbol(mt5)
    rates = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_M15, 0, n if _need_full("mt5") else 8)
    tick = mt5.symbol_info_tick(sym)
    if rates is None or len(rates) == 0 or tick is None:
        raise RuntimeError(f"no MT5 data for {sym}")
    df = pd.DataFrame(rates)
    srv = pd.to_datetime(df["time"], unit="s")
    # MT5 'time' is broker server time; estimate offset from the latest tick vs real UTC
    offset_h = round((pd.Timestamp(tick.time, unit="s") - pd.Timestamp.now(tz="UTC").tz_localize(None)).total_seconds() / 3600)
    df.index = srv - pd.Timedelta(hours=offset_h)
    df = df.rename(columns={"tick_volume": "volume"})[["open", "high", "low", "close", "volume"]].astype(float)
    if _need_full("mt5"):
        _full_at["mt5"] = time.time()
    return _merge("mt5", df, n), float(tick.bid), f"MT5 ({sym})"


# ------------------------------------------------------------------ TwelveData
def _twelvedata(n: int):
    if not TWELVEDATA_API_KEY:
        raise RuntimeError("no TwelveData key")
    full = _need_full("twelvedata")
    r = requests.get("https://api.twelvedata.com/time_series", timeout=30, params={
        "symbol": "XAU/USD", "interval": "15min", "outputsize": min(n, 5000) if full else 8, "timezone": "UTC",
        "apikey": TWELVEDATA_API_KEY, "order": "ASC"}).json()
    if r.get("status") != "ok":
        raise RuntimeError(r.get("message", "twelvedata error"))
    df = pd.DataFrame(r["values"])
    df.index = pd.to_datetime(df.pop("datetime"))
    df = df.astype(float)
    if "volume" not in df:
        df["volume"] = 0.0
    if full:
        _full_at["twelvedata"] = time.time()
    df = _merge("twelvedata", df[["open", "high", "low", "close", "volume"]], n)
    return df, float(df["close"].iloc[-1]), "TwelveData XAU/USD"


# ------------------------------------------------------------------ Yahoo
def _yahoo(n: int):
    from .yahoo import chart

    full = _need_full("yahoo")
    df = chart("GC=F", "15m", rng="30d" if full else "1d")
    if df.empty:
        raise RuntimeError("yahoo returned no data")
    df["volume"] = df["volume"].fillna(0)
    if full:
        _full_at["yahoo"] = time.time()
    df = _merge("yahoo", df, n)
    try:
        price = float(chart("GC=F", "1m", rng="1d")["close"].iloc[-1])
    except Exception:
        price = float(df["close"].iloc[-1])
    return df, price, "Yahoo GC=F (COMEX futures, approx. spot)"


PROVIDERS = {"mt5": _mt5, "twelvedata": _twelvedata, "yahoo": _yahoo}


def get_bars(n: int = 1500) -> tuple[pd.DataFrame, float, str]:
    """Returns (closed 15m bars, latest price, source name)."""
    global _last_ok
    order = [DATA_PROVIDER] if DATA_PROVIDER in PROVIDERS else ([_last_ok] if _last_ok else []) + ["mt5", "twelvedata", "yahoo"]
    errors = []
    for name in dict.fromkeys(order):
        try:
            df, price, src = PROVIDERS[name](n)
            _last_ok = name
            return _closed(df).tail(n), price, src
        except Exception as e:
            errors.append(f"{name}: {e}")
    raise RuntimeError("all data providers failed -> " + " | ".join(errors))


def archive(df: pd.DataFrame, source: str) -> None:
    """Keep every closed live bar (per provider) so the model can be retrained on recent data.
    Only spot sources (MT5 / TwelveData) are used for retraining; Yahoo futures are archived for reference."""
    if df is None or df.empty:
        return
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    key = "mt5" if source.startswith("MT5") else "twelvedata" if source.startswith("TwelveData") else "yahoo_futures"
    f = ARCHIVE_DIR / f"{key}_15m.parquet"
    cols = ["open", "high", "low", "close", "volume"]
    if f.exists():
        old = normalize_15m(pd.read_parquet(f))
        df = pd.concat([old, df[cols][~df.index.isin(old.index)]])
    normalize_15m(df[cols]).to_parquet(f)


def market_open(ts: datetime | None = None) -> bool:
    """Gold trades Sunday ~22:00 UTC -> Friday ~21:00 UTC with a daily break ~21:00-22:00 UTC."""
    t = ts or datetime.now(timezone.utc)
    wd, h = t.weekday(), t.hour
    if wd == 5:
        return False
    if wd == 6:
        return h >= 22
    if wd == 4 and h >= 21:
        return False
    return not (h == 21)
