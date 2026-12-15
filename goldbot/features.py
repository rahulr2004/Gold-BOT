"""Market context + machine-learning features. Every value at bar t only uses
information available when bar t CLOSES (no look-ahead)."""
from __future__ import annotations

from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from . import indicators as ind
from .config import SESSION_LNY

NY = ZoneInfo("America/New_York")
BAR = pd.Timedelta(minutes=15)


def _htf_trend(df: pd.DataFrame, rule: str, prefix: str) -> pd.DataFrame:
    """Higher-timeframe trend, aligned so a 15m bar only sees HTF bars that already closed."""
    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    h = df[["open", "high", "low", "close"]].resample(rule, label="left", closed="left").agg(agg).dropna()
    s20, s50 = ind.sma(h["close"], 20), ind.sma(h["close"], 50)
    out = pd.DataFrame(index=h.index)
    trend = np.where((h["close"] > s50) & (s20 > s50), 1, np.where((h["close"] < s50) & (s20 < s50), -1, 0))
    out[f"{prefix}_trend"] = trend
    out[f"{prefix}_rsi"] = ind.rsi(h["close"])
    out[f"{prefix}_dist50"] = (h["close"] - s50) / ind.atr(h)
    out.index = out.index + pd.Timedelta(rule)          # value becomes known when HTF bar closes
    close_times = df.index + BAR
    aligned = out.reindex(out.index.union(close_times)).ffill().reindex(close_times)
    aligned.index = df.index
    return aligned


def news_blackout_mask(index: pd.DatetimeIndex) -> np.ndarray:
    """Approximate high-impact US news windows for backtesting (live uses the real calendar):
    * every weekday 08:30 ET (CPI, PPI, retail sales, claims...): -15m .. +30m
    * Wednesday 14:00 ET (FOMC decisions/minutes):            -15m .. +45m
    * first Friday 08:30 ET (NFP):                              -30m .. +60m
    Applied to the ENTRY time (= signal bar close)."""
    entry = (index + BAR).tz_localize("UTC").tz_convert(NY)
    mins = entry.hour * 60 + entry.minute
    wd = entry.weekday
    m = (wd < 5) & (mins >= 8 * 60 + 15) & (mins <= 9 * 60)
    m |= (wd == 2) & (mins >= 13 * 60 + 45) & (mins <= 14 * 60 + 45)
    m |= (wd == 4) & (entry.day <= 7) & (mins >= 8 * 60) & (mins <= 9 * 60 + 30)
    return np.asarray(m)


def add_context(df15: pd.DataFrame) -> pd.DataFrame:
    # defensive: never let duplicate or unsorted timestamps from any data source crash the engine
    df15 = df15[~df15.index.duplicated(keep="last")].sort_index()
    df = ind.add_all(df15)
    idx = df.index
    df["hour"] = idx.hour
    df["dow"] = idx.dayofweek
    df["in_lny"] = ((idx.hour >= SESSION_LNY[0]) & (idx.hour < SESSION_LNY[1])).astype(int)
    df["session"] = np.select([idx.hour < 7, idx.hour < 12, idx.hour < 17], [0, 1, 2], 3)  # asia/london/overlap/late
    # trading day starts 22:00 UTC
    tday = (idx + pd.Timedelta(hours=2)).floor("D")
    df["tday"] = tday
    daily = df.groupby("tday").agg(dh=("high", "max"), dl=("low", "min"), dc=("close", "last"))
    prev = daily.shift(1)
    df["pdh"] = prev["dh"].reindex(tday).to_numpy()
    df["pdl"] = prev["dl"].reindex(tday).to_numpy()
    df["pdc"] = prev["dc"].reindex(tday).to_numpy()
    # Asian range (00:00-07:00 UTC) of the same UTC date, usable from 07:00
    date = idx.floor("D")
    asia = df[idx.hour < 7].groupby(date[idx.hour < 7]).agg(ah=("high", "max"), al=("low", "min"))
    df["asia_high"] = asia["ah"].reindex(date).to_numpy()
    df["asia_low"] = asia["al"].reindex(date).to_numpy()
    df.loc[idx.hour < 7, ["asia_high", "asia_low"]] = np.nan
    # London open = open of the first candle at/after 07:00 UTC each day (one value per day, so no duplicates)
    after7 = df[idx.hour >= 7]
    lo = after7["open"].groupby(after7.index.floor("D")).first()
    df["london_open"] = lo.reindex(date).to_numpy()
    df.loc[idx.hour < 7, "london_open"] = np.nan
    for rule, p in (("1h", "h1"), ("4h", "h4")):
        df = df.join(_htf_trend(df15, rule, p))
    df["news_block"] = news_blackout_mask(idx)
    df["roll20_high"] = df["high"].rolling(20).max().shift(1)
    df["roll20_low"] = df["low"].rolling(20).min().shift(1)
    return df


FEATURES = [
    "ret1", "ret4", "ret16", "d_sma20", "d_sma50", "d_sma200", "slope20", "slope50",
    "rsi", "adx", "atr_pct", "bb_width_pct", "macd_hist_n", "body", "upper_wick", "lower_wick",
    "range_atr", "hour", "dow", "session", "h1_trend", "h4_trend", "h1_rsi", "h4_rsi", "h1_dist50", "h4_dist50",
    "d_pdh", "d_pdl", "asia_range_atr", "dxy_ret1d", "us10y_chg1d",
    "side", "strategy_id", "sl_atr",
]


def add_ml_features(df: pd.DataFrame, macro: pd.DataFrame | None = None) -> pd.DataFrame:
    a = df["atr"]
    c = df["close"]
    df["ret1"] = c.pct_change()
    df["ret4"] = c.pct_change(4)
    df["ret16"] = c.pct_change(16)
    for n in (20, 50, 200):
        df[f"d_sma{n}"] = (c - df[f"sma{n}"]) / a
    df["slope20"] = df["sma20"].diff(4) / a
    df["slope50"] = df["sma50"].diff(4) / a
    df["macd_hist_n"] = df["macd_hist"] / a
    rng = (df["high"] - df["low"]).replace(0, np.nan)
    df["body"] = (c - df["open"]) / rng
    df["upper_wick"] = (df["high"] - df[["open", "close"]].max(axis=1)) / rng
    df["lower_wick"] = (df[["open", "close"]].min(axis=1) - df["low"]) / rng
    df["range_atr"] = rng / a
    df["d_pdh"] = (c - df["pdh"]) / a
    df["d_pdl"] = (c - df["pdl"]) / a
    df["asia_range_atr"] = (df["asia_high"] - df["asia_low"]) / a
    if macro is not None and not macro.empty:
        # macro is daily; use PREVIOUS day's value (known before today's session)
        m = macro.copy()
        m.index = pd.to_datetime(m.index).tz_localize(None).normalize() + pd.Timedelta(days=1)
        m = m.reindex(pd.date_range(m.index.min(), df.index.max().normalize() + pd.Timedelta(days=1))).ffill()
        day = df.index.normalize()
        df["dxy_ret1d"] = m["dxy_ret1d"].reindex(day).to_numpy() if "dxy_ret1d" in m else np.nan
        df["us10y_chg1d"] = m["us10y_chg1d"].reindex(day).to_numpy() if "us10y_chg1d" in m else np.nan
    else:
        df["dxy_ret1d"] = np.nan
        df["us10y_chg1d"] = np.nan
    return df
