"""Historical data loading, cleaning and resampling.

Source: HistData.com XAU/USD 1-minute bars (MetaTrader format), mirrored on
Hugging Face (dataset `fokan/xauusd-2009-2026`). HistData timestamps are
Eastern Standard Time WITHOUT daylight saving (fixed UTC-5); we convert to UTC.
Prices are BID quotes.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import PROC_DIR, RAW_DIR

M1_PARQUET = PROC_DIR / "xauusd_m1.parquet"
M15_PARQUET = PROC_DIR / "xauusd_m15.parquet"
QUALITY_JSON = PROC_DIR / "data_quality.json"


def _read_histdata_file(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, header=None, names=["d", "t", "open", "high", "low", "close", "volume"],
                     dtype={"d": str, "t": str})
    ts = pd.to_datetime(df["d"] + " " + df["t"], format="%Y.%m.%d %H:%M")
    df.index = ts + pd.Timedelta(hours=5)          # EST (fixed) -> UTC
    df.index.name = "time"
    return df[["open", "high", "low", "close", "volume"]].astype("float64")


def clean_ohlc(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    q = {"rows_in": int(len(df))}
    df = df.sort_index()
    dup = df.index.duplicated(keep="last")
    q["duplicates_removed"] = int(dup.sum())
    df = df[~dup]
    na = df[["open", "high", "low", "close"]].isna().any(axis=1)
    q["nan_rows_removed"] = int(na.sum())
    df = df[~na]
    bad = (df["high"] < df["low"]) | (df["high"] < df[["open", "close"]].max(axis=1)) | \
          (df["low"] > df[["open", "close"]].min(axis=1)) | (df[["open", "high", "low", "close"]] <= 0).any(axis=1)
    q["invalid_ohlc_removed"] = int(bad.sum())
    df = df[~bad]
    # Spike filter: a 1-minute bar with a range > 25x the rolling median range is a bad tick
    rng = df["high"] - df["low"]
    med = rng.rolling(500, min_periods=50).median()
    spike = rng > (25 * med.clip(lower=0.05))
    q["spikes_removed"] = int(spike.sum())
    df = df[~spike]
    q["rows_out"] = int(len(df))
    return df, q


def resample(m1: pd.DataFrame, rule: str = "15min") -> pd.DataFrame:
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    out = m1.resample(rule, label="left", closed="left").agg(agg).dropna(subset=["open"])
    out["n_m1"] = m1["close"].resample(rule, label="left", closed="left").count()
    return out


def _detect_and_convert_tz(df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Find the data's timezone from when the weekly session opens and convert to UTC.
    Gold opens Sunday ~22:00/23:00 UTC = Sunday 17:00/18:00 New York = Monday 00:00/01:00 at
    'NY+7' broker servers (most MT4/MT5 brokers)."""
    t = df.index.to_series()
    week_open = t[t.diff() > pd.Timedelta(hours=30)]
    key = (week_open.dt.dayofweek.astype(str) + "@" + week_open.dt.hour.astype(str)).value_counts()
    top = key.index[0] if len(key) else "6@22"
    day, hour = (int(x) for x in top.split("@"))
    if day == 0 and hour in (0, 1):            # broker server time = New York + 7h (DST aware)
        local = (df.index - pd.Timedelta(hours=7)).tz_localize("America/New_York", ambiguous="NaT",
                                                                 nonexistent="shift_forward")
        df = df[~local.isna()]
        df.index = local[~local.isna()].tz_convert("UTC").tz_localize(None)
        return df, "server time NY+7 (converted to UTC)"
    if day == 6 and hour in (17, 18):          # New York / EST
        if (key.index.str.endswith("@17")).any() and (key.index.str.endswith("@18")).any():
            local = df.index.tz_localize("America/New_York", ambiguous="NaT", nonexistent="shift_forward")
            df = df[~local.isna()]
            df.index = local[~local.isna()].tz_convert("UTC").tz_localize(None)
            return df, "New York time (converted to UTC)"
        df.index = df.index + pd.Timedelta(hours=5)
        return df, "EST fixed UTC-5 (converted to UTC)"
    return df, f"assumed UTC (weekly open {top})"


def _read_jsonl_15m(path: str) -> pd.DataFrame:
    df = pd.read_json(path, lines=True)
    df.columns = [c.lower() for c in df.columns]
    df.index = pd.to_datetime(df["date"], format="%Y.%m.%d %H:%M")
    df.index.name = "time"
    return df[["open", "high", "low", "close", "volume"]].astype("float64")


def build_processed(raw_glob: str | None = None) -> dict:
    """Prefer 1-minute HistData (most accurate exits); fall back to the 15-minute dataset."""
    files = sorted(glob.glob(raw_glob or str(RAW_DIR / "histdata_m1" / "DAT_MT_XAUUSD_M1_*.csv")))
    files = [f for f in files if Path(f).stat().st_size > 300_000]
    f15 = RAW_DIR / "hf15m" / "XAU_15m_data.jsonl"
    if f15.exists() and files:
        # 15m dataset as the base; months where it has holes are replaced by HistData 1-minute -> 15m
        raw = _read_jsonl_15m(str(f15))
        raw, tzinfo = _detect_and_convert_tz(raw)
        raw = raw[raw.index >= "2010-01-01"]
        hd, qh = clean_ohlc(pd.concat([_read_histdata_file(f) for f in files]))
        hd15 = resample(hd, "15min")
        hd15 = hd15[hd15["n_m1"] >= 5].drop(columns="n_m1")
        cnt = raw.groupby(raw.index.to_period("M")).size()
        complete = set(cnt[cnt >= 1500].index)
        hd_months = set(hd15.index.to_period("M"))
        replace = hd_months - complete
        base = raw[~raw.index.to_period("M").isin(list(replace))]
        add = hd15[hd15.index.to_period("M").isin(list(replace))]
        m15, q = clean_ohlc(pd.concat([base, add]))
        q["source"] = (f"Hugging Face ZombitX64 XAU 15m ({tzinfo}) + HistData 1-minute resampled to 15m for "
                       f"{len(replace)} months ({min(replace)} -> {max(replace)})")
        q["histdata_months"] = sorted(str(m) for m in replace)
        m15["n_m1"] = 15
        m1 = m15
        files = [f15.name] + [Path(f).name for f in files]
    elif files and all(Path(f).stat().st_size > 1_000_000 for f in files):
        m1 = pd.concat([_read_histdata_file(f) for f in files])
        m1, q = clean_ohlc(m1)
        q["source"] = "HistData 1-minute (EST fixed -> UTC)"
        m15 = resample(m1, "15min")
        thin = m15["n_m1"] < 5
        q["m15_thin_bars_removed"] = int(thin.sum())
        m15 = m15[~thin]
    elif f15.exists():
        raw = _read_jsonl_15m(str(f15))
        raw, tzinfo = _detect_and_convert_tz(raw)
        raw = raw[raw.index >= "2010-01-01"]
        m15, q = clean_ohlc(raw)
        q["source"] = f"Hugging Face ZombitX64 XAU 15m ({tzinfo})"
        m15["n_m1"] = 15
        m1 = m15                    # exits are simulated on 15m bars (SL assumed first if both hit)
        files = [f15.name]
    else:
        raise FileNotFoundError("No data. Run: python scripts/download_data.py")
    # gaps (inside the trading week) larger than 1 hour
    gaps = m15.index.to_series().diff()
    wk = (gaps > pd.Timedelta(hours=1)) & (gaps < pd.Timedelta(hours=40))
    q["m15_intraweek_gaps_gt_1h"] = int(wk.sum())
    q["exec_bars"] = "1-minute" if m1 is not m15 else "15-minute"
    q["start"], q["end"] = str(m15.index[0]), str(m15.index[-1])
    q["m15_rows"] = int(len(m15))
    q["files"] = [Path(f).name for f in files]
    m1.to_parquet(M1_PARQUET)
    m15.to_parquet(M15_PARQUET)
    QUALITY_JSON.write_text(json.dumps(q, indent=2))
    return q


def load_m1() -> pd.DataFrame:
    return pd.read_parquet(M1_PARQUET)


def load_m15() -> pd.DataFrame:
    return pd.read_parquet(M15_PARQUET)


def append_bars(new15: pd.DataFrame) -> None:
    """Append freshly downloaded live 15m bars to the processed history (used for monthly retraining)."""
    if not M15_PARQUET.exists() or new15 is None or new15.empty:
        return
    old = load_m15()
    both = pd.concat([old, new15[~new15.index.isin(old.index)]]).sort_index()
    both.to_parquet(M15_PARQUET)
