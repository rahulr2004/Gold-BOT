"""Daily macro factors that move gold: US Dollar Index (DXY) and the US 10-year yield.
Downloaded from Yahoo Finance (free). Cached to data/processed/macro.parquet.

Live use only downloads the last few weeks and merges them into the cache (fast on slow
internet); a failed download never deletes data that is already cached."""
from __future__ import annotations

import pandas as pd

from .config import PROC_DIR

MACRO_PARQUET = PROC_DIR / "macro.parquet"
TICKERS = (("dxy", "DX-Y.NYB"), ("us10y", "^TNX"))


def _derive(m: pd.DataFrame) -> pd.DataFrame:
    m = m.sort_index()
    m = m[~m.index.duplicated(keep="last")]
    if "dxy" in m:
        m["dxy_ret1d"] = m["dxy"].pct_change()
    if "us10y" in m:
        m["us10y_chg1d"] = m["us10y"].diff()
    return m


def _download(start: str) -> dict[str, pd.Series]:
    from .yahoo import chart

    out = {}
    for name, tk in TICKERS:
        try:
            h = chart(tk, "1d", start=start)
            h.index = h.index.normalize()
            out[name] = h["close"].groupby(level=0).last()
        except Exception as e:  # network problems must not break anything
            print("macro download failed", tk, str(e)[:120], flush=True)
    return out


def _merge_save(new: dict[str, pd.Series]) -> pd.DataFrame:
    old = pd.read_parquet(MACRO_PARQUET) if MACRO_PARQUET.exists() else pd.DataFrame()
    base = old[[c for c in ("dxy", "us10y") if c in old]] if not old.empty else pd.DataFrame()
    for name, s in new.items():
        s.index = pd.to_datetime(s.index).tz_localize(None)
        if name in base:
            base = base.reindex(base.index.union(s.index))
            base.loc[s.index, name] = s.values          # new values replace old ones for the same day
        else:
            base = base.join(s.rename(name), how="outer") if not base.empty else s.rename(name).to_frame()
    if base.empty:
        return old
    m = _derive(base.dropna(how="all"))
    m.to_parquet(MACRO_PARQUET)
    return m


def fetch_macro(start: str = "2009-06-01") -> pd.DataFrame:
    """Full history (used by the research pipeline)."""
    return _merge_save(_download(start))


def update_macro() -> pd.DataFrame:
    """Incremental update: only the last ~3 weeks are downloaded."""
    if not MACRO_PARQUET.exists():
        return fetch_macro()
    old = pd.read_parquet(MACRO_PARQUET)
    if old.empty:
        return fetch_macro()
    start = (old.index.max() - pd.Timedelta(days=21)).strftime("%Y-%m-%d")
    return _merge_save(_download(start))


def load_macro(refresh: bool = False) -> pd.DataFrame:
    try:
        if refresh:
            return update_macro()
        if MACRO_PARQUET.exists():
            return pd.read_parquet(MACRO_PARQUET)
        return fetch_macro()
    except Exception as e:
        print("macro unavailable:", e, flush=True)
        return pd.read_parquet(MACRO_PARQUET) if MACRO_PARQUET.exists() else pd.DataFrame()
