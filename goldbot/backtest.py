"""Event-driven backtest engine.

* Signal on the CLOSE of a 15m bar, entry at the OPEN of the next minute (no look-ahead)
* Exits are simulated on 1-MINUTE data, so we know whether SL or TP was hit first.
  If SL and TP are inside the same minute we assume the worst (SL).
* Costs: spread (longs buy at ask, shorts exit at ask) + slippage on every market/stop fill.
* Trade management = exactly what the Telegram signal tells the user:
  TP1 = 1R -> close 50% and move SL to entry; TP2 = tp2_r * R for the rest;
  time exit after MAX_HOLD_BARS; gaps (weekend / data holes) force an exit.
* One open trade at a time, max signals per day, daily loss limit.
Results are in R (1R = the money risked on the trade).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import MAX_HOLD_BARS, SLIPPAGE, SPREAD


@dataclass
class Costs:
    spread: float = SPREAD
    slippage: float = SLIPPAGE


class M1Book:
    def __init__(self, m1: pd.DataFrame):
        self.t = m1.index.values.astype("datetime64[ns]").astype(np.int64)
        self.o = m1["open"].to_numpy()
        self.h = m1["high"].to_numpy()
        self.l = m1["low"].to_numpy()
        self.c = m1["close"].to_numpy()


MIN = 60_000_000_000


def simulate_trade(book: M1Book, entry_ns: int, side: int, dist: float, tp2_r: float, costs: Costs,
                   max_minutes: int = MAX_HOLD_BARS * 15, limit_px: float | None = None, fill_minutes: int = 30):
    i0 = int(np.searchsorted(book.t, entry_ns))
    if i0 >= len(book.t) or book.t[i0] - entry_ns > 5 * MIN:
        return None
    end_ns = book.t[i0] + max_minutes * MIN
    i1 = int(np.searchsorted(book.t, end_ns))
    t = book.t[i0:i1]
    gap = np.nonzero(np.diff(t) > 60 * MIN)[0]
    if len(gap):
        i1 = i0 + gap[0] + 1
    o, h, l, c = book.o[i0:i1], book.h[i0:i1], book.l[i0:i1], book.c[i0:i1]
    if len(o) == 0:
        return None
    sp, sl_ = costs.spread, costs.slippage
    if limit_px is not None:
        # limit order: buy when the ASK trades down to the limit / sell when the BID trades up to it
        win = t[: len(o)] <= t[0] + fill_minutes * MIN
        hits = ((l + sp) <= limit_px) if side > 0 else (h >= limit_px)
        hits = hits & win
        if not hits.any():
            return None                    # not filled -> no trade (same as live: signal expires)
        k0 = int(np.argmax(hits))
        i0 += k0
        o, h, l, c = o[k0:], h[k0:], l[k0:], c[k0:]
        o = o.copy()
        o[0] = limit_px - (sp if side > 0 else 0)   # entry treated as filled exactly at the limit
    if side > 0:
        entry = o[0] + sp + (0 if limit_px is not None else sl_)
        sl, tp1, tp2 = entry - dist, entry + dist, entry + tp2_r * dist
        ex_h, ex_l, ex_o, ex_c = h, l, o, c                 # long exits on bid
    else:
        entry = o[0] - (0 if limit_px is not None else sl_)
        sl, tp1, tp2 = entry + dist, entry - dist, entry - tp2_r * dist
        ex_h, ex_l, ex_o, ex_c = h + sp, l + sp, o + sp, c + sp  # short exits on ask

    def pnl(px):  # in price units, positive = profit
        return (px - entry) * side

    def hit_sl(k, level):
        return (ex_l[k] <= level) if side > 0 else (ex_h[k] >= level)

    def hit_tp(k, level):
        return (ex_h[k] >= level) if side > 0 else (ex_l[k] <= level)

    def stop_fill(k, level):
        gap_through = (ex_o[k] < level) if side > 0 else (ex_o[k] > level)
        px = ex_o[k] if gap_through else level
        return px - side * sl_

    n = len(o)
    # phase 1
    r_first, k1, outcome = None, None, None
    sl_hits = (ex_l <= sl) if side > 0 else (ex_h >= sl)
    tp_hits = (ex_h >= tp1) if side > 0 else (ex_l <= tp1)
    sl_k = int(np.argmax(sl_hits)) if sl_hits.any() else n
    tp_k = int(np.argmax(tp_hits)) if tp_hits.any() else n
    if sl_k == n and tp_k == n:
        px = ex_c[-1] - side * sl_
        return dict(r=pnl(px) / dist, outcome="TIME", exit_idx=i1 - 1, entry=entry, sl=sl, tp1=tp1, tp2=tp2,
                    exit_px=px, minutes=n)
    if sl_k <= tp_k:  # SL first (or same minute -> worst case)
        px = stop_fill(sl_k, sl)
        return dict(r=pnl(px) / dist, outcome="SL", exit_idx=i0 + sl_k, entry=entry, sl=sl, tp1=tp1, tp2=tp2,
                    exit_px=px, minutes=sl_k + 1)
    k1 = tp_k
    r_half1 = 0.5 * pnl(tp1) / dist
    if hit_tp(k1, tp2):
        return dict(r=r_half1 + 0.5 * pnl(tp2) / dist, outcome="TP2", exit_idx=i0 + k1, entry=entry, sl=sl,
                    tp1=tp1, tp2=tp2, exit_px=tp2, minutes=k1 + 1)
    # phase 2: SL moved to entry (break-even)
    be = entry
    rest = slice(k1 + 1, n)
    if k1 + 1 >= n:
        px = ex_c[-1] - side * sl_
        return dict(r=r_half1 + 0.5 * pnl(px) / dist, outcome="TP1_TIME", exit_idx=i1 - 1, entry=entry, sl=sl,
                    tp1=tp1, tp2=tp2, exit_px=px, minutes=n)
    be_hits = (ex_l[rest] <= be) if side > 0 else (ex_h[rest] >= be)
    t2_hits = (ex_h[rest] >= tp2) if side > 0 else (ex_l[rest] <= tp2)
    m = n - (k1 + 1)
    bk = int(np.argmax(be_hits)) if be_hits.any() else m
    tk = int(np.argmax(t2_hits)) if t2_hits.any() else m
    if bk == m and tk == m:
        px = ex_c[-1] - side * sl_
        return dict(r=r_half1 + 0.5 * pnl(px) / dist, outcome="TP1_TIME", exit_idx=i1 - 1, entry=entry, sl=sl,
                    tp1=tp1, tp2=tp2, exit_px=px, minutes=n)
    if bk <= tk:
        px = stop_fill(k1 + 1 + bk, be)
        return dict(r=r_half1 + 0.5 * pnl(px) / dist, outcome="TP1_BE", exit_idx=i0 + k1 + 1 + bk, entry=entry,
                    sl=sl, tp1=tp1, tp2=tp2, exit_px=px, minutes=k1 + 2 + bk)
    return dict(r=r_half1 + 0.5 * pnl(tp2) / dist, outcome="TP2", exit_idx=i0 + k1 + 1 + tk, entry=entry, sl=sl,
                tp1=tp1, tp2=tp2, exit_px=tp2, minutes=k1 + 2 + tk)


def simulate_candidates(book: M1Book, cands: pd.DataFrame, tp2_r: float, costs: Costs,
                        hold_bars: int = MAX_HOLD_BARS) -> pd.DataFrame:
    """Simulate EVERY candidate independently (used for ML labels and before portfolio rules)."""
    rows = []
    bar = pd.Timedelta(minutes=15).value
    has_tp = "tp2_r" in cands
    has_lim = "limit_off" in cands
    for ts, row in cands.iterrows():
        lim = None
        if has_lim and row.limit_off > 0:
            lim = float(row.ref) - row.side * float(row.limit_off)
        res = simulate_trade(book, ts.value + bar, int(row.side), float(row.sl_dist),
                             float(row.tp2_r) if has_tp else tp2_r, costs, hold_bars * 15, lim)
        if res is None:
            continue
        res["time"] = ts
        res["exit_time"] = pd.Timestamp(book.t[res.pop("exit_idx")])
        rows.append(res)
    if not rows:
        return pd.DataFrame(index=pd.DatetimeIndex([], name="time"))
    out = pd.DataFrame(rows).set_index("time")
    return cands.join(out, how="inner")


def apply_portfolio_rules(trades: pd.DataFrame, tday: pd.Series, max_per_day: int = 5,
                          daily_loss_limit_r: float = 2.0) -> pd.DataFrame:
    """One open trade at a time, max signals per day, stop for the day after -X R."""
    keep = []
    busy_until = pd.Timestamp.min
    day_count, day_r = {}, {}
    for ts, tr in trades.sort_index().iterrows():
        d = tday.get(ts)
        if ts + pd.Timedelta(minutes=15) < busy_until:
            continue
        if day_count.get(d, 0) >= max_per_day or day_r.get(d, 0.0) <= -daily_loss_limit_r:
            continue
        keep.append(ts)
        busy_until = tr.exit_time
        day_count[d] = day_count.get(d, 0) + 1
        day_r[d] = day_r.get(d, 0.0) + tr.r
    return trades.loc[keep]


# ---------------------------------------------------------------- metrics
def max_drawdown(r: np.ndarray) -> float:
    eq = np.cumsum(r)
    peak = np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:]
    return float((peak - eq).max()) if len(eq) else 0.0


def longest_losing_streak(r: np.ndarray) -> int:
    best = cur = 0
    for x in r:
        cur = cur + 1 if x < 0 else 0
        best = max(best, cur)
    return best


def metrics(trades: pd.DataFrame, risk_pct: float = 1.0) -> dict:
    if trades is None or len(trades) == 0:
        return {"trades": 0}
    r = trades["r"].to_numpy()
    wins, losses = r[r > 0], r[r < 0]
    pf = wins.sum() / -losses.sum() if len(losses) and losses.sum() < 0 else None   # None = no losing trades
    daily = trades["r"].groupby(trades.index.normalize()).sum()
    monthly = trades["r"].groupby(trades.index.to_period("M")).sum()
    yearly = trades["r"].groupby(trades.index.year).sum()
    years = max((trades.index[-1] - trades.index[0]).days / 365.25, 1e-9)
    sharpe = float(daily.mean() / daily.std() * np.sqrt(252)) if daily.std() > 0 else 0.0
    oc = trades["outcome"].value_counts(normalize=True).round(4).to_dict() if "outcome" in trades else {}
    return {
        "trades": int(len(r)),
        "trades_per_month": round(len(r) / (years * 12), 2),
        "win_rate": round(float((r > 0).mean()), 4),
        "tp1_hit_rate": round(float(trades["outcome"].isin(["TP2", "TP1_BE", "TP1_TIME"]).mean()), 4) if "outcome" in trades else None,
        "profit_factor": round(float(pf), 3) if pf is not None else None,
        "expectancy_r": round(float(r.mean()), 4),
        "total_r": round(float(r.sum()), 2),
        "avg_win_r": round(float(wins.mean()), 3) if len(wins) else 0,
        "avg_loss_r": round(float(losses.mean()), 3) if len(losses) else 0,
        "max_dd_r": round(max_drawdown(r), 2),
        "max_dd_pct_at_risk": round(max_drawdown(r) * risk_pct, 2),
        "return_pct_at_risk": round(float(r.sum()) * risk_pct, 2),
        "longest_losing_streak": longest_losing_streak(r),
        "sharpe_daily": round(sharpe, 2),
        "profitable_months_pct": round(float((monthly > 0).mean()), 4),
        "profitable_days_pct": round(float((daily > 0).mean()), 4),
        "profitable_years": int((yearly > 0).sum()),
        "years": int(len(yearly)),
        "worst_day_r": round(float(daily.min()), 2),
        "best_day_r": round(float(daily.max()), 2),
        "worst_month_r": round(float(monthly.min()), 2),
        "yearly_r": {int(k): round(float(v), 2) for k, v in yearly.items()},
        "outcomes": oc,
    }


def monte_carlo(r: np.ndarray, n: int = 2000, seed: int = 7) -> dict:
    if len(r) < 10:
        return {}
    rng = np.random.default_rng(seed)
    dds, streaks, finals = [], [], []
    for _ in range(n):
        s = rng.permutation(r)
        dds.append(max_drawdown(s))
        streaks.append(longest_losing_streak(s))
        finals.append(rng.choice(r, size=len(r), replace=True).sum())
    return {
        "dd_r_median": round(float(np.median(dds)), 2),
        "dd_r_p95": round(float(np.percentile(dds, 95)), 2),
        "dd_r_p99": round(float(np.percentile(dds, 99)), 2),
        "losing_streak_median": int(np.median(streaks)),
        "losing_streak_p95": int(np.percentile(streaks, 95)),
        "total_r_p05": round(float(np.percentile(finals, 5)), 2),
        "total_r_median": round(float(np.median(finals)), 2),
        "prob_total_negative": round(float((np.array(finals) < 0).mean()), 4),
    }
