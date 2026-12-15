"""Switchable trading "ideas" (extra checks on top of the strategies).

Each idea returns (passed, detail) for a candidate trade, so the bot can
filter signals AND explain in Telegram exactly which concepts were used.
The same functions are used by scripts/idea_stats.py to backtest every idea.
"""
from __future__ import annotations

import math

import numpy as np

IDEAS = {
    "ml_filter": {
        "label": "Machine-learning model filter",
        "default": True,
        "desc": "Only send setups the trained ML model rates at your minimum grade or better (probability of ending in profit).",
    },
    "htf_trend": {
        "label": "1H + 4H SMA trend confirmation (extra)",
        "default": False,
        "desc": "Require both the 1-hour and 4-hour SMA 20/50 trend to point in the trade direction. "
                "(London breakout and SMA crossover already include this as part of their tested rules.)",
    },
    "sr_room": {
        "label": "Support / resistance room to TP1",
        "default": False,
        "desc": "Skip the trade if a support/resistance level (previous-day high/low, Asian high/low, 20-candle high/low, "
                "round number every $50) sits between the entry and TP1.",
    },
    "rejection": {
        "label": "Rejection candle confirmation",
        "default": False,
        "desc": "The signal candle must show rejection in the trade direction: for a BUY it closes in the top 40% of its "
                "range (buyers pushed back), for a SELL in the bottom 40%.",
    },
    "news": {
        "label": "High-impact news blackout",
        "default": True,
        "desc": "No new signals from 30 min before to 30 min after high-impact USD news (CPI, NFP, FOMC...).",
    },
}


def merged(settings_ideas: dict | None) -> dict:
    s = settings_ideas or {}
    return {k: bool(s.get(k, v["default"])) for k, v in IDEAS.items()}


def _f(x) -> float | None:
    try:
        x = float(x)
        return None if math.isnan(x) else x
    except (TypeError, ValueError):
        return None


def sr_levels(row) -> list[tuple[float, str]]:
    lv = []
    for key, name in (("pdh", "previous-day high"), ("pdl", "previous-day low"), ("asia_high", "Asian high"),
                      ("asia_low", "Asian low"), ("roll20_high", "20-candle high"), ("roll20_low", "20-candle low")):
        v = _f(row.get(key) if hasattr(row, "get") else getattr(row, key, None))
        if v is not None:
            lv.append((v, name))
    c = float(row["close"])
    base = math.floor(c / 50) * 50
    for k in range(-3, 4):
        lv.append((base + 50 * k, "round number"))
    return lv


def check_sr(row, side: int, entry: float, dist: float) -> tuple[bool, str]:
    atr = float(row["atr"])
    ahead = [(lvl, n) for lvl, n in sr_levels(row) if (lvl - entry) * side > 0.1 * atr]
    if not ahead:
        return True, "no support/resistance level before TP1"
    lvl, name = min(ahead, key=lambda t: abs(t[0] - entry))
    room = abs(lvl - entry) / dist if dist > 0 else 0
    word = "resistance" if side > 0 else "support"
    if room >= 1.0:
        return True, f"next {word} {lvl:,.2f} ({name}) is {room:.1f}R away – room to TP1"
    return False, f"{word} {lvl:,.2f} ({name}) only {room:.1f}R away – blocks TP1"


def check_rejection(row, side: int) -> tuple[bool, str]:
    h, l, c = float(row["high"]), float(row["low"]), float(row["close"])
    rng = h - l
    if rng <= 0:
        return False, "flat candle – no rejection"
    pos = (c - l) / rng
    if side > 0:
        ok = pos >= 0.6
        return ok, f"candle closed in the {'top' if ok else 'lower part'} ({pos * 100:.0f}% of range) – " + \
            ("buyers rejected lower prices" if ok else "no bullish rejection")
    ok = pos <= 0.4
    return ok, f"candle closed in the {'bottom' if ok else 'upper part'} ({pos * 100:.0f}% of range) – " + \
        ("sellers rejected higher prices" if ok else "no bearish rejection")


def check_htf(row, side: int) -> tuple[bool, str]:
    tr = {1: "bullish", -1: "bearish", 0: "neutral"}
    h1, h4 = int(row["h1_trend"]), int(row["h4_trend"])
    ok = h1 == side and h4 == side
    return ok, f"1H {tr[h1]}, 4H {tr[h4]}" + (" – both agree" if ok else " – not both in the trade direction")


def vector_masks(df, trades) -> dict[str, np.ndarray]:
    """Backtest helper: which historical trades pass each idea (trades indexed by signal-bar time,
    with columns side, entry, sl)."""
    rows = df.loc[trades.index]
    out = {"htf_trend": [], "sr_room": [], "rejection": []}
    for (ts, t), (_, r) in zip(trades.iterrows(), rows.iterrows()):
        side, entry = int(t["side"]), float(t["entry"])
        dist = abs(entry - float(t["sl"]))
        out["htf_trend"].append(check_htf(r, side)[0])
        out["sr_room"].append(check_sr(r, side, entry, dist)[0])
        out["rejection"].append(check_rejection(r, side)[0])
    return {k: np.array(v, bool) for k, v in out.items()}
