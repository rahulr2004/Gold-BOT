"""Grade + risk score logic shared by the backtest and the live engine, so that
live signals behave exactly like the tested ones."""
from __future__ import annotations

import numpy as np

GRADE_ORDER = {"A+": 3, "A": 2, "B": 1, None: 0}


def grade(p: float, side: int, h1_trend: float, h4_trend: float, in_lny: int, thr: dict) -> str | None:
    if p is None or np.isnan(p):
        return None
    if p >= thr["A+"] and h1_trend == side and h4_trend == side and in_lny == 1:
        return "A+"
    if p >= thr["A"] and h1_trend != -side:
        return "A"
    if p >= thr["B"]:
        return "B"
    return None


def risk_score(p: float, side: int, h1_trend: float, h4_trend: float, in_lny: int, atr_pct: float,
               news_soon: bool = False) -> int:
    """0 = very low risk, 100 = very high risk."""
    s = 70 * (1 - float(p))
    s += 8 if h1_trend != side else 0
    s += 7 if h4_trend != side else 0
    s += 6 if in_lny != 1 else 0
    s += 10 if (atr_pct is not None and not np.isnan(atr_pct) and atr_pct > 0.9) else 0
    s += 15 if news_soon else 0
    return int(max(0, min(100, round(s))))


def risk_label(score: int) -> str:
    return "Low" if score < 30 else "Low-Medium" if score < 45 else "Medium" if score < 60 else "High"


def passes_min_grade(g: str | None, min_grade: str) -> bool:
    return GRADE_ORDER.get(g, 0) >= GRADE_ORDER.get(min_grade, 2)
