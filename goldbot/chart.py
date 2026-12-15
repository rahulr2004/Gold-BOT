"""Black-and-gold chart screenshots for Telegram (candles + SMA 20/50/200 + entry/SL/TP lines)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mplfinance as mpf  # noqa: E402
import pandas as pd  # noqa: E402

from .config import DATA_DIR

CHART_DIR = DATA_DIR / "charts"
CHART_DIR.mkdir(parents=True, exist_ok=True)

GOLD, DEEP, CHAMP, BG = "#D4AF37", "#B8860B", "#F5E6A8", "#0B0B0C"
STYLE = mpf.make_mpf_style(
    base_mpf_style="nightclouds",
    marketcolors=mpf.make_marketcolors(up="#3FB37F", down="#D9534F", edge="inherit", wick="inherit", volume="in"),
    facecolor=BG, figcolor=BG, edgecolor="#3a3220", gridcolor="#1f1b12", gridstyle="-",
    rc={"axes.labelcolor": CHAMP, "xtick.color": "#bfae7a", "ytick.color": "#bfae7a", "font.size": 9},
)


def render(df: pd.DataFrame, path: Path | str, title: str = "XAU/USD 15m", levels: dict | None = None,
           marker: tuple | None = None, bars: int = 110) -> str:
    d = df.tail(bars).copy()
    d.index = pd.DatetimeIndex(d.index)
    adds = []
    for col, color, w in (("sma20", CHAMP, 1.0), ("sma50", GOLD, 1.2), ("sma200", DEEP, 1.4)):
        if col in d and d[col].notna().any():
            adds.append(mpf.make_addplot(d[col], color=color, width=w))
    hl = dict(hlines=[], colors=[], linestyle="--", linewidths=1.0)
    if levels:
        for k, color in (("entry", "#FFFFFF"), ("sl", "#D9534F"), ("tp1", "#3FB37F"), ("tp2", "#5FD39F")):
            if levels.get(k):
                hl["hlines"].append(levels[k])
                hl["colors"].append(color)
    kw = dict(type="candle", style=STYLE, addplot=adds or None, figsize=(11, 6.2), returnfig=True,
              datetime_format="%d %b %H:%M", xrotation=0, ylabel="",
              scale_padding={"left": 0.3, "right": 0.9, "top": 0.55, "bottom": 0.7})
    if hl["hlines"]:
        kw["hlines"] = hl
    fig, axes = mpf.plot(d, **kw)
    ax = axes[0]
    ax.set_title(title, color=GOLD, fontsize=13, fontweight="bold", loc="left")
    ax.text(0.995, 0.985, "SMA20  SMA50  SMA200", transform=ax.transAxes, ha="right", va="top", fontsize=8, color=CHAMP)
    if levels:
        import matplotlib.transforms as mtrans
        tr = mtrans.blended_transform_factory(ax.transAxes, ax.transData)
        lo, hi = ax.get_ylim()
        vals = [levels[k] for k in ("entry", "sl", "tp1", "tp2") if levels.get(k)]
        ax.set_ylim(min(lo, min(vals) - (hi - lo) * 0.04), max(hi, max(vals) + (hi - lo) * 0.04))
        for k, color in (("entry", "#FFFFFF"), ("sl", "#D9534F"), ("tp1", "#3FB37F"), ("tp2", "#5FD39F")):
            if levels.get(k):
                ax.text(0.01, levels[k], f" {k.upper()}  {levels[k]:,.2f} ", transform=tr, color=color, fontsize=9,
                        va="bottom", ha="left", fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.2", fc=BG, ec=color, lw=0.8, alpha=0.85))
    if marker:
        i, price, side = marker
        ax.scatter([i if i >= 0 else len(d) + i], [price], marker="^" if side > 0 else "v", s=140,
                   color="#FFD700", edgecolors="black", zorder=5)
    fig.text(0.01, 0.01, "Gold Forex Trading Bot", color="#7d6b3a", fontsize=8)
    fig.savefig(path, dpi=110, facecolor=BG)
    plt.close(fig)
    return str(path)
