"""Rule-based strategy library. Each strategy looks at a CLOSED 15-minute bar and
returns +1 (buy), -1 (sell) or 0 (no trade). The backtest tournament decides
which of them (if any) are good enough to be used live."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


def _cross_up(a: pd.Series, b: pd.Series) -> pd.Series:
    return (a > b) & (a.shift(1) <= b.shift(1))


def _first_per_day(sig: pd.Series, df: pd.DataFrame) -> pd.Series:
    """Keep only the first non-zero signal per trading day and direction."""
    out = sig.copy()
    for side in (1, -1):
        m = sig == side
        first = m & ~m.groupby(df["tday"]).cumsum().gt(1)
        out[m & ~first] = 0
    return out


def s_sma_pullback(df):
    up = (df.close > df.sma200) & (df.sma50 > df.sma200) & (df.sma20 > df.sma50)
    dn = (df.close < df.sma200) & (df.sma50 < df.sma200) & (df.sma20 < df.sma50)
    touch_l = df.low <= df.sma20 + 0.1 * df.atr
    touch_s = df.high >= df.sma20 - 0.1 * df.atr
    bull = (df.close > df.open) & (df.close > df.sma20)
    bear = (df.close < df.open) & (df.close < df.sma20)
    return pd.Series(np.where(up & touch_l & bull & (df.rsi < 70), 1,
                              np.where(dn & touch_s & bear & (df.rsi > 30), -1, 0)), index=df.index)


def s_sma_cross(df):
    b = _cross_up(df.sma20, df.sma50) & (df.close > df.sma200)
    s = _cross_up(df.sma50, df.sma20) & (df.close < df.sma200)
    return pd.Series(np.where(b, 1, np.where(s, -1, 0)), index=df.index)


def s_london_breakout(df):
    win = (df.hour >= 7) & (df.hour < 10)
    width = (df.asia_high - df.asia_low) / df.atr
    ok = win & (width > 1.0) & (width < 8.0)
    b = ok & (df.close > df.asia_high) & (df.close.shift(1) <= df.asia_high)
    s = ok & (df.close < df.asia_low) & (df.close.shift(1) >= df.asia_low)
    return _first_per_day(pd.Series(np.where(b, 1, np.where(s, -1, 0)), index=df.index), df)


def s_ny_momentum(df):
    win = (df.index.hour * 60 + df.index.minute >= 13 * 60 + 30) & (df.hour < 16)
    hi4 = df.high.rolling(4).max().shift(1)
    lo4 = df.low.rolling(4).min().shift(1)
    b = win & (df.close > df.london_open + 0.5 * df.atr) & (df.close > df.sma20) & (df.close > hi4)
    s = win & (df.close < df.london_open - 0.5 * df.atr) & (df.close < df.sma20) & (df.close < lo4)
    return _first_per_day(pd.Series(np.where(b, 1, np.where(s, -1, 0)), index=df.index), df)


def s_pdhl_breakout(df):
    b = (df.close > df.pdh) & (df.close.shift(1) <= df.pdh) & (df.close > df.sma200)
    s = (df.close < df.pdl) & (df.close.shift(1) >= df.pdl) & (df.close < df.sma200)
    return _first_per_day(pd.Series(np.where(b, 1, np.where(s, -1, 0)), index=df.index), df)


def s_sr_rejection(df):
    rng = (df.high - df.low).replace(0, np.nan)
    body = (df.close - df.open).abs()
    lw = df[["open", "close"]].min(axis=1) - df.low
    uw = df.high - df[["open", "close"]].max(axis=1)
    near_sup = df.low <= df.roll20_low + 0.2 * df.atr
    near_res = df.high >= df.roll20_high - 0.2 * df.atr
    b = near_sup & (lw > 2 * body) & ((df.close - df.low) / rng > 0.66) & (df.rsi < 45) & (rng > 0.8 * df.atr)
    s = near_res & (uw > 2 * body) & ((df.high - df.close) / rng > 0.66) & (df.rsi > 55) & (rng > 0.8 * df.atr)
    return pd.Series(np.where(b, 1, np.where(s, -1, 0)), index=df.index)


def s_bb_squeeze(df):
    sq = df.bb_width_pct.shift(1) < 0.2
    b = sq & (df.close > df.bb_up) & (df.close.shift(1) <= df.bb_up.shift(1))
    s = sq & (df.close < df.bb_lo) & (df.close.shift(1) >= df.bb_lo.shift(1))
    return pd.Series(np.where(b, 1, np.where(s, -1, 0)), index=df.index)


def s_range_mr(df):
    rangey = df.adx < 20
    b = rangey & (df.close < df.bb_lo) & (df.rsi < 30)
    s = rangey & (df.close > df.bb_up) & (df.rsi > 70)
    return pd.Series(np.where(b, 1, np.where(s, -1, 0)), index=df.index)


def s_sma9_15_cross(df):
    """Fast crossover: SMA 9 crosses SMA 15 (no SMA 200 filter - the tournament tests trend/session filters)."""
    b = _cross_up(df.sma9, df.sma15)
    s = _cross_up(df.sma15, df.sma9)
    return pd.Series(np.where(b, 1, np.where(s, -1, 0)), index=df.index)


STRATEGIES = {
    "sma_pullback": (s_sma_pullback, "SMA trend pullback: trend up/down on SMA 20/50/200, price pulled back to SMA 20 and resumed"),
    "sma_cross": (s_sma_cross, "SMA 20/50 crossover in the direction of the SMA 200 trend"),
    "london_breakout": (s_london_breakout, "London breakout of the Asian session range (07:00-10:00 UTC)"),
    "ny_momentum": (s_ny_momentum, "New York open momentum continuing the London move"),
    "pdhl_breakout": (s_pdhl_breakout, "Break of previous day high/low with SMA 200 trend filter"),
    "sr_rejection": (s_sr_rejection, "Rejection candle (long wick) at 20-bar support/resistance"),
    "bb_squeeze": (s_bb_squeeze, "Bollinger squeeze (low volatility) followed by breakout"),
    "range_mr": (s_range_mr, "Range mean reversion when ADX < 20 (no trend)"),
    "sma9_15_cross": (s_sma9_15_cross, "SMA 9/15 crossover: fast SMA 9 crosses the SMA 15"),
}
STRATEGY_IDS = {k: i for i, k in enumerate(STRATEGIES)}

# Exact rules in plain English (given to the AI so it can explain and check setups like the bot does)
STRATEGY_RULES = {
    "sma_pullback": "BUY when price > SMA200, SMA50 > SMA200 and SMA20 > SMA50, the candle's low touches SMA20 (within 0.1 ATR), "
                    "the candle closes bullish above SMA20 and RSI < 70. SELL is the mirror image (RSI > 30).",
    "sma_cross": "BUY when SMA20 crosses above SMA50 on a closed 15m candle while price is above SMA200. SELL when SMA20 crosses "
                 "below SMA50 while price is below SMA200.",
    "london_breakout": "Asian range = high/low of 00:00-07:00 UTC (05:30-12:30 IST). Between 07:00 and 10:00 UTC (12:30-15:30 IST), "
                       "BUY when a 15m candle CLOSES above the Asian high (previous close was not above it); SELL when it closes below "
                       "the Asian low. Range width must be 1-8 x ATR. Only the first breakout per day and direction counts.",
    "ny_momentum": "13:30-16:00 UTC: BUY when price is > 0.5 ATR above the London open (07:00 UTC), above SMA20 and closes above "
                   "the last 4 candles' high. SELL mirror image. First signal per day only.",
    "pdhl_breakout": "BUY when a 15m candle closes above the previous day's high while price > SMA200; SELL when it closes below "
                     "the previous day's low while price < SMA200. First signal per day only.",
    "sr_rejection": "BUY on a long-lower-wick rejection candle (wick > 2x body, close in top third, range > 0.8 ATR) at the 20-candle "
                    "low with RSI < 45. SELL mirror image at the 20-candle high with RSI > 55.",
    "bb_squeeze": "After Bollinger width was in its lowest 20% (of 100 candles), BUY on a close above the upper band, SELL on a close "
                  "below the lower band.",
    "range_mr": "Only when ADX < 20 (no trend): BUY on a close below the lower Bollinger band with RSI < 30, SELL on a close above "
                "the upper band with RSI > 70.",
    "sma9_15_cross": "BUY when SMA 9 crosses above SMA 15 on a closed 15m candle; SELL when SMA 9 crosses below SMA 15. "
                     "Session, 1H+4H trend filter, stop, targets and holding time are the tested settings shown in Settings.",
}
COMMON_RULES = ("Every strategy: no entries 15 min before to 30 min after US 08:30 ET releases, around Wednesday 14:00 ET (FOMC) and "
                "NFP; no new trades after 19:00 UTC Friday. Stop loss = beyond the last 5 candles' swing low/high + 0.2 ATR, at least "
                "SL-mult x ATR, trade skipped if the stop would be wider than 3 ATR. TP1 = 1R (close 50%, move SL to entry), "
                "TP2 = 2R/3R (or 3R calm / 2R volatile), time exit after 4h or 8h.")


@dataclass(frozen=True)
class Params:
    strategy: str
    session: str = "lny"      # "lny" London+NY 07-20 UTC | "london" 07-12 | "overlap" 12-17 | "all"
    sl_mult: float = 1.5      # minimum stop distance in ATR
    tp2_r: float = 2.0        # TP2 in R (TP1 is always 1R); 0 = volatility-adjusted (3R calm / 2R volatile)
    htf: bool = False         # require 1H and 4H trend to agree with the trade direction
    hold: int = 16            # max holding time in 15m bars (16 = 4h, 32 = 8h)
    entry: str = "market"     # "market" = next candle open | "limit" = better price within 30 min or no trade

    @property
    def key(self) -> str:
        return f"{self.strategy}|{self.session}|sl{self.sl_mult}|tp{self.tp2_r}|htf{int(self.htf)}|h{self.hold}|{self.entry}"


def signals(df: pd.DataFrame, p: Params) -> pd.DataFrame:
    """Return candidate trades (index = signal bar) with side and stop distance."""
    fn = STRATEGIES[p.strategy][0]
    side = fn(df).fillna(0).astype(int)
    if p.session == "lny":
        side[df.in_lny == 0] = 0
    elif p.session == "london":
        side[(df.hour < 7) | (df.hour >= 12)] = 0
    elif p.session == "overlap":
        side[(df.hour < 12) | (df.hour >= 17)] = 0
    side[df.news_block] = 0
    if p.htf:
        side[(side != 0) & ((df.h1_trend != side) | (df.h4_trend != side))] = 0
    side[df.atr.isna() | df.sma200.isna()] = 0
    # no new trades in the last 2 hours before the Friday close
    side[(df.dow == 4) & (df.hour >= 19)] = 0
    swing_lo = df.low.rolling(5).min()
    swing_hi = df.high.rolling(5).max()
    dist_l = np.maximum(df.close - (swing_lo - 0.2 * df.atr), p.sl_mult * df.atr)
    dist_s = np.maximum((swing_hi + 0.2 * df.atr) - df.close, p.sl_mult * df.atr)
    dist = np.where(side > 0, dist_l, dist_s)
    out = pd.DataFrame({"side": side, "sl_dist": dist}, index=df.index)
    out = out[(out.side != 0) & (out.sl_dist <= 3.0 * df.atr)]
    out["sl_atr"] = out.sl_dist / df.atr.reindex(out.index)
    out["tp2_r"] = tp2_for(p, df.atr_pct.reindex(out.index)) if len(out) else p.tp2_r
    out["limit_off"] = 0.15 * df.atr.reindex(out.index) if p.entry == "limit" else 0.0
    out["ref"] = df.close.reindex(out.index)
    return out


def tp2_for(p: Params, atr_pct) -> np.ndarray:
    """Fixed TP2, or volatility-adjusted: 3R when volatility is below its median, 2R when above."""
    if p.tp2_r > 0:
        return np.full(len(atr_pct), p.tp2_r)
    return np.where(np.nan_to_num(np.asarray(atr_pct, float), nan=0.5) < 0.5, 3.0, 2.0)
