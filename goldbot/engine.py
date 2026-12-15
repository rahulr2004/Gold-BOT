"""Live signal engine.

Every ~30 s: fetch closed 15m bars -> on each NEW closed bar run the selected
strategies -> ML probability -> grade -> risk/news/session filters -> send the
signal (chart screenshot + full details) -> track it (TP1 / TP2 / SL / BE / time
exit / expiry / news warnings) and send follow-ups. Same rules as the backtest.
"""
from __future__ import annotations

import asyncio
import html
import json
import traceback
from datetime import datetime, timedelta, timezone

import joblib
import numpy as np
import pandas as pd

from . import db, ideas, news
from .chart import CHART_DIR, render
from .config import BOT_NAME, MAX_HOLD_BARS, MODELS_DIR
from .feed import archive, get_bars, market_open
from .features import FEATURES, add_context, add_ml_features
from .macro import load_macro
from .signal_logic import grade, passes_min_grade, risk_label, risk_score
from .strategies import COMMON_RULES, STRATEGIES, STRATEGY_IDS, STRATEGY_RULES, Params, signals, tp2_for

IST = timezone(timedelta(hours=5, minutes=30))
BAR = pd.Timedelta(minutes=15)


def fmt(x: float) -> str:
    return f"{x:,.2f}"


class Engine:
    def __init__(self):
        self.notifier = None
        self.ctx: pd.DataFrame | None = None
        self.price: float | None = None
        self.source = "-"
        self.status = "starting"
        self.last_error = ""
        self.last_bar = None
        self.last_update = None
        self.model = None
        self.cfg: dict = {}
        self.all_params: dict = {}
        self.last_decision: dict = {}
        self.recent_triggers: dict = {}
        self.macro = pd.DataFrame()
        self._macro_day = None
        self.load_model()

    # ------------------------------------------------------------ setup
    def load_model(self) -> None:
        try:
            self.model = joblib.load(MODELS_DIR / "meta_model.joblib")
            self.cfg = json.loads((MODELS_DIR / "live_config.json").read_text())
            self.all_params = {}
            try:
                from .config import RESULTS_DIR
                rj = json.loads((RESULTS_DIR / "research.json").read_text())
                self.all_params = {x["strategy"]: x["best_params"] for x in rj.get("leaderboard", [])}
            except Exception:
                pass
            self.all_params.update(self.cfg.get("params", {}))
        except Exception as e:
            self.model, self.cfg = None, {}
            self.last_error = f"model not found - run scripts/run_research.py ({e})"

    @property
    def ready(self) -> bool:
        return self.model is not None and bool(self.cfg.get("selected"))

    # ------------------------------------------------------------ main loop
    async def run(self) -> None:
        while True:
            try:
                await self.tick()
            except Exception as e:
                self.last_error = f"{datetime.now(timezone.utc):%H:%M} {e}"
                traceback.print_exc()
            await asyncio.sleep(30)

    async def refresh_data(self) -> None:
        bars, price, src = await asyncio.to_thread(get_bars, 1500)
        today = datetime.now(timezone.utc).date()
        if self._macro_day != today:
            self.macro = await asyncio.to_thread(load_macro, True)
            self._macro_day = today
        self.price, self.source = price, src
        self.last_update = datetime.now(timezone.utc)
        if self.ctx is not None and len(bars) and bars.index[-1] == self.ctx.index[-1]:
            return                         # no new candle: only the live price changed (fast path)
        ctx = await asyncio.to_thread(lambda: add_ml_features(add_context(bars), self.macro))
        self.ctx = ctx
        await asyncio.to_thread(archive, bars.tail(200), src)
        await asyncio.to_thread(news.prefetch)

    async def tick(self) -> None:
        """One cycle. A failed price download no longer skips the rest: open trades are still tracked and
        briefings / daily summaries are still sent; the error clears automatically once data is back."""
        is_open = market_open()
        data_ok = True
        if is_open or self.ctx is None:
            try:
                await self.refresh_data()
                self.last_error = ""                       # recovered -> clear the old error on the dashboard
            except Exception as e:
                data_ok = False
                self.last_error = f"{datetime.now(timezone.utc):%H:%M} UTC – price data unavailable, retrying: {str(e)[:200]}"
                print(self.last_error, flush=True)
        if not data_ok:
            self.status = "price data unavailable – retrying"
        else:
            self.status = "live" if is_open else "market closed"
        if self.ctx is not None:
            try:
                await self.track_open()
            except Exception as e:
                print("track_open failed:", e, flush=True)
            if data_ok and is_open:
                last = self.ctx.index[-1]
                if self.last_bar is None:
                    self.last_bar = last          # don't fire on old bars at start-up
                elif last != self.last_bar:
                    self.last_bar = last
                    await self.on_new_bar()
        await self.scheduled()

    # ------------------------------------------------------------ signal generation
    def active_strategies(self) -> list[str]:
        """Strategies switched on in Settings. Default: the ones the research selected."""
        st = db.get_settings()
        on = st.get("strategy_on") or {}
        off = set(st.get("disabled_strategies") or [])          # older setting, still respected
        sel = set(self.cfg.get("selected", []))
        return [s for s in STRATEGIES if on.get(s, s in sel and s not in off) and s in getattr(self, "all_params", {})]

    def evaluate_last_bar(self) -> list[dict]:
        """All strategy candidates on the last closed bar, with ML probability and grade."""
        if not self.ready or self.ctx is None:
            return []
        news_on = ideas.merged(db.get_settings().get("ideas")).get("news", True)
        ctx = self.ctx.tail(400)
        if not news_on:                                   # news idea off -> ignore the news schedule too
            ctx = ctx.assign(news_block=False)
        last = ctx.index[-1]
        row = ctx.iloc[-1]
        out = []
        window = max(1, int(db.get_settings().get("strategy_window_bars", 4) or 4))
        recent = {}
        for s in self.active_strategies():
            p = Params(**self.all_params[s])
            c = signals(ctx, p)
            # most recent trigger of this strategy inside the confirmation window (for the ALL strategy rule)
            win = c[c.index >= ctx.index[-min(window, len(ctx))]]
            if len(win):
                ts = win.index[-1]
                recent[s] = {"side": int(win.side.iloc[-1]), "bars_ago": int(len(ctx.loc[ts:]) - 1)}
            if last not in c.index:
                continue
            cand = c.loc[last]
            feat = {f: row.get(f, np.nan) for f in FEATURES}
            feat.update(side=int(cand.side), strategy_id=STRATEGY_IDS[s], sl_atr=float(cand.sl_atr))
            X = pd.DataFrame([feat])[FEATURES].astype(float)
            raw = float(self.model["model"].predict_proba(X)[:, 1][0])
            pc = float(self.model["calibrator"].predict([raw])[0])
            g = grade(pc, int(cand.side), row.h1_trend, row.h4_trend, int(row.in_lny), self.cfg["thresholds"])
            out.append({"strategy": s, "params": p, "side": int(cand.side), "sl_dist": float(cand.sl_dist),
                        "p": pc, "grade": g})
        self.recent_triggers = recent
        return sorted(out, key=lambda d: -d["p"])

    def today_signals(self) -> list[dict]:
        day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        return db.q("SELECT * FROM signals WHERE substr(created_at,1,10)=?", (day,))

    def lot_for_owner(self, st: dict) -> float:
        done = db.discipline_count()["disciplined"]
        return st["discipline_lot_scaled"] if done >= st["discipline_target"] else st["discipline_lot_base"]

    def in_quiet_hours(self, st: dict) -> bool:
        qh = (st.get("quiet_hours_ist") or "").strip()
        if "-" not in qh:
            return False
        try:
            a, b = [datetime.strptime(x.strip(), "%H:%M").time() for x in qh.split("-")]
        except ValueError:
            return False
        n = datetime.now(IST).time()
        return a <= n < b if a < b else (n >= a or n < b)

    async def on_new_bar(self) -> None:
        if not self.ready:
            return
        st = db.get_settings()
        to_send, why = self.decide(self.evaluate_last_bar(), st)
        self.last_decision = {"time": str(self.ctx.index[-1]) if self.ctx is not None else None, "result": why}
        for c in to_send:                      # every strategy that qualifies gets its own signal
            await self.create_signal(c, st)

    def decide(self, cands: list[dict], st: dict) -> tuple[list[dict], str]:
        """The single place that decides which setups become signals. Every Settings switch is applied here
        (strategy switches are applied earlier in evaluate_last_bar). Returns (candidates to send, reason)."""
        if st.get("paused"):
            return [], "kill switch is ON (signals paused)"
        if not cands:
            return [], "no active strategy has a setup on this candle"
        idea_on = ideas.merged(st.get("ideas"))
        passed, failed = [], []
        for c in cands:
            checks, ok = self.run_checks(c, st, idea_on)
            c["checks"] = checks
            (passed if ok else failed).append(c)
        # tell every signal which other strategies fired on the same candle
        summary = [{"strategy": c["strategy"], "side": c["side"], "sent": c in passed} for c in cands]
        sides = {c["side"] for c in passed}
        for c in passed:
            c["also"] = [x for x in summary if x["strategy"] != c["strategy"]]
            c["conflict"] = len(sides) > 1
        if not passed:
            mode = "at least one ON idea" if st.get("idea_mode") == "any" else "every ON idea"
            why = [f"{c['strategy']}: " + ", ".join(ch["label"] for ch in c["checks"] if ch["on"] and not ch["ok"]) for c in failed]
            return [], f"blocked by ideas (rule: {mode} must pass) – " + "; ".join(why)
        # strategy rule ALL: every ON strategy must agree on the direction within the confirmation window
        active = self.active_strategies()
        if st.get("strategy_mode") == "all" and len(active) > 1:
            window = int(st.get("strategy_window_bars", 4) or 4)
            recent = self.recent_triggers or {}
            confirmed = []
            for c in passed:
                others = [s for s in active if s != c["strategy"]]
                if all(recent.get(s, {}).get("side") == c["side"] for s in others):
                    c["confirmed_by"] = [{"strategy": s, **recent[s]} for s in others]
                    confirmed.append(c)
            if not confirmed:
                missing = sorted({s for c in passed for s in active if s != c["strategy"]
                                  and recent.get(s, {}).get("side") != c["side"]})
                return [], (f"strategy rule ALL: waiting for {', '.join(missing)} to agree "
                            f"within {window} candles ({window * 15} min)")
            passed = confirmed[:1]                 # ALL = one combined signal, not duplicates
            passed[0]["conflict"] = False
        if idea_on["news"] and news.news_blackout_now():
            return [], "high-impact news blackout"
        todays = self.today_signals()
        # limit orders that were never filled (EXPIRED) were not trades, so they don't use up the daily limit
        left_today = int(st["max_signals_per_day"]) - len([s for s in todays if s["status"] != "EXPIRED"])
        if left_today <= 0:
            return [], f"max signals per day reached ({st['max_signals_per_day']})"
        if sum((s["result_r"] or 0) for s in todays if s["result_r"] is not None) <= -float(st["daily_loss_limit_r"]):
            return [], f"daily loss limit reached (-{st['daily_loss_limit_r']}R)"
        max_open = int(st.get("max_open_trades", 1) or 1)
        n_open = len(db.q("SELECT id FROM signals WHERE status IN ('OPEN','TP1')"))
        free = max_open - n_open
        if free <= 0:
            return [], f"{n_open} trade(s) already open (max open trades = {max_open})"
        send = passed[:min(free, left_today)]
        note = f"sent {len(send)} signal(s): " + ", ".join(c["strategy"] for c in send)
        if len(send) < len(passed):
            note += f" – {len(passed) - len(send)} more qualified but max open trades / max per day was reached"
        return send, note

    def signal_mode(self, st: dict, force_paper: bool = False) -> str:
        """The Paper-mode switch decides PAPER vs LIVE; strategies the research could not validate get an extra tag."""
        mode = "PAPER" if (st.get("paper_mode") or force_paper) else "LIVE"
        return mode + (" · EXPERIMENTAL" if self.cfg.get("experimental") else "")

    def run_checks(self, c: dict, st: dict, idea_on: dict) -> tuple[list[dict], bool]:
        """Evaluates every idea for a candidate. Returns (checks for the message, passes the idea rule).
        Idea rule 'all': every ON idea must pass. Idea rule 'any': at least one ON idea must pass.
        News blackout is a safety rule and is never part of 'any' (it is checked separately in decide)."""
        r = self.ctx.iloc[-1]
        side, dist = c["side"], c["sl_dist"]
        atr = float(r.atr)
        entry = float(r.close) - side * 0.15 * atr if c["params"].entry == "limit" else float(r.close)
        g = c["grade"]
        res = {
            "ml_filter": (passes_min_grade(g, st["min_grade"]),
                          f"{c['p'] * 100:.0f}% chance of profit → grade {g or 'below B'} (minimum {st['min_grade']})"),
            "htf_trend": ideas.check_htf(r, side),
            "sr_room": ideas.check_sr(r, side, entry, dist),
            "rejection": ideas.check_rejection(r, side),
            "news": (True, "no high-impact USD news within 30 min"),
        }
        any_mode = st.get("idea_mode") == "any"
        checks = []
        for k, meta in ideas.IDEAS.items():
            passed, detail = res[k]
            checks.append({"key": k, "label": meta["label"], "on": idea_on[k], "ok": bool(passed), "detail": detail,
                           "required": idea_on[k] and (k == "news" or not any_mode)})
        quality = [ch for ch in checks if ch["key"] != "news" and ch["on"]]
        if not quality:
            ok = True                                   # no quality idea switched on -> strategy setup alone is enough
        elif any_mode:
            ok = any(ch["ok"] for ch in quality)
        else:
            ok = all(ch["ok"] for ch in quality)
        return checks, ok

    def reasons(self, side: int, strategy: str, p: float) -> list[str]:
        r = self.ctx.iloc[-1]
        word = "above" if side > 0 else "below"
        out = [STRATEGIES[strategy][1]]
        sma_ok = [n for n in (20, 50, 200) if (r.close - r[f"sma{n}"]) * side > 0]
        if sma_ok:
            out.append(f"Price {word} SMA {'/'.join(map(str, sma_ok))}")
        tr = {1: "bullish", -1: "bearish", 0: "neutral"}
        conf = [f"{n} {tr[int(r[c])]}" for n, c in (("1H", "h1_trend"), ("4H", "h4_trend"))]
        out.append("Higher timeframes: " + ", ".join(conf))
        out.append(f"RSI {r.rsi:.0f}, ADX {r.adx:.0f} ({'trending' if r.adx >= 20 else 'weak trend'})")
        sess = {0: "Asian", 1: "London", 2: "London-NY overlap", 3: "Late NY"}[int(r.session)]
        out.append(f"{sess} session, volatility {'high' if r.atr_pct > 0.8 else 'normal' if r.atr_pct > 0.3 else 'low'} (ATR {r.atr:.2f})")
        out.append(f"ML model: {p * 100:.0f}% historical chance this setup ends in profit")
        return out

    def news_block(self, side: int) -> dict:
        upcoming = [e for e in news.calendar() if 0 <= e["ts"] - datetime.now(timezone.utc).timestamp() <= 4 * 3600]
        sent = news.sentiment_summary()
        fac = news.factors()
        heads = news.headlines(3)
        return {"upcoming": upcoming[:4], "sentiment": sent, "factors": fac.get("notes", []),
                "headlines": [{"title": h["title"], "sentiment": h["sentiment"]} for h in heads]}

    async def create_signal(self, c: dict, st: dict, force_paper: bool = False) -> int:
        r = self.ctx.iloc[-1]
        side, dist, p, strat = c["side"], c["sl_dist"], c["p"], c["strategy"]
        ref, atr = float(r.close), float(r.atr)
        prm = c["params"]
        tp2_r = float(tp2_for(prm, [r.atr_pct])[0])          # fixed or volatility-adjusted TP2
        limit = prm.entry == "limit"
        if limit:                                             # limit order 0.15 ATR better than the close
            ref = ref - side * 0.15 * atr
            zone, skip = [ref, ref], ref
        else:
            zone = sorted([ref - side * 0.10 * atr, ref + side * 0.15 * atr])
            skip = ref + side * 0.35 * atr
        sl, tp1, tp2 = ref - side * dist, ref + side * dist, ref + side * tp2_r * dist
        upcoming_hi = news.upcoming_high_impact(within_min=120, before_min=0)
        rs = risk_score(p, side, r.h1_trend, r.h4_trend, int(r.in_lny), r.atr_pct, bool(upcoming_hi))
        lot = self.lot_for_owner(st)
        risk_usd = dist * 100 * lot
        reasons = self.reasons(side, strat, p)
        nb = await asyncio.to_thread(self.news_block, side)
        now = datetime.now(timezone.utc)
        valid_until = now + timedelta(minutes=30 if limit else int(st["signal_valid_minutes"]))
        mode = self.signal_mode(st, force_paper)
        sid = db.x("""INSERT INTO signals(created_at,bar_time,side,strategy,grade,prob,risk,entry,zone_lo,zone_hi,skip_level,
                      sl,tp1,tp2,valid_until,status,reasons,news,mode,lot,risk_usd,notes) VALUES
                      (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                   (db.now_iso(), str(self.ctx.index[-1]), side, strat, c["grade"] or "ML off", p, rs, ref, zone[0], zone[1], skip,
                    sl, tp1, tp2, valid_until.strftime("%Y-%m-%d %H:%M:%S"), "OPEN", json.dumps(reasons),
                    json.dumps(nb), mode, lot, risk_usd, json.dumps({"hold": prm.hold, "limit": limit, "tp2_r": tp2_r, "checks": c.get("checks", []),
                                "rules": STRATEGY_RULES.get(strat, ""), "idea_mode": st.get("idea_mode", "all"),
                                "also": c.get("also", []), "conflict": bool(c.get("conflict")),
                                "strategy_mode": st.get("strategy_mode", "any"), "confirmed_by": c.get("confirmed_by", []),
                                "source": self.source})))
        path = CHART_DIR / f"signal_{sid}.png"
        await asyncio.to_thread(render, self.ctx, path, f"XAU/USD 15m  -  {'BUY' if side > 0 else 'SELL'} #{sid}",
                                {"entry": ref, "sl": sl, "tp1": tp1, "tp2": tp2}, (-1, ref, side))
        db.x("UPDATE signals SET chart_path=? WHERE id=?", (str(path), sid))
        sig = db.q("SELECT * FROM signals WHERE id=?", (sid,))[0]
        if self.notifier and not self.in_quiet_hours(st):
            await self.notifier.broadcast("signal", self.signal_text(sig, st), photo=str(path), signal_id=sid,
                                          buttons=True)
        return sid

    def signal_text(self, s: dict, st: dict | None = None) -> str:
        st = st or db.get_settings()
        side = "BUY" if s["side"] > 0 else "SELL"
        dot = "🟢" if s["side"] > 0 else "🔴"
        t_ist = datetime.strptime(s["created_at"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).astimezone(IST)
        v_ist = datetime.strptime(s["valid_until"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).astimezone(IST)
        reasons = json.loads(s["reasons"] or "[]")
        nb = json.loads(s["news"] or "{}")
        inr = s["risk_usd"] * float(st.get("usd_inr", 88))
        skip_word = "above" if s["side"] > 0 else "below"
        limit = json.loads(s.get("notes") or "{}").get("limit", False)
        entry_lines = ([f"📍 <b>{side} LIMIT</b> at <b>{fmt(s['entry'])}</b> (place a limit order)"] if limit else
                       [f"📍 Entry zone: <b>{fmt(s['zone_lo'])} – {fmt(s['zone_hi'])}</b>"])
        valid_line = (f"⌛ Order valid until {v_ist:%H:%M} IST – cancel it if not filled by then" if limit else
                      f"⌛ Valid until {v_ist:%H:%M} IST – skip if price is {skip_word} {fmt(s['skip_level'])}")
        lines = [
            f"🟡 <b>{BOT_NAME.upper()}</b>",
            f"{dot} <b>{side} XAU/USD</b>  |  Grade <b>{s['grade']}</b>  |  15m  |  {t_ist:%H:%M} IST  |  {s['mode']}",
            "",
            *entry_lines,
            f"🛑 Stop loss: <b>{fmt(s['sl'])}</b>",
            f"🎯 TP1: <b>{fmt(s['tp1'])}</b>  (close 50%, move SL to entry)",
            f"🎯 TP2: <b>{fmt(s['tp2'])}</b>",
            valid_line,
            "",
            f"📊 Risk score: <b>{s['risk']}/100 ({risk_label(s['risk'])})</b>",
            f"🤖 Model confidence: <b>{s['prob'] * 100:.0f}%</b>",
            f"💰 Your lot (discipline rule): <b>{s['lot']}</b> → risk ≈ ${s['risk_usd']:.2f} (₹{inr:,.0f})",
            "",
        ] + self.why_lines(s) + ["", "📈 <b>Market context</b>"] + [f"• {html.escape(x)}" for x in reasons[1:] if not x.startswith("ML model")] + \
            ["", "📰 <b>News & factors</b>"]
        sent = nb.get("sentiment", {})
        if sent:
            lines.append(f"• Headline sentiment: {sent.get('bias', 'neutral')} ({sent.get('bullish', 0)} bullish / {sent.get('bearish', 0)} bearish)")
        for f in nb.get("factors", [])[:2]:
            lines.append(f"• {html.escape(f)}")
        for h in nb.get("headlines", [])[:2]:
            lines.append(f"• [{h['sentiment']}] {html.escape(h['title'][:110])}")
        ups = nb.get("upcoming", [])
        if ups:
            for e in ups[:2]:
                t = datetime.fromtimestamp(e["ts"], timezone.utc).astimezone(IST)
                lines.append(f"• ⚠️ {e['impact']} impact: {html.escape(e['title'])} at {t:%H:%M} IST")
        else:
            lines.append("• No high-impact USD news in the next 4 hours")
        src = json.loads(s.get("notes") or "{}").get("source", "")
        if "GC=F" in src or "futures" in src.lower():
            lines += ["", "⚠️ <b>Prices are COMEX gold futures (GC=F), not spot XAU/USD.</b> Futures usually trade "
                          "$10–30 above your broker's price. Check the difference on your broker's chart and shift "
                          "entry, SL, TP1 and TP2 by the same amount. (Connect MT5 or TwelveData to fix this.)"]
        lines += ["", "Place SL and TP in your broker app immediately after entry."]
        return "\n".join(lines)

    def why_lines(self, s: dict) -> list[str]:
        """'Why this signal': strategy + rule, ML probability, and every idea (passed / off)."""
        notes = json.loads(s.get("notes") or "{}")
        name = s["strategy"].replace("_", " ").title()
        rule = notes.get("rules") or STRATEGY_RULES.get(s["strategy"], "")
        checks = notes.get("checks", [])
        any_mode = notes.get("idea_mode") == "any"
        passed = [ch["label"] for ch in checks if ch["on"] and ch["ok"] and ch["key"] != "news"]
        out = ["🧠 <b>Why this signal</b>",
               f"📌 Strategy: <b>{html.escape(name)}</b>",
               f"   <i>{html.escape(rule)}</i>",
               f"🤖 ML model: <b>{s['prob'] * 100:.0f}%</b> chance of profit → grade <b>{html.escape(str(s['grade']))}</b>"]
        if checks:
            out.append(f"💡 Ideas that passed: <b>{html.escape(', '.join(passed)) if passed else 'none switched on'}</b>")
            out.append("📏 Idea rule: " + ("<b>ANY</b> – at least one ON idea must pass" if any_mode
                                          else "<b>ALL</b> – every ON idea must pass"))
        for ch in checks:
            if not ch["on"]:
                out.append(f"⚪ {html.escape(ch['label'])}: off")
            elif ch["ok"]:
                out.append(f"✅ {html.escape(ch['label'])}: {html.escape(ch['detail'])}")
            else:
                note = " <i>(not required – ANY rule)</i>" if not ch.get("required", True) else ""
                out.append(f"❌ {html.escape(ch['label'])}: {html.escape(ch['detail'])}{note}")
        if notes.get("strategy_mode") == "all":
            conf = notes.get("confirmed_by", [])
            parts = [f"{x['strategy'].replace('_', ' ')} {'BUY' if x['side'] > 0 else 'SELL'}"
                     f" ({'this candle' if x.get('bars_ago', 0) == 0 else str(x['bars_ago'] * 15) + ' min ago'})" for x in conf]
            out.append("🤝 Strategy rule: <b>ALL</b> – confirmed by " + (html.escape(", ".join(parts)) if parts else "the only ON strategy"))
        else:
            out.append("🧩 Strategy rule: <b>ANY</b> – each ON strategy can send its own signal")
        also = notes.get("also", [])
        if also:
            parts = [f"{a['strategy'].replace('_', ' ')} {'BUY' if a['side'] > 0 else 'SELL'}"
                     f"{'' if a['sent'] else ' (blocked by ideas)'}" for a in also]
            out.append("🔁 Also triggered on this candle: " + html.escape(", ".join(parts)))
        if notes.get("conflict"):
            out.append("⚠️ <b>Strategies disagree on direction</b> (one says BUY, another SELL) – consider skipping both.")
        return out

    # ------------------------------------------------------------ tracking
    @staticmethod
    def replay(s: dict, bars: pd.DataFrame, price: float | None) -> tuple[str, float | None, str | None]:
        """Re-simulate a signal on bars after it (same rules as the backtest, worst case on ties)."""
        side, entry, sl, tp1, tp2 = s["side"], s["entry"], s["sl"], s["tp1"], s["tp2"]
        dist = abs(entry - sl)
        start = pd.Timestamp(s["bar_time"]) + BAR
        b = bars[bars.index >= start]
        hi, lo = list(b.high), list(b.low)
        times = list(b.index + BAR)
        if price is not None:
            hi.append(price), lo.append(price), times.append(pd.Timestamp.now(tz="UTC").tz_localize(None))
        notes = json.loads(s.get("notes") or "{}")
        if notes.get("limit"):
            # limit order: wait for the fill (max 30 min), otherwise the signal expires with no trade
            deadline = start + pd.Timedelta(minutes=30)
            k = next((i for i, (h, l, t) in enumerate(zip(hi, lo, times))
                      if t - BAR <= deadline and ((l <= entry) if side > 0 else (h >= entry))), None)
            if k is None:
                now = pd.Timestamp.now(tz="UTC").tz_localize(None)
                return ("EXPIRED", None, None) if now > deadline + BAR else ("OPEN", None, None)
            hi, lo, times = hi[k:], lo[k:], times[k:]
        stage = "OPEN"
        for h, l, t in zip(hi, lo, times):
            fav, adv = (h, l) if side > 0 else (l, h)
            if stage == "OPEN":
                if (adv <= sl) if side > 0 else (adv >= sl):
                    return "SL", -1.0, str(t)
                if (fav >= tp1) if side > 0 else (fav <= tp1):
                    stage = "TP1"
                    if (fav >= tp2) if side > 0 else (fav <= tp2):
                        return "TP2", 0.5 + 0.5 * abs(tp2 - entry) / dist, str(t)
                    continue
            else:
                if (adv <= entry) if side > 0 else (adv >= entry):
                    return "BE", 0.5, str(t)
                if (fav >= tp2) if side > 0 else (fav <= tp2):
                    return "TP2", 0.5 + 0.5 * abs(tp2 - entry) / dist, str(t)
        hold = json.loads(s.get("notes") or "{}").get("hold", MAX_HOLD_BARS)
        held = (pd.Timestamp.now(tz="UTC").tz_localize(None) - start) >= pd.Timedelta(minutes=15 * hold)
        if held and price is not None:
            mtm = (price - entry) * side / dist
            return ("TP1_TIME" if stage == "TP1" else "TIME"), (0.5 + 0.5 * mtm if stage == "TP1" else mtm), db.now_iso()
        return stage, None, None

    async def track_open(self) -> None:
        if self.ctx is None:
            return
        for s in db.q("SELECT * FROM signals WHERE status IN ('OPEN','TP1')"):
            new, r, t = self.replay(s, self.ctx, self.price)
            notes = json.loads(s["notes"] or "{}")
            if new != s["status"]:
                if r is not None:
                    db.x("UPDATE signals SET status=?, result_r=?, closed_at=? WHERE id=?", (new, round(r, 3), t, s["id"]))
                else:
                    db.x("UPDATE signals SET status=? WHERE id=?", (new, s["id"]))
                await self.send_update(s, new, r)
            elif s["status"] == "OPEN" and not notes.get("expired") and not notes.get("limit"):
                vu = datetime.strptime(s["valid_until"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
                if datetime.now(timezone.utc) > vu:
                    notes["expired"] = True
                    db.x("UPDATE signals SET notes=? WHERE id=?", (json.dumps(notes), s["id"]))
                    beyond = self.price is not None and (self.price - s["skip_level"]) * s["side"] > 0
                    if beyond and self.notifier:
                        await self.notifier.broadcast("updates", f"⌛ <b>Signal #{s['id']} entry window closed.</b>\n"
                                                      f"Price {fmt(self.price)} is beyond the skip level – if you have NOT entered yet, don't enter now.",
                                                      signal_id=s["id"])
            if s["status"] in ("OPEN", "TP1") and not notes.get("news_warned"):
                ev = news.upcoming_high_impact(within_min=30, before_min=0)
                if ev and self.notifier:
                    notes["news_warned"] = True
                    db.x("UPDATE signals SET notes=? WHERE id=?", (json.dumps(notes), s["id"]))
                    await self.notifier.broadcast("news", f"⚠️ <b>High-impact news in &lt;30 min:</b> {html.escape(ev[0]['title'])}\n"
                                                  f"Signal #{s['id']} is still open – consider closing or tightening your stop.",
                                                  signal_id=s["id"])

    async def send_update(self, s: dict, new: str, r: float | None) -> None:
        if not self.notifier:
            return
        n = s["id"]
        hrs = json.loads(s.get("notes") or "{}").get("hold", MAX_HOLD_BARS) * 15 / 60
        msgs = {
            "TP1": f"✅ <b>TP1 hit – signal #{n}</b>\nClose 50% of the position and move your stop loss to entry ({fmt(s['entry'])}). The rest is now risk-free.",
            "TP2": f"🎯 <b>TP2 hit – signal #{n}</b>\nTrade complete. Result: <b>{r:+.2f}R</b>" if r is not None else "",
            "SL": f"❌ <b>Stop loss hit – signal #{n}</b>\nResult: <b>-1R</b>. Losses are part of the process – no revenge trading.",
            "BE": f"🟡 <b>Signal #{n} closed at entry after TP1</b>\nResult: <b>+0.5R</b> (TP1 half).",
            "TIME": f"⏱ <b>Signal #{n}: {hrs:.0f} hours passed</b> – close the trade at market. Result ≈ <b>{(r or 0):+.2f}R</b>.",
            "EXPIRED": f"⌛ <b>Signal #{n}: limit order not filled</b> – cancel the order. No trade.",
            "TP1_TIME": f"⏱ <b>Signal #{n}: {hrs:.0f} hours passed</b> – close the remaining half at market. Result ≈ <b>{(r or 0):+.2f}R</b>.",
        }
        txt = msgs.get(new)
        if txt:
            await self.notifier.broadcast("updates", txt, signal_id=n)
        if new not in ("OPEN", "TP1", "EXPIRED"):
            await self.notifier.ask_discipline(n)

    # ------------------------------------------------------------ scheduled messages
    # ------------------------------------------------------------ monthly retraining
    retrain_proc = None
    retrain_started = None

    async def start_retrain(self) -> bool:
        """Runs scripts/monthly_update.py in a separate process (website and bot keep working)."""
        if self.retrain_proc is not None and self.retrain_proc.returncode is None:
            return False
        import sys
        from .config import ROOT
        self.retrain_proc = await asyncio.create_subprocess_exec(
            sys.executable, str(ROOT / "scripts" / "monthly_update.py"), cwd=str(ROOT),
            stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
        self.retrain_started = datetime.now(timezone.utc)
        asyncio.create_task(self._after_retrain())
        return True

    async def _after_retrain(self) -> None:
        await self.retrain_proc.wait()
        self.load_model()
        try:
            from .config import RESULTS_DIR
            s = json.loads((RESULTS_DIR / "last_retrain.json").read_text())
        except Exception:
            s = {"ok": False, "error": "no summary"}
        if self.notifier:
            if s.get("ok"):
                txt = (f"🔄 <b>Monthly retraining complete</b>\nData until {s.get('data_end', '?')[:10]} · strategies: "
                       f"{', '.join(s.get('selected', []))}\nOut-of-sample: {s.get('oos_trades')} trades, "
                       f"{(s.get('oos_expectancy_r') or 0):+.3f}R/trade, PF {s.get('oos_profit_factor')}\n"
                       f"Mode: {'EXPERIMENTAL (paper)' if s.get('experimental') else 'validated'} · new report on the website.")
            else:
                txt = f"⚠️ Monthly retraining failed: {html.escape(str(s.get('error', ''))[:300])}"
            for r in db.recipients(active_only=True):
                if r["is_owner"]:
                    await self.notifier.send(r["chat_id"], txt)

    async def maybe_retrain(self) -> None:
        """First Saturday/Sunday of each month (market closed) if the last run is from an older month."""
        if not db.get_settings().get("auto_retrain", True):
            return
        now = datetime.now(timezone.utc)
        month = now.strftime("%Y-%m")
        if now.weekday() >= 5 and now.day <= 7 and db.get_settings().get("last_retrain_month") != month:
            db.set_setting("last_retrain_month", month)
            await self.start_retrain()

    async def scheduled(self) -> None:
        now = datetime.now(timezone.utc)
        if now.weekday() >= 5:
            await self.maybe_retrain()
            return
        if not self.notifier:
            return
        st = db.get_settings()
        day = now.strftime("%Y-%m-%d")
        jobs = [("briefing_london", 6, 45, "briefing"), ("briefing_ny", 12, 45, "briefing"), ("daily_summary", 21, 5, "daily")]
        for key, h, m, alert in jobs:
            due = now.replace(hour=h, minute=m, second=0, microsecond=0)
            if due <= now < due + timedelta(minutes=45) and st.get(f"last_{key}") != day:
                if alert == "briefing" and self.ctx is None:
                    continue                         # no market data yet - try again next cycle, inside the window
                try:
                    txt = self.daily_summary() if alert == "daily" else await asyncio.to_thread(self.briefing, key)
                    await self.notifier.broadcast(alert, txt)
                    db.set_setting(f"last_{key}", day)   # only marked as done once it was actually sent
                except Exception as e:
                    print(f"{key} failed, will retry:", e, flush=True)

    def briefing(self, key: str) -> str:
        r = self.ctx.iloc[-1]
        tr = {1: "bullish", -1: "bearish", 0: "neutral"}
        sess = "London" if "london" in key else "New York"
        ev = [e for e in news.calendar() if 0 <= e["ts"] - datetime.now(timezone.utc).timestamp() <= 10 * 3600]
        bias = "bullish" if r.h4_trend > 0 and r.h1_trend >= 0 else "bearish" if r.h4_trend < 0 and r.h1_trend <= 0 else "mixed – be selective"
        lines = [f"🌅 <b>{sess} session briefing</b> – {BOT_NAME}", "",
                 f"Price: <b>{fmt(self.price or r.close)}</b>   Bias: <b>{bias}</b>",
                 f"Trend 15m/1H/4H: {('up' if r.close > r.sma200 else 'down')}/{tr[int(r.h1_trend)]}/{tr[int(r.h4_trend)]}",
                 f"Previous day high/low: {fmt(r.pdh)} / {fmt(r.pdl)}"]
        if not np.isnan(r.asia_high):
            lines.append(f"Asian range: {fmt(r.asia_low)} – {fmt(r.asia_high)}")
        lines.append(f"Volatility (ATR 15m): {r.atr:.2f}")
        lines.append("Active strategies: " + (", ".join(s.replace("_", " ") for s in self.active_strategies()) or "none switched on"))
        lines.append("")
        lines.append("<b>News today</b>" if ev else "No high/medium-impact USD news in the next 10 h.")
        for e in ev[:5]:
            t = datetime.fromtimestamp(e["ts"], timezone.utc).astimezone(IST)
            lines.append(f"• {t:%H:%M} IST – {html.escape(e['title'])} ({e['impact']})")
        for f in news.factors().get("notes", []):
            lines.append(f"• {html.escape(f)}")
        return "\n".join(lines)

    def daily_summary(self) -> str:
        sigs = self.today_signals()
        closed = [s for s in sigs if s["result_r"] is not None]
        tot = sum(s["result_r"] for s in closed)
        d = db.discipline_count()
        lines = [f"📒 <b>Daily summary</b> – trading day {datetime.now(timezone.utc):%d %b %Y}", "",
                 f"Signals today: {len(sigs)}   Closed: {len(closed)}   Result: <b>{tot:+.2f}R</b>"]
        for s in sigs:
            lines.append(f"• #{s['id']} {'BUY' if s['side'] > 0 else 'SELL'} {s['grade']} – {s['status']}"
                         + (f" ({s['result_r']:+.2f}R)" if s["result_r"] is not None else ""))
        lines.append(f"\nDiscipline: <b>{d['disciplined']} / 15</b> disciplined trades")
        return "\n".join(lines)

    # ------------------------------------------------------------ the ML model's own view (for the AI)
    def model_view(self) -> str:
        """Exactly what the bot's strategies + ML model see on the last closed 15m candle,
        including how close each active setup is to triggering."""
        if self.ctx is None:
            return "BOT MODEL VIEW: live data not loaded."
        if not self.ready:
            return "BOT MODEL VIEW: model not trained."
        r = self.ctx.iloc[-1]
        last = self.ctx.index[-1]
        now = datetime.now(timezone.utc)
        tr = {1: "bullish", -1: "bearish", 0: "neutral"}
        thr = self.cfg.get("thresholds", {})
        active = self.active_strategies()
        L = ["BOT MODEL VIEW (computed by the bot's strategies and its trained ML model on live XAU/USD 15m data – this is the ONLY source "
             "of the bot's signals):",
             f"Last closed candle {last} UTC, close {r.close:.2f}, ATR {r.atr:.2f}. 1H trend {tr[int(r.h1_trend)]}, 4H trend {tr[int(r.h4_trend)]}.",
             f"Key levels: SMA20 {r.sma20:.2f} | SMA50 {r.sma50:.2f} | SMA200 {r.sma200:.2f} | prev-day high {r.pdh:.2f} / low {r.pdl:.2f}"
             + (f" | Asian range {r.asia_low:.2f}-{r.asia_high:.2f}" if not np.isnan(r.asia_high) else ""),
             f"Grades: A+ >= {thr.get('A+')} (and 1H+4H agree, London/NY session), A >= {thr.get('A')}, B >= {thr.get('B')}; "
             f"signals sent at grade {db.get_settings().get('min_grade')} or better. Market {'open' if market_open() else 'CLOSED'}."]
        try:
            cands = self.evaluate_last_bar()
        except Exception:
            cands = []
        if cands:
            for c in cands:
                rs = risk_score(c["p"], c["side"], r.h1_trend, r.h4_trend, int(r.in_lny), r.atr_pct)
                L.append(f"TRIGGERED on this candle: {c['strategy']} {'BUY' if c['side'] > 0 else 'SELL'} – ML probability "
                         f"{c['p'] * 100:.0f}%, grade {c['grade'] or 'below B (rejected)'}, risk score {rs}/100, stop distance {c['sl_dist']:.2f}.")
        else:
            L.append("TRIGGERED on this candle: nothing – no active strategy has a setup right now, so the model has NOT approved any trade.")
        for s in active:
            p = self.all_params[s]
            L.append(f"- {s} (session {p['session']}, HTF filter {'on' if p.get('htf') else 'off'}, {p.get('entry', 'market')} entry, "
                     f"TP2 {'auto' if not p['tp2_r'] else str(p['tp2_r']) + 'R'}, max hold {p['hold'] // 4}h): {STRATEGY_RULES[s]}")
            L.append("  status: " + self._proximity(s, r, now))
        L.append("Common rules: " + COMMON_RULES)
        return "\n".join(L)

    def _proximity(self, s: str, r, now: datetime) -> str:
        mins = now.hour * 60 + now.minute
        htf = lambda side: (r.h1_trend == side and r.h4_trend == side)
        if s == "london_breakout":
            in_win = 7 * 60 <= mins < 10 * 60 and now.weekday() < 5
            if np.isnan(r.asia_high):
                return "Asian range not formed yet (forms 05:30-12:30 IST); window 12:30-15:30 IST."
            width = (r.asia_high - r.asia_low) / r.atr
            today = self.ctx[(self.ctx.index.floor("D") == self.ctx.index[-1].floor("D")) & (self.ctx.index.hour >= 7)]
            done_up = bool((today.close > r.asia_high).any())
            done_dn = bool((today.close < r.asia_low).any())
            parts = [f"window {'OPEN' if in_win else 'closed'} (12:30-15:30 IST)", f"range width {width:.1f} ATR "
                     f"({'ok' if 1 <= width <= 8 else 'outside 1-8, no trade today'})",
                     f"BUY needs a close above {r.asia_high:.2f} ({r.asia_high - r.close:+.2f} away), 1H+4H bullish: {'yes' if htf(1) else 'no'}",
                     f"SELL needs a close below {r.asia_low:.2f} ({r.asia_low - r.close:+.2f} away), 1H+4H bearish: {'yes' if htf(-1) else 'no'}"]
            if done_up or done_dn:
                parts.append("a breakout close already happened today" )
            return "; ".join(parts)
        if s == "sma_cross":
            sess = self.all_params[s]["session"]
            win = {"overlap": (12, 17, "17:30-22:30 IST"), "london": (7, 12, "12:30-17:30 IST"),
                   "lny": (7, 20, "12:30-01:30 IST"), "all": (0, 24, "all hours")}[sess]
            in_win = win[0] * 60 <= mins < win[1] * 60 and now.weekday() < 5
            gap = (r.sma20 - r.sma50) / r.atr
            side_needed = -1 if gap > 0 else 1
            above200 = r.close > r.sma200
            ok200 = (side_needed > 0 and above200) or (side_needed < 0 and not above200)
            return (f"window {'OPEN' if in_win else 'closed'} ({win[2]}); SMA20 is {abs(gap):.2f} ATR {'above' if gap > 0 else 'below'} SMA50, "
                    f"so the next cross would be a {'SELL' if side_needed < 0 else 'BUY'}; price is {'above' if above200 else 'below'} SMA200 "
                    f"({'consistent' if ok200 else 'NOT consistent'} with that direction); 1H+4H agree with it: {'yes' if htf(side_needed) else 'no'}")
        return "see rules above"

    # ------------------------------------------------------------ context for the AI
    def context_text(self) -> str:
        if self.ctx is None:
            return "Live data not loaded yet."
        r = self.ctx.iloc[-1]
        tr = {1: "bullish", -1: "bearish", 0: "neutral"}
        last = db.q("SELECT * FROM signals ORDER BY id DESC LIMIT 3")
        perf = db.q("SELECT COUNT(*) n, SUM(result_r) r, SUM(result_r>0) w FROM signals WHERE result_r IS NOT NULL")[0]
        d = db.discipline_count()
        parts = [
            f"Time UTC: {datetime.now(timezone.utc):%Y-%m-%d %H:%M}, market {'open' if market_open() else 'closed'}, source {self.source}",
            f"XAU/USD price {self.price}. Last closed 15m bar {self.ctx.index[-1]} O{r.open:.2f} H{r.high:.2f} L{r.low:.2f} C{r.close:.2f}",
            f"SMA20 {r.sma20:.2f}, SMA50 {r.sma50:.2f}, SMA200 {r.sma200:.2f}, RSI {r.rsi:.1f}, ADX {r.adx:.1f}, ATR {r.atr:.2f}",
            f"1H trend {tr[int(r.h1_trend)]}, 4H trend {tr[int(r.h4_trend)]}, prev day H/L {r.pdh:.2f}/{r.pdl:.2f}",
            f"Recent 15m closes: {', '.join(f'{v:.2f}' for v in self.ctx.close.tail(8))}",
            f"Bot performance (live/paper): {perf['n']} closed signals, total {(perf['r'] or 0):.2f}R, wins {perf['w'] or 0}",
            f"Discipline: {d['disciplined']}/15 disciplined trades (lot 0.01 until 15).",
            f"Active strategies: {self.cfg.get('selected')}, thresholds {self.cfg.get('thresholds')}",
        ]
        for s in last:
            parts.append(f"Signal #{s['id']} {s['created_at']} {'BUY' if s['side'] > 0 else 'SELL'} grade {s['grade']} entry {s['entry']:.2f} "
                         f"SL {s['sl']:.2f} TP1 {s['tp1']:.2f} TP2 {s['tp2']:.2f} status {s['status']} result {s['result_r']}; "
                         f"reasons: {'; '.join(json.loads(s['reasons'] or '[]'))}")
        try:
            ev = news.calendar()[:6]
            parts.append("Calendar: " + "; ".join(f"{e['time_utc']} UTC {e['title']} ({e['impact']})" for e in ev))
            parts.append("Headlines: " + " | ".join(f"[{h['sentiment']}] {h['title']}" for h in news.headlines(6)))
            parts.append("Factors: " + "; ".join(news.factors().get("notes", [])))
        except Exception:
            pass
        try:
            parts.append("")
            parts.append(self.model_view())
        except Exception as e:
            parts.append(f"BOT MODEL VIEW unavailable: {e}")
        return "\n".join(parts)
