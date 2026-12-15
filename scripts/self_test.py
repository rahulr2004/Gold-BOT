"""Self-test: checks the whole website + bot logic WITHOUT touching your real database or Telegram.

    .venv\\Scripts\\python.exe scripts\\self_test.py

It uses a temporary database filled with sample signals, then checks:
  1. every page template parses (catches the "Internal Server Error" kind of bug)
  2. every page and API returns 200 OK
  3. signal tracking logic (TP1 / TP2 / break-even / stop loss / limit expiry)
  4. Telegram message building ("Why this signal", length limits)
  5. the strategy / idea switches
Prints PASS / FAIL for each check and exits with code 1 if anything failed.
"""
import json
import os
import secrets
import sys
import tempfile
import traceback
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
TMP = Path(tempfile.mkdtemp(prefix="goldbot_selftest_"))
os.environ["DB_PATH"] = str(TMP / "selftest.db")
os.environ["ADMIN_PASSWORD"] = secrets.token_hex(8)
os.environ["TELEGRAM_BOT_TOKEN"] = ""          # never contact Telegram
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from goldbot import db, ideas  # noqa: E402

RESULTS: list[tuple[str, bool, str]] = []


def check(name, fn):
    try:
        out = fn()
        RESULTS.append((name, True, "" if out is None else str(out)))
    except Exception as e:
        RESULTS.append((name, False, f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}"))


# ---------------------------------------------------------------- 1. templates
def t_templates():
    from jinja2 import Environment, FileSystemLoader
    env = Environment(loader=FileSystemLoader(str(ROOT / "goldbot" / "web" / "templates")))
    names = sorted(p.name for p in (ROOT / "goldbot" / "web" / "templates").glob("*.html"))
    for n in names:
        env.get_template(n)
    return f"{len(names)} templates parse"


# ---------------------------------------------------------------- sample data
def seed():
    db.init()
    db.add_recipient("Owner", "1", "person", 1)
    base = pd.Timestamp("2026-10-01 08:00")
    for i, (status, r) in enumerate([("TP2", 2.0), ("SL", -1.0), ("BE", 0.5), ("TIME", 0.3), ("EXPIRED", None), ("OPEN", None)]):
        t = base + pd.Timedelta(days=i)
        notes = {"hold": 32, "limit": i % 2 == 0, "checks": [
            {"key": "ml_filter", "label": "Machine-learning model filter", "on": True, "ok": True, "detail": "x"},
            {"key": "sr_room", "label": "Support / resistance room to TP1", "on": False, "ok": True, "detail": "x"}]}
        db.x("""INSERT INTO signals(created_at,bar_time,side,strategy,grade,prob,risk,entry,zone_lo,zone_hi,skip_level,sl,tp1,tp2,
                valid_until,status,result_r,reasons,news,mode,lot,risk_usd,notes) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
             (str(t), str(t - pd.Timedelta(minutes=15)), 1, "london_breakout", "A", 0.5, 40, 4000, 3999, 4001, 4002, 3990, 4010,
              4030, str(t + pd.Timedelta(minutes=30)), status, r, json.dumps(["desc", "Price above SMA 20", "ML model: 50%"]),
              json.dumps({"headlines": [{"title": "Gold <test> & co", "sentiment": "neutral"}]}), "PAPER", 0.01, 10, json.dumps(notes)))


# ---------------------------------------------------------------- 2. pages + APIs
def t_routes():
    from fastapi.testclient import TestClient
    from goldbot.web import app as A
    c = TestClient(A.app, raise_server_exceptions=False)
    r = c.post("/login", data={"username": "admin", "password": os.environ["ADMIN_PASSWORD"]}, follow_redirects=False)
    assert r.status_code == 303, f"login failed {r.status_code}"
    urls = ["/", "/chart", "/signals", "/history", "/backtest", "/model", "/news", "/assistant", "/telegram", "/discipline",
            "/settings", "/report", "/api/status", "/api/bars?n=50", "/api/history?start=2025-06-01&tf=4h", "/api/signals",
            "/api/compare", "/api/research", "/api/equity", "/api/recipients", "/api/discipline", "/api/settings", "/api/chat",
            "/api/strategy_stats", "/api/retrain"]
    bad = [f"{u} -> {c.get(u).status_code}" for u in urls if c.get(u).status_code != 200]
    assert not bad, "; ".join(bad)
    # settings round-trip for the switches
    assert c.post("/api/settings", json={"strategy_on": {"london_breakout": True}, "ideas": {"rejection": True}}).status_code == 200
    s = c.get("/api/settings").json()
    assert s["ideas"]["rejection"] is True and s["strategy_on"]["london_breakout"] is True
    # signals API exposes the 'why' checks
    sig = c.get("/api/signals").json()
    assert sig and "checks" in sig[0]
    # invalid backtest input is rejected cleanly (400, not a crash)
    assert c.post("/api/backtest", json={"strategy": "nope"}).status_code == 400
    # unauthenticated access is blocked
    c2 = TestClient(A.app, raise_server_exceptions=False)
    assert c2.get("/api/status").status_code == 401
    return f"{len(urls)} pages/APIs OK, settings + auth OK"


# ---------------------------------------------------------------- 3. tracking logic
def t_tracking():
    from goldbot.engine import Engine
    idx = pd.date_range("2026-10-01 08:15", periods=6, freq="15min")
    base = {"side": 1, "entry": 4000.0, "sl": 3990.0, "tp1": 4010.0, "tp2": 4030.0, "bar_time": "2026-10-01 08:00:00",
            "notes": json.dumps({"hold": 9999})}

    def bars(highs, lows):
        return pd.DataFrame({"open": 4000.0, "high": highs, "low": lows, "close": 4000.0}, index=idx[:len(highs)])

    assert Engine.replay(base, bars([4011, 4031], [3995, 4005]), None)[0] == "TP2"
    assert Engine.replay(base, bars([4011, 4005], [3995, 3999]), None)[:2] == ("BE", 0.5)
    assert Engine.replay(base, bars([4005], [3989]), None)[:2] == ("SL", -1.0)
    assert Engine.replay(base, bars([4011], [3989]), None)[0] == "SL", "same-candle SL+TP must count as SL (worst case)"
    lim = dict(base, notes=json.dumps({"hold": 9999, "limit": True}))
    assert Engine.replay(lim, bars([4010, 4010, 4010], [4001, 4001, 4001]), None)[0] == "EXPIRED"
    return "TP2 / BE / SL / worst-case / limit expiry all correct"


# ---------------------------------------------------------------- 4. telegram message
def t_message():
    from goldbot.engine import Engine
    e = Engine()
    s = db.q("SELECT * FROM signals ORDER BY id LIMIT 1")[0]
    txt = e.signal_text(s)
    assert "Why this signal" in txt and "Stop loss" in txt and "TP2" in txt
    assert "&lt;test&gt;" in txt, "headline HTML must be escaped"
    assert len(txt) < 4096
    return f"message OK ({len(txt)} chars)"


# ---------------------------------------------------------------- 5. ideas
def t_ideas():
    row = pd.Series({"close": 4000.0, "high": 4004.0, "low": 3990.0, "atr": 5.0, "h1_trend": 1, "h4_trend": 1,
                     "pdh": 4012.0, "pdl": 3950.0, "asia_high": float("nan"), "asia_low": float("nan"),
                     "roll20_high": 4030.0, "roll20_low": 3980.0})
    assert ideas.check_htf(row, 1)[0] and not ideas.check_htf(row, -1)[0]
    assert ideas.check_rejection(row, 1)[0] and not ideas.check_rejection(row, -1)[0]
    ok, detail = ideas.check_sr(row, 1, 4000.0, 10.0)
    assert ok, detail                                   # next resistance 4012 = 1.2R away
    assert not ideas.check_sr(row, 1, 4000.0, 20.0)[0]  # 0.6R away -> blocked
    assert set(ideas.merged({}).keys()) == set(ideas.IDEAS)
    return "trend / rejection / support-resistance checks correct"


# ---------------------------------------------------------------- 6. every Settings switch really works
def t_switches():
    import asyncio

    from goldbot import news
    from goldbot.engine import Engine
    from goldbot.strategies import STRATEGIES, Params

    db.x("DELETE FROM signals")                    # clean slate for the decision tests
    e = Engine()
    e.cfg = {"selected": ["london_breakout", "sma_cross"], "thresholds": {"A+": .52, "A": .46, "B": .42}, "experimental": False}
    e.all_params = {s: {"strategy": s} for s in STRATEGIES}
    # a "perfect" BUY candle: trend up, closes near its high, lots of room above
    good = {"close": 4000.0, "open": 3993.0, "high": 4001.0, "low": 3990.0, "atr": 5.0, "h1_trend": 1, "h4_trend": 1,
            "pdh": 4100.0, "pdl": 3900.0, "asia_high": float("nan"), "asia_low": float("nan"),
            "roll20_high": 4100.0, "roll20_low": 3950.0, "in_lny": 1, "atr_pct": .5}
    e.ctx = pd.DataFrame([good], index=[pd.Timestamp("2026-11-09 08:00")])

    def cand(grade="A"):
        return {"strategy": "london_breakout", "params": Params("london_breakout"), "side": 1, "sl_dist": 10.0,
                "p": 0.5, "grade": grade}

    def base(**kw):
        s = {"paused": False, "min_grade": "A", "max_signals_per_day": 5, "daily_loss_limit_r": 2.0,
             "ideas": {"ml_filter": True, "htf_trend": False, "sr_room": False, "rejection": False, "news": True}}
        s.update(kw)
        return s

    def sent(st, c=None, row=None):
        if row is not None:
            e.ctx = pd.DataFrame([{**good, **row}], index=[pd.Timestamp("2026-11-09 08:00")])
        else:
            e.ctx = pd.DataFrame([good], index=[pd.Timestamp("2026-11-09 08:00")])
        to_send, why = e.decide([c or cand()], st)
        return bool(to_send), why

    real_blackout = news.news_blackout_now
    news.news_blackout_now = lambda: False
    try:
        done = []
        # kill switch
        assert sent(base())[0], "baseline signal should be sent"
        assert not sent(base(paused=True))[0], "kill switch ON must block"
        done.append("kill switch")
        # each strategy switch
        for s in STRATEGIES:
            db.set_setting("strategy_on", {x: (x == s) for x in STRATEGIES})
            assert e.active_strategies() == [s], f"strategy switch {s}"
        db.set_setting("strategy_on", {})
        assert e.active_strategies() == ["sma_cross", "london_breakout"], "default = research-selected strategies"
        done.append(f"{len(STRATEGIES)} strategy switches")
        # ML filter + minimum grade
        ideas_on = base()["ideas"]
        assert not sent(base(), cand("B"))[0], "ML filter ON must block grade B when minimum is A"
        assert sent(base(ideas={**ideas_on, "ml_filter": False}), cand("B"))[0], "ML filter OFF must allow grade B"
        assert sent(base(min_grade="B"), cand("B"))[0], "minimum grade B must allow grade B"
        assert not sent(base(min_grade="A+"), cand("A"))[0], "minimum grade A+ must block grade A"
        assert sent(base(min_grade="A+"), cand("A+"))[0], "minimum grade A+ must allow grade A+"
        done.append("ML filter + minimum grade")
        # extra ideas: blocked when ON, allowed when OFF
        cases = {"htf_trend": {"h1_trend": -1}, "rejection": {"close": 3992.0},
                 "sr_room": {"roll20_high": 4004.0}}
        for idea, bad in cases.items():
            on = base(ideas={**ideas_on, idea: True})
            off = base(ideas={**ideas_on, idea: False})
            assert sent(on)[0], f"{idea} ON must allow a setup that passes it"
            assert not sent(on, row=bad)[0], f"{idea} ON must block a setup that fails it"
            assert sent(off, row=bad)[0], f"{idea} OFF must not block"
        done.append("trend / S-R / rejection ideas")
        # idea rule ANY: one passing idea is enough; ALL: every ON idea must pass
        two = {**ideas_on, "ml_filter": True, "rejection": True}
        assert not sent(base(ideas=two), cand("B"))[0], "ALL: grade B fails ML -> blocked even if rejection passes"
        assert sent(base(ideas=two, idea_mode="any"), cand("B"))[0], "ANY: rejection passes -> sent"
        assert not sent(base(ideas=two, idea_mode="any"), cand("B"), row={"close": 3992.0})[0], "ANY: nothing passes -> blocked"
        news.news_blackout_now = lambda: True
        assert not sent(base(ideas=two, idea_mode="any"))[0], "ANY must never override the news blackout"
        news.news_blackout_now = lambda: False
        none_on = {k: False for k in ideas_on}
        assert sent(base(ideas=none_on, idea_mode="any"), cand("B"))[0], "no ideas ON -> strategy setup alone is sent"
        done.append("idea rule ALL / ANY")
        # several strategies on the same candle -> each one sent, limited by max open trades
        c1 = cand("A")
        c2 = {**cand("A+"), "strategy": "sma9_15_cross", "params": Params("sma9_15_cross")}
        out, _ = e.decide([c1, c2], base(max_open_trades=3))
        assert [x["strategy"] for x in out] == ["london_breakout", "sma9_15_cross"], "both strategies must be sent"
        assert out[0]["also"][0]["strategy"] == "sma9_15_cross" and not out[0]["conflict"]
        out, _ = e.decide([c1, c2], base(max_open_trades=1))
        assert len(out) == 1, "max open trades 1 -> only one sent"
        c3 = {**c2, "side": -1}
        out, _ = e.decide([c1, c3], base(max_open_trades=3))
        assert len(out) == 2 and all(x["conflict"] for x in out), "BUY + SELL together must be flagged as a conflict"
        done.append("multiple strategies + max open trades + conflict warning")
        # strategy rule ALL: every ON strategy must agree within the window
        db.set_setting("strategy_on", {s: s in ("london_breakout", "sma9_15_cross") for s in STRATEGIES})
        e.recent_triggers = {"london_breakout": {"side": 1, "bars_ago": 0}}
        assert not sent(base(strategy_mode="all"))[0], "ALL: other strategy has not triggered -> blocked"
        assert sent(base(strategy_mode="any"))[0], "ANY: one strategy is enough"
        e.recent_triggers = {"london_breakout": {"side": 1, "bars_ago": 0}, "sma9_15_cross": {"side": -1, "bars_ago": 2}}
        assert not sent(base(strategy_mode="all"))[0], "ALL: other strategy disagrees (SELL) -> blocked"
        e.recent_triggers = {"london_breakout": {"side": 1, "bars_ago": 0}, "sma9_15_cross": {"side": 1, "bars_ago": 2}}
        out, _ = e.decide([cand()], base(strategy_mode="all"))
        assert len(out) == 1 and out[0]["confirmed_by"][0]["strategy"] == "sma9_15_cross", "ALL: both agree -> one combined signal"
        out, _ = e.decide([c1, c2], base(strategy_mode="all", max_open_trades=3))
        assert len(out) == 1, "ALL: both firing together -> one signal, not duplicates"
        db.set_setting("strategy_on", {s: s == "london_breakout" for s in STRATEGIES})
        e.recent_triggers = {"london_breakout": {"side": 1, "bars_ago": 0}}
        assert sent(base(strategy_mode="all"))[0], "ALL with a single ON strategy behaves like ANY"
        db.set_setting("strategy_on", {})
        done.append("strategy rule ALL / ANY")
        # news blackout
        news.news_blackout_now = lambda: True
        assert not sent(base())[0], "news blackout ON must block during news"
        assert sent(base(ideas={**ideas_on, "news": False}))[0], "news blackout OFF must allow"
        news.news_blackout_now = lambda: False
        done.append("news blackout")
        # limits
        today = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M:%S")
        for r in (-1.0, -1.0, -1.0):
            db.x("INSERT INTO signals(created_at,bar_time,side,strategy,status,result_r,entry,sl,tp1,tp2) VALUES(?,?,?,?,?,?,?,?,?,?)",
                 (today, today, 1, "x", "SL", r, 1, 0, 2, 3))
        assert not sent(base(max_signals_per_day=3, daily_loss_limit_r=10))[0], "max signals per day must block"
        assert not sent(base(max_signals_per_day=10, daily_loss_limit_r=2))[0], "daily loss limit must block"
        assert sent(base(max_signals_per_day=10, daily_loss_limit_r=10))[0], "under both limits must allow"
        db.x("INSERT INTO signals(created_at,bar_time,side,strategy,status,entry,sl,tp1,tp2) VALUES(?,?,?,?,?,?,?,?,?)",
             (today, today, 1, "x", "OPEN", 1, 0, 2, 3))
        assert not sent(base(max_signals_per_day=10, daily_loss_limit_r=10))[0], "an open trade must block a new one"
        db.x("DELETE FROM signals")
        done.append("max/day, daily loss limit, one trade at a time")
        # paper mode switch
        assert e.signal_mode({"paper_mode": True}) == "PAPER" and e.signal_mode({"paper_mode": False}) == "LIVE"
        e.cfg["experimental"] = True
        assert e.signal_mode({"paper_mode": False}) == "LIVE · EXPERIMENTAL"
        done.append("paper mode")
        # quiet hours
        from datetime import datetime, timedelta
        from goldbot.engine import IST
        n = datetime.now(IST)
        win = f"{(n - timedelta(hours=1)):%H:%M}-{(n + timedelta(hours=1)):%H:%M}"
        away = f"{(n + timedelta(hours=2)):%H:%M}-{(n + timedelta(hours=3)):%H:%M}"
        assert e.in_quiet_hours({"quiet_hours_ist": win}) and not e.in_quiet_hours({"quiet_hours_ist": away})
        assert not e.in_quiet_hours({"quiet_hours_ist": ""})
        done.append("quiet hours")
        # auto retrain switch
        started = []

        async def fake_start():
            started.append(1)
            return True
        e.start_retrain = fake_start
        db.set_setting("last_retrain_month", "1999-01")
        db.set_setting("auto_retrain", False)
        asyncio.run(e.maybe_retrain())
        assert not started, "auto-retrain OFF must not start"
        done.append("auto-retrain")
        # settings validation through the website
        from fastapi.testclient import TestClient
        from goldbot.web import app as A
        c = TestClient(A.app, raise_server_exceptions=False)
        c.post("/login", data={"username": "admin", "password": os.environ["ADMIN_PASSWORD"]})
        for bad in ({"min_grade": "Z"}, {"max_signals_per_day": -1}, {"quiet_hours_ist": "25:00-xx"}, {"daily_loss_limit_r": "abc"},
                    {"idea_mode": "maybe"}, {"max_open_trades": 0}, {"strategy_mode": "some"}, {"strategy_window_bars": 99}):
            assert c.post("/api/settings", json=bad).status_code == 400, f"bad setting accepted: {bad}"
        assert c.post("/api/settings", json={"min_grade": "A", "quiet_hours_ist": ""}).status_code == 200
        done.append("settings validation")
        return "; ".join(done)
    finally:
        news.news_blackout_now = real_blackout


# ---------------------------------------------------------------- 7. regression tests for the Nov-2026 review bugs
def t_review_fixes():
    import asyncio

    from goldbot import feed
    from goldbot.engine import Engine
    from goldbot.features import add_context
    done = []
    # 1) in-progress snapshots stamped e.g. 11:51:46 must merge into the real 11:45 candle (no fake candles)
    idx = pd.date_range("2026-11-09 06:00", periods=40, freq="15min")
    real = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5, "volume": 1.0}, index=idx)
    feed._cache.clear()
    feed._merge("yahoo", real, 1500)
    snaps = pd.DataFrame({"open": [100.2, 100.3], "high": [103.0, 101.5], "low": [99.5, 98.0], "close": [100.9, 101.2],
                          "volume": [1.0, 1.0]}, index=pd.to_datetime(["2026-11-09 11:51:46", "2026-11-09 11:52:20"]))
    out = feed._merge("yahoo", snaps, 1500)
    assert len(out) == 40, f"fake candles created: {len(out)}"
    assert ((out.index.second == 0) & (out.index.minute % 15 == 0)).all(), "misaligned timestamps"
    c = out.loc["2026-11-09 11:45"]
    assert c.high == 103.0 and c.low == 98.0 and c.close == 101.2, "snapshot not merged into its candle"
    feed._cache.clear()
    done.append("no fake candles")
    # 2) duplicate candle (what crashed the live engine 203 times) must not crash add_context
    from goldbot.data import load_m15
    m = load_m15().tail(1200)
    add_context(pd.concat([m, m.iloc[[-100]]]))
    done.append("duplicate candle no crash")
    # 3) a failed price download must not skip trade tracking / scheduled messages, and the error clears later
    e = Engine()
    e.ctx = add_context(m)
    calls = []

    async def boom():
        raise RuntimeError("no internet")

    async def ok_refresh():
        return None

    async def track():
        calls.append("track")

    async def sched():
        calls.append("sched")
    e.refresh_data, e.track_open, e.scheduled = boom, track, sched
    import goldbot.engine as eng
    real_open = eng.market_open
    eng.market_open = lambda: True
    try:
        asyncio.run(e.tick())
        assert calls == ["track", "sched"], f"steps skipped when data failed: {calls}"
        assert e.last_error and "unavailable" in e.status
        e.refresh_data = ok_refresh
        asyncio.run(e.tick())
        assert e.last_error == "" and e.status == "live", "error did not clear after recovery"
    finally:
        eng.market_open = real_open
    done.append("tracking + briefings survive data errors; error clears")
    # 4) unfilled limit orders don't use up the daily limit
    db.x("DELETE FROM signals")
    now = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M:%S")
    for _ in range(5):
        db.x("INSERT INTO signals(created_at,bar_time,side,strategy,status,entry,sl,tp1,tp2) VALUES(?,?,?,?,?,?,?,?,?)",
             (now, now, 1, "x", "EXPIRED", 1, 0, 2, 3))
    from goldbot.strategies import STRATEGIES, Params
    e.cfg = {"selected": ["london_breakout"], "thresholds": {"A+": .52, "A": .46, "B": .42}}
    e.all_params = {s: {"strategy": s} for s in STRATEGIES}
    e.ctx = pd.DataFrame([{"close": 4000.0, "open": 3993.0, "high": 4001.0, "low": 3990.0, "atr": 5.0, "h1_trend": 1,
                           "h4_trend": 1, "pdh": 4100.0, "pdl": 3900.0, "asia_high": float("nan"), "asia_low": float("nan"),
                           "roll20_high": 4100.0, "roll20_low": 3950.0, "in_lny": 1, "atr_pct": .5}],
                         index=[pd.Timestamp("2026-11-09 08:00")])
    from goldbot import news
    real_b = news.news_blackout_now
    news.news_blackout_now = lambda: False
    try:
        cand = {"strategy": "london_breakout", "params": Params("london_breakout"), "side": 1, "sl_dist": 10.0, "p": .5, "grade": "A"}
        st = {"paused": False, "min_grade": "A", "max_signals_per_day": 5, "daily_loss_limit_r": 2.0, "max_open_trades": 3,
              "ideas": {"ml_filter": True, "htf_trend": False, "sr_room": False, "rejection": False, "news": True}}
        assert e.decide([cand], st)[0], "EXPIRED signals wrongly counted toward max per day"
    finally:
        news.news_blackout_now = real_b
        db.x("DELETE FROM signals")
    done.append("EXPIRED not counted")
    # 5) futures price warning shown when the source is Yahoo GC=F
    s = {"id": 9, "side": 1, "grade": "A", "created_at": now, "valid_until": now, "mode": "PAPER", "zone_lo": 1, "zone_hi": 2,
         "skip_level": 3, "entry": 1.5, "sl": 1, "tp1": 2, "tp2": 3, "risk": 40, "prob": .5, "lot": .01, "risk_usd": 1,
         "strategy": "london_breakout", "reasons": "[]", "news": "{}",
         "notes": json.dumps({"source": "Yahoo GC=F (COMEX futures, approx. spot)"})}
    assert "COMEX gold futures" in e.signal_text(s)
    done.append("futures warning")
    return "; ".join(done)


if __name__ == "__main__":
    check("1. page templates parse", t_templates)
    seed()
    check("2. pages, APIs, settings, login", t_routes)
    check("3. signal tracking (TP/SL/BE/limit)", t_tracking)
    check("4. Telegram message", t_message)
    check("5. idea checks", t_ideas)
    check("6. every Settings switch", t_switches)
    check("7. review bug fixes (regression)", t_review_fixes)
    print()
    for name, ok, info in RESULTS:
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {info}")
    n_bad = sum(not ok for _, ok, _ in RESULTS)
    print(f"\n{len(RESULTS) - n_bad}/{len(RESULTS)} checks passed")
    sys.exit(1 if n_bad else 0)
