"""FastAPI website + API. Admin-only (single account). Starts the live engine and
the Telegram bot in the same process, so one command runs everything."""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import os
import secrets
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from itsdangerous import BadSignature, URLSafeTimedSerializer

from .. import ai, db, news
from ..chart import CHART_DIR
from ..config import (ADMIN_PASSWORD, ADMIN_USERNAME, BOT_NAME, REPORTS_DIR, RESULTS_DIR, SECRET_KEY,
                      TELEGRAM_BOT_USERNAME)
from ..engine import Engine
from ..feed import market_open
from ..telegram_bot import TelegramService, new_invite

HERE = Path(__file__).parent
templates = Jinja2Templates(directory=str(HERE / "templates"))


def asset_v() -> str:
    """Version stamp for app.js / gold.css: changes whenever the files change, so browsers never use a stale copy."""
    try:
        return str(int(max((HERE / "static" / n).stat().st_mtime for n in ("app.js", "gold.css"))))
    except OSError:
        return "1"


templates.env.globals["asset_v"] = asset_v
signer = URLSafeTimedSerializer(SECRET_KEY, salt="goldbot-session")
COOKIE = "gb_session"
engine = Engine()
tg = TelegramService(engine)
engine.notifier = tg
_fails: dict[str, list[float]] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init()
    tg_task = asyncio.create_task(tg.run_forever())     # connects in the background, retries, reconnects
    task = asyncio.create_task(engine.run())
    yield
    task.cancel()
    tg_task.cancel()
    await tg.stop()


app = FastAPI(title=BOT_NAME, lifespan=lifespan, docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory=str(HERE / "static")), name="static")


# ------------------------------------------------------------------ auth
def _hash(pw: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", pw.encode(), salt.encode(), 200_000).hex()


def check_password(user: str, pw: str) -> bool:
    if not hmac.compare_digest(user, ADMIN_USERNAME):
        return False
    if ADMIN_PASSWORD:
        return hmac.compare_digest(pw, ADMIN_PASSWORD)
    st = db.get_settings()
    h = st.get("admin_hash")
    return bool(h) and hmac.compare_digest(_hash(pw, st.get("admin_salt", "")), h)


def needs_setup() -> bool:
    return not ADMIN_PASSWORD and not db.get_settings().get("admin_hash")


def authed(request: Request) -> bool:
    tok = request.cookies.get(COOKIE)
    if not tok:
        return False
    try:
        return signer.loads(tok, max_age=7 * 24 * 3600) == ADMIN_USERNAME
    except BadSignature:
        return False


@app.middleware("http")
async def guard(request: Request, call_next):
    p = request.url.path
    if p.startswith("/static") or p in ("/login", "/setup", "/favicon.ico"):
        return await call_next(request)
    if needs_setup():
        return RedirectResponse("/setup", 303) if not p.startswith("/api") else JSONResponse({"detail": "setup"}, 401)
    if not authed(request):
        return JSONResponse({"detail": "login required"}, 401) if p.startswith("/api") else RedirectResponse("/login", 303)
    return await call_next(request)


def page(request: Request, name: str, path: str, title: str, **kw):
    return templates.TemplateResponse(request, name, {"page": path, "title": title, "bot_username": TELEGRAM_BOT_USERNAME, **kw})


@app.get("/login", response_class=HTMLResponse)
async def login_page(request: Request):
    if needs_setup():
        return RedirectResponse("/setup", 303)
    return templates.TemplateResponse(request, "login.html", {"error": "", "setup": False})


@app.post("/login")
async def login(request: Request):
    form = await request.form()
    # behind Tailscale every request comes from 127.0.0.1, so use the real device address the proxy passes on
    ip = (request.headers.get("x-forwarded-for", "").split(",")[0].strip()
          or (request.client.host if request.client else "?"))
    recent = [t for t in _fails.get(ip, []) if time.time() - t < 600]
    if len(recent) >= 8:
        return templates.TemplateResponse(request, "login.html", {"error": "Too many attempts. Wait 10 minutes.", "setup": False})
    if check_password(str(form.get("username", "")), str(form.get("password", ""))):
        r = RedirectResponse("/", 303)
        # over the Tailscale https link the cookie is HTTPS-only; on http://localhost it stays usable
        https = request.url.scheme == "https" or request.headers.get("x-forwarded-proto", "") == "https" \
            or request.headers.get("host", "").endswith(".ts.net")
        r.set_cookie(COOKIE, signer.dumps(ADMIN_USERNAME), httponly=True, samesite="lax", max_age=7 * 24 * 3600,
                     secure=https)
        _fails.pop(ip, None)                          # successful login clears earlier failed attempts
        return r
    _fails[ip] = recent + [time.time()]
    return templates.TemplateResponse(request, "login.html", {"error": "Wrong username or password.", "setup": False})


@app.get("/setup", response_class=HTMLResponse)
async def setup_page(request: Request):
    if not needs_setup():
        return RedirectResponse("/login", 303)
    return templates.TemplateResponse(request, "login.html", {"error": "", "setup": True, "username": ADMIN_USERNAME})


@app.post("/setup")
async def setup(request: Request):
    if not needs_setup():
        return RedirectResponse("/login", 303)
    form = await request.form()
    pw, pw2 = str(form.get("password", "")), str(form.get("password2", ""))
    if len(pw) < 8 or pw != pw2:
        return templates.TemplateResponse(request, "login.html", {"error": "Passwords must match and be 8+ characters.",
                                                                  "setup": True, "username": ADMIN_USERNAME})
    salt = secrets.token_hex(16)
    db.set_setting("admin_salt", salt)
    db.set_setting("admin_hash", _hash(pw, salt))
    return RedirectResponse("/login", 303)


@app.get("/logout")
async def logout():
    r = RedirectResponse("/login", 303)
    r.delete_cookie(COOKIE)
    return r


# ------------------------------------------------------------------ pages
PAGES = {"/": ("dashboard.html", "Dashboard"), "/chart": ("chart.html", "Live Chart"), "/signals": ("signals.html", "Signals"),
         "/history": ("history.html", "History"), "/backtest": ("backtest.html", "Backtest"),
         "/model": ("model.html", "Strategies & Model"), "/news": ("news.html", "News & Factors"),
         "/assistant": ("assistant.html", "AI Assistant"), "/telegram": ("telegram.html", "Telegram Manager"),
         "/discipline": ("discipline.html", "Discipline"), "/settings": ("settings.html", "Settings")}


def _mk(path):
    tpl, title = PAGES[path]

    async def view(request: Request):
        return page(request, tpl, path, title)
    return view


for _p in PAGES:
    app.add_api_route(_p, _mk(_p), methods=["GET"], response_class=HTMLResponse)


@app.get("/report")
async def report():
    f = REPORTS_DIR / "Gold_Forex_Trading_Bot_Report.html"
    if not f.exists():
        return HTMLResponse("<p style='font-family:sans-serif'>Report not generated yet. Run <code>python scripts/make_report.py</code>.</p>")
    return FileResponse(f)


@app.get("/charts/{name}")
async def chart_file(name: str):
    f = (CHART_DIR / Path(name).name)
    if not f.exists():
        raise HTTPException(404)
    return FileResponse(f)


# ------------------------------------------------------------------ helpers
def clean(o):
    """Replace Infinity / NaN (not valid JSON) with None, recursively."""
    import math
    if isinstance(o, float):
        return None if (math.isnan(o) or math.isinf(o)) else o
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.floating):
        return clean(float(o))
    if isinstance(o, np.integer):
        return int(o)
    return o


def _nan(v):
    if v is None:
        return None
    try:
        return None if (isinstance(v, float) and np.isnan(v)) else v
    except Exception:
        return v


def bars_json(df: pd.DataFrame) -> list[dict]:
    t = (df.index.view("int64") // 10**9).astype(int)
    out = []
    cols = [c for c in ("sma9", "sma15", "sma20", "sma50", "sma200") if c in df]
    for i, (ts, r) in enumerate(zip(t, df.itertuples())):
        d = {"t": int(ts), "o": round(r.open, 2), "h": round(r.high, 2), "l": round(r.low, 2), "c": round(r.close, 2)}
        for c in cols:
            v = getattr(r, c)
            d[c] = None if pd.isna(v) else round(float(v), 2)
        out.append(d)
    return out


def session_name() -> str:
    h = datetime.now(timezone.utc).hour
    return "Asian session" if h < 7 else "London session" if h < 12 else "London–NY overlap" if h < 17 else "Late New York"


# ------------------------------------------------------------------ API: status / market
@app.get("/api/status")
async def api_status():
    st = db.get_settings()
    st = {k: v for k, v in st.items() if not k.startswith(("admin_", "last_"))}
    open_s = db.q("SELECT * FROM signals WHERE status IN ('OPEN','TP1') ORDER BY id DESC LIMIT 1")
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    td = db.q("SELECT COUNT(*) n, COALESCE(SUM(result_r),0) r FROM signals WHERE substr(created_at,1,10)=?", (today,))[0]
    allr = db.q("SELECT COUNT(*) n, COALESCE(SUM(result_r),0) r, SUM(result_r>0) w FROM signals WHERE result_r IS NOT NULL")[0]
    return {"price": engine.price, "source": engine.source, "market_open": market_open(), "engine": engine.status,
            "last_update": str(engine.last_update) if engine.last_update else None, "error": engine.last_error,
            "telegram_running": tg.running, "telegram_error": tg.error, "ai": ai.available(), "model_ready": engine.ready,
            "model": engine.cfg, "settings": st, "open_signal": open_s[0] if open_s else None, "session": session_name(),
            "today": td, "live_record": allr, "discipline": {k: v for k, v in db.discipline_count().items() if k != "rows"}}


@app.get("/api/bars")
async def api_bars(n: int = 300):
    if engine.ctx is None:
        return {"bars": [], "markers": [], "levels": None}
    df = engine.ctx.tail(min(n, 1500))
    sigs = db.q("SELECT * FROM signals ORDER BY id DESC LIMIT 50")
    t0 = df.index[0]
    markers = [{"time": int(pd.Timestamp(s["bar_time"]).value // 10**9), "side": s["side"], "id": s["id"], "grade": s["grade"]}
               for s in sigs if pd.Timestamp(s["bar_time"]) >= t0]
    open_s = db.q("SELECT * FROM signals WHERE status IN ('OPEN','TP1') ORDER BY id DESC LIMIT 1")
    r = engine.ctx.iloc[-1]
    snap = {k: _nan(round(float(r[k]), 2)) for k in ("close", "sma9", "sma15", "sma20", "sma50", "sma200", "rsi", "adx", "atr", "pdh", "pdl",
                                                       "asia_high", "asia_low") if k in r}
    # trend can be NaN while history is still short - show "neutral" instead of crashing the chart
    snap.update(h1_trend=0 if pd.isna(r.h1_trend) else int(r.h1_trend), h4_trend=0 if pd.isna(r.h4_trend) else int(r.h4_trend))
    try:                       # never let the candidates panel break the chart
        cands = engine.evaluate_last_bar()
    except Exception as e:
        print("evaluate_last_bar failed:", e)
        cands = []
    return {"bars": bars_json(df), "markers": sorted(markers, key=lambda m: m["time"]),
            "levels": open_s[0] if open_s else None, "snapshot": snap,
            "last_decision": engine.last_decision, "active_strategies": engine.active_strategies(),
            "candidates": [{"strategy": c["strategy"], "side": c["side"], "p": round(c["p"], 3), "grade": c["grade"]} for c in cands]}


_hist_cache: dict = {}


@app.get("/api/history")
async def api_history(start: str = "2025-01-01", end: str = "", tf: str = "1h"):
    from ..data import M15_PARQUET
    from ..indicators import sma
    if not M15_PARQUET.exists():
        return {"bars": [], "info": "no historical data"}
    mt = M15_PARQUET.stat().st_mtime
    if _hist_cache.get("mtime") != mt:                 # reload after monthly retraining adds new data
        _hist_cache["m15"], _hist_cache["mtime"] = pd.read_parquet(M15_PARQUET), mt
    df = _hist_cache["m15"]
    rule = {"15m": "15min", "1h": "1h", "4h": "4h", "1d": "1D"}.get(tf, "1h")
    try:
        a = pd.Timestamp(start)
        b = pd.Timestamp(end) + pd.Timedelta(days=1) if end else df.index[-1] + pd.Timedelta(minutes=15)
    except Exception:
        raise HTTPException(400, "invalid date")
    if b <= a:
        return {"bars": [], "info": "'To' date must be after 'From' date"}
    warm = {"15min": pd.Timedelta(days=5), "1h": pd.Timedelta(days=20), "4h": pd.Timedelta(days=80), "1D": pd.Timedelta(days=400)}[rule]
    d = df[(df.index >= a - warm) & (df.index < b)]
    if rule != "15min":
        d = d.resample(rule).agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    for n in (9, 15, 20, 50, 200):
        d[f"sma{n}"] = sma(d["close"], n)
    d = d[d.index >= a]
    if len(d) > 6000:
        d = d.tail(6000)
    first, last = df.index[0], df.index[-1]
    return {"bars": bars_json(d), "info": f"{len(d)} bars ({tf}); dataset covers {first.date()} → {last.date()}"}


# ------------------------------------------------------------------ API: signals / research
@app.get("/api/signals")
async def api_signals(limit: int = 200):
    rows = db.q("SELECT * FROM signals ORDER BY id DESC LIMIT ?", (limit,))
    for r in rows:
        r["reasons"] = json.loads(r["reasons"] or "[]")
        r["news"] = json.loads(r["news"] or "{}")
        r["chart"] = f"/charts/{Path(r['chart_path']).name}" if r.get("chart_path") else None
        try:
            notes = json.loads(r.get("notes") or "{}")
        except Exception:
            notes = {}
        r["checks"], r["rules"], r["limit"] = notes.get("checks", []), notes.get("rules", ""), bool(notes.get("limit"))
    return rows


@app.get("/api/compare")
async def api_compare():
    """Live/paper results vs what the out-of-sample backtest expects."""
    f = RESULTS_DIR / "research.json"
    r = json.loads(f.read_text()) if f.exists() else {}
    exp = r.get("oos_record_2013_end", {})
    mc = r.get("monte_carlo", {})
    rows = db.q("SELECT result_r, created_at FROM signals WHERE result_r IS NOT NULL ORDER BY id")
    rr = np.array([x["result_r"] for x in rows], float)
    live = {"trades": int(len(rr))}
    if len(rr):
        wins, losses = rr[rr > 0], rr[rr < 0]
        eq = np.cumsum(rr)
        live.update(win_rate=float((rr > 0).mean()), expectancy_r=float(rr.mean()), total_r=float(rr.sum()),
                    profit_factor=float(wins.sum() / -losses.sum()) if len(losses) else None,
                    max_dd_r=float((np.maximum.accumulate(np.r_[0, eq])[1:] - eq).max()))
    status, note = "collecting", f"{len(rr)} closed signals – at least 30 are needed before comparing fairly."
    if len(rr) >= 30:
        se = float(rr.std(ddof=1) / np.sqrt(len(rr)))
        gap = (live["expectancy_r"] - (exp.get("expectancy_r") or 0)) / se if se > 0 else 0
        if mc.get("dd_r_p95") and live["max_dd_r"] > mc["dd_r_p95"]:
            status, note = "warning", "Live drawdown is worse than the backtest's 95% worst case – pause and review."
        elif gap < -2:
            status, note = "warning", "Live results are clearly below backtest expectations (more than 2 standard errors)."
        else:
            status, note = "ok", "Live results are within the normal range of the backtest."
    return clean({"expected": {k: exp.get(k) for k in ("trades", "win_rate", "expectancy_r", "profit_factor", "max_dd_r",
                                                        "trades_per_month", "longest_losing_streak")},
                  "mc_dd_p95": mc.get("dd_r_p95"), "mc_streak_p95": mc.get("losing_streak_p95"),
                  "live": live, "status": status, "note": note, "grade": r.get("live_min_grade")})


@app.get("/api/strategy_stats")
async def api_strategy_stats():
    """Every strategy and idea switch with its on/off state and backtest results (for Settings)."""
    from .. import backtest as bt
    from .. import ideas as I
    from ..strategies import STRATEGIES, STRATEGY_RULES
    f = RESULTS_DIR / "oos_trades.parquet"
    t = pd.read_parquet(f) if f.exists() else pd.DataFrame()
    fs = RESULTS_DIR / "idea_stats.json"
    stats = json.loads(fs.read_text()) if fs.exists() else {}
    active = set(engine.active_strategies())
    selected = set(engine.cfg.get("selected", []))
    strats = []
    for s in STRATEGIES:
        st = (stats.get("strategies", {}).get(s) or {}).get("no_ml", {})
        row = {"strategy": s, "description": STRATEGIES[s][1], "rules": STRATEGY_RULES.get(s, ""), "on": s in active,
               "selected": s in selected, "params": engine.all_params.get(s, {}) if hasattr(engine, "all_params") else {},
               "no_ml": st}
        if s in selected and len(t):
            sub = t[t.strategy == s]
            row["with_ml"] = {"all": bt.metrics(sub), "2024_latest": bt.metrics(sub[sub.index >= "2024-01-01"])}
        strats.append(row)
    on = I.merged(db.get_settings().get("ideas"))
    idea_rows = []
    for k, meta in I.IDEAS.items():
        r = {"key": k, "label": meta["label"], "desc": meta["desc"], "on": on[k], "default": meta["default"]}
        if k == "ml_filter":
            r["stats"] = {"with": (stats.get("ml") or {}).get("on"), "without": (stats.get("ml") or {}).get("off")}
        elif k in (stats.get("ideas") or {}):
            r["stats"] = stats["ideas"][k]
        idea_rows.append(r)
    return clean({"strategies": strats, "ideas": idea_rows, "stats_generated": stats.get("generated"),
            "min_grade": db.get_settings().get("min_grade")})


@app.get("/api/research")
async def api_research():
    f = RESULTS_DIR / "research.json"
    return clean(json.loads(f.read_text())) if f.exists() else {}


@app.get("/api/equity")
async def api_equity():
    f = RESULTS_DIR / "oos_trades.parquet"
    if not f.exists():
        return {"equity": [], "dd": [], "monthly": {}}
    t = pd.read_parquet(f).sort_index()
    eq = t["r"].cumsum()
    dd = eq - eq.cummax()
    daily_eq = eq.groupby(eq.index.normalize()).last()
    daily_dd = dd.groupby(dd.index.normalize()).min()
    m = t["r"].groupby([t.index.year, t.index.month]).sum()
    monthly = {}
    for (y, mo), v in m.items():
        monthly.setdefault(str(y), {})[str(mo)] = round(float(v), 2)
    trades = t.tail(300).reset_index()
    trades["time"] = trades["time"].astype(str)
    trades["exit_time"] = trades["exit_time"].astype(str)
    return {"equity": [{"time": int(i.value // 10**9), "value": round(float(v), 2)} for i, v in daily_eq.items()],
            "dd": [{"time": int(i.value // 10**9), "value": round(float(v), 2)} for i, v in daily_dd.items()],
            "monthly": monthly, "trades": json.loads(trades.to_json(orient="records"))}


# ------------------------------------------------------------------ API: custom backtest
_bt_cache: dict = {}


def _bt_prepare():
    from ..data import M15_PARQUET
    mt = M15_PARQUET.stat().st_mtime if M15_PARQUET.exists() else None
    if "ctx" not in _bt_cache or _bt_cache.get("mtime") != mt:   # rebuild after monthly retraining
        from .. import backtest as bt
        from ..data import load_m1, load_m15
        from ..features import add_context, add_ml_features
        from ..macro import load_macro
        ctx = add_ml_features(add_context(load_m15()), load_macro())
        _bt_cache.update(ctx=ctx, book=bt.M1Book(load_m1()), mtime=mt)
    return _bt_cache["ctx"], _bt_cache["book"]


def _run_bt(body: dict) -> dict:
    from .. import backtest as bt
    from ..strategies import Params, signals
    ctx, book = _bt_prepare()
    from ..strategies import STRATEGIES
    if body.get("strategy") not in STRATEGIES:
        raise ValueError("unknown strategy")
    if body.get("session", "lny") not in ("lny", "all", "london", "overlap"):
        raise ValueError("unknown session")
    p = Params(body["strategy"], body.get("session", "lny"), float(body.get("sl_mult", 1.5)),
               float(body.get("tp2_r", 2.0)), bool(body.get("htf")), int(body.get("hold", 16)),
               "limit" if body.get("entry") == "limit" else "market")
    a, b = pd.Timestamp(body.get("start") or "2015-01-01"), pd.Timestamp(body.get("end") or "2100-01-01")
    if b <= a:
        raise ValueError("'To' date must be after 'From' date")
    sub = ctx[(ctx.index >= a - pd.Timedelta(days=3)) & (ctx.index < b + pd.Timedelta(days=1))]
    c = signals(sub, p)
    c = c[c.index >= a]
    costs = bt.Costs(float(body.get("spread", 0.30)), float(body.get("slippage", 0.05)))
    sim = bt.simulate_candidates(book, c, p.tp2_r, costs, p.hold)
    if body.get("use_ml") and engine.model is not None and not sim.empty:
        from ..features import FEATURES
        from ..signal_logic import GRADE_ORDER, grade
        from ..strategies import STRATEGY_IDS
        X = ctx.loc[sim.index, [f for f in FEATURES if f not in ("side", "strategy_id", "sl_atr")]].copy()
        X["side"], X["strategy_id"], X["sl_atr"] = sim["side"], STRATEGY_IDS[p.strategy], sim["sl_atr"]
        raw = engine.model["model"].predict_proba(X[FEATURES].astype(float))[:, 1]
        pc = engine.model["calibrator"].predict(raw)
        thr = engine.cfg.get("thresholds", {"A+": .6, "A": .54, "B": .5})
        g = [grade(pp, s, h1, h4, l, thr) for pp, s, h1, h4, l in zip(pc, sim.side, ctx.loc[sim.index, "h1_trend"],
                                                                      ctx.loc[sim.index, "h4_trend"], ctx.loc[sim.index, "in_lny"])]
        keep = np.array([GRADE_ORDER.get(x, 0) >= GRADE_ORDER[body.get("min_grade", "A")] for x in g])
        sim = sim[keep]
    tr = bt.apply_portfolio_rules(sim, ctx["tday"], int(body.get("max_per_day", 5)), float(body.get("dll", 2.0))) if not sim.empty else sim
    m = bt.metrics(tr, float(body.get("risk_pct", 1.0)))
    mc = bt.monte_carlo(tr["r"].to_numpy()) if len(tr) else {}
    eq = tr["r"].cumsum() if len(tr) else pd.Series(dtype=float)
    pts = eq.groupby(eq.index.normalize()).last() if len(eq) else eq
    rows = tr.tail(200).reset_index()[["time", "side", "entry", "sl", "tp1", "tp2", "outcome", "r"]] if len(tr) else pd.DataFrame()
    if len(rows):
        rows["time"] = rows["time"].astype(str)
    return {"metrics": m, "monte_carlo": mc, "equity": [{"time": int(i.value // 10**9), "value": round(float(v), 2)} for i, v in pts.items()],
            "trades": json.loads(rows.to_json(orient="records")) if len(rows) else [],
            "warning": ("ML probabilities before " + str(engine.cfg.get("trained_until", "2024")) +
                        " are in-sample (the model saw those years) – use the Strategies & Model page for honest out-of-sample results.")
            if body.get("use_ml") else ""}


@app.post("/api/backtest")
async def api_backtest(request: Request):
    body = await request.json()
    try:
        return clean(await asyncio.to_thread(_run_bt, body))
    except FileNotFoundError:
        raise HTTPException(400, "Historical data missing – run scripts/run_research.py first")
    except ValueError as e:
        raise HTTPException(400, str(e))


# ------------------------------------------------------------------ API: news
@app.get("/api/news")
async def api_news():
    heads, cal, fac = await asyncio.gather(asyncio.to_thread(news.headlines, 25), asyncio.to_thread(news.calendar),
                                           asyncio.to_thread(news.factors))
    return {"headlines": heads, "calendar": cal, "factors": fac, "sentiment": news.sentiment_summary(heads)}


# ------------------------------------------------------------------ API: AI chat
@app.get("/api/chat")
async def api_chat_hist():
    return db.q("SELECT role,content,ts FROM chat WHERE source='web' ORDER BY id DESC LIMIT 40")[::-1]


@app.post("/api/chat")
async def api_chat(request: Request):
    body = await request.json()
    q = str(body.get("message", "")).strip()[:4000]
    if not q:
        raise HTTPException(400, "empty message")
    hist = [{"role": r["role"], "content": r["content"]} for r in
            db.q("SELECT role,content FROM chat WHERE source='web' ORDER BY id DESC LIMIT 8")][::-1]
    ans = await asyncio.to_thread(ai.ask, q, engine.context_text(), hist)
    db.x("INSERT INTO chat(ts,source,role,content) VALUES(?,?,?,?)", (db.now_iso(), "web", "user", q))
    db.x("INSERT INTO chat(ts,source,role,content) VALUES(?,?,?,?)", (db.now_iso(), "web", "assistant", ans))
    return {"answer": ans}


@app.post("/api/chat/clear")
async def api_chat_clear():
    db.x("DELETE FROM chat WHERE source='web'")
    return {"ok": True}


# ------------------------------------------------------------------ API: telegram recipients
@app.get("/api/recipients")
async def api_recipients():
    rows = db.recipients()
    for r in rows:
        last = db.q("SELECT ts, ok, error FROM deliveries WHERE chat_id=? ORDER BY id DESC LIMIT 1", (r["chat_id"],))
        r["last_delivery"] = last[0] if last else None
    invites = db.q("SELECT * FROM invites WHERE used_at IS NULL ORDER BY created_at DESC LIMIT 20")
    for i in invites:
        i["link"] = f"https://t.me/{TELEGRAM_BOT_USERNAME}?start={i['token']}" if TELEGRAM_BOT_USERNAME else f"/start {i['token']}"
    log = db.q("SELECT * FROM deliveries ORDER BY id DESC LIMIT 60")
    return {"recipients": rows, "invites": invites, "log": log, "bot_username": TELEGRAM_BOT_USERNAME,
            "running": tg.running, "error": tg.error}


@app.post("/api/invite")
async def api_invite(request: Request):
    b = await request.json()
    return new_invite(str(b.get("name", "")).strip()[:60] , bool(b.get("owner")))


@app.delete("/api/invite/{token}")
async def api_invite_del(token: str):
    db.x("DELETE FROM invites WHERE token=?", (token,))
    return {"ok": True}


@app.post("/api/recipients/manual")
async def api_rec_manual(request: Request):
    b = await request.json()
    cid = str(b.get("chat_id", "")).strip()
    if not cid:
        raise HTTPException(400, "chat id required (number like 123456789, -100… for groups, or @channelname)")
    db.add_recipient(str(b.get("name") or cid)[:60], cid, b.get("kind", "person"), int(bool(b.get("owner"))))
    return {"ok": True}


@app.post("/api/recipients/{rid}")
async def api_rec_update(rid: int, request: Request):
    b = await request.json()
    db.update_recipient(rid, **{k: v for k, v in b.items() if k in ("name", "active", "alerts", "kind", "is_owner")})
    return {"ok": True}


@app.delete("/api/recipients/{rid}")
async def api_rec_del(rid: int):
    db.x("DELETE FROM recipients WHERE id=?", (rid,))
    return {"ok": True}


@app.post("/api/recipients/{rid}/test")
async def api_rec_test(rid: int):
    r = db.q("SELECT * FROM recipients WHERE id=?", (rid,))
    if not r:
        raise HTTPException(404)
    ok, err = await tg.send(r[0]["chat_id"], f"✅ <b>Test message</b> from {BOT_NAME}. Your alerts are working.")
    db.log_delivery(None, r[0]["chat_id"], "test", ok, err)
    if not ok:
        raise HTTPException(400, err or "failed")
    return {"ok": True}


@app.post("/api/test_signal")
async def api_test_signal():
    """Sends a clearly-marked SAMPLE signal (with a real chart) to owner chats, to preview the format."""
    if engine.ctx is None:
        raise HTTPException(400, "live data not loaded yet")
    from ..chart import render
    r = engine.ctx.iloc[-1]
    side = 1 if r.close >= r.sma50 else -1
    dist = 1.5 * float(r.atr)
    s = {"id": 0, "side": side, "grade": "TEST", "created_at": db.now_iso(), "valid_until": db.now_iso(), "mode": "SAMPLE",
         "zone_lo": r.close - 0.1 * r.atr, "zone_hi": r.close + 0.15 * r.atr, "skip_level": r.close + side * 0.35 * r.atr,
         "entry": float(r.close), "sl": r.close - side * dist, "tp1": r.close + side * dist, "tp2": r.close + side * 2 * dist,
         "risk": 50, "prob": 0.5, "lot": 0.01, "risk_usd": dist, "reasons": json.dumps(["SAMPLE MESSAGE – not a real signal"]),
         "news": json.dumps(await asyncio.to_thread(engine.news_block, side)), "strategy": "london_breakout",
         "notes": json.dumps({"hold": 32, "limit": False, "checks": [
             {"key": "ml_filter", "label": "Machine-learning model filter", "on": True, "ok": True, "detail": "sample"},
             {"key": "rejection", "label": "Rejection candle confirmation", "on": True, "ok": True,
              "detail": "sample – shows how each idea is listed"}]})}
    path = CHART_DIR / "sample_signal.png"
    await asyncio.to_thread(render, engine.ctx, path, "XAU/USD 15m – SAMPLE", {k: s[k] for k in ("entry", "sl", "tp1", "tp2")})
    txt = "🧪 <b>SAMPLE – format preview only</b>\n\n" + engine.signal_text(s)
    n = 0
    for rcp in db.recipients(active_only=True):
        if rcp["is_owner"]:
            ok, _ = await tg.send(rcp["chat_id"], txt, str(path))
            n += ok
    return {"sent": n, "preview": txt, "chart": "/charts/sample_signal.png"}


# ------------------------------------------------------------------ API: discipline / settings
@app.get("/api/discipline")
async def api_discipline():
    d = db.discipline_count()
    rows = db.q("""SELECT d.*, s.side, s.grade, s.status, s.result_r, s.created_at AS sig_time FROM discipline d
                   LEFT JOIN signals s ON s.id=d.signal_id ORDER BY d.id DESC LIMIT 100""")
    owners = [r["name"] for r in db.recipients() if r["is_owner"]]
    return {**{k: v for k, v in d.items() if k != "rows"}, "rows": rows, "owners": owners, "target": 15}


@app.get("/api/settings")
async def api_settings_get():
    return {k: v for k, v in db.get_settings().items() if not k.startswith(("admin_", "last_"))}


@app.post("/api/settings")
async def api_settings_set(request: Request):
    """Validates every value before saving, so a bad input can never silently break the bot."""
    import re as _re

    from .. import ideas as I
    from ..strategies import STRATEGIES
    b = await request.json()
    num = {"max_signals_per_day": (1, 50, int), "daily_loss_limit_r": (0.5, 50, float), "risk_percent": (0.01, 10, float),
           "account_balance_usd": (1, 1e9, float), "usd_inr": (1, 1000, float), "signal_valid_minutes": (5, 240, int),
           "max_open_trades": (1, 10, int), "strategy_window_bars": (1, 32, int)}
    flags = {"paper_mode", "paused", "auto_retrain"}
    clean_vals, errors = {}, []
    for k, v in b.items():
        try:
            if k in num:
                lo, hi, typ = num[k]
                x = typ(float(v))
                if not lo <= x <= hi:
                    raise ValueError(f"must be between {lo:g} and {hi:g}")
                clean_vals[k] = x
            elif k in flags:
                clean_vals[k] = bool(v)
            elif k == "min_grade":
                if v not in ("A+", "A", "B"):
                    raise ValueError("must be A+, A or B")
                clean_vals[k] = v
            elif k in ("idea_mode", "strategy_mode"):
                if v not in ("all", "any"):
                    raise ValueError("must be 'all' or 'any'")
                clean_vals[k] = v
            elif k == "quiet_hours_ist":
                v = str(v or "").strip()
                if v and not _re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d\s*-\s*([01]\d|2[0-3]):[0-5]\d", v):
                    raise ValueError("use the format HH:MM-HH:MM, e.g. 00:00-06:00, or leave it empty")
                clean_vals[k] = v
            elif k == "strategy_on":
                on = {s: bool(x) for s, x in dict(v).items() if s in STRATEGIES}
                if on and not any(on.get(s, False) for s in STRATEGIES) and len(on) == len(STRATEGIES):
                    raise ValueError("keep at least one strategy on")
                clean_vals[k] = {**(db.get_settings().get("strategy_on") or {}), **on}
            elif k == "ideas":
                clean_vals[k] = {**(db.get_settings().get("ideas") or {}),
                                 **{i: bool(x) for i, x in dict(v).items() if i in I.IDEAS}}
            elif k == "disabled_strategies":
                clean_vals[k] = [s for s in (v or []) if s in STRATEGIES]
        except (TypeError, ValueError) as e:
            errors.append(f"{k}: {e}")
    if errors:
        raise HTTPException(400, "; ".join(errors))
    for k, v in clean_vals.items():
        db.set_setting(k, v)
    return {"ok": True, "saved": sorted(clean_vals)}


@app.post("/api/pause")
async def api_pause():
    p = not db.get_settings().get("paused")
    db.set_setting("paused", p)
    return {"paused": p}


@app.post("/api/retrain")
async def api_retrain():
    started = await engine.start_retrain()
    return {"started": started, "message": "Retraining started (about 10-20 minutes). You'll get a Telegram message when done."
            if started else "Retraining is already running."}


@app.get("/api/retrain")
async def api_retrain_status():
    p = engine.retrain_proc
    f = RESULTS_DIR / "last_retrain.json"
    return {"running": p is not None and p.returncode is None,
            "started": str(engine.retrain_started) if engine.retrain_started else None,
            "last": json.loads(f.read_text()) if f.exists() else None,
            "auto": db.get_settings().get("auto_retrain", True)}


@app.post("/api/reload_model")
async def api_reload():
    engine.load_model()
    return {"ready": engine.ready, "cfg": engine.cfg}
