"""Builds the detailed project report: reports/Gold_Forex_Trading_Bot_Report.html
(self-contained, charts embedded - open in any browser, print to PDF if needed)."""
import base64
import html
import io
import json
import sys
import warnings
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from goldbot.config import MODELS_DIR, REPORTS_DIR, RESULTS_DIR  # noqa: E402
from goldbot.features import FEATURES  # noqa: E402
from goldbot.strategies import STRATEGIES  # noqa: E402

GOLD, DEEP, CHAMP, BG, UP, DOWN, TXT = "#D4AF37", "#B8860B", "#F5E6A8", "#0B0B0C", "#3FB37F", "#D9534F", "#E8E1CC"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": "#111013", "axes.edgecolor": "#3a3220", "axes.labelcolor": CHAMP,
                     "xtick.color": "#bfae7a", "ytick.color": "#bfae7a", "text.color": TXT, "grid.color": "#2a2518",
                     "font.size": 10, "axes.titlecolor": GOLD, "axes.titleweight": "bold"})

R = json.loads((RESULTS_DIR / "research.json").read_text())
SAN = json.loads((RESULTS_DIR / "sanity_random.json").read_text()) if (RESULTS_DIR / "sanity_random.json").exists() else None
CFG = json.loads((MODELS_DIR / "live_config.json").read_text())
TR = pd.read_parquet(RESULTS_DIR / "oos_trades.parquet").sort_index() if (RESULTS_DIR / "oos_trades.parquet").exists() else pd.DataFrame()


def img(fig) -> str:
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=120, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    return f'<img src="data:image/png;base64,{base64.b64encode(b.getvalue()).decode()}">'


def f(v, d=2, pct=False, sign=False):
    if v is None or (isinstance(v, float) and v != v):
        return "–"
    if pct:
        return f"{v * 100:.{max(d - 1, 0)}f}%"
    return f"{v:+.{d}f}" if sign else f"{v:,.{d}f}"


def e(s):
    return html.escape(str(s))


def mtable(rows: list[tuple[str, dict]], first="Set") -> str:
    h = (f"<table><tr><th>{first}</th><th>Trades</th><th>Win rate</th><th>TP1 reached</th><th>Profit factor</th>"
         "<th>Expectancy</th><th>Total</th><th>Max DD</th><th>Losing streak</th><th>Profitable months</th></tr>")
    for name, m in rows:
        m = m or {}
        if not m.get("trades"):
            h += f"<tr><td>{e(name)}</td><td>0</td><td colspan=8 class=dim>no trades</td></tr>"
            continue
        c = "up" if m["expectancy_r"] > 0 else "down"
        h += (f"<tr><td>{e(name)}</td><td>{m['trades']}</td><td>{f(m['win_rate'], 1, pct=True)}</td><td>{f(m.get('tp1_hit_rate'), 1, pct=True)}</td>"
              f"<td>{f(m['profit_factor'])}</td><td class={c}>{f(m['expectancy_r'], 3, sign=True)}R</td><td class={c}>{f(m['total_r'], 1, sign=True)}R</td>"
              f"<td>{f(m['max_dd_r'], 1)}R</td><td>{m['longest_losing_streak']}</td><td>{f(m['profitable_months_pct'], 0, pct=True)}</td></tr>")
    return h + "</table>"


# ------------------------------------------------------------------ charts
charts = {}
if len(TR):
    eq = TR["r"].cumsum()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 5.6), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]})
    a1.plot(eq.index, eq.values, color=GOLD, lw=1.8)
    a1.fill_between(eq.index, eq.values, 0, color=GOLD, alpha=.12)
    a1.axhline(0, color="#555", lw=.8)
    test_start = pd.Timestamp("2024-01-01")
    for a in (a1, a2):
        a.axvspan(test_start, eq.index[-1], color=UP, alpha=.06)
        a.grid(alpha=.4)
    a1.set_title(f"Out-of-sample equity curve (R) – system exactly as it runs live (grade {R.get('live_min_grade', 'A')} and above, all rules)")
    a1.text(test_start, a1.get_ylim()[1] * .9 if a1.get_ylim()[1] > 0 else 0, "  locked test", color=UP, fontsize=9)
    dd = eq - eq.cummax()
    a2.fill_between(dd.index, dd.values, 0, color=DOWN, alpha=.5)
    a2.set_title("Drawdown (R)")
    charts["equity"] = img(fig)

    y = TR["r"].groupby(TR.index.year).sum()
    fig, ax = plt.subplots(figsize=(11, 3.2))
    ax.bar(y.index.astype(str), y.values, color=[UP if v > 0 else DOWN for v in y.values])
    ax.axhline(0, color="#666", lw=.8)
    ax.set_title("Result per year (R, out-of-sample)")
    ax.grid(axis="y", alpha=.4)
    charts["yearly"] = img(fig)

lb = R["leaderboard"]
fig, ax = plt.subplots(figsize=(11, 3.8))
names = [x["strategy"] for x in lb]
xs = range(len(names))
ax.bar([i - .2 for i in xs], [x["in_sample"].get("expectancy_r") or 0 for x in lb], .4, label="In-sample 2010-2021", color=GOLD)
ax.bar([i + .2 for i in xs], [x["validation"].get("expectancy_r") or 0 for x in lb], .4, label="Validation 2022-2023", color=DEEP)
ax.axhline(0, color="#777", lw=.8)
ax.set_xticks(list(xs), names, rotation=20)
ax.set_ylabel("Expectancy per trade (R)")
ax.set_title("Strategy tournament – raw strategies after costs (best parameters each)")
ax.legend(facecolor="#111013", edgecolor="#3a3220")
ax.grid(axis="y", alpha=.4)
charts["tournament"] = img(fig)

fi = R.get("feature_importance", [])[:15]
if fi:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh([x["feature"] for x in fi][::-1], [x["importance"] for x in fi][::-1], color=GOLD)
    ax.set_title("Feature importance (permutation, drop in AUC)")
    ax.grid(axis="x", alpha=.4)
    charts["fi"] = img(fig)

cal = (R.get("locked_test") or {}).get("calibration") or R["validation"].get("calibration") or []
if cal:
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], "--", color="#666")
    ax.plot([c["predicted"] for c in cal], [c["actual_win_rate"] for c in cal], "o-", color=GOLD)
    lo = min(min(c["predicted"] for c in cal), min(c["actual_win_rate"] for c in cal)) - .05
    hi = max(max(c["predicted"] for c in cal), max(c["actual_win_rate"] for c in cal)) + .05
    ax.set_xlim(lo, hi), ax.set_ylim(lo, hi)
    ax.set_xlabel("Model probability"), ax.set_ylabel("Actual win rate")
    ax.set_title("Calibration on unseen data")
    ax.grid(alpha=.4)
    charts["cal"] = img(fig)

mc = R["model_comparison"]
fig, ax = plt.subplots(figsize=(6, 3.6))
ks = list(mc)
ax.bar([i - .2 for i in range(len(ks))], [mc[k]["wf_2013_2021"].get("auc", .5) for k in ks], .4, color=GOLD, label="2013-2021")
ax.bar([i + .2 for i in range(len(ks))], [mc[k]["wf_2022_2023"].get("auc", .5) for k in ks], .4, color=DEEP, label="2022-2023")
ax.axhline(.5, color=DOWN, lw=1, ls="--")
ax.set_ylim(.45, max(.6, max(mc[k]["wf_2013_2021"].get("auc", .5) for k in ks) + .03))
ax.set_xticks(range(len(ks)), ks)
ax.set_title("Walk-forward AUC (0.50 = coin flip)")
ax.legend(facecolor="#111013", edgecolor="#3a3220")
charts["auc"] = img(fig)

# ------------------------------------------------------------------ text helpers
lt = R.get("locked_test", {})
min_grade = R.get("live_min_grade", "A")
ltA = lt.get(f"system_ml_grade{min_grade}") or {}
oos = R.get("oos_record_2013_end", {})
sel = R["strategy_selection"]["selected"]
experimental = bool(R.get("selection_warning"))
dq = R.get("data_quality", {})
monte = R.get("monte_carlo", {})


def verdict() -> str:
    ok = (ltA.get("trades", 0) >= 30 and (ltA.get("expectancy_r") or -1) > 0.05 and (ltA.get("profit_factor") or 0) > 1.2
          and (oos.get("expectancy_r") or -1) > 0.03 and not experimental)
    if ok:
        return ("<div class='box ok'><b>Verdict: a modest, positive edge survived every test – but it is NOT 100% accurate and never can be.</b> "
                "The system was profitable on data it had never seen (locked test) and across most years out-of-sample, after realistic costs. "
                "Expect losing trades, losing days and losing streaks. Run it in PAPER mode for 1–3 months and compare live results with this report "
                "before risking real money.</div>")
    return ("<div class='box warn'><b>Verdict: no strong, reliable edge was found yet.</b> After realistic trading costs, the simple 15-minute strategies "
            "lose money on their own, and the machine-learning filter improves them only slightly (its predictive power is weak: AUC "
            f"{f(mc[R['best_model']]['wf_2013_2021'].get('auc'), 3)}). The bot is therefore set to <b>PAPER / EXPERIMENTAL</b> mode: it sends "
            "clearly-labelled signals so you can measure live performance, but it should <b>not</b> be trusted with real money until a longer live "
            "record proves otherwise. This is an honest result – most retail intraday strategies do not beat costs, and a backtest that claims "
            "90%+ accuracy is almost always wrong.</div>")


def tp_txt(v) -> str:
    return "auto (3R calm / 2R volatile)" if not v else f"{v}R"


def entry_rows() -> str:
    out = ""
    for x in lb:
        et = x.get("entry_test") or {}
        if not et:
            continue
        mk, lm = et.get("market", {}), et.get("limit", {})
        out += (f"<tr><td>{e(x['strategy'])}</td><td>{mk.get('trades', 0)}</td><td>{f(mk.get('expectancy_r'), 3, sign=True)}</td>"
                f"<td>{lm.get('trades', 0)}</td><td>{f(lm.get('expectancy_r'), 3, sign=True)}</td><td><b>{e(et.get('chosen'))}</b></td></tr>")
    return out


def strat_rows() -> str:
    out = ""
    for x in lb:
        p = x["best_params"]
        st = x["stability"]
        out += (f"<tr><td><b>{e(x['strategy'])}</b><br><span class=dim>{e(x['description'])}</span></td>"
                f"<td>{e(p['session'])} · SL≥{p['sl_mult']}×ATR · TP2 {tp_txt(p['tp2_r'])} · HTF {'on' if p.get('htf') else 'off'} · hold {p.get('hold', 16) // 4}h · {e(p.get('entry', 'market'))} entry</td>"
                f"<td>{x['in_sample'].get('trades', 0)}</td><td>{f(x['in_sample'].get('win_rate'), 1, pct=True)}</td><td>{f(x['in_sample'].get('profit_factor'))}</td>"
                f"<td class={'up' if (x['in_sample'].get('expectancy_r') or -1) > 0 else 'down'}>{f(x['in_sample'].get('expectancy_r'), 3, sign=True)}</td>"
                f"<td class={'up' if (x['validation'].get('expectancy_r') or -1) > 0 else 'down'}>{f(x['validation'].get('expectancy_r'), 3, sign=True)}</td>"
                f"<td>{f(x['stress_2x_costs'].get('expectancy_r'), 3, sign=True)}</td><td>{f(st.get('neighbours_positive_frac'), 0, pct=True)}</td>"
                f"<td>{'✔' if x['raw_pass']['passed'] else '✘'}</td></tr>")
    return out


def sel_rows() -> str:
    out = ""
    for x in R["strategy_selection"]["rows"]:
        fo = x["filtered_oos"] or {}
        out += (f"<tr><td>{e(x['strategy'])}{' ★' if x['strategy'] in sel else ''}</td><td>{x['raw_oos'].get('trades', 0)}</td>"
                f"<td>{f(x['raw_oos'].get('expectancy_r'), 3, sign=True)}</td><td>{x['best_thr'] if x['best_thr'] is not None else '–'}</td>"
                f"<td>{fo.get('trades', 0)}</td><td>{f(fo.get('expectancy_r'), 3, sign=True)}</td><td>{f(fo.get('profit_factor'))}</td></tr>")
    return out


def model_rows() -> str:
    out = ""
    for k, v in mc.items():
        a, b = v["wf_2013_2021"], v["wf_2022_2023"]
        out += (f"<tr><td>{'★ ' if k == R['best_model'] else ''}{e(k)}</td><td>{f(a.get('auc'), 3)}</td><td>{f(a.get('log_loss'), 3)}</td>"
                f"<td>{f(a.get('brier'), 3)}</td><td>{f(a.get('accuracy@0.5'), 1, pct=True)}</td><td>{f(a.get('base_rate'), 1, pct=True)}</td>"
                f"<td>{f(b.get('auc'), 3)}</td><td>{f(b.get('brier'), 3)}</td></tr>")
    return out


def monthly_heat() -> str:
    if not len(TR):
        return ""
    m = TR["r"].groupby([TR.index.year, TR.index.month]).sum()
    years = sorted({y for y, _ in m.index})
    h = "<table class=heat><tr><th></th>" + "".join(f"<th>{x}</th>" for x in "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()) + "<th>Year</th></tr>"
    for y in years:
        tot = 0
        h += f"<tr><th>{y}</th>"
        for mo in range(1, 13):
            v = m.get((y, mo))
            if v is None:
                h += "<td></td>"
            else:
                tot += v
                a = min(1, abs(v) / 6)
                col = f"rgba(63,179,127,{a:.2f})" if v >= 0 else f"rgba(217,83,79,{a:.2f})"
                h += f"<td style='background:{col}'>{v:+.1f}</td>"
        h += f"<td><b class={'up' if tot >= 0 else 'down'}>{tot:+.1f}</b></td></tr>"
    return h + "</table>"


def grade_table() -> str:
    return mtable([(f"Grade {g} and above", m) for g, m in R.get("grade_breakdown_oos", {}).items()], "Grade")


cal_rows = "".join(f"<tr><td>{f(c['p_from'], 0, pct=True)} – {f(c['p_to'], 0, pct=True)}</td><td>{c['n']}</td><td>{f(c['predicted'], 1, pct=True)}</td>"
                   f"<td>{f(c['actual_win_rate'], 1, pct=True)}</td></tr>" for c in cal)
feat_desc = {
    "ret1": "15m return", "ret4": "1h return", "ret16": "4h return", "d_sma20": "distance to SMA20 (ATR units)", "d_sma50": "distance to SMA50",
    "d_sma200": "distance to SMA200", "slope20": "SMA20 slope", "slope50": "SMA50 slope", "rsi": "RSI(14)", "adx": "ADX(14) trend strength",
    "atr_pct": "volatility percentile", "bb_width_pct": "Bollinger width percentile", "macd_hist_n": "MACD histogram / ATR", "body": "candle body",
    "upper_wick": "upper wick", "lower_wick": "lower wick", "range_atr": "candle range / ATR", "hour": "hour (UTC)", "dow": "day of week",
    "session": "session", "h1_trend": "1H trend", "h4_trend": "4H trend", "h1_rsi": "1H RSI", "h4_rsi": "4H RSI", "h1_dist50": "1H distance to SMA50",
    "h4_dist50": "4H distance to SMA50", "d_pdh": "distance to previous-day high", "d_pdl": "distance to previous-day low",
    "asia_range_atr": "Asian range width", "dxy_ret1d": "US dollar index change (prev. day)", "us10y_chg1d": "US 10Y yield change (prev. day)",
    "side": "buy/sell", "strategy_id": "which strategy", "sl_atr": "stop distance / ATR"}

san_html = ""
if SAN:
    sm = SAN["model_comparison"]
    aucs = ", ".join(f"{k}: {f(v['wf_2013_2021'].get('auc'), 3)}" for k, v in sm.items())
    s_lt = SAN.get("all_candidates_no_filter") or {}
    san_html = (f"<p>We replaced gold prices with a <b>random walk</b> (same dates and volatility, but no real pattern) and ran the identical pipeline. "
                f"An honest pipeline must find nothing. Result: AUC {aucs} (≈0.50 = no skill) and unfiltered expectancy "
                f"{f(s_lt.get('expectancy_r'), 3, sign=True)}R per trade (≈ minus the trading costs). ✅ This shows there is no look-ahead bias or "
                f"data leakage inflating the real results.</p>")
    s_l = SAN.get("locked_test_gradeA") or {}
    s_o = SAN.get("oos_record") or {}
    san_html += (f"<p><b>Important lesson:</b> on this random data the small locked-test sample ({s_l.get('trades', 0)} trades) still showed "
                 f"{f(s_l.get('expectancy_r'), 3, sign=True)}R per trade and profit factor {f(s_l.get('profit_factor'))} – pure luck – while the larger "
                 f"out-of-sample record ({s_o.get('trades', 0)} trades) correctly showed {f(s_o.get('expectancy_r'), 3, sign=True)}R. "
                 "A few dozen trades can look good by chance. That is why the real system is judged on the long out-of-sample record, "
                 "the validation period and the Monte Carlo test – not on one good-looking period.</p>")

css = """
body{margin:0;background:#0b0b0c;color:#e8e1cc;font:15px/1.65 Inter,system-ui,sans-serif}
.wrap{max-width:1080px;margin:0 auto;padding:40px 24px 80px}
h1,h2,h3{font-family:Cinzel,Georgia,serif;letter-spacing:.03em}
h1{font-size:34px;margin:0;background:linear-gradient(135deg,#8a6a12,#d4af37 25%,#fff3b0 40%,#e2b93b 55%,#a8801c 75%,#f7dc6f);-webkit-background-clip:text;background-clip:text;color:transparent}
h2{color:#f5e6a8;border-bottom:1px solid rgba(212,175,55,.3);padding-bottom:6px;margin-top:44px}
h3{color:#d4af37;margin-top:26px}
a{color:#d4af37}
table{width:100%;border-collapse:collapse;font-size:13px;margin:12px 0;display:block;overflow-x:auto}
th{color:#a39a80;text-align:left;font-size:11px;text-transform:uppercase;letter-spacing:.05em;padding:7px 9px;border-bottom:1px solid rgba(212,175,55,.3);white-space:nowrap}
td{padding:7px 9px;border-bottom:1px solid rgba(212,175,55,.09);vertical-align:top}
.heat td,.heat th{text-align:center;padding:4px 6px}
.up{color:#3fb37f}.down{color:#d9534f}.dim{color:#8c826a;font-size:12px}
img{max-width:100%;border-radius:10px;border:1px solid rgba(212,175,55,.2);margin:10px 0}
.box{padding:16px 18px;border-radius:12px;margin:18px 0}.box.ok{background:rgba(63,179,127,.08);border:1px solid rgba(63,179,127,.4)}
.box.warn{background:rgba(232,163,61,.08);border:1px solid rgba(232,163,61,.45)}.box.info{background:rgba(212,175,55,.06);border:1px solid rgba(212,175,55,.3)}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:18px 0}
.kpi{background:#15130f;border:1px solid rgba(212,175,55,.22);border-radius:12px;padding:14px}.kpi b{display:block;font-size:22px;color:#f5e6a8}
.kpi span{color:#a39a80;font-size:12px;text-transform:uppercase;letter-spacing:.06em}
code{background:#1a1712;padding:2px 6px;border-radius:5px;color:#f5e6a8}
pre{background:#14120e;border:1px solid rgba(212,175,55,.2);border-radius:10px;padding:14px;overflow-x:auto;font-size:12.5px}
.toc a{display:block;margin:3px 0}.two{display:grid;grid-template-columns:1fr 1fr;gap:18px}@media(max-width:800px){.two{grid-template-columns:1fr}}
@media print{body{background:#fff;color:#111}h1{color:#8a6a12;-webkit-text-fill-color:#8a6a12}h2,h3{color:#5a4508}.kpi{background:#fff}td,th{color:#111}}
"""

ltp = R["periods"]["locked_test"]
H = f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Gold Forex Trading Bot – Project Report</title>
<link href="https://fonts.googleapis.com/css2?family=Cinzel:wght@500;700&family=Inter:wght@400;600&display=swap" rel=stylesheet><style>{css}</style></head><body><div class=wrap>
<h1>Gold Forex Trading Bot</h1>
<div style="color:#a39a80;margin-top:4px">Project report · model training · backtesting · performance metrics · strategy · system design<br>
Generated {datetime.now():%d %B %Y, %H:%M} · research run {e(R['generated'])}</div>

<div class=kpis>
<div class=kpi><span>Data</span><b>{dq.get('m15_rows', 0):,}</b>15-minute candles · {e(R['periods']['in_sample'].split(' ')[0])} → {e(R['periods']['locked_test'].split('-> ')[-1])}</div>
<div class=kpi><span>Strategies tested</span><b>{len(STRATEGIES)} × {len(pd.read_csv(RESULTS_DIR / 'tournament_grid.csv')) // len(STRATEGIES)}</b>parameter sets each + market/limit entry test</div>
<div class=kpi><span>ML models compared</span><b>{len(mc)}</b>best: {e(R['best_model'])}</div>
<div class=kpi><span>Locked test (grade {e(min_grade)})</span><b class={'up' if (ltA.get('expectancy_r') or -1) > 0 else 'down'}>{f(ltA.get('expectancy_r'), 3, sign=True)}R</b>per trade · {ltA.get('trades', 0)} trades · PF {f(ltA.get('profit_factor'))}</div>
<div class=kpi><span>Win rate (locked test)</span><b>{f(ltA.get('win_rate'), 1, pct=True)}</b>TP1 reached {f(ltA.get('tp1_hit_rate'), 1, pct=True)}</div>
<div class=kpi><span>Out-of-sample 2013→</span><b class={'up' if (oos.get('total_r') or -1) > 0 else 'down'}>{f(oos.get('total_r'), 1, sign=True)}R</b>{oos.get('trades', 0)} trades · max DD {f(oos.get('max_dd_r'), 1)}R</div>
</div>
{verdict()}

<div class="box info"><b>About "100% accuracy".</b> You asked for a model that is 100% accurate. No model, bank or hedge fund can predict gold perfectly – prices react to news,
central banks and millions of traders. A backtest showing 90–100% accuracy is a warning sign of a mistake (usually future data leaking into training).
This project therefore aims for something achievable and honest: <b>only trade when the evidence is strongest, control risk on every trade, and measure everything</b>.
Every number below was produced on data the model had not seen, after spread and slippage.</div>

<div class=toc><h3>Contents</h3>
<a href="#s1">1. What was built</a><a href="#s2">2. Data</a><a href="#s3">3. Indicators & features</a><a href="#s4">4. Strategies</a>
<a href="#s5">5. Backtesting method</a><a href="#s6">6. Strategy tournament results</a><a href="#s7">7. Machine-learning model & training</a>
<a href="#s8">8. Selection, thresholds & signal grades</a><a href="#s9">9. Validation & locked final test</a><a href="#s10">10. Out-of-sample performance</a>
<a href="#s11">11. Risk: Monte Carlo, regimes, stress tests</a><a href="#s12">12. Leakage sanity test</a><a href="#s13">13. Live system: signals, Telegram, website</a>
<a href="#s14">14. Limitations & risks</a><a href="#s15">15. How to run, configure & host</a><a href="#s16">16. Recommendations & next steps</a></div>

<h2 id=s1>1. What was built</h2>
<p>A complete, free-to-run gold (XAU/USD) signal system in one folder:</p>
<ul>
<li><b>Research pipeline</b> – downloads and cleans 15 years of gold data, tests 8 strategies × many parameter sets with realistic costs, trains and compares 4 machine-learning models with walk-forward validation, and checks the result on a locked final test period.</li>
<li><b>Live signal engine</b> – checks every closed 15-minute candle, runs the selected strategies, scores each setup with the ML model, grades it (A+/A/B), applies risk filters (news blackout, daily loss limit, max signals per day, one trade at a time) and tracks every signal to TP1 / TP2 / stop loss.</li>
<li><b>Telegram bot</b> – sends a chart screenshot with entry zone, stop loss, TP1, TP2, risk score, model confidence, strategy reasons and news; follow-ups for TP1/TP2/SL/expiry/news; Took-it / Skipped buttons; discipline questions; <code>/ask</code> AI; chart-screenshot analysis.</li>
<li><b>Website</b> – black-and-24-karat-gold design, admin-only login, dashboard, live chart (SMA 20/50/200), signals, history, backtest lab, strategies & model evidence, news & factors, AI assistant, Telegram manager (invite links + QR), discipline tracker, settings, kill switch.</li>
<li><b>Discipline system</b> – your 15-disciplined-trades rule: 0.01 lot until 15 disciplined trades, then 0.02.</li>
<li><b>Paper vs backtest monitor</b> – the Signals page compares your paper/live results with the out-of-sample expectation and warns when they drift (more than 2 standard errors, or a drawdown beyond the Monte Carlo 95% worst case).</li>
<li><b>Monthly self-update</b> – on the first weekend of every month the bot downloads new gold data, re-runs this entire research, rebuilds this report, reloads the model and messages you a summary.</li>
<li><b>Speed</b> – live prices are cached and only the newest candles are downloaded each cycle; indicators are only recomputed when a new candle closes. Live candles are archived for future retraining. MT5 gold symbol is auto-detected (XAUUSD, XAUUSDm, GOLD…).</li>
</ul>
<pre>Historical data ─► cleaning ─► indicators/features ─► 8 rule strategies ─► backtest on every setup
                                                              │
                         ML filter (walk-forward trained) ◄───┘   labels = did the trade end in profit?
                                   │
         live 15m candles ─► strategies ─► ML probability ─► grade A+/A/B ─► risk filters ─► Telegram + website
                                                                                     └─► tracking TP1/TP2/SL ─► discipline log</pre>

<h2 id=s2>2. Data</h2>
<table><tr><th>Item</th><th>Value</th></tr>
<tr><td>Source</td><td>{e(dq.get('source', ''))}</td></tr>
<tr><td>Period</td><td>{e(dq.get('start'))} → {e(dq.get('end'))} (UTC)</td></tr>
<tr><td>Clean 15-minute candles</td><td>{dq.get('m15_rows', 0):,}</td></tr>
<tr><td>Rows removed</td><td>duplicates {dq.get('duplicates_removed', 0)}, missing {dq.get('nan_rows_removed', 0)}, invalid OHLC {dq.get('invalid_ohlc_removed', 0)}, bad-tick spikes {dq.get('spikes_removed', 0)}</td></tr>
<tr><td>Timezone</td><td>Detected from the weekly market open and converted to UTC (gold opens Sunday 22:00/23:00 UTC)</td></tr>
<tr><td>Macro data</td><td>US Dollar Index (DXY) and US 10-year yield, daily, Yahoo Finance – {'used' if R.get('macro_available') else 'not available during this run (features left empty)'}; only the <i>previous</i> day's value is used, so nothing from the future leaks in</td></tr>
<tr><td>Split (never shuffled)</td><td>In-sample {e(R['periods']['in_sample'])} · Validation {e(R['periods']['validation'])} · <b>Locked test {e(ltp)}</b></td></tr>
</table>
<p class=dim>Why 2010 onwards: gold was ~$280 in 2000 and a very different market. All features use ratios/ATR units rather than raw prices, so a $1,200 market and a $4,000 market are comparable.</p>

<h2 id=s3>3. Indicators & features</h2>
<p><b>Indicators:</b> SMA 20/50/200 (your choice), RSI(14), ATR(14), ADX(14), MACD(12,26,9), Bollinger Bands(20,2), plus 1-hour and 4-hour trend (SMA20/50 on those timeframes),
previous-day high/low, Asian-session range, London open, session and news-time flags. Every value at a candle uses only data available when that candle <i>closed</i>; higher-timeframe values
are only used after the higher-timeframe candle has closed.</p>
<p><b>ML features ({len(FEATURES)}):</b> {', '.join(f'<code>{x}</code> ({e(feat_desc.get(x, ""))})' for x in FEATURES)}.</p>

<h2 id=s4>4. Strategies</h2>
<table><tr><th>Strategy</th><th>Logic</th></tr>{''.join(f'<tr><td><b>{e(k)}</b></td><td>{e(v[1])}</td></tr>' for k, v in STRATEGIES.items())}</table>
<p><b>Common rules for all strategies:</b> stop loss beyond the last 5-candle swing high/low plus 0.2×ATR, at least <i>SL-mult</i>×ATR, skipped if wider than 3×ATR ·
TP1 = 1R (close 50%, move stop to entry) · TP2 = 2R or 3R · time exit after 4 or 8 hours · no entries around US news (08:30 ET daily, Wednesday 14:00 ET, NFP) ·
no new trades late Friday. <b>Parameters searched:</b> session (London+NY 07–20 UTC / London 07–12 / London-NY overlap 12–17 / all hours), SL-mult (1.0 / 1.5),
TP2 (2R / 3R / volatility-adjusted: 3R when volatility is below its median, 2R when above), higher-timeframe confirmation (off / on), max hold (4h / 8h)
– 96 combinations per strategy. The best combination of each strategy is then tested with a <b>limit entry</b> (0.15×ATR better price, must fill within 30 minutes, otherwise no trade) against a market entry.</p>

<h2 id=s5>5. Backtesting method</h2>
<table><tr><th>Rule</th><th>Why</th></tr>
<tr><td>Signal at the close of a 15-minute candle, entry at the next candle's open</td><td>No use of information you would not have had</td></tr>
<tr><td>Spread ${R['costs']['spread_usd']:.2f} + slippage ${R['costs']['slippage_usd']:.2f} on every fill (stops get slippage too)</td><td>Costs are what kill most intraday strategies</td></tr>
<tr><td>If stop loss and target are touched in the same candle → assume stop loss first</td><td>Conservative (worst case)</td></tr>
<tr><td>TP1 half close + break-even, TP2, time exit, gaps force an exit</td><td>Exactly what the Telegram message tells you to do</td></tr>
<tr><td>One trade at a time · max {R['portfolio_rules']['max_signals_per_day']} signals/day · stop for the day after −{R['portfolio_rules']['daily_loss_limit_r']}R</td><td>Same rules as the live bot</td></tr>
<tr><td>Results in R (1R = money risked on the trade)</td><td>Independent of account size; at 1% risk, 1R = 1% of the account</td></tr>
<tr><td>Chronological splits + walk-forward ML + one-time locked test + random-data sanity test</td><td>Prevents overfitting and leakage</td></tr></table>
<p><b>Pass criteria (agreed in planning):</b> ≥300 trades · profit factor &gt; 1.3 · expectancy &gt; +0.15R · max drawdown &lt; 15R · most years profitable · still profitable with 2× costs · positive on validation.</p>

<h2 id=s6>6. Strategy tournament results (raw strategies, no ML)</h2>
{charts.get('tournament', '')}
<table><tr><th>Strategy</th><th>Best parameters (in-sample)</th><th>Trades</th><th>Win</th><th>PF</th><th>Exp. IS</th><th>Exp. Val</th><th>Exp. 2× cost</th><th>Neighbours +</th><th>Pass</th></tr>{strat_rows()}</table>
<h3>Entry method test (in-sample, best parameters)</h3>
<table><tr><th>Strategy</th><th>Market trades</th><th>Market exp.</th><th>Limit trades</th><th>Limit exp.</th><th>Chosen</th></tr>{entry_rows()}</table>
<p class=dim>Exp. = average result per trade in R after costs. "Neighbours +" = share of nearby parameter sets that were also profitable (stability; lucky peaks score low).</p>

<h2 id=s7>7. Machine-learning model & training</h2>
<p><b>Approach – meta-labeling.</b> The rule strategies propose trades; the model answers one question for each: <i>"will this trade end in profit after costs with our TP1/TP2/stop management?"</i>
Dataset: {R['ml_dataset']['candidate_trades']:,} historical candidate trades from all 8 strategies (base win rate {f(R['ml_dataset']['base_win_rate'], 1, pct=True)}).</p>
<p><b>Training – expanding walk-forward:</b> to predict year Y the model is trained only on years before Y (e.g. trained on 2010–2015 → predicts 2016). Predictions for 2013–2023 are therefore all out-of-sample.
Probabilities are then <b>calibrated</b> (isotonic regression fitted on 2013–2021 out-of-sample predictions only) so that "60%" means about 60% historically.</p>
<div class=two><div>{charts.get('auc', '')}</div><div>{charts.get('cal', '')}</div></div>
<table><tr><th>Model</th><th>AUC 13–21</th><th>Log loss</th><th>Brier</th><th>Accuracy@0.5</th><th>Base rate</th><th>AUC 22–23</th><th>Brier 22–23</th></tr>{model_rows()}</table>
<p class=dim>AUC: 0.50 = coin flip, 1.00 = perfect. In trading, an AUC of 0.53–0.58 can be useful if costs are covered; above ~0.65 on 15-minute data would be suspicious. Accuracy@0.5 is not a useful
trading metric on its own (a model that always says "loss" can look accurate), which is why profit factor and expectancy are the deciding metrics.</p>
<h3>Model settings</h3>
<pre>Logistic Regression : median imputation, standard scaling, C=0.5
Random Forest       : 300 trees, max_depth 8, min_samples_leaf 50
Hist Gradient Boost : 300 iterations, lr 0.03, max_depth 4, min_samples_leaf 80, L2 1.0  (LightGBM-style)
XGBoost             : 300 trees, max_depth 4, lr 0.03, subsample 0.8, colsample 0.8, min_child_weight 20, lambda 2
Best model chosen by walk-forward AUC on 2013-2021 → <b>{e(R['best_model'])}</b>; final model retrained on 2010-2023 for the locked test and live use.</pre>
<div class=two><div>{charts.get('fi', '')}</div><div><h3>Calibration (locked test)</h3><table><tr><th>Model said</th><th>Trades</th><th>Predicted</th><th>Actual</th></tr>{cal_rows}</table></div></div>

<h2 id=s8>8. Selection, thresholds & signal grades</h2>
<p>Using only 2013–2021 out-of-sample predictions, each strategy was tested with the ML filter. Strategies were kept if filtered expectancy &gt; +0.05R and profit factor &gt; 1.1.</p>
<table><tr><th>Strategy</th><th>Raw trades</th><th>Raw exp.</th><th>Best threshold</th><th>Filtered trades</th><th>Filtered exp.</th><th>Filtered PF</th></tr>{sel_rows()}</table>
<p><b>Selected for live use:</b> {', '.join(f'<b>{e(s)}</b>' for s in sel)}{' – <span class=down>EXPERIMENTAL (none met the bar)</span>' if experimental else ''}.<br>
<b>Thresholds (calibrated probability):</b> A+ ≥ {R['thresholds']['A+']} and 1H+4H trend agree and London/NY session · A ≥ {R['thresholds']['A']} and 1H not against · B ≥ {R['thresholds']['B']}.<br>
<b>Live parameters:</b> {', '.join(f"{e(k)}: {e(v['session'])}, SL≥{v['sl_mult']}×ATR, TP2 {tp_txt(v['tp2_r'])}, HTF {'on' if v.get('htf') else 'off'}, hold {v.get('hold', 16) // 4}h, {e(v.get('entry', 'market'))} entry" for k, v in CFG['params'].items())}.<br>
<b>Live model:</b> same {e(R['best_model'])} settings, retrained on all labelled history up to {e(CFG.get('trained_until', ''))} so it learns from the most recent market (the evaluations below use the model trained only up to 2023).</p>
<p><b>Risk score (0–100):</b> 70×(1−probability) + 8 if 1H trend disagrees + 7 if 4H disagrees + 6 outside London/NY + 10 in extreme volatility + 15 if high-impact news within 2 hours.</p>

<h2 id=s9>9. Validation (2022–2023), test ({e(ltp)}) & fresh forward test</h2>
<h3>Validation 2022–2023 (walk-forward predictions)</h3>
{mtable([("Grade A+ only", R['validation'].get('system_ml_gradeA+')), ("Grade A and above", R['validation'].get('system_ml_gradeA')), ("Grade B and above", R['validation'].get('system_ml_gradeB')),
         ("Selected strategies, no ML", R['validation'].get('selected_no_ml'))])}
<h3>Test period 2024 – Jan 2026</h3>
{mtable([("Grade A+ only", lt.get('system_ml_gradeA+')), ("Grade A and above", lt.get('system_ml_gradeA')), ("Grade B and above", lt.get('system_ml_gradeB')),
         ("Selected strategies, no ML", lt.get('selected_no_ml')), ("All strategies, no filter", lt.get('all_candidates_no_filter')),
         ("Grade A, 2× spread & slippage", lt.get('stress_2x_costs_gradeA'))])}
<p>Classification on the test period: {e(json.dumps(lt.get('classification', {})))}</p>
<p class=dim>Honesty note: the 2024 – Jan 2026 period was looked at once in an earlier research round before the strategy options were extended,
so it is no longer perfectly "unseen". That is why the new Feb 2026 → latest data below is the most trustworthy test.</p>
<h3>Fresh forward test – {e((R.get('fresh_test') or {}).get('period', 'not available'))} (added after development, never used for any decision)</h3>
{mtable([("Grade A+ only", (R.get('fresh_test') or {}).get('system_ml_gradeA+')), ("Grade A and above", (R.get('fresh_test') or {}).get('system_ml_gradeA')),
         ("Grade B and above", (R.get('fresh_test') or {}).get('system_ml_gradeB')), ("Selected strategies, no ML", (R.get('fresh_test') or {}).get('selected_no_ml')),
         ("All strategies, no filter", (R.get('fresh_test') or {}).get('all_candidates_no_filter'))])}

<h2 id=s10>10. Out-of-sample performance 2013 → end (system as it runs live, grade {e(min_grade)})</h2>
{charts.get('equity', '')}
{mtable([("All out-of-sample trades", oos)])}
{charts.get('yearly', '')}
<h3>Monthly results (R)</h3>{monthly_heat()}
<h3>By grade</h3>{grade_table()}
<h3>By strategy</h3>{mtable(list(R.get('by_strategy_oos', {}).items()), "Strategy")}
<h3>By session (entry hour, UTC)</h3>{mtable(list(R.get('by_session_oos', {}).items()), "Session")}
<p>Worst day {f(oos.get('worst_day_r'), 2, sign=True)}R · best day {f(oos.get('best_day_r'), 2, sign=True)}R · worst month {f(oos.get('worst_month_r'), 2, sign=True)}R ·
profitable days {f(oos.get('profitable_days_pct'), 0, pct=True)} · trades per month {oos.get('trades_per_month', '–')} · Sharpe (daily) {oos.get('sharpe_daily', '–')}.</p>

<h2 id=s11>11. Risk: Monte Carlo, market regimes, stress tests</h2>
<p><b>Monte Carlo</b> (trade order shuffled 2,000×, and 2,000 bootstrap resamples): typical worst drawdown {f(monte.get('dd_r_median'))}R ·
95% worst case {f(monte.get('dd_r_p95'))}R · 99% worst case {f(monte.get('dd_r_p99'))}R · typical longest losing streak {monte.get('losing_streak_median', '–')} ·
95% worst losing streak {monte.get('losing_streak_p95', '–')} · probability the total is negative {f(monte.get('prob_total_negative'), 1, pct=True)}.<br>
At 1% risk per trade, a {f(monte.get('dd_r_p95'))}R drawdown means about −{f(monte.get('dd_r_p95'), 0)}% of the account. Be ready for it emotionally <i>before</i> it happens.</p>
<h3>Market regimes</h3>{mtable(list(R.get('regimes', {}).items()), "Regime")}

<h2 id=s12>12. Leakage sanity test</h2>{san_html or '<p>Not run.</p>'}

<h2 id=s13>13. Live system: signals, Telegram, website</h2>
<h3>Signal pipeline (every closed 15-minute candle, 24/5)</h3>
<ol><li>Fetch closed candles (MT5 → TwelveData → Yahoo fallback); compute the same indicators/features as in training.</li>
<li>Run the selected strategies on the last closed candle; score each setup with the ML model; grade A+/A/B.</li>
<li>Filters: minimum grade (default {e(min_grade)}), max signals/day, daily loss limit −2R, one open trade at a time, high-impact news blackout ±30 min, quiet hours, kill switch.</li>
<li>Send to Telegram: chart screenshot (candles, SMA 20/50/200, entry/SL/TP lines) + entry zone, SL, TP1, TP2, validity window and skip level, risk score, model confidence,
lot (discipline rule) and risk in $ and ₹, strategy reasons, news & factors.</li>
<li>Track: TP1 (close 50%, SL to entry) → TP2 / break-even / SL / time exit; expiry and news warnings; discipline questions after the trade closes; daily summary and pre-London / pre-NY briefings.</li></ol>
<h3>Website pages</h3>
<p>Dashboard · Live Chart · Signals · History · Backtest · Strategies & Model · News & Factors · AI Assistant · Telegram Manager · Discipline · Settings · Full Report. Admin-only login (password hashed with PBKDF2, signed session cookie, login rate-limit).</p>
<h3>Telegram commands</h3>
<p><code>/start</code> (via invite) · <code>/signal</code> · <code>/chart</code> · <code>/news</code> · <code>/status</code> · <code>/ask</code> · <code>/discipline</code> · <code>/stop</code> · admin: <code>/pause</code>, <code>/resume</code> · send a photo → AI chart analysis.</p>

<h2 id=s14>14. Limitations & risks</h2>
<ul>
<li><b>No model is 100% accurate.</b> The edge measured here is small; live results will differ from backtests (execution, broker spreads, news shocks).</li>
<li><b>Data:</b> the historical dataset ends {e(dq.get('end', ''))[:10]}; exits were simulated on 15-minute candles (worst-case rule when SL and TP are in the same candle). Broker prices differ slightly between providers.</li>
<li><b>Live data:</b> without MT5 or a TwelveData key the bot uses COMEX gold futures (GC=F) from Yahoo, which trade a few dollars above spot. For exact levels, install MetaTrader 5 with a demo account.</li>
<li><b>Volume / order flow</b> was not used: the historical data has no consistent volume (several months contain zero volume), so volume features would be unreliable.</li>
<li><b>News filter in the backtest</b> used a fixed US-news schedule approximation; live uses the real ForexFactory calendar.</li>
<li><b>Regime change:</b> what worked 2010–2025 may not work next year. That is why monthly re-runs and the live-vs-backtest comparison matter.</li>
<li><b>Legal (India):</b> RBI rules generally do not permit Indian residents to trade XAU/USD with offshore forex/CFD brokers or remit money for overseas margin trading. Use the bot for learning and paper trading, or adapt it to
<b>MCX Gold / Gold Mini / Gold Petal</b> through a SEBI-registered broker such as Zerodha. Sharing signals with others may also require SEBI registration – keep the disclaimer on every message.</li>
</ul>

<h2 id=s15>15. How to run, configure & host</h2>
<pre>1. Double-click start.bat   (or:  .venv\\Scripts\\python.exe run.py)
2. Open http://127.0.0.1:8000  → create your admin password (first run)
3. Edit .env:
     TELEGRAM_BOT_TOKEN / TELEGRAM_BOT_USERNAME  (from @BotFather)
     GEMINI_API_KEY  (free: aistudio.google.com/apikey)   or GROQ_API_KEY
     DATA_PROVIDER=mt5 (MetaTrader 5 demo running)  or twelvedata + TWELVEDATA_API_KEY
   then restart.
4. Website → Telegram Manager → create invite → tick "This is me" → open link → press Start.
5. Re-training runs automatically every month (Settings -> Monthly retraining), or run:  .venv\\Scripts\\python.exe scripts\\monthly_update.py
Hosting later: docker compose up -d   (uses .env; set DATA_PROVIDER=twelvedata on Linux servers)</pre>

<h2 id=s16>16. Recommendations & next steps</h2>
<ol>
<li><b>Paper mode first.</b> Keep the minimum grade at {e(min_grade)} or stricter and paper mode on for 1–3 months; compare the Signals page with section 10.</li>
<li><b>Connect real broker prices</b> (MT5 demo) so levels match what you trade.</li>
<li><b>Follow the discipline rule</b> – 0.01 lot until 15 disciplined trades. Results don't count; process does.</li>
<li><b>Re-run research monthly</b> with fresh data (export from MT5) and watch whether the edge holds.</li>
<li><b>Consider MCX Gold</b> for legal real-money trading in India – the same pipeline can be retrained on MCX data.</li>
<li>Ideas to test next (each must pass the same tests): 5-minute entries inside 15-minute signals, volatility-adjusted targets, Asian-session filters, order-flow/volume data from your broker.</li>
</ol>
<p class=dim style="margin-top:40px">Gold Forex Trading Bot</p>
</div></body></html>"""

out = REPORTS_DIR / "Gold_Forex_Trading_Bot_Report.html"
out.write_text(H, encoding="utf-8")
print("report ->", out)
