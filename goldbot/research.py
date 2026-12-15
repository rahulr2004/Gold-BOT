"""Full research pipeline: strategy tournament -> robustness checks -> ML filter ->
validation -> ONE-TIME locked test -> stress tests -> Monte Carlo. Everything is
saved to results/ and models/ and is used by the website, live engine and report.

Data periods (never shuffled):
  In-sample (development)  2010-2021
  Validation               2022-2023
  Test                     2024 -> Jan 2026
  Fresh forward test       Feb 2026 -> latest (added later; never used for any decision)
"""
from __future__ import annotations

import itertools
import json
import time
from dataclasses import asdict, replace

import joblib
import numpy as np
import pandas as pd

from . import backtest as bt
from . import ml
from .config import MODELS_DIR, RESULTS_DIR, SLIPPAGE, SPREAD
from .data import QUALITY_JSON, load_m1, load_m15
from .features import FEATURES, add_context, add_ml_features
from .macro import load_macro
from .signal_logic import GRADE_ORDER, grade
from .strategies import STRATEGIES, STRATEGY_IDS, Params, signals

IS_END, VAL_START, VAL_END, TEST_START = 2021, 2022, 2023, 2024
FRESH_START = pd.Timestamp("2026-02-01")   # data after this was never seen while developing
WF_FIRST = 2013                      # first walk-forward (out-of-sample) prediction year
MAX_PER_DAY, DLL = 5, 2.0
PASS = {"min_trades": 300, "min_pf": 1.3, "min_exp": 0.15, "max_dd_r": 15.0, "min_year_frac": 0.6}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def per(df: pd.DataFrame, a: int | None, b: int | None) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    y = df.index.year
    m = np.ones(len(df), bool)
    if a is not None:
        m &= y >= a
    if b is not None:
        m &= y <= b
    return df[m]


def prepare():
    m15 = load_m15()
    book = bt.M1Book(load_m1())
    macro = load_macro()
    ctx = add_context(m15)
    ctx = add_ml_features(ctx, macro)
    return ctx, book, macro


def portfolio(trades: pd.DataFrame, ctx: pd.DataFrame) -> pd.DataFrame:
    if trades is None or trades.empty:
        return trades
    return bt.apply_portfolio_rules(trades, ctx["tday"], MAX_PER_DAY, DLL)


def stage_grid(ctx, book, costs):
    grid = list(itertools.product(STRATEGIES, ["lny", "all", "london", "overlap"], [1.0, 1.5], [2.0, 3.0, 0.0],
                                  [False, True], [16, 32]))
    rows, sims = [], {}
    for s, sess, slm, tp, htf, hold in grid:
        p = Params(s, sess, slm, tp, htf, hold)
        sim = bt.simulate_candidates(book, signals(ctx, p), tp, costs, hold)
        sims[p.key] = (p, sim)
        r = {"key": p.key, **asdict(p)}
        for name, a, b in (("is", None, IS_END), ("val", VAL_START, VAL_END)):
            m = bt.metrics(portfolio(per(sim, a, b), ctx))
            r.update({f"{name}_{k}": m.get(k) for k in ("trades", "win_rate", "profit_factor", "expectancy_r",
                                                         "total_r", "max_dd_r", "profitable_years", "years")})
        n, e = r["is_trades"] or 0, r["is_expectancy_r"] or -9
        r["is_score"] = e * np.sqrt(n) if n >= 150 else -99
        rows.append(r)
        log(f"grid {p.key:40s} IS n={n:5d} exp={e:+.3f}  VAL exp={r['val_expectancy_r']}")
    return pd.DataFrame(rows), sims


def neighbours_ok(grid: pd.DataFrame, best: pd.Series) -> dict:
    g = grid[grid.strategy == best.strategy]
    nb = g[((g.session != best.session).astype(int) + (g.sl_mult != best.sl_mult).astype(int)
            + (g.tp2_r != best.tp2_r).astype(int) + (g.htf != best.htf).astype(int)
            + (g.hold != best.hold).astype(int)) == 1]
    frac = float((nb.is_expectancy_r > 0).mean()) if len(nb) else 0.0
    return {"neighbours": int(len(nb)), "neighbours_positive_frac": round(frac, 3),
            "neighbours_mean_exp": round(float(nb.is_expectancy_r.mean()), 4) if len(nb) else None}


def raw_pass(m_is: dict) -> dict:
    checks = {
        "trades>=300": m_is.get("trades", 0) >= PASS["min_trades"],
        "PF>1.3": (m_is.get("profit_factor") or 0) > PASS["min_pf"],
        "expectancy>0.15R": m_is.get("expectancy_r", -1) > PASS["min_exp"],
        "maxDD<15R": m_is.get("max_dd_r", 99) < PASS["max_dd_r"],
        "most_years_profitable": m_is.get("profitable_years", 0) >= PASS["min_year_frac"] * max(m_is.get("years", 1), 1),
    }
    return {"checks": checks, "passed": all(checks.values())}


def build_meta_dataset(ctx, chosen: dict) -> pd.DataFrame:
    parts = []
    for strat, (p, sim) in chosen.items():
        if sim.empty:
            continue
        d = sim.copy()
        f = ctx.loc[d.index, [c for c in FEATURES if c not in ("side", "strategy_id", "sl_atr")]]
        d = d.join(f, rsuffix="_ctx")
        d["strategy"] = strat
        d["strategy_id"] = STRATEGY_IDS[strat]
        for c in ("h1_trend", "h4_trend", "in_lny", "atr_pct", "tday"):
            d[c] = ctx.loc[d.index, c]
        parts.append(d)
    data = pd.concat(parts).sort_index()
    data["y"] = (data["r"] > 0).astype(int)
    return data


def apply_grades(d: pd.DataFrame, pcol: str, thr: dict) -> pd.Series:
    return pd.Series([grade(p, s, h1, h4, l, thr) for p, s, h1, h4, l in
                      zip(d[pcol], d["side"], d["h1_trend"], d["h4_trend"], d["in_lny"])], index=d.index)


def system_trades(d: pd.DataFrame, ctx, pcol: str, thr: dict, strategies: list[str], min_grade: str = "A"):
    x = d[d.strategy.isin(strategies)].copy()
    x["grade"] = apply_grades(x, pcol, thr)
    x = x[x.grade.map(lambda g: GRADE_ORDER.get(g, 0)) >= GRADE_ORDER[min_grade]]
    # if two strategies fire on the same bar keep the higher probability one
    x = x.sort_values(pcol, ascending=False)
    x = x[~x.index.duplicated(keep="first")].sort_index()
    return portfolio(x, ctx)


def run(fast: bool = False) -> dict:
    t0 = time.time()
    log("preparing data")
    ctx, book, macro = prepare()
    costs = bt.Costs()
    report: dict = {"generated": time.strftime("%Y-%m-%d %H:%M"), "periods": {
        "in_sample": f"{ctx.index[0].date()} -> {IS_END}-12-31", "validation": f"{VAL_START}-{VAL_END}",
        "locked_test": f"{TEST_START}-01-01 -> {ctx.index[-1].date()}"},
        "costs": {"spread_usd": SPREAD, "slippage_usd": SLIPPAGE},
        "portfolio_rules": {"max_signals_per_day": MAX_PER_DAY, "daily_loss_limit_r": DLL, "one_trade_at_a_time": True},
        "pass_criteria": PASS, "macro_available": not macro.empty}
    if QUALITY_JSON.exists():
        report["data_quality"] = json.loads(QUALITY_JSON.read_text())

    # ---------------- 1. strategy tournament (in-sample only) ----------------
    log("stage 1: strategy tournament")
    grid, sims = stage_grid(ctx, book, costs)
    grid.to_csv(RESULTS_DIR / "tournament_grid.csv", index=False)
    chosen, leaderboard = {}, []
    for s in STRATEGIES:
        g = grid[grid.strategy == s].sort_values("is_score", ascending=False)
        best = g.iloc[0]
        p, sim = sims[best.key]
        # entry test: market order vs limit order (better price within 30 min, otherwise no trade)
        p_lim = replace(p, entry="limit")
        sim_lim = bt.simulate_candidates(book, signals(ctx, p_lim), p.tp2_r, costs, p.hold)
        m_mk = bt.metrics(portfolio(per(sim, None, IS_END), ctx))
        m_lm = bt.metrics(portfolio(per(sim_lim, None, IS_END), ctx))
        sc = lambda m: (m.get("expectancy_r") or -9) * np.sqrt(m.get("trades") or 0) if (m.get("trades") or 0) >= 150 else -99
        entry_test = {"market": {k: m_mk.get(k) for k in ("trades", "win_rate", "expectancy_r", "profit_factor")},
                      "limit": {k: m_lm.get(k) for k in ("trades", "win_rate", "expectancy_r", "profit_factor")}}
        if sc(m_lm) > sc(m_mk):
            p, sim = p_lim, sim_lim
        entry_test["chosen"] = p.entry
        chosen[s] = (p, sim)
        m_is = bt.metrics(portfolio(per(sim, None, IS_END), ctx))
        m_val = bt.metrics(portfolio(per(sim, VAL_START, VAL_END), ctx))
        # cost stress: double spread and slippage
        sim2 = bt.simulate_candidates(book, signals(ctx, p), p.tp2_r, bt.Costs(SPREAD * 2, SLIPPAGE * 2), p.hold)
        m_st = bt.metrics(portfolio(per(sim2, None, VAL_END), ctx))
        leaderboard.append({"strategy": s, "description": STRATEGIES[s][1], "best_params": asdict(p),
                            "in_sample": m_is, "validation": m_val, "stress_2x_costs": {k: m_st.get(k) for k in (
                                "trades", "profit_factor", "expectancy_r", "total_r")},
                            "stability": neighbours_ok(grid, best), "raw_pass": raw_pass(m_is), "entry_test": entry_test})
    leaderboard.sort(key=lambda r: -(r["in_sample"].get("expectancy_r") or -9) * np.sqrt(r["in_sample"].get("trades") or 0))
    report["leaderboard"] = leaderboard

    # ---------------- 2. ML filter: walk-forward model comparison ----------------
    log("stage 2: building meta-label dataset")
    data = build_meta_dataset(ctx, chosen)
    report["ml_dataset"] = {"candidate_trades": int(len(data)), "base_win_rate": round(float(data.y.mean()), 4),
                            "features": FEATURES}
    dev = data[data.index.year <= VAL_END].copy()
    comp = {}
    for name in (["xgboost", "logreg"] if fast else ml.MODEL_NAMES):
        log("walk-forward", name)
        pr = ml.walk_forward(dev, name, WF_FIRST, VAL_END)
        dev[f"p_{name}"] = pr.to_numpy()
        mi = np.asarray(dev.index.year <= IS_END)
        comp[name] = {"wf_2013_2021": ml.classification_metrics(dev.y[mi].to_numpy(), pr[mi].to_numpy()),
                      "wf_2022_2023": ml.classification_metrics(dev.y[~mi].to_numpy(), pr[~mi].to_numpy())}
    best_model = max(comp, key=lambda k: comp[k]["wf_2013_2021"].get("auc", 0))
    report["model_comparison"] = comp
    report["best_model"] = best_model
    log("best model", best_model)

    # calibrate on 2013-2021 OOS predictions
    pcol = f"p_{best_model}"
    oos = dev[(dev.index.year >= WF_FIRST) & dev[pcol].notna()]
    oos_is = oos[oos.index.year <= IS_END]
    cal = ml.fit_calibrator(oos_is.y.to_numpy(), oos_is[pcol].to_numpy())
    dev["p_cal"] = np.nan
    ok = dev[pcol].notna().to_numpy()
    pc = np.full(len(dev), np.nan)
    pc[ok] = cal.predict(dev[pcol].to_numpy()[ok])
    dev["p_cal"] = pc

    # ---------------- 3. strategy selection + threshold (2013-2021 OOS only) ----------------
    log("stage 3: threshold + strategy selection")
    oos_is = dev[(dev.index.year >= WF_FIRST) & (dev.index.year <= IS_END) & dev.p_cal.notna()]
    sel_rows = []
    for s in STRATEGIES:
        x = oos_is[oos_is.strategy == s]
        raw = bt.metrics(portfolio(x, ctx))
        best = None
        for t in np.round(np.arange(0.40, 0.71, 0.02), 2):
            m = bt.metrics(portfolio(x[x.p_cal >= t], ctx))
            if m.get("trades", 0) >= 60 and (best is None or m["expectancy_r"] * np.sqrt(m["trades"]) >
                                              best[1]["expectancy_r"] * np.sqrt(best[1]["trades"])):
                best = (float(t), m)
        sel_rows.append({"strategy": s, "raw_oos": raw, "best_thr": best[0] if best else None,
                         "filtered_oos": best[1] if best else {}})
    selected = [r["strategy"] for r in sel_rows if r["filtered_oos"].get("expectancy_r", -1) > 0.05
                and (r["filtered_oos"].get("profit_factor") or 0) > 1.1]
    if not selected:   # nothing qualifies -> keep the 2 least-bad, flagged as experimental
        selected = [r["strategy"] for r in sorted(sel_rows, key=lambda r: -(r["filtered_oos"].get("expectancy_r") or -9))[:2]]
        report["selection_warning"] = "No strategy met the selection bar; the 2 best are kept as EXPERIMENTAL (paper only)."
    report["strategy_selection"] = {"rows": sel_rows, "selected": selected}

    best_t = None
    xs = oos_is[oos_is.strategy.isin(selected)]
    for t in np.round(np.arange(0.40, 0.71, 0.01), 2):
        thr = {"A+": t + 0.06, "A": t, "B": t - 0.04}
        m = bt.metrics(system_trades(xs, ctx, "p_cal", thr, selected, "A"))
        if m.get("trades", 0) >= 100 and (best_t is None or m["expectancy_r"] * np.sqrt(m["trades"]) >
                                           best_t[1]["expectancy_r"] * np.sqrt(best_t[1]["trades"])):
            best_t = (float(t), m)
    if best_t:
        tA = best_t[0]
    else:  # too few trades for a portfolio-level search -> use the per-strategy thresholds chosen above
        ts = [r["best_thr"] for r in sel_rows if r["strategy"] in selected and r["best_thr"] is not None]
        tA = float(np.median(ts)) if ts else 0.5
        report["threshold_note"] = "portfolio threshold search had <100 trades; used per-strategy threshold"

    thr = {"A+": round(tA + 0.06, 2), "A": round(tA, 2), "B": round(tA - 0.04, 2)}
    report["thresholds"] = thr
    log("thresholds", thr, "selected", selected)

    # ---------------- 4. validation 2022-2023 (walk-forward predictions) ----------------
    val = dev[(dev.index.year >= VAL_START) & (dev.index.year <= VAL_END)]
    report["validation"] = {
        "system_ml_gradeA": bt.metrics(system_trades(val, ctx, "p_cal", thr, selected, "A")),
        "system_ml_gradeA+": bt.metrics(system_trades(val, ctx, "p_cal", thr, selected, "A+")),
        "system_ml_gradeB": bt.metrics(system_trades(val, ctx, "p_cal", thr, selected, "B")),
        "selected_no_ml": bt.metrics(portfolio(val[val.strategy.isin(selected)].pipe(
            lambda z: z[~z.index.duplicated()]), ctx)),
        "calibration": ml.calibration_table(val.y.to_numpy(), val.p_cal.to_numpy()),
    }

    # ---------------- 5. final model on 2010-2023, LOCKED TEST 2024+ ----------------
    log("stage 5: final model + locked test")
    final = ml.make_model(best_model)
    final.fit(dev[FEATURES], dev.y)
    test = data[(data.index.year >= TEST_START) & (data.index < FRESH_START)].copy()
    fresh = data[data.index >= FRESH_START].copy()
    if len(fresh):
        fresh[pcol] = final.predict_proba(fresh[FEATURES])[:, 1]
        fresh["p_cal"] = cal.predict(fresh[pcol].to_numpy())
        report["fresh_test"] = {
            "period": f"{fresh.index[0].date()} -> {fresh.index[-1].date()}",
            "system_ml_gradeA+": bt.metrics(system_trades(fresh, ctx, "p_cal", thr, selected, "A+")),
            "system_ml_gradeA": bt.metrics(system_trades(fresh, ctx, "p_cal", thr, selected, "A")),
            "system_ml_gradeB": bt.metrics(system_trades(fresh, ctx, "p_cal", thr, selected, "B")),
            "selected_no_ml": bt.metrics(portfolio(fresh[fresh.strategy.isin(selected)].pipe(
                lambda z: z[~z.index.duplicated()]), ctx)),
            "all_candidates_no_filter": bt.metrics(portfolio(fresh[~fresh.index.duplicated()], ctx)),
        }
        log("fresh test", report["fresh_test"]["period"])
    if len(test):
        test[pcol] = final.predict_proba(test[FEATURES])[:, 1]
        test["p_cal"] = cal.predict(test[pcol].to_numpy())
        sysA = system_trades(test, ctx, "p_cal", thr, selected, "A")
        report["locked_test"] = {
            "system_ml_gradeA": bt.metrics(sysA),
            "system_ml_gradeA+": bt.metrics(system_trades(test, ctx, "p_cal", thr, selected, "A+")),
            "system_ml_gradeB": bt.metrics(system_trades(test, ctx, "p_cal", thr, selected, "B")),
            "selected_no_ml": bt.metrics(portfolio(test[test.strategy.isin(selected)].pipe(
                lambda z: z[~z.index.duplicated()]), ctx)),
            "all_candidates_no_filter": bt.metrics(portfolio(test[~test.index.duplicated()], ctx)),
            "classification": ml.classification_metrics(test.y.to_numpy(), test.p_cal.to_numpy(), thr["A"]),
            "calibration": ml.calibration_table(test.y.to_numpy(), test.p_cal.to_numpy()),
        }
        # stress test on the locked period: double costs
        stress_parts = []
        for s in selected:
            p = chosen[s][0]
            s2 = bt.simulate_candidates(book, signals(ctx, p), p.tp2_r, bt.Costs(SPREAD * 2, SLIPPAGE * 2), p.hold)
            s2 = per(s2, TEST_START, None)
            s2 = s2[s2.index < FRESH_START] if not s2.empty else s2
            if not s2.empty:
                s2 = s2[["r", "outcome", "exit_time"]].join(test[test.strategy == s].drop(
                    columns=["r", "outcome", "exit_time"]), how="inner")
                stress_parts.append(s2)
        if stress_parts:
            st = pd.concat(stress_parts).sort_index()
            report["locked_test"]["stress_2x_costs_gradeA"] = bt.metrics(system_trades(st, ctx, "p_cal", thr, selected, "A"))
    else:
        sysA = pd.DataFrame()

    # ---------------- 6. live default grade (chosen on VALIDATION only), full OOS record, Monte Carlo ----------------
    vg = {g: report["validation"][f"system_ml_grade{g}"] for g in ("A+", "A", "B")}
    eligible = [g for g in ("A+", "A", "B") if vg[g].get("trades", 0) >= 20]
    live_grade = max(eligible, key=lambda g: (vg[g].get("expectancy_r") or -9)) if eligible else "A"
    report["live_min_grade"] = live_grade
    vA = report["validation"][f"system_ml_grade{live_grade}"]
    if "selection_warning" not in report and (vA.get("trades", 0) < 20 or (vA.get("expectancy_r") or -1) <= 0.03):
        report["selection_warning"] = ("Selected strategy did not hold up on the 2022-2023 validation data "
                                       "(fewer than 20 trades or less than +0.03R per trade) - kept as EXPERIMENTAL (paper only).")
    oos_all = pd.concat([dev[(dev.index.year >= WF_FIRST) & dev.p_cal.notna()], test if len(test) else None,
                         fresh if len(fresh) else None])
    rec = system_trades(oos_all, ctx, "p_cal", thr, selected, live_grade)
    report["oos_record_2013_end"] = bt.metrics(rec)
    report["monte_carlo"] = bt.monte_carlo(rec["r"].to_numpy()) if len(rec) else {}
    report["grade_breakdown_oos"] = {g: bt.metrics(system_trades(oos_all, ctx, "p_cal", thr, selected, g))
                                     for g in ("A+", "A", "B")}
    report["by_strategy_oos"] = {s: bt.metrics(rec[rec.strategy == s]) for s in selected}
    report["by_session_oos"] = {n: bt.metrics(rec[rec.index.hour.isin(h)]) for n, h in (
        ("asia_00_07", range(0, 7)), ("london_07_12", range(7, 12)), ("overlap_12_17", range(12, 17)),
        ("late_17_24", range(17, 24)))}
    regimes = {"2013 gold crash": (2013, 2013), "2015-2018 range": (2015, 2018), "2020 COVID": (2020, 2020),
               "2022 rate hikes": (2022, 2022), "2024-2026 bull run": (2024, 2026)}
    report["regimes"] = {k: bt.metrics(per(rec, a, b)) for k, (a, b) in regimes.items()}
    imp_src = dev[dev.index.year <= VAL_END]
    report["feature_importance"] = ml.feature_importance(final, imp_src[FEATURES], imp_src.y)[:20]

    # ---------------- 7. save ----------------
    keep_cols = ["side", "strategy", "grade", "p_cal", "r", "outcome", "entry", "sl", "tp1", "tp2", "exit_time", "exit_px"]
    rec[[c for c in keep_cols if c in rec]].to_parquet(RESULTS_DIR / "oos_trades.parquet")
    # live model: same settings, retrained on ALL labelled history before the fresh period (more recent data)
    live_src = data[data.index < FRESH_START]
    live_model = ml.make_model(best_model)
    live_model.fit(live_src[FEATURES], live_src.y)
    joblib.dump({"model": live_model, "calibrator": cal, "features": FEATURES}, MODELS_DIR / "meta_model.joblib")
    live_cfg = {"model": best_model, "thresholds": thr, "selected": selected, "min_grade": live_grade,
                "params": {s: asdict(chosen[s][0]) for s in selected},
                "experimental": "selection_warning" in report, "trained_until": str(live_src.index[-1].date()),
                "generated": report["generated"]}
    (MODELS_DIR / "live_config.json").write_text(json.dumps(live_cfg, indent=2))
    report["runtime_minutes"] = round((time.time() - t0) / 60, 1)
    (RESULTS_DIR / "research.json").write_text(json.dumps(report, indent=2, default=str))
    log("done in", report["runtime_minutes"], "min")
    return report
