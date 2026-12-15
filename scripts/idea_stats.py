"""Backtests every switch on the Settings page so you can see what turning it on/off does.

  * each of the 8 strategies on its own (tested parameters, no ML), 2013-2023 and 2024 -> latest
  * ML filter on vs off for the selected strategies
  * each extra idea (trend confirmation, support/resistance room, rejection candle) applied on top
    of the current system's out-of-sample trades
Results -> results/idea_stats.json  (run automatically after monthly retraining)
"""
import json
import sys
import warnings
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from goldbot import backtest as bt  # noqa: E402
from goldbot import ideas, research  # noqa: E402
from goldbot.config import MODELS_DIR, RESULTS_DIR  # noqa: E402
from goldbot.strategies import STRATEGIES, Params, signals  # noqa: E402

KEYS = ("trades", "trades_per_month", "win_rate", "expectancy_r", "profit_factor", "total_r", "max_dd_r")


def m(trades) -> dict:
    x = bt.metrics(trades)
    return {k: x.get(k) for k in KEYS}


def periods(trades) -> dict:
    if trades is None or trades.empty:
        return {"2013_2023": {"trades": 0}, "2024_latest": {"trades": 0}, "all": {"trades": 0}}
    return {"2013_2023": m(trades[(trades.index >= "2013-01-01") & (trades.index < "2024-01-01")]),
            "2024_latest": m(trades[trades.index >= "2024-01-01"]), "all": m(trades[trades.index >= "2013-01-01"])}


if __name__ == "__main__":
    print("loading data ...", flush=True)
    ctx, book, _ = research.prepare()
    rj = json.loads((RESULTS_DIR / "research.json").read_text())
    cfg = json.loads((MODELS_DIR / "live_config.json").read_text())
    params = {x["strategy"]: x["best_params"] for x in rj["leaderboard"]}
    params.update(cfg.get("params", {}))
    out = {"generated": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"), "strategies": {}, "ideas": {}, "ml": {}}

    raw = {}
    for s in STRATEGIES:
        p = Params(**params[s])
        sim = bt.simulate_candidates(book, signals(ctx, p), p.tp2_r, bt.Costs(), p.hold)
        sim = sim[sim.index >= "2013-01-01"] if not sim.empty else sim
        raw[s] = research.portfolio(sim, ctx)
        out["strategies"][s] = {"selected": s in cfg.get("selected", []), "params": params[s], "no_ml": periods(raw[s])}
        print("strategy", s, out["strategies"][s]["no_ml"]["all"], flush=True)

    # ML filter on / off (selected strategies)
    sel = cfg.get("selected", [])
    sys_trades = pd.read_parquet(RESULTS_DIR / "oos_trades.parquet").sort_index()
    if sel:
        both = pd.concat([raw[s].assign(strategy=s) for s in sel if raw[s] is not None and not raw[s].empty]).sort_index()
        both = both[~both.index.duplicated()]
        out["ml"] = {"on": periods(sys_trades), "off": periods(research.portfolio(both, ctx))}

    # extra ideas on top of the current system
    masks = ideas.vector_masks(ctx, sys_trades)
    for k, mask in masks.items():
        out["ideas"][k] = {"without": periods(sys_trades), "with": periods(sys_trades[mask]),
                           "kept_pct": round(float(mask.mean()), 3) if len(mask) else None}
        print("idea", k, "kept", out["ideas"][k]["kept_pct"], out["ideas"][k]["with"]["all"], flush=True)
    (RESULTS_DIR / "idea_stats.json").write_text(json.dumps(out, indent=2, default=str))
    print("saved results/idea_stats.json", flush=True)
