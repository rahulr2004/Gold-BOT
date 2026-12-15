"""Monthly maintenance (run automatically by the bot on the first weekend of each month,
or manually):  .venv\\Scripts\\python.exe scripts\\monthly_update.py

1. download any new monthly XAU/USD files from HistData
2. rebuild the processed 15-minute dataset + refresh DXY / US10Y
3. re-run the full research pipeline (tournament -> ML -> tests)
4. rebuild the report
Writes results/last_retrain.json with a short summary.
"""
import json
import runpy
import sys
import time
import traceback
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
warnings.filterwarnings("ignore")

from goldbot import data, research  # noqa: E402
from goldbot.config import RESULTS_DIR  # noqa: E402
from goldbot.macro import fetch_macro  # noqa: E402


def next_month_needed() -> str:
    files = sorted((ROOT / "data" / "raw" / "histdata_m1").glob("DAT_MT_XAUUSD_M1_*.csv"))
    yms = [f.stem.split("_")[-1] for f in files if len(f.stem.split("_")[-1]) == 6]
    if not yms:
        return "202602"
    y, m = int(max(yms)[:4]), int(max(yms)[4:])
    y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return f"{y}{m:02d}"


if __name__ == "__main__":
    t0 = time.time()
    summary = {"started": time.strftime("%Y-%m-%d %H:%M"), "ok": False}
    try:
        import download_data
        download_data.histdata_from(next_month_needed())
        q = data.build_processed()
        summary["data_end"] = q.get("end")
        fetch_macro()
        rep = research.run()
        runpy.run_path(str(ROOT / "scripts" / "make_report.py"), run_name="__main__")
        runpy.run_path(str(ROOT / "scripts" / "idea_stats.py"), run_name="__main__")
        o = rep.get("oos_record_2013_end", {})
        summary.update(ok=True, selected=rep["strategy_selection"]["selected"], thresholds=rep["thresholds"],
                       experimental=bool(rep.get("selection_warning")), oos_trades=o.get("trades"),
                       oos_expectancy_r=o.get("expectancy_r"), oos_profit_factor=o.get("profit_factor"),
                       fresh=rep.get("fresh_test", {}).get(f"system_ml_grade{rep.get('live_min_grade', 'A')}"))
    except Exception as e:
        summary["error"] = f"{e}\n{traceback.format_exc()[-1500:]}"
    summary["minutes"] = round((time.time() - t0) / 60, 1)
    (RESULTS_DIR / "last_retrain.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))
