"""Step 1 of the project: build data -> backtest tournament -> train ML -> locked test.

    python scripts/run_research.py            # full run (all 4 ML models)
    python scripts/run_research.py --fast     # quicker (2 models)
    python scripts/run_research.py --skip-data  # reuse processed data
"""
import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from goldbot import data, research  # noqa: E402
from goldbot.macro import fetch_macro  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--skip-data", action="store_true")
    a = ap.parse_args()
    if not a.skip_data:
        print("building processed data ...", flush=True)
        print(data.build_processed(), flush=True)
        print("downloading macro data (DXY, US10Y) ...", flush=True)
        m = fetch_macro()
        print("macro rows:", len(m), flush=True)
    rep = research.run(fast=a.fast)
    print("\nSELECTED:", rep["strategy_selection"]["selected"], "THRESHOLDS:", rep["thresholds"])
    print("LOCKED TEST (grade A):", rep.get("locked_test", {}).get("system_ml_gradeA"))
