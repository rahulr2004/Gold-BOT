"""Leakage / honesty test.

Runs the COMPLETE research pipeline on a synthetic random-walk price series that
has the same calendar and volatility as gold but contains NO real pattern.
If the pipeline is honest (no look-ahead bias, no data leakage), the ML model
must score AUC ~0.50 and the locked test must NOT show a meaningful profit.
Results -> results/sanity_random.json
"""
import json
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import goldbot.data as D  # noqa: E402
import goldbot.research as R  # noqa: E402
from goldbot.config import RESULTS_DIR  # noqa: E402

if __name__ == "__main__":
    real = D.load_m15()
    rng = np.random.default_rng(42)
    idx = real.index
    vol = real["close"].pct_change().std()
    c = real["close"].iloc[0] * np.exp(np.cumsum(rng.normal(0, vol, len(idx))))
    o = np.r_[c[0], c[:-1]]
    spread_hl = (real["high"] - real["low"]).to_numpy() / real["close"].to_numpy() * c
    h = np.maximum(o, c) + rng.random(len(c)) * spread_hl * 0.5
    lo = np.minimum(o, c) - rng.random(len(c)) * spread_hl * 0.5
    fake = pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "volume": 0.0, "n_m1": 15}, index=idx)
    tmp = Path(tempfile.mkdtemp())
    D.M15_PARQUET = D.M1_PARQUET = tmp / "fake.parquet"
    fake.to_parquet(D.M15_PARQUET)
    R.load_m15, R.load_m1 = D.load_m15, D.load_m1
    R.RESULTS_DIR = R.MODELS_DIR = tmp
    rep = R.run(fast=True)
    out = {"description": "Full pipeline on random-walk prices (no real pattern). Expect AUC ~0.5 and no reliable profit.",
           "model_comparison": rep["model_comparison"], "locked_test_gradeA": rep.get("locked_test", {}).get("system_ml_gradeA"),
           "oos_record": rep.get("oos_record_2013_end"), "all_candidates_no_filter": rep.get("locked_test", {}).get("all_candidates_no_filter")}
    (RESULTS_DIR / "sanity_random.json").write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps({k: v for k, v in out.items() if k != "oos_record"}, indent=1, default=str))
