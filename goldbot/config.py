"""Central configuration. Every secret / setting comes from the .env file so the
project can be moved to a server later without code changes."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROC_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
REPORTS_DIR = ROOT / "reports"
DB_PATH = Path(os.getenv("DB_PATH", str(DATA_DIR / "goldbot.db")))
for _d in (RAW_DIR, PROC_DIR, MODELS_DIR, RESULTS_DIR, REPORTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

BOT_NAME = "Gold Forex Trading Bot"
SYMBOL = "XAUUSD"

# ---------------- secrets / integrations ----------------
ADMIN_USERNAME = os.getenv("ADMIN_USERNAME", "admin")
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "")          # plain, hashed at start-up
SECRET_KEY = os.getenv("SECRET_KEY", "change-me-please")
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_BOT_USERNAME = os.getenv("TELEGRAM_BOT_USERNAME", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
TWELVEDATA_API_KEY = os.getenv("TWELVEDATA_API_KEY", "")
DATA_PROVIDER = os.getenv("DATA_PROVIDER", "auto")  # auto | mt5 | twelvedata | yahoo
MT5_SYMBOL = os.getenv("MT5_SYMBOL", "XAUUSD")

HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "8000"))

# ---------------- trading / backtest assumptions ----------------
SPREAD = float(os.getenv("SPREAD", "0.30"))        # USD per oz, round-trip quoted spread
SLIPPAGE = float(os.getenv("SLIPPAGE", "0.05"))    # USD per oz per fill
OZ_PER_LOT = 100
MAX_HOLD_BARS = 16                                  # 16 x 15m = 4 hours, then time exit
SESSION_LNY = (7, 20)                               # London+NY window in UTC hours [start, end)

# Default runtime settings (editable from the website, stored in the DB)
DEFAULT_SETTINGS = {
    "min_grade": "A",              # A+, A or B
    "max_signals_per_day": 5,
    "daily_loss_limit_r": 2.0,     # stop signals after -2R in a day
    "risk_percent": 1.0,
    "account_balance_usd": 1000.0,
    "usd_inr": 88.0,
    "signal_valid_minutes": 30,
    "quiet_hours_ist": "",         # e.g. "00:00-06:00"
    "paper_mode": True,
    "paused": False,
    "discipline_lot_base": 0.01,
    "discipline_lot_scaled": 0.02,
    "discipline_target": 15,
    "auto_retrain": True,
    "idea_mode": "all",            # "all" = every ON idea must pass, "any" = at least one ON idea must pass
    "max_open_trades": 1,          # how many signals may be open at the same time
    "strategy_mode": "any",        # "any" = each ON strategy signals on its own, "all" = every ON strategy must agree
    "strategy_window_bars": 4,     # ALL rule: the other strategies must have agreed within this many 15m candles
    "disabled_strategies": [],     # strategies switched off by the user in Settings          # monthly data update + retraining on the first weekend of the month
}

try:  # the research pipeline recommends the default minimum grade (chosen on validation data)
    import json as _json
    DEFAULT_SETTINGS["min_grade"] = _json.loads((MODELS_DIR / "live_config.json").read_text()).get("min_grade", "A")
except Exception:
    pass

DISCLAIMER ="Educational only - not financial advice. Trading gold carries a high risk of loss."
