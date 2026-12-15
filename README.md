# Gold Forex Trading Bot

XAU/USD (gold) signal system: machine-learning-filtered 15-minute strategies, strict backtesting,
a black-and-gold admin website, Telegram alerts with chart screenshots, an AI mentor and a
discipline tracker. Runs free on your own PC; Docker-ready for hosting later.

> Educational software – not financial advice. No model is 100% accurate. Read
> `reports/Gold_Forex_Trading_Bot_Report.html` before trusting any signal.

## Quick start on Windows

Install Git and Python 3.12. In PowerShell run the following commands.

```powershell
git clone https://github.com/rahulr2004/Gold-BOT.git
cd Gold-BOT
Copy-Item .env.example .env
python -c "import secrets; print(secrets.token_hex(32))"
```

Paste the generated value into SECRET_KEY in your local .env. Keep HOST at 127.0.0.1 for first setup. Never commit credentials.

1. Double-click **start.bat** to create the virtual environment, install dependencies and start the server. If the browser opens too early, refresh once the server finishes starting.
2. Visit http://127.0.0.1:8000 and create your admin password. Keep access local until setup is complete.
3. Configure optional integrations below and restart. In Telegram Manager create an invite, select **This is me**, open the invite and press **Start**.

## How the system works

The feed supplies candles to the strategy engine. Indicators and market context feed the entry rules and ML filter. The dashboard presents signals, charts and history. SQLite stores local state. Telegram can deliver alerts and the AI assistant can explain setups using an external provider.

The included [model configuration](models/live_config.json) selects the London SMA pullback strategy with a histogram gradient boosting model and minimum grade A. It records a training cutoff of 9 January 2026. See the [research results](results/research.json), [parameter sweep](results/tournament_grid.csv) and [HTML report](reports/Gold_Forex_Trading_Bot_Report.html) for the saved experiment. Download the report and open it locally.

Only load trusted joblib files. A fresh clone includes model artifacts and research outputs. Historical datasets, private settings, user records, logs and virtual environments stay local.

## Background operation

After initial setup use **start_bot.bat** to launch the Windows supervisor and **stop_bot.bat** to stop it. Check data/bot.log for startup errors. To launch at sign-in, place a shortcut to start_bot.bat in the Windows shell:startup folder. Cloning the repository does not install a shortcut.

## `.env` settings

| Key | What it is |
|---|---|
| `TELEGRAM_BOT_TOKEN`, `TELEGRAM_BOT_USERNAME` | Create a bot with **@BotFather** in Telegram (`/newbot`) |
| `GEMINI_API_KEY` | Free AI key from <https://aistudio.google.com/apikey> (or `GROQ_API_KEY` from <https://console.groq.com/keys>) |
| `DATA_PROVIDER` | `auto` (default), `mt5` (MetaTrader 5 demo running on this PC – best), `twelvedata` (+ `TWELVEDATA_API_KEY`), `yahoo` (no key, COMEX futures approximation) |
| `ADMIN_USERNAME` / `ADMIN_PASSWORD` | Optional – leave the password empty to create it in the browser |
| `SPREAD`, `SLIPPAGE` | Backtest cost assumptions in USD/oz |

For MT5: install MetaTrader 5, open a demo account, keep it running, then `pip install MetaTrader5` and set `DATA_PROVIDER=mt5`.

## Rebuilding the research

Run these commands from the repository root after installing dependencies. Back up models and results first. Training replaces saved artifacts. The default download supplies 15-minute history. For optional minute data run the downloader with --m1 and a year. Data coverage and execution resolution can change the results.

```bat
.venv\Scripts\python.exe scripts\download_data.py
```

Use --fast on run_research.py for a two-model trial or --skip-data to reuse previously processed files.

```bat
.venv\Scripts\python.exe scripts\run_research.py      :: data -> tournament -> ML -> locked test
.venv\Scripts\python.exe scripts\sanity_random_test.py :: leakage check on random data
.venv\Scripts\python.exe scripts\make_report.py        :: rebuild the report
```
Then click **Settings → Reload trained model** (or restart).

## Folder layout

```
Gold Bot/
├─ run.py, start.bat, .env, requirements.txt, Dockerfile, docker-compose.yml
├─ goldbot/
│  ├─ config.py        settings from .env
│  ├─ data.py          loading, cleaning, timezone detection, 15m resampling
│  ├─ indicators.py    SMA, RSI, ATR, ADX, MACD, Bollinger
│  ├─ features.py      market context + ML features (no look-ahead)
│  ├─ strategies.py    8 rule strategies + parameters
│  ├─ backtest.py      realistic backtest engine, metrics, Monte Carlo
│  ├─ ml.py            4 models, walk-forward, calibration, importance
│  ├─ research.py      full research pipeline (tournament -> ML -> locked test)
│  ├─ signal_logic.py  grades A+/A/B and risk score (shared by backtest + live)
│  ├─ engine.py        live signal engine + tracking + briefings
│  ├─ telegram_bot.py  Telegram delivery, commands, buttons, discipline
│  ├─ ai.py            Gemini / Groq AI mentor (your master prompt)
│  ├─ news.py          calendar, headlines, DXY & yields
│  ├─ chart.py         chart screenshots
│  ├─ feed.py, yahoo.py live data providers
│  ├─ db.py            SQLite storage
│  └─ web/             FastAPI app, templates, gold theme
├─ scripts/            download_data, run_research, sanity_random_test, make_report
├─ data/               raw + processed data, SQLite DB, chart images
├─ models/             trained model + live configuration
├─ results/            research results (JSON, trades)
└─ reports/            Gold_Forex_Trading_Bot_Report.html
```

## Hosting later

```bash
docker compose up -d
```
Use `DATA_PROVIDER=twelvedata` on Linux servers (MetaTrader 5 is Windows-only). Put the site behind HTTPS
(e.g. Caddy or Cloudflare Tunnel) before exposing it to the internet.


Compose sets the provider to Twelve Data and publishes port 8000 on all interfaces. Set TWELVEDATA_API_KEY in .env and change the port mapping to "127.0.0.1:8000:8000" for local access. The data, models, results and reports directories are mounted from the host.

## Verification and troubleshooting

The full self-test requires processed candles. To prepare them without retraining the supplied model, run the following after installing dependencies.

```bat
.venv\Scripts\python.exe scripts\download_data.py
.venv\Scripts\python.exe -c "from goldbot import data; print(data.build_processed())"
.venv\Scripts\python.exe scripts\self_test.py
```

The seven checks cover templates, authenticated routes, signal tracking, Telegram formatting, strategy filters, settings and regression cases. Tests use a temporary database. A missing xauusd_m15.parquet means the processing step has not completed.

If the dashboard is unavailable, run the server in the foreground with start.bat and check for port conflicts. If Telegram is silent, verify the bot token, username and invite acceptance. If the model fails to load after a dependency upgrade, rebuild it in the active environment.
