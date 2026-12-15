"""Start everything: website + live signal engine + Telegram bot.

    python run.py            -> open http://127.0.0.1:8000

Exit code 3 = the bot is already running (port in use) - nothing was started,
so two copies can never fight over Telegram.
"""
import socket
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

import uvicorn  # noqa: E402

from goldbot.config import HOST, PORT  # noqa: E402


def port_in_use(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1" if host in ("0.0.0.0", "") else host, port)) == 0


class _OneLine(__import__("logging").Filter):
    """Network hiccups (Wi-Fi drop, DNS failure) are retried automatically - log one short line, not a traceback."""
    def filter(self, record):
        if record.exc_info and record.exc_info[1] is not None:
            e = record.exc_info[1]
            record.msg = f"network problem, retrying automatically: {type(e).__name__}: {str(e)[:120]}"
            record.args, record.exc_info, record.exc_text = (), None, None
        return True


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for name in ("telegram", "telegram.ext", "httpx"):
        logging.getLogger(name).addFilter(_OneLine())
    for h in logging.getLogger().handlers:
        h.addFilter(_OneLine())
    if port_in_use(HOST, PORT):
        print(f"\n  Gold Forex Trading Bot is already running on port {PORT} - not starting a second copy.\n", flush=True)
        sys.exit(3)
    print(f"\n  Gold Forex Trading Bot  ->  http://{HOST}:{PORT}\n", flush=True)
    uvicorn.run("goldbot.web.app:app", host=HOST, port=PORT, log_level="warning")
