"""Background supervisor for the Gold Forex Trading Bot (Windows).

Started hidden (pythonw.exe, no window) by the Windows Startup shortcut or start_bot.bat:
  * keeps exactly ONE copy of the bot running and restarts it within 30 s if it stops or crashes
  * asks Windows not to go to sleep from inactivity while the bot is running (the screen may still
    turn off). This does not change Windows settings and ends as soon as the bot is stopped.
    Closing a laptop lid, pressing the power button or choosing Sleep still puts the PC to sleep.
  * writes everything to data\\bot.log (rolled over at 5 MB)
Stop it with stop_bot.bat.
"""
from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
LOG = DATA / "bot.log"
PIDFILE = DATA / "supervisor.pid"
PY = ROOT / ".venv" / "Scripts" / "python.exe"
CREATE_NO_WINDOW = 0x08000000
ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001


def pid_alive(pid: int) -> bool:
    k = ctypes.windll.kernel32
    h = k.OpenProcess(0x1000, False, pid)          # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return False
    code = ctypes.c_ulong()
    k.GetExitCodeProcess(h, ctypes.byref(code))
    k.CloseHandle(h)
    return code.value == 259                        # STILL_ACTIVE


def log(msg: str) -> None:
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"[{datetime.now():%d-%m-%Y %H:%M:%S}] {msg}\n")


def main() -> None:
    DATA.mkdir(exist_ok=True)
    if PIDFILE.exists():
        try:
            old = int(PIDFILE.read_text().strip())
            if old != os.getpid() and pid_alive(old):
                return                              # a supervisor is already running - never start a second one
        except ValueError:
            pass
    PIDFILE.write_text(str(os.getpid()))
    ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONUTF8="1")
    log("supervisor started (hidden) - keeping the bot running")
    time.sleep(20)                                  # let Wi-Fi / Tailscale come up after login
    while True:
        if LOG.exists() and LOG.stat().st_size > 5_000_000:
            try:
                os.replace(LOG, DATA / "bot.old.log")
            except OSError:
                pass
        log("starting bot")
        with open(LOG, "a", encoding="utf-8") as out:
            p = subprocess.Popen([str(PY), str(ROOT / "run.py")], cwd=str(ROOT), stdout=out, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, env=env, creationflags=CREATE_NO_WINDOW)
            (DATA / "bot.pid").write_text(str(p.pid))
            code = p.wait()
        if code == 3:
            log("bot already running elsewhere (port in use) - checking again in 5 minutes")
            time.sleep(300)
        else:
            log(f"bot stopped (code {code}) - restarting in 30 seconds")
            time.sleep(30)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:                           # never die silently
        log(f"supervisor error: {e}")
        sys.exit(1)
