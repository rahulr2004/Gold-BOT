"""SQLite storage (switchable to PostgreSQL later). Small helper layer, no ORM."""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone

from .config import DB_PATH, DEFAULT_SETTINGS

_lock = threading.RLock()

SCHEMA = """
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS recipients (
  id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, chat_id TEXT UNIQUE, kind TEXT DEFAULT 'person',
  active INTEGER DEFAULT 1, alerts TEXT, created_at TEXT, is_owner INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS invites (
  token TEXT PRIMARY KEY, name TEXT, created_at TEXT, used_at TEXT, chat_id TEXT);
CREATE TABLE IF NOT EXISTS signals (
  id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, bar_time TEXT, side INTEGER, strategy TEXT,
  grade TEXT, prob REAL, risk INTEGER, entry REAL, zone_lo REAL, zone_hi REAL, skip_level REAL,
  sl REAL, tp1 REAL, tp2 REAL, valid_until TEXT, status TEXT, result_r REAL, closed_at TEXT,
  reasons TEXT, news TEXT, mode TEXT, chart_path TEXT, lot REAL, risk_usd REAL, notes TEXT);
CREATE TABLE IF NOT EXISTS deliveries (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, signal_id INTEGER, chat_id TEXT, kind TEXT, ok INTEGER, error TEXT);
CREATE TABLE IF NOT EXISTS discipline (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, signal_id INTEGER, chat_id TEXT, took INTEGER,
  sl_placed INTEGER, sl_respected INTEGER, no_revenge INTEGER, no_size_increase INTEGER, disciplined INTEGER,
  UNIQUE(signal_id, chat_id));
CREATE TABLE IF NOT EXISTS chat (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, source TEXT, role TEXT, content TEXT);
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def conn() -> sqlite3.Connection:
    c = sqlite3.connect(DB_PATH, check_same_thread=False, timeout=30)
    c.row_factory = sqlite3.Row
    return c


def init() -> None:
    with _lock, conn() as c:
        c.executescript(SCHEMA)
        for k, v in DEFAULT_SETTINGS.items():
            c.execute("INSERT OR IGNORE INTO settings(key,value) VALUES(?,?)", (k, json.dumps(v)))


def q(sql: str, args: tuple = ()) -> list[dict]:
    with _lock, conn() as c:
        return [dict(r) for r in c.execute(sql, args).fetchall()]


def x(sql: str, args: tuple = ()) -> int:
    with _lock, conn() as c:
        cur = c.execute(sql, args)
        return cur.lastrowid


# ---------------- settings ----------------
def get_settings() -> dict:
    s = dict(DEFAULT_SETTINGS)
    for r in q("SELECT key,value FROM settings"):
        try:
            s[r["key"]] = json.loads(r["value"])
        except Exception:
            s[r["key"]] = r["value"]
    return s


def set_setting(key: str, value) -> None:
    x("INSERT INTO settings(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
      (key, json.dumps(value)))


# ---------------- recipients ----------------
DEFAULT_ALERTS = {"signal": True, "updates": True, "news": True, "daily": True, "briefing": True}


def recipients(active_only: bool = False, alert: str | None = None) -> list[dict]:
    rows = q("SELECT * FROM recipients" + (" WHERE active=1" if active_only else "") + " ORDER BY id")
    for r in rows:
        r["alerts"] = {**DEFAULT_ALERTS, **json.loads(r["alerts"] or "{}")}
    if alert:
        rows = [r for r in rows if r["alerts"].get(alert)]
    return rows


def add_recipient(name: str, chat_id: str, kind: str = "person", is_owner: int = 0) -> None:
    x("""INSERT INTO recipients(name,chat_id,kind,active,alerts,created_at,is_owner) VALUES(?,?,?,?,?,?,?)
         ON CONFLICT(chat_id) DO UPDATE SET active=1, name=excluded.name, kind=excluded.kind,
             is_owner=MAX(recipients.is_owner, excluded.is_owner)""",
      (name, str(chat_id), kind, 1, json.dumps(DEFAULT_ALERTS), now_iso(), is_owner))


def update_recipient(rid: int, **kw) -> None:
    if "alerts" in kw:
        kw["alerts"] = json.dumps(kw["alerts"])
    for k, v in kw.items():
        if k in ("name", "active", "alerts", "kind", "is_owner"):
            x(f"UPDATE recipients SET {k}=? WHERE id=?", (v, rid))


def log_delivery(signal_id, chat_id, kind, ok, error="") -> None:
    x("INSERT INTO deliveries(ts,signal_id,chat_id,kind,ok,error) VALUES(?,?,?,?,?,?)",
      (now_iso(), signal_id, str(chat_id), kind, int(ok), str(error)[:300]))


# ---------------- discipline ----------------
def discipline_count(chat_id: str | None = None) -> dict:
    """Counts for one chat, or (default) for the owner's Telegram chat(s)."""
    if chat_id:
        rows = q("SELECT * FROM discipline WHERE took=1 AND chat_id=? ORDER BY id", (str(chat_id),))
    else:
        rows = q("SELECT * FROM discipline WHERE took=1 AND chat_id IN "
                 "(SELECT chat_id FROM recipients WHERE is_owner=1) ORDER BY id")
    done = sum(1 for r in rows if r["disciplined"] == 1)
    broken = sum(1 for r in rows if r["disciplined"] == 0)
    return {"disciplined": done, "broken": broken, "logged": len(rows), "rows": rows}
