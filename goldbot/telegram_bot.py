"""Telegram bot: delivery of signals + commands + AI + discipline tracking.

Recipients join with an invite link created on the website (t.me/<bot>?start=<token>).
Commands: /start /stop /signal /chart /news /status /ask /discipline /pause /resume /help
Send a chart screenshot (photo) to get an AI analysis in the master-prompt format.
"""
from __future__ import annotations

import asyncio
import html
import secrets
from pathlib import Path

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ParseMode
from telegram.ext import Application, CallbackQueryHandler, CommandHandler, ContextTypes, MessageHandler, filters

from . import ai, db, news
from .chart import CHART_DIR, render
from .config import BOT_NAME, TELEGRAM_BOT_TOKEN, TELEGRAM_BOT_USERNAME

QUESTIONS = [
    ("sl_placed", "1/4 – Did you place the stop loss immediately after entry?"),
    ("sl_respected", "2/4 – Did you respect the stop loss (no moving it further away)?"),
    ("no_revenge", "3/4 – Did you avoid revenge trading after this trade?"),
    ("no_size_increase", "4/4 – Did you keep the allowed lot size (no impulsive doubling)?"),
]
HELP = (f"🟡 <b>{BOT_NAME}</b>\n\n"
        "/signal – latest signal\n/chart – current 15m chart\n/news – gold news & calendar\n"
        "/status – market, price, open trade\n/ask &lt;question&gt; – ask the AI mentor\n"
        "/discipline – your disciplined-trade count\n/stop – stop receiving alerts\n\n"
        "📸 Send a chart screenshot and the AI will analyse it.")


def plain(text: str) -> str:
    """Make AI markdown readable in Telegram plain text."""
    import re
    text = re.sub(r"^#{1,6}\s*", "", text, flags=re.M)
    text = text.replace("**", "").replace("__", "")
    return re.sub(r"^\s*[*-]\s+", "• ", text, flags=re.M)


def new_invite(name: str, owner: bool = False) -> dict:
    token = ("own_" if owner else "inv_") + secrets.token_urlsafe(9)
    db.x("INSERT INTO invites(token,name,created_at) VALUES(?,?,?)", (token, name, db.now_iso()))
    link = f"https://t.me/{TELEGRAM_BOT_USERNAME}?start={token}" if TELEGRAM_BOT_USERNAME else f"/start {token}"
    return {"token": token, "link": link, "name": name}


class TelegramService:
    def __init__(self, engine):
        self.engine = engine
        self.app: Application | None = None
        self.running = False
        self.error = ""

    @property
    def enabled(self) -> bool:
        return bool(TELEGRAM_BOT_TOKEN)

    async def run_forever(self) -> None:
        """Connect, and keep the connection alive: retry every 30 s until it works, and reconnect
        automatically if polling stops (internet cut, PC sleep, network change)."""
        if not self.enabled:
            self.error = "TELEGRAM_BOT_TOKEN missing in .env"
            return
        while True:
            try:
                alive = self.running and self.app is not None and self.app.updater is not None and self.app.updater.running
                if not alive:
                    if self.running or self.app is not None:
                        print("Telegram: connection lost - reconnecting", flush=True)
                        await self._cleanup()
                    await self.start()
            except Exception as e:                       # never let the watchdog die
                self.error = f"Telegram watchdog error: {e}"
                print(self.error, flush=True)
            await asyncio.sleep(30)

    async def _cleanup(self) -> None:
        a, self.app, self.running = self.app, None, False
        if a is None:
            return
        for step in ("updater.stop", "stop", "shutdown"):
            try:
                obj = a.updater if step == "updater.stop" else a
                fn = getattr(obj, step.split(".")[-1])
                await asyncio.wait_for(fn(), timeout=20)
            except Exception:
                pass

    async def start(self) -> None:
        if not self.enabled:
            self.error = "TELEGRAM_BOT_TOKEN missing in .env"
            return
        try:
            self.app = (Application.builder().token(TELEGRAM_BOT_TOKEN)
                        .connect_timeout(30).read_timeout(30).write_timeout(60).pool_timeout(30)
                        .get_updates_connect_timeout(30).get_updates_read_timeout(40).build())
            a = self.app
            a.add_handler(CommandHandler("start", self.cmd_start))
            a.add_handler(CommandHandler("help", self.cmd_help))
            a.add_handler(CommandHandler("stop", self.cmd_stop))
            a.add_handler(CommandHandler("signal", self.cmd_signal))
            a.add_handler(CommandHandler("chart", self.cmd_chart))
            a.add_handler(CommandHandler("news", self.cmd_news))
            a.add_handler(CommandHandler("status", self.cmd_status))
            a.add_handler(CommandHandler("ask", self.cmd_ask))
            a.add_handler(CommandHandler("discipline", self.cmd_discipline))
            a.add_handler(CommandHandler("pause", self.cmd_pause))
            a.add_handler(CommandHandler("resume", self.cmd_resume))
            a.add_handler(CallbackQueryHandler(self.on_button))
            a.add_handler(MessageHandler(filters.PHOTO, self.on_photo))
            await asyncio.wait_for(a.initialize(), timeout=90)
            await a.start()
            await a.updater.start_polling(drop_pending_updates=True, timeout=30, bootstrap_retries=-1)
            self.running = True
            self.error = ""
            print(f"Telegram: connected as @{a.bot.username}", flush=True)
        except Exception as e:
            self.error = f"Telegram not connected yet ({type(e).__name__}: {str(e)[:150]}) – retrying every 30 s"
            print(self.error, flush=True)
            await self._cleanup()

    async def stop(self) -> None:
        await self._cleanup()

    # ------------------------------------------------------------ sending
    async def send(self, chat_id, text: str, photo: str | None = None, markup=None) -> tuple[bool, str]:
        """Robust send: photo first (never re-sent on retry), text split from the photo when longer than a caption,
        long texts trimmed to Telegram's 4096 limit, HTML errors fall back to plain text, permanent errors not retried."""
        import re

        from telegram.error import BadRequest, Forbidden

        if not self.running:
            return False, "telegram not running"
        if len(text) > 4000:
            text = text[:3990].rsplit("\n", 1)[0] + "\n…"
        as_caption = bool(photo) and len(text) <= 1024
        photo_done = not photo
        text_done = as_caption
        html_mode = True
        err = ""
        for attempt in range(3):
            try:
                pm = ParseMode.HTML if html_mode else None
                body = text if html_mode else re.sub(r"<[^>]+>", "", text).replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
                if not photo_done:
                    if Path(photo).exists():
                        with open(photo, "rb") as f:
                            await self.app.bot.send_photo(chat_id, f, caption=body if as_caption else None, parse_mode=pm,
                                                          reply_markup=markup if as_caption else None)
                    else:
                        text_done = False          # chart missing -> still send the text
                    photo_done = True
                if not text_done:
                    await self.app.bot.send_message(chat_id, body, parse_mode=pm, reply_markup=markup,
                                                    disable_web_page_preview=True)
                    text_done = True
                return True, ""
            except Forbidden as e:                  # user blocked the bot / bot removed from group
                return False, f"blocked: {e}"
            except BadRequest as e:
                err = str(e)
                if "parse" in err.lower() or "entities" in err.lower():
                    html_mode = False               # formatting problem -> resend as plain text
                    if as_caption:
                        photo_done = False
                    continue
                if "chat not found" in err.lower():
                    return False, err
            except Exception as e:
                err = str(e)
            await asyncio.sleep(2 * (attempt + 1))
        return False, err

    async def broadcast(self, kind: str, text: str, photo: str | None = None, signal_id: int | None = None,
                        buttons: bool = False) -> int:
        sent = 0
        for r in db.recipients(active_only=True, alert=kind):
            markup = None
            if buttons and signal_id and r["kind"] == "person":
                markup = InlineKeyboardMarkup([[InlineKeyboardButton("✅ Took it", callback_data=f"took:{signal_id}"),
                                                InlineKeyboardButton("⏭ Skipped", callback_data=f"skip:{signal_id}")]])
            ok, err = await self.send(r["chat_id"], text, photo, markup)
            db.log_delivery(signal_id, r["chat_id"], kind, ok, err)
            sent += ok
        return sent

    async def ask_discipline(self, signal_id: int) -> None:
        rows = db.q("SELECT * FROM discipline WHERE signal_id=? AND took=1 AND sl_placed IS NULL", (signal_id,))
        for r in rows:
            await self._ask_q(r["chat_id"], signal_id, 0)

    async def _ask_q(self, chat_id, signal_id: int, i: int) -> None:
        field, q = QUESTIONS[i]
        kb = InlineKeyboardMarkup([[InlineKeyboardButton("Yes", callback_data=f"dq:{signal_id}:{i}:1"),
                                    InlineKeyboardButton("No", callback_data=f"dq:{signal_id}:{i}:0")]])
        await self.send(chat_id, f"🧭 <b>Discipline check – signal #{signal_id}</b>\n{q}", markup=kb)

    # ------------------------------------------------------------ helpers
    @staticmethod
    def _is_member(update: Update) -> dict | None:
        rows = db.q("SELECT * FROM recipients WHERE chat_id=? AND active=1", (str(update.effective_chat.id),))
        return rows[0] if rows else None

    async def _reply(self, update: Update, text: str, **kw):
        await update.effective_message.reply_text(text, parse_mode=ParseMode.HTML, disable_web_page_preview=True, **kw)

    async def _guard(self, update: Update) -> dict | None:
        m = self._is_member(update)
        if not m:
            await self._reply(update, "🔒 You are not subscribed. Ask the admin for an invite link.")
        return m

    # ------------------------------------------------------------ commands
    async def cmd_start(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        chat = update.effective_chat
        token = context.args[0] if context.args else ""
        inv = db.q("SELECT * FROM invites WHERE token=? AND used_at IS NULL", (token,)) if token else []
        if inv:
            inv = inv[0]
            kind = "person" if chat.type == "private" else ("channel" if chat.type == "channel" else "group")
            name = inv["name"] or (chat.full_name if chat.type == "private" else chat.title) or str(chat.id)
            db.add_recipient(name, str(chat.id), kind, int(token.startswith("own_")))
            db.x("UPDATE invites SET used_at=?, chat_id=? WHERE token=?", (db.now_iso(), str(chat.id), token))
            await self._reply(update, f"✅ Welcome <b>{html.escape(name)}</b>! You will now receive gold signals, "
                                      f"chart screenshots and updates.\n\n" + HELP)
        elif self._is_member(update):
            await self._reply(update, HELP)
        else:
            await self._reply(update, f"🟡 <b>{BOT_NAME}</b>\nThis bot is private. Please use the invite link you received from the admin.")

    async def cmd_help(self, update, context):
        await self._reply(update, HELP)

    async def cmd_stop(self, update, context):
        db.x("UPDATE recipients SET active=0 WHERE chat_id=?", (str(update.effective_chat.id),))
        await self._reply(update, "You have been unsubscribed. Ask the admin for a new invite to join again.")

    async def cmd_signal(self, update, context):
        if not await self._guard(update):
            return
        s = db.q("SELECT * FROM signals ORDER BY id DESC LIMIT 1")
        if not s:
            await self._reply(update, "No signals yet. The bot only sends signals that pass every quality check.")
            return
        s = s[0]
        txt = self.engine.signal_text(s) + f"\n\nStatus now: <b>{s['status']}</b>" + (
            f" ({s['result_r']:+.2f}R)" if s["result_r"] is not None else "")
        ok, _ = await self.send(update.effective_chat.id, txt, s["chart_path"])
        if not ok:
            await self._reply(update, txt)

    async def cmd_chart(self, update, context):
        if not await self._guard(update):
            return
        if self.engine.ctx is None:
            await self._reply(update, "Live data is not loaded yet, try again in a minute.")
            return
        path = CHART_DIR / f"chart_{update.effective_chat.id}.png"
        await asyncio.to_thread(render, self.engine.ctx, path, "XAU/USD 15m – live")
        px = f"{self.engine.price:,.2f}" if self.engine.price is not None else "–"
        await self.send(update.effective_chat.id, f"XAU/USD: <b>{px}</b> ({html.escape(self.engine.source)})", str(path))

    async def cmd_news(self, update, context):
        if not await self._guard(update):
            return
        heads, cal, fac = await asyncio.gather(asyncio.to_thread(news.headlines, 8), asyncio.to_thread(news.calendar),
                                               asyncio.to_thread(news.factors))
        icon = {"bullish": "🟢", "bearish": "🔴", "neutral": "⚪"}
        lines = ["📰 <b>Gold news</b>"] + [f"{icon[h['sentiment']]} {html.escape(h['title'][:120])}" for h in heads]
        lines += ["", "🗓 <b>USD calendar (UTC)</b>"] + [f"• {e['time_utc']} – {html.escape(e['title'])} ({e['impact']})" for e in cal[:8]]
        lines += ["", "🌐 <b>Factors</b>"] + [f"• {html.escape(n)}" for n in fac.get("notes", [])]
        await self._reply(update, "\n".join(lines))

    async def cmd_status(self, update, context):
        if not await self._guard(update):
            return
        e = self.engine
        open_s = db.q("SELECT * FROM signals WHERE status IN ('OPEN','TP1')")
        st = db.get_settings()
        txt = (f"🟡 <b>Status</b>\nMarket: <b>{html.escape(e.status)}</b>\nPrice: <b>{(e.price or 0):,.2f}</b> ({html.escape(e.source)})\n"
               f"Signals: {'⏸ paused' if st.get('paused') else '▶ active'} (min grade {st['min_grade']}, max {st['max_signals_per_day']}/day)\n"
               f"Open trades: {', '.join('#' + str(o['id']) + ' ' + o['strategy'].replace('_', ' ') + ' ' + o['status'] for o in open_s) if open_s else 'none'}"
               + (f"\n⚠️ {html.escape(e.last_error[:150])}" if e.last_error else ""))
        await self._reply(update, txt)

    async def cmd_ask(self, update, context):
        m = await self._guard(update)
        if not m:
            return
        q = " ".join(context.args).strip()
        if not q:
            await self._reply(update, "Usage: /ask What is moving gold today?")
            return
        await update.effective_chat.send_action("typing")
        hist = [{"role": r["role"], "content": r["content"]} for r in
                db.q("SELECT role,content FROM chat WHERE source=? ORDER BY id DESC LIMIT 6", (f"tg:{m['chat_id']}",))][::-1]
        ans = await asyncio.to_thread(ai.ask, q, self.engine.context_text(), hist)
        db.x("INSERT INTO chat(ts,source,role,content) VALUES(?,?,?,?)", (db.now_iso(), f"tg:{m['chat_id']}", "user", q))
        db.x("INSERT INTO chat(ts,source,role,content) VALUES(?,?,?,?)", (db.now_iso(), f"tg:{m['chat_id']}", "assistant", ans))
        ans = plain(ans)
        for i in range(0, len(ans), 3900):
            await update.effective_message.reply_text(ans[i:i + 3900])

    async def cmd_discipline(self, update, context):
        if not await self._guard(update):
            return
        d = db.discipline_count(str(update.effective_chat.id))
        left = max(0, 15 - d["disciplined"])
        await self._reply(update, f"🧭 Disciplined trades: <b>{d['disciplined']} / 15</b>\nRemaining before scale-up: <b>{left}</b>\n"
                                  f"Rule breaks logged: {d['broken']}\nLot allowed now: <b>{'0.02' if left == 0 else '0.01'}</b>")

    async def _owner_only(self, update) -> bool:
        m = self._is_member(update)
        if not m or not m["is_owner"]:
            await self._reply(update, "Only the admin can do this.")
            return False
        return True

    async def cmd_pause(self, update, context):
        if await self._owner_only(update):
            db.set_setting("paused", True)
            await self._reply(update, "⏸ Signals paused (kill switch). Use /resume to continue.")

    async def cmd_resume(self, update, context):
        if await self._owner_only(update):
            db.set_setting("paused", False)
            await self._reply(update, "▶ Signals resumed.")

    # ------------------------------------------------------------ buttons + photos
    async def on_button(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        qd = update.callback_query
        await qd.answer()
        chat_id = str(update.effective_chat.id)
        parts = qd.data.split(":")
        if parts[0] in ("took", "skip"):
            sid = int(parts[1])
            st_row = db.q("SELECT status FROM signals WHERE id=?", (sid,))
            if parts[0] == "took" and st_row and st_row[0]["status"] == "EXPIRED":
                await qd.message.reply_text(f"⌛ Signal #{sid} was a limit order that never filled, so there was no trade "
                                            "to take. Nothing was logged.")
                return
            db.x("""INSERT INTO discipline(ts,signal_id,chat_id,took) VALUES(?,?,?,?)
                    ON CONFLICT(signal_id,chat_id) DO UPDATE SET took=excluded.took""",
                 (db.now_iso(), sid, chat_id, int(parts[0] == "took")))
            msg = ("✅ Logged: you took signal #%d. Place SL + TP now. I'll ask 4 quick discipline questions when it closes." % sid
                   if parts[0] == "took" else "⏭ Logged: you skipped signal #%d. Skipping is fine – protecting capital comes first." % sid)
            await qd.message.reply_text(msg)
            s = db.q("SELECT status FROM signals WHERE id=?", (sid,))
            if parts[0] == "took" and s and s[0]["status"] not in ("OPEN", "TP1"):
                await self._ask_q(chat_id, sid, 0)
        elif parts[0] == "dq":
            sid, i, val = int(parts[1]), int(parts[2]), int(parts[3])
            if not 0 <= i < len(QUESTIONS):
                return
            field = QUESTIONS[i][0]
            db.x(f"UPDATE discipline SET {field}=? WHERE signal_id=? AND chat_id=?", (val, sid, chat_id))
            await qd.edit_message_reply_markup(None)
            if i + 1 < len(QUESTIONS):
                await self._ask_q(chat_id, sid, i + 1)
            else:
                r = db.q("SELECT * FROM discipline WHERE signal_id=? AND chat_id=?", (sid, chat_id))[0]
                ok = all(r[f] == 1 for f, _ in QUESTIONS)
                db.x("UPDATE discipline SET disciplined=? WHERE id=?", (int(ok), r["id"]))
                d = db.discipline_count(chat_id)
                left = max(0, 15 - d["disciplined"])
                head = "✅ Disciplined trade counted." if ok else "⚠️ Not counted – a rule was broken. Review what happened and reset your focus."
                await self.send(chat_id, f"{head}\n\nDisciplined trades completed: <b>{d['disciplined']} / 15</b>\n"
                                         f"Trades remaining before scale-up: <b>{left}</b>")

    async def on_photo(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        if not await self._guard(update):
            return
        await update.effective_chat.send_action("typing")
        f = await update.effective_message.photo[-1].get_file()
        data = bytes(await f.download_as_bytearray())
        q = update.effective_message.caption or "Analyse this gold chart screenshot using the trade analysis format."
        ans = await asyncio.to_thread(ai.ask, q, self.engine.context_text(), None, data, "image/jpeg")
        ans = plain(ans)
        for i in range(0, len(ans), 3900):
            await update.effective_message.reply_text(ans[i:i + 3900])
