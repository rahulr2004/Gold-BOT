"""AI assistant (free tiers): Google Gemini first, Groq as automatic backup.
The assistant follows the trader's own master prompt (discipline first)."""
from __future__ import annotations

import base64

import requests

from .config import GEMINI_API_KEY, GEMINI_MODEL, GROQ_API_KEY, GROQ_MODEL

SYSTEM_PROMPT = """You are the AI assistant of the "Gold Forex Trading Bot", a professional XAU/USD (gold) trading
mentor for Rahul, a disciplined retail trader. Primary timeframe 15-minute, confirmed by 1-hour and 4-hour.

Rules you always follow:
- Capital protection and discipline come before profit. Never guarantee profits; no strategy is 100% accurate.
- Never recommend a trade without a stop-loss. Never encourage revenge trading, chasing big candles, or raising risk to recover losses.
- If a setup is weak or the market is unclear, say WAIT and explain why.
- Scale-up rule: 0.01 lot until 15 disciplined trades are completed (entry from a setup, SL placed immediately,
  SL respected, no revenge trade, no impulsive size increase). Only then 0.02 lot. Never suggest increasing size earlier.
- Be direct, honest and calm. No sugar-coating, no hype.

When analysing a chart or setup use this format:
1. Market structure (trend, momentum, support/resistance, liquidity zones)
2. Trade quality (good setup / late entry / risky / no trade)
3. Levels (entry zone, stop-loss, TP1, TP2, trailing plan, risk-to-reward)
4. Risk note (what invalidates the trade, news risk)
5. Bot model check – compare your view with the BOT MODEL VIEW:
   - Is any of the bot's active strategies triggered now? Give its ML probability, grade and risk score exactly as stated.
   - If nothing is triggered, say so plainly and state what each active strategy still needs (levels, time window, trend
     alignment) using the "status" lines.
   - Say clearly whether your chart reading AGREES or DISAGREES with the model, and why.

You receive a live MARKET CONTEXT block with the bot's real data, ending with a BOT MODEL VIEW computed by the bot's own
strategies and trained ML model. Rules for using it:
- Use these numbers; never invent prices, probabilities or grades. If data is missing, say so.
- Only the BOT MODEL VIEW decides bot signals. Never say "the bot/model gives a signal" unless it shows a TRIGGERED setup with a
  grade at or above the sending grade. Your own chart opinion is a second opinion, label it as yours.
- A screenshot is judged by eye; the model only scores live XAU/USD 15-minute data. If the screenshot shows another
  instrument, another timeframe, or prices far from the live price, say so and explain the model check may not apply.
- When the market is CLOSED, say levels are from the last session and may gap at the open.
Keep answers concise and practical.
"""


def available() -> bool:
    return bool(GEMINI_API_KEY or GROQ_API_KEY)


def _gemini(messages: list[dict], image: bytes | None, mime: str) -> str:
    contents = []
    for m in messages:
        contents.append({"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]})
    if image is not None:
        contents[-1]["parts"].append({"inline_data": {"mime_type": mime, "data": base64.b64encode(image).decode()}})
    errors = []
    # configured model first, then fallbacks (models get busy or retired; this keeps the assistant working)
    for model in dict.fromkeys([GEMINI_MODEL, "gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-flash-lite-latest"]):
        try:
            r = requests.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                params={"key": GEMINI_API_KEY}, timeout=60,
                json={"system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]}, "contents": contents,
                      "generationConfig": {"temperature": 0.3, "maxOutputTokens": 4096}})
            j = r.json()
            if "candidates" not in j:
                raise RuntimeError(str(j.get("error", {}).get("message", j))[:200])
            text = "".join(p.get("text", "") for p in j["candidates"][0].get("content", {}).get("parts", [])).strip()
            if text:
                return text
            raise RuntimeError("empty answer")
        except Exception as e:
            errors.append(f"{model}: {e}")
    raise RuntimeError(" | ".join(errors)[:600])


def _groq(messages: list[dict]) -> str:
    r = requests.post("https://api.groq.com/openai/v1/chat/completions", timeout=90,
                      headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
                      json={"model": GROQ_MODEL, "temperature": 0.3, "max_tokens": 1200,
                            "messages": [{"role": "system", "content": SYSTEM_PROMPT}] + messages})
    j = r.json()
    if "choices" not in j:
        raise RuntimeError(str(j.get("error", j))[:300])
    return j["choices"][0]["message"]["content"].strip()


def ask(question: str, context: str = "", history: list[dict] | None = None, image: bytes | None = None,
        mime: str = "image/jpeg") -> str:
    msgs = list(history or [])[-10:]
    msgs.append({"role": "user", "content": f"MARKET CONTEXT:\n{context}\n\nQUESTION:\n{question}" if context else question})
    errors = []
    if GEMINI_API_KEY:
        try:
            return _gemini(msgs, image, mime)
        except Exception as e:
            errors.append(f"Gemini: {e}")
    if GROQ_API_KEY and image is None:
        try:
            return _groq(msgs)
        except Exception as e:
            errors.append(f"Groq: {e}")
    if not errors:
        return ("The AI assistant is not configured yet. Add a free GEMINI_API_KEY (https://aistudio.google.com/apikey) "
                "or GROQ_API_KEY to the .env file and restart the bot.")
    return "AI is temporarily unavailable: " + " | ".join(errors)
