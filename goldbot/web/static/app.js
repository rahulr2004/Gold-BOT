/* Shared helpers for every page */
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const fmt = (v, d = 2) => (v === null || v === undefined || isNaN(v)) ? "–" : Number(v).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
const pct = (v, d = 1) => (v === null || v === undefined || isNaN(v)) ? "–" : (v * 100).toFixed(d) + "%";
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const sgn = (v, d = 2) => (v === null || v === undefined || isNaN(v)) ? "–" : (v > 0 ? "+" : "") + Number(v).toFixed(d);
const cls = v => v > 0 ? "up" : v < 0 ? "down" : "";

async function api(url, opts = {}) {
  const o = { headers: { "Content-Type": "application/json" }, ...opts };
  if (o.body && typeof o.body !== "string") o.body = JSON.stringify(o.body);
  const r = await fetch(url, o);
  if (r.status === 401) { location.href = "/login"; return; }
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.detail || r.statusText);
  return j;
}

function toast(msg, ok = true) {
  const t = document.createElement("div");
  t.className = "notice" + (ok ? " ok" : "");
  Object.assign(t.style, { position: "fixed", left: "50%", bottom: "24px", transform: "translateX(-50%)", zIndex: 50, maxWidth: "90vw" });
  t.textContent = msg; document.body.appendChild(t); setTimeout(() => t.remove(), 3500);
}

/* ---------- top bar ---------- */
async function refreshTop() {
  try {
    const s = await api("/api/status");
    $("#tp-price").textContent = fmt(s.price);
    $("#tp-src").textContent = s.source || "";
    const m = $("#tp-market"); m.className = "pill " + (s.market_open ? "ok" : "bad");
    m.innerHTML = `<span class="dot"></span>${s.market_open ? "Market open" : "Market closed"}`;
    const tg = $("#tp-tg"); tg.className = "pill " + (s.telegram_running ? "ok" : "bad");
    tg.innerHTML = `<span class="dot"></span>Telegram ${s.telegram_running ? "online" : "offline"}`;
    $("#tp-mode").textContent = s.settings.paused ? "PAUSED" : (s.settings.paper_mode ? "PAPER MODE" : "LIVE MODE");
    $("#tp-session").textContent = s.session || "";
    window.__status = s;
    document.dispatchEvent(new CustomEvent("status", { detail: s }));
  } catch (e) { console.warn(e); }
}

/* ---------- chart helpers (TradingView Lightweight Charts) ---------- */
function chartMessage(el, text) {
  el.innerHTML = `<div style="height:100%;display:grid;place-items:center;color:var(--muted);text-align:center;padding:16px">
    <div><span class="spinner" style="margin-bottom:10px"></span><div>${esc(text)}</div></div></div>`;
}

const GOLD = { bg: "#0b0b0c", grid: "rgba(212,175,55,.07)", text: "#bfae7a", up: "#3fb37f", down: "#d9534f",
  sma9: "#4fc3f7", sma15: "#ce93d8", sma20: "#f5e6a8", sma50: "#d4af37", sma200: "#b8860b" };

/* SMA lines: which ones exist, their width, and which are switched on (remembered in this browser) */
const SMAS = [["sma9", 1], ["sma15", 1], ["sma20", 1], ["sma50", 2], ["sma200", 2]];
function smaPrefs() {
  const def = { sma9: true, sma15: true, sma20: true, sma50: true, sma200: true };
  try { return { ...def, ...JSON.parse(localStorage.getItem("gb_smas") || "{}") }; } catch (e) { return def; }
}
function saveSmaPrefs(p) { try { localStorage.setItem("gb_smas", JSON.stringify(p)); } catch (e) { /* private mode */ } }
const _smaCharts = new Set();     // every chart on the page, so one click updates all of them

/* Clickable legend chips: SMA 9 · SMA 15 · SMA 20 · SMA 50 · SMA 200 (click to show / hide) */
function smaLegend(el) {
  if (!el) return;
  const draw = () => {
    const p = smaPrefs();
    el.innerHTML = SMAS.map(([k]) => `<button type="button" class="sma-chip ${p[k] ? "on" : ""}" data-k="${k}" title="Show / hide">
      <i style="background:${GOLD[k]}"></i>SMA ${k.slice(3)}</button>`).join("") + '<span class="dim" style="align-self:center">click to show / hide</span>';
    el.querySelectorAll("[data-k]").forEach(b => b.onclick = () => {
      const q = smaPrefs(); q[b.dataset.k] = !q[b.dataset.k]; saveSmaPrefs(q); draw();
      _smaCharts.forEach(ch => applySmaPrefs(ch));
    });
  };
  draw();
}
function applySmaPrefs(chart) {
  const p = smaPrefs();
  for (const [k, s] of Object.entries(chart._smas || {})) s.applyOptions({ visible: !!p[k] });
}

function makeChart(el, opts = {}) {
  const chart = LightweightCharts.createChart(el, {
    layout: { background: { type: "solid", color: GOLD.bg }, textColor: GOLD.text, fontFamily: "Inter" },
    grid: { vertLines: { color: GOLD.grid }, horzLines: { color: GOLD.grid } },
    rightPriceScale: { borderColor: "rgba(212,175,55,.25)" },
    timeScale: { borderColor: "rgba(212,175,55,.25)", timeVisible: true, secondsVisible: false },
    crosshair: { mode: 0, vertLine: { color: "rgba(255,215,0,.35)" }, horzLine: { color: "rgba(255,215,0,.35)" } },
    autoSize: true, ...opts,
  });
  return chart;
}

function addCandles(chart, bars) {
  const s = chart.addCandlestickSeries({ upColor: GOLD.up, downColor: GOLD.down, wickUpColor: GOLD.up, wickDownColor: GOLD.down, borderVisible: false });
  s.setData(bars.map(b => ({ time: b.t, open: b.o, high: b.h, low: b.l, close: b.c })));
  chart._smas = {};
  const p = smaPrefs();
  for (const [k, w] of SMAS) {
    const pts = bars.filter(b => b[k] !== null && b[k] !== undefined).map(b => ({ time: b.t, value: b[k] }));
    if (!pts.length) continue;
    const l = chart.addLineSeries({ color: GOLD[k], lineWidth: w, priceLineVisible: false, lastValueVisible: false,
      crosshairMarkerVisible: false, visible: !!p[k], title: "" });
    l.setData(pts);
    chart._smas[k] = l;
  }
  _smaCharts.forEach(ch => { try { ch.timeScale(); } catch (e) { _smaCharts.delete(ch); } });   // forget removed charts
  _smaCharts.add(chart);
  return s;
}

function lineChart(el, points, color = "#d4af37", area = true) {
  const c = makeChart(el, { timeScale: { timeVisible: false, borderColor: "rgba(212,175,55,.25)" } });
  const s = area ? c.addAreaSeries({ lineColor: color, topColor: "rgba(212,175,55,.35)", bottomColor: "rgba(212,175,55,0)", lineWidth: 2 })
                 : c.addLineSeries({ color, lineWidth: 2 });
  s.setData(points); c.timeScale().fitContent(); return { chart: c, series: s };
}

/* ---------- mini chat ---------- */
function initMiniChat() {
  const fab = $("#fab"), box = $("#mini-chat");
  if (!fab) return;
  fab.onclick = () => box.classList.toggle("open");
  $("#mini-form").onsubmit = async e => {
    e.preventDefault();
    const inp = $("#mini-input"), q = inp.value.trim(); if (!q) return;
    inp.value = ""; addMsg($("#mini-log"), "user", q);
    const w = addMsg($("#mini-log"), "assistant", "Thinking…");
    try { const r = await api("/api/chat", { method: "POST", body: { message: q } }); w.textContent = r.answer; }
    catch (err) { w.textContent = "Error: " + err.message; }
  };
}
function addMsg(log, role, text) {
  const d = document.createElement("div"); d.className = "msg " + role; d.textContent = text;
  log.appendChild(d); log.scrollTop = log.scrollHeight; return d;
}

document.addEventListener("DOMContentLoaded", () => {
  if ($("#tp-price")) { refreshTop(); setInterval(refreshTop, 20000); }
  initMiniChat();
  const mb = $("#menu-btn"); if (mb) mb.onclick = () => $(".sidebar").classList.toggle("open");
});
