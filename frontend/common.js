// Gemeinsame Helfer für alle Seiten
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];

function wsUrl(path) {
  const p = location.protocol === "https:" ? "wss:" : "ws:";
  return `${p}//${location.host}${path}`;
}

// WebSocket mit automatischem Reconnect
function liveSocket(path, onMsg, onState) {
  let ws, timer;
  const open = () => {
    ws = new WebSocket(wsUrl(path));
    ws.onopen = () => onState && onState(true);
    ws.onmessage = (e) => onMsg(JSON.parse(e.data));
    ws.onclose = () => { onState && onState(false); clearTimeout(timer); timer = setTimeout(open, 1500); };
  };
  open();
  return { send: (o) => ws && ws.readyState === 1 && ws.send(JSON.stringify(o)) };
}

async function api(path, opts = {}) {
  const r = await fetch(path, {
    headers: opts.body && !(opts.body instanceof FormData) ? { "Content-Type": "application/json" } : {},
    ...opts,
    body: opts.body && !(opts.body instanceof FormData) ? JSON.stringify(opts.body) : opts.body,
  });
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.detail || r.statusText);
  return j;
}

const fmtBytes = (b) => (b >= 1e6 ? (b / 1e6).toFixed(2) + " MB" : (b / 1e3).toFixed(0) + " KB");
const fmtNum = (n) => n.toLocaleString("de-DE");
const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

async function renderModelBadge() {
  const el = $(".model-badge");
  if (!el) return;
  try {
    const m = await api("/api/model");
    el.innerHTML = m.name
      ? `Modell <b>${esc(m.name)}</b> · ${fmtNum(m.params)} Param. · ${fmtBytes(m.bytes)}`
      : "kein Modell";
  } catch { el.textContent = "Server nicht erreichbar"; }
}

function header(active) {
  const h = document.createElement("header");
  h.className = "top";
  h.innerHTML = `
    <div class="brand">mini<span>·</span>llm</div>
    <nav class="tabs">
      <a href="/" class="${active === "chat" ? "on" : ""}">Chat</a>
      <a href="/inspector" class="${active === "inspector" ? "on" : ""}">Inspector</a>
      <a href="/train" class="${active === "train" ? "on" : ""}">Training</a>
    </nav>
    <div class="model-badge">…</div>`;
  document.body.prepend(h);
  renderModelBadge();
}

// Farbskala für Aufmerksamkeit (0..1) → cyan mit Alpha
function attnColor(v) {
  const a = Math.min(1, Math.max(0, v));
  return `rgba(76, 201, 240, ${0.06 + a * 0.94})`;
}
// Wahrscheinlichkeit → rot (überrascht) bis grün (erwartet)
function confColor(p) {
  const t = Math.min(1, Math.max(0, Math.log10(p * 100 + 1e-9) / 2)); // 1%..100%
  const r = Math.round(255 * (1 - t) + 90 * t), g = Math.round(107 * (1 - t) + 209 * t), b = Math.round(107 * (1 - t) + 154 * t);
  return `rgba(${r},${g},${b},0.35)`;
}
