// shelf-ui.js — shelf のチャット＋モニター UI。
// 土台は Strata の設計システム（tokens/components/app css、クラス名そのまま）。Based on Strata (MIT, Niko1221/Strata).
// 抜き取り対象: chat（保存チャット一覧・SSE 生成・サンプリング設定）と monitor の 5 項目（Speed / GPU load / VRAM / GPU temp / Power）だけ。
"use strict";
window.__shelf_ran = 1;

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

const store = {
  get(k, d) { try { const v = localStorage.getItem("shelf." + k); return v === null ? d : JSON.parse(v); } catch (e) { return d; } },
  set(k, v) { try { localStorage.setItem("shelf." + k, JSON.stringify(v)); } catch (e) {} },
};

let model = "shelf";
let chats = [], chat = null, chatId = "";
let busy = null;                       // { ctrl } while an answer streams
let settings = Object.assign({ thinking: "high", temp: 1, topp: 1, topk: 64, max: null, seed: null }, store.get("sampling", {}));

const chatStore = StrataChatStore.createChatStore({
  onProblem(kind) {
    toast("warn", "Chat list not saved", kind === "memory"
      ? "This browser will not keep the chat list. It stays in memory until you close the page."
      : kind === "quota" ? "This browser cannot keep more." : "The chat list could not be saved.");
  },
});

// ------------------------------------------------------------------ toast
function toast(kind, title, text, ms = 5000) {
  const box = $("toasts");
  const el = document.createElement("div");
  el.className = "st-card st-toast";
  el.innerHTML = `<span class="card-title">${esc(title)}</span><p class="muted small">${esc(text || "")}</p>`;
  box.append(el);
  setTimeout(() => el.remove(), ms);
  while (box.children.length > 4) box.firstChild.remove();
}

// ------------------------------------------------------------------ markdown lite
function md(src) {
  const parts = String(src).split("```");
  let out = "";
  parts.forEach((p, i) => {
    if (i % 2) {                                   // fenced block: drop the optional language line
      const nl = p.indexOf("\n");
      out += "<pre><code>" + esc(nl >= 0 ? p.slice(nl + 1) : p) + "</code></pre>";
    } else {
      out += esc(p)
        .replace(/`([^`\n]+)`/g, "<code>$1</code>")
        .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
        .replace(/\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>')
        .replace(/\n/g, "<br>");
    }
  });
  return out;
}

// ------------------------------------------------------------------ chats（IndexedDB・このブラウザの中だけ）
function newChat() {
  chat = { id: "c" + Date.now().toString(36), title: "", time: Date.now(), messages: [] };
  chats.push(chat);
  store.set("chatId", chat.id);
  return chat;
}
function saveChat() {
  if (!chat) return;
  chat.time = Date.now();
  try { const p = chatStore.put({ id: chat.id, title: chat.title, time: chat.time, messages: chat.messages }); if (p && p.catch) p.catch(() => {}); } catch (e) {}
}
function openChat(id) {
  if (busy) { toast("warn", "Still writing", "Stop the answer first."); return; }
  const c = chats.find((x) => x.id === id);
  if (!c) return;
  chat = c; chatId = id; store.set("chatId", id);
  renderChat(); renderSidebar();
}
function deleteChat(id) {
  const i = chats.findIndex((c) => c.id === id);
  if (i < 0) return;
  chats.splice(i, 1);
  try { const p = chatStore.remove(id); if (p && p.catch) p.catch(() => {}); } catch (e) {}
  if (id === chatId) { const next = chats[0] || newChat(); chat = next; chatId = next.id; store.set("chatId", chatId); }
  renderChat(); renderSidebar();
}
function chatTitle(c) { return c.title || (c.messages.find((m) => m.role === "user") || {}).text || "New chat"; }
function renderSidebar() {
  const q = $("sidebar-search").value.toLowerCase();
  const box = $("sidebar-list"); box.innerHTML = "";
  const visible = chats.filter((c) => !q || String(chatTitle(c)).toLowerCase().includes(q)
    || c.messages.some((m) => String(m.text).toLowerCase().includes(q)));
  visible.sort((a, b) => b.time - a.time);
  for (const c of visible) {
    const row = document.createElement("div");
    row.className = `chat-item${c.id === chatId ? " on" : ""}`;
    row.dataset.id = c.id;
    const t = String(chatTitle(c)).slice(0, 40);
    row.innerHTML = `<button class="chat-item__title" data-open-chat title="${esc(t)}">${esc(t)}</button>` +
      `<span class="chat-item__actions"><button class="st-btn st-btn--icon" data-delete aria-label="Delete this chat" title="Delete">` +
      `<svg class="st-icon"><use href="web/sprite.svg#i-trash"/></svg></button></span>`;
    box.append(row);
  }
  $("sidebar-foot").textContent = `${chats.length} chat${chats.length === 1 ? "" : "s"} · kept in this browser`;
}

// ------------------------------------------------------------------ chat render
function renderChat() {
  const box = $("chat"); box.innerHTML = "";
  const messages = chat ? chat.messages : [];
  $("chat-empty").hidden = messages.length > 0;
  if (!messages.length) { box.append($("chat-empty")); return liveEl = null; }
  for (let i = 0; i < messages.length; i++) box.append(msgEl(messages[i], i));
  if (busy) { liveEl = box.lastElementChild; } else liveEl = null;
  scrollBottom();
}
let liveEl = null;                      // the assistant bubble being streamed
function msgEl(m, i) {
  const div = document.createElement("div");
  div.className = `st-msg st-msg--${m.role}`;
  div.dataset.i = i;
  let inner = "";
  if (m.thinking) {
    inner += `<details class="st-msg__thinking"${busy && i === messagesNow().length - 1 ? " open" : ""}>` +
      `<summary>Thinking</summary><pre>${esc(m.thinking)}</pre></details>`;
  }
  inner += `<div class="st-bubble">${m.role === "user" ? esc(m.text).replace(/\n/g, "<br>") : md(m.text)}</div>`;
  div.innerHTML = inner;
  return div;
}
function messagesNow() { return chat ? chat.messages : []; }
function paintLive(a) {
  if (!liveEl) return;
  const det = liveEl.querySelector(".st-msg__thinking");
  if (det) { det.querySelector("pre").textContent = a.thinking; det.open = true; }
  liveEl.querySelector(".st-bubble").textContent = a.text;
  scrollBottom();
}
function scrollBottom() { const s = $("chat-scroll"); s.scrollTop = s.scrollHeight; }
function autosize() {
  const t = $("input"); t.style.height = "auto"; t.style.height = Math.min(t.scrollHeight, 200) + "px";
}

// ------------------------------------------------------------------ sending
function trimmedMessages() {
  // shelf の自動コンテキスト上限は 4096 tok — 文字数でざっくり端から落とす（約 1 万字 = 4096 tok 相当）
  const keep = [];
  let budget = 10000;
  const ms = messagesNow().slice(-24);
  for (let i = ms.length - 1; i >= 0; i--) {
    const c = ms[i].text.length + 8;
    if (budget - c < 0 && keep.length) break;
    budget -= c;
    keep.unshift({ role: ms[i].role, content: ms[i].text });
  }
  return keep;
}
async function generateReply() {
  const a = { role: "assistant", text: "", thinking: "", time: Date.now() };
  chat.messages.push(a);
  const ctrl = new AbortController();
  busy = { ctrl }; setBusy(true);
  renderChat();
  liveEl = $("chat").lastElementChild;
  const body = {
    model, messages: trimmedMessages(), stream: true,
    temperature: settings.temp, top_p: settings.topp, top_k: settings.topk,
    reasoning_effort: settings.thinking,
  };
  if (settings.max) body.max_tokens = +settings.max;
  if (settings.seed) body.seed = +settings.seed;
  try {
    const r = await fetch("/v1/chat/completions", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body), signal: ctrl.signal,
    });
    if (!r.ok) {
      let msg = `HTTP ${r.status}`;
      try { const j = await r.json(); msg = j.error?.message || j.message || msg; } catch (e) {}
      throw new Error(msg);
    }
    await streamReply(r, a);
  } catch (e) {
    if (e.name === "AbortError") { a.text += "（止めた）"; }
    else { toast("error", "Request failed", e.message); if (!a.text && !a.thinking) { chat.messages.pop(); } }
  } finally {
    busy = null; setBusy(false); liveEl = null;
    a.time = Date.now(); saveChat(); renderChat(); renderSidebar();
  }
}
async function streamReply(r, a) {
  const reader = r.body.getReader(); const dec = new TextDecoder();
  let buf = "";
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let sep;
    while ((sep = buf.indexOf("\n\n")) >= 0) {
      const block = buf.slice(0, sep); buf = buf.slice(sep + 2);
      const line = block.split("\n").find((l) => l.startsWith("data:"));
      if (!line) continue;
      const data = line.slice(5).trim();
      if (data === "[DONE]") continue;
      let j; try { j = JSON.parse(data); } catch (e) { continue; }
      const d = j.choices && j.choices[0] && j.choices[0].delta;
      if (d && d.reasoning_content) a.thinking += d.reasoning_content;
      if (d && typeof d.content === "string") a.text += d.content;
      paintLive(a);
    }
  }
}
async function send() {
  if (busy) { toast("warn", "Still writing", "Stop the answer first."); return; }
  const text = $("input").value.trim();
  if (!text) return;
  if (!chat) newChat();
  chat.messages.push({ role: "user", text, time: Date.now() });
  $("input").value = ""; autosize();
  saveChat(); renderChat(); renderSidebar();
  await generateReply();
}
function setBusy(on) {
  $("stop-btn").hidden = !on;
  $("send-btn").disabled = !!on;
  $("input").disabled = false;
}

// ------------------------------------------------------------------ monitor（5 項目だけ）
const gib = (b) => (typeof b === "number" ? (b / 1073741824).toFixed(1) : "—");
const intv = (n) => (typeof n === "number" ? Math.round(n).toString() : "—");
async function monitorTick() {
  try {
    const j = await (await fetch("/api/monitor", { cache: "no-store" })).json();
    setPill(j.ok ? (j.busy ? "busy" : "idle") : "error", j.ok ? (j.busy ? "Generating" : "Ready") : "shelf down");
    const cards = j.cards || [];
    const sp = j.speed || {};
    const tile = (title, rows, sub) => `<div class="st-card metric-card"><span class="card-title">${title}</span>` +
      rows.map((r) => `<div class="metric-row"><span class="metric-label">${esc(r[0])}</span><span class="metric-value">${r[1]}</span></div>`).join("") +
      (sub ? `<p class="muted small metric-sub">${esc(sub)}</p>` : "") + "</div>";
    $("metrics").innerHTML =
      tile("Speed", sp.tokens ? [["tok/s", (Math.round(sp.tok_s * 10) / 10).toFixed(1)]] : [["tok/s", "—"]], sp.tokens ? `last request · ${sp.est ? "≈" : ""}${sp.tokens} tok / ${Math.round(sp.seconds * 10) / 10}s` : "no request yet") +
      tile("GPU load", cards.length ? cards.map((c) => [c.name, `${intv(c.mem_busy)}%`]) : [["—", "—"]]) +
      tile("VRAM", cards.length ? cards.map((c) => [c.name, `${gib(c.vram_used)} / ${gib(c.vram_total)} GiB`]) : [["—", "—"]]) +
      tile("GPU temp", cards.length ? cards.map((c) => [c.name, typeof c.temp_c === "number" ? `${Math.round(c.temp_c)} °C` : "—"]) : [["—", "—"]]) +
      tile("Power", cards.length ? cards.map((c) => [c.name, typeof c.power_w === "number" ? `${Math.round(c.power_w)} W` : "—"]) : [["—", "—"]]);
  } catch (e) { setPill("error", "shelf down"); }
  clearTimeout(monitorTick._t);
  monitorTick._t = setTimeout(monitorTick, 3000);
}

// ------------------------------------------------------------------ pill / theme / tabs / drawer
function setPill(state, text) {
  const p = $("pill"); p.dataset.state = state;
  $("pill-text").textContent = text;
}
function applyTheme() {
  const dark = document.documentElement.dataset.theme === "dark";
  $("theme-icon").setAttribute("href", `web/sprite.svg#${dark ? "i-sun" : "i-moon"}`);
}
function setTab(name) {
  document.querySelectorAll(".st-tab").forEach((b) => {
    const on = b.dataset.tab === name;
    b.setAttribute("aria-selected", String(on));
    $((`view-${b.dataset.tab}`)).hidden = !on;
  });
}
function drawSampling() {
  $("s-temp").value = settings.temp; $("o-temp").textContent = String(settings.temp);
  $("s-topp").value = settings.topp; $("o-topp").textContent = String(settings.topp);
  $("s-topk").value = settings.topk; $("o-topk").textContent = String(settings.topk);
  $("s-max").value = settings.max || ""; $("s-seed").value = settings.seed || "";
  document.querySelectorAll("#s-thinking [data-v]").forEach((b) => {
    const on = b.dataset.v === settings.thinking;
    b.setAttribute("aria-checked", String(on)); b.dataset.active = on ? "true" : "false";
  });
  $("o-thinking").textContent = settings.thinking;
}
function applySampling() {
  settings = {
    thinking: (document.querySelector("#s-thinking [aria-checked=true]") || { dataset: { v: "high" } }).dataset.v,
    temp: +$("s-temp").value, topp: +$("s-topp").value, topk: +$("s-topk").value,
    max: $("s-max").value ? +$("s-max").value : null, seed: $("s-seed").value ? +$("s-seed").value : null,
  };
  store.set("sampling", settings); drawSampling();
}

// ------------------------------------------------------------------ wiring
function wire() {
  $("composer").addEventListener("submit", (e) => { e.preventDefault(); send(); });
  $("input").addEventListener("input", autosize);
  $("input").addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); e.target.form.dispatchEvent(new Event("submit", { cancelable: true })); } });
  $("stop-btn").onclick = () => { if (busy) busy.ctrl.abort(); };
  $("sidebar-new").onclick = () => { newChat(); renderChat(); renderSidebar(); };
  $("sidebar-search").addEventListener("input", renderSidebar);
  $("sidebar-toggle").onclick = () => {
    const s = $("sidebar"); s.dataset.open = s.dataset.open === "true" ? "false" : "true";
    s.hidden = s.dataset.open !== "true";
  };
  $("sidebar-list").addEventListener("click", (e) => {
    const row = e.target.closest(".chat-item"); if (!row) return;
    if (e.target.closest("[data-delete]")) { deleteChat(row.dataset.id); return; }
    openChat(row.dataset.id);
  });
  $("tab-btn-chat").onclick = () => setTab("chat");
  $("tab-btn-monitor").onclick = () => { setTab("monitor"); };
  $("theme-btn").onclick = () => {
    const theme = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = theme;
    try { localStorage.setItem("shelf.theme", theme); } catch (e) {}
    applyTheme();
  };
  const drawer = $("drawer");
  const openDrawer = (on) => { drawer.dataset.open = String(on); drawer.setAttribute("aria-hidden", String(!on)); $("scrim").hidden = !on; };
  $("sampling-btn").onclick = () => { drawSampling(); openDrawer(true); };
  $("drawer-close").onclick = () => { applySampling(); openDrawer(false); };
  $("scrim").onclick = () => { applySampling(); openDrawer(false); };
  $("s-apply").onclick = () => { applySampling(); openDrawer(false); };
  $("s-reset").onclick = () => { settings = { thinking: "high", temp: 1, topp: 1, topk: 64, max: null, seed: null }; store.set("sampling", settings); drawSampling(); };
  document.querySelectorAll("#s-thinking [data-v]").forEach((b) => {
    b.onclick = () => { document.querySelectorAll("#s-thinking [data-v]").forEach((x) => x.setAttribute("aria-checked", String(x === b))); $("o-thinking").textContent = b.dataset.v; };
  });
  ["s-temp", "s-topp", "s-topk"].forEach((id) => $(id).addEventListener("input", () => {
    const o = { "s-temp": "o-temp", "s-topp": "o-topp", "s-topk": "o-topk" }[id];
    $(o).textContent = $(id).value;
  }));
}

// ------------------------------------------------------------------ boot
async function checkShelf() {
  try {
    const r = await fetch("/v1/models", { cache: "no-store" });
    if (r.ok) { const j = await r.json(); if (j.data && j.data.length) model = j.data[0].id; $("brand").textContent = model; setPill("idle", "Ready"); }
    else setPill("error", "shelf down");
  } catch (e) { setPill("error", "shelf down"); }
}
async function boot() {
  const P = (s) => { const p = $("pill-text"); if (p) p.textContent = "T:" + s; };
  P("boot");
  wire(); P("wire");
  applyTheme(); drawSampling(); P("theme");
  // IndexedDB が喋らないブラウザ（storage 無効・headless）でもチャットと monitor は動く
  await Promise.race([
    chatStore.start().catch(() => {}),
    new Promise((r) => setTimeout(r, 3000)),
  ]);
  P("idb");
  try {
    // このブラウザによっては all() が返らない（IDB 固着席）— 4 秒で空履歴に降りる
    chats = chatStore.usable ? await Promise.race([chatStore.all(), new Promise((r) => setTimeout(() => r([]), 4000))]) : [];
  } catch (e) { chats = []; }
  chats.forEach((c) => { c.messages = c.messages || []; });
  chat = chats.find((c) => c.id === store.get("chatId", "")) || chats[0] || newChat();
  chatId = chat.id;
  renderChat(); renderSidebar(); P("render");
  checkShelf(); P("check");
  monitorTick();
  setInterval(checkShelf, 15000);
}
boot();
