"use strict";
const $ = (id) => document.getElementById(id);

const store = {
  get(k, d) { try { const v = localStorage.getItem("shelf." + k); return v === null ? d : JSON.parse(v); } catch (e) { return d; } },
  set(k, v) { try { localStorage.setItem("shelf." + k, JSON.stringify(v)); } catch (e) {} },
};

let model = "shelf";
let chats = [], chat = null, chatId = "";
let chatEmptyEl = null;
let busy = null;
let settings = Object.assign({ thinking: "high", temp: 1, topp: 1, topk: 64, max: null, seed: null }, store.get("sampling", {}));
let reasoningEfforts = ["low", "high", "max"];
let uiApiKey = "";
const speedByChat = new Map();

const chatStore = typeof StrataChatStore !== "undefined" ? StrataChatStore.createChatStore({
  onProblem(kind) {
    toast("warn", "Chat list not saved", kind === "memory"
      ? "This browser will not keep the chat list. It stays in memory until you close the page."
      : kind === "quota" ? "This browser cannot keep more." : "The chat list could not be saved.");
  },
}) : null;

function toast(kind, title, text, ms = 5000) {
  const box = $("toasts");
  const el = document.createElement("div");
  el.className = "st-card st-toast";
  const heading = document.createElement("span");
  heading.className = "card-title";
  heading.textContent = title;
  const body = document.createElement("p");
  body.className = "muted small";
  body.textContent = text || "";
  el.append(heading, body);
  box.append(el);
  setTimeout(() => el.remove(), ms);
  while (box.children.length > 4) box.firstChild.remove();
}

function renderMarkdown(bubble, text) {
  String(text).split("```").forEach((part, i) => {
    if (i % 2) {
      const pre = document.createElement("pre");
      const code = document.createElement("code");
      code.textContent = part.slice(part.indexOf("\n") + 1);
      pre.append(code);
      bubble.append(pre);
      return;
    }
    const tokens = /`([^`\n]+)`|\*\*([^*]+)\*\*|\[([^\]\n]+)\]\((https?:\/\/[^)\s]+)\)|\n/g;
    let start = 0;
    for (const match of part.matchAll(tokens)) {
      bubble.append(part.slice(start, match.index));
      const [, code, strong, label, href] = match;
      const node = document.createElement(href ? "a" : code ? "code" : strong ? "strong" : "br");
      if (href) {
        node.href = href;
        node.target = "_blank";
        node.rel = "noopener noreferrer";
      }
      if (label || code || strong) node.textContent = label || code || strong;
      bubble.append(node);
      start = match.index + match[0].length;
    }
    bubble.append(part.slice(start));
  });
}

function cancelBusy() {
  const state = busy;
  if (!state) return;
  busy = null;
  state.ctrl.abort();
  state.liveEl = null;
  setBusy(false);
}

function newChat() {
  cancelBusy();
  chat = { id: "c" + Date.now().toString(36) + Math.random().toString(36).slice(2), title: "", time: Date.now(), messages: [] };
  chats.push(chat);
  chatId = chat.id;
  store.set("chatId", chat.id);
  return chat;
}

function saveChat(target = chat) {
  if (!target || !chatStore) return;
  target.time = Date.now();
  try {
    const p = chatStore.put({ id: target.id, title: target.title, time: target.time, messages: target.messages });
    if (p && p.catch) p.catch(() => {});
  } catch (e) {}
}

function openChat(id) {
  const selected = chats.find((x) => x.id === id);
  if (!selected) return;
  cancelBusy();
  chat = selected;
  chatId = id;
  store.set("chatId", id);
  renderChat();
  renderSidebar();
}

function deleteChat(id) {
  cancelBusy();
  const i = chats.findIndex((c) => c.id === id);
  if (i < 0) return;
  const [removed] = chats.splice(i, 1);
  speedByChat.delete(removed.id);
  try { const p = chatStore && chatStore.remove(id); if (p && p.catch) p.catch(() => {}); } catch (e) {}
  if (id === chatId) {
    const next = chats[0] || newChat();
    chat = next;
    chatId = next.id;
    store.set("chatId", chatId);
  }
  renderChat();
  renderSidebar();
}

function chatTitle(c) { return c.title || (c.messages.find((m) => m.role === "user") || {}).text || "New chat"; }

function renderSidebar() {
  const q = $("sidebar-search").value.toLowerCase();
  const box = $("sidebar-list");
  box.replaceChildren();
  const visible = chats.filter((c) => !q || String(chatTitle(c)).toLowerCase().includes(q)
    || c.messages.some((m) => String(m.text).toLowerCase().includes(q)));
  visible.sort((a, b) => b.time - a.time);
  for (const c of visible) {
    const row = document.createElement("div");
    row.className = `chat-item${c.id === chatId ? " on" : ""}`;
    row.dataset.id = c.id;
    const title = document.createElement("button");
    title.className = "chat-item__title";
    title.dataset.openChat = "";
    title.title = String(chatTitle(c)).slice(0, 40);
    title.textContent = title.title;
    const actions = document.createElement("span");
    actions.className = "chat-item__actions";
    const remove = document.createElement("button");
    remove.className = "st-btn st-btn--icon";
    remove.dataset.delete = "";
    remove.setAttribute("aria-label", "Delete this chat");
    remove.title = "Delete";
    const icon = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    icon.setAttribute("class", "st-icon");
    const use = document.createElementNS("http://www.w3.org/2000/svg", "use");
    use.setAttribute("href", "web/sprite.svg#i-trash");
    icon.append(use);
    remove.append(icon);
    actions.append(remove);
    row.append(title, actions);
    box.append(row);
  }
  const location = chatStore?.usable ? "kept in this browser" : "this session only";
  $("sidebar-foot").textContent = `${chats.length} chat${chats.length === 1 ? "" : "s"} · ${location}`;
}

function renderChat() {
  const box = $("chat");
  if (!chatEmptyEl) chatEmptyEl = $("chat-empty");
  box.replaceChildren();
  const messages = chat ? chat.messages : [];
  chatEmptyEl.hidden = messages.length > 0;
  if (!messages.length) {
    box.append(chatEmptyEl);
    if (busy) busy.liveEl = null;
    return;
  }
  for (let i = 0; i < messages.length; i++) box.append(msgEl(messages[i], i));
  if (busy && busy.chat === chat) busy.liveEl = box.lastElementChild;
  else if (busy) busy.liveEl = null;
  scrollBottom();
}

function msgEl(m, i) {
  const div = document.createElement("div");
  const role = ["user", "assistant", "system"].includes(m.role) ? m.role : "assistant";
  div.className = `st-msg st-msg--${role}`;
  div.dataset.i = i;
  if (m.thinking) {
    const details = document.createElement("details");
    details.className = "st-msg__thinking";
    details.open = !!busy && busy.assistant === m;
    const summary = document.createElement("summary");
    summary.textContent = "Thinking";
    const pre = document.createElement("pre");
    pre.textContent = m.thinking;
    details.append(summary, pre);
    div.append(details);
  }
  const bubble = document.createElement("div");
  bubble.className = "st-bubble";
  if (role === "user") bubble.textContent = m.text || "";
  else renderMarkdown(bubble, m.text || "");
  div.append(bubble);
  return div;
}

function paintLive(a, state) {
  if (!state || !state.liveEl) return;
  if (a.thinking && !state.liveEl.querySelector(".st-msg__thinking")) renderChat();
  const details = state.liveEl.querySelector(".st-msg__thinking");
  if (details) {
    const pre = details.querySelector("pre");
    if (pre) pre.textContent = a.thinking;
    details.open = true;
  }
  const bubble = state.liveEl.querySelector(".st-bubble");
  if (bubble) bubble.textContent = a.text;
  scrollBottom();
}

function scrollBottom() { const s = $("chat-scroll"); s.scrollTop = s.scrollHeight; }
function autosize() { const t = $("input"); t.style.height = "auto"; t.style.height = Math.min(t.scrollHeight, 200) + "px"; }

function trimmedMessages() {
  const keep = [];
  let budget = 10000;
  const ms = (chat ? chat.messages : []).slice(-24);
  for (let i = ms.length - 1; i >= 0; i--) {
    const message = ms[i];
    const text = String(message.text ?? message.content ?? "");
    const cost = text.length + 8;
    if (budget - cost < 0 && keep.length) break;
    budget -= cost;
    const item = { role: message.role, content: text };
    for (const key of ["reasoning_content", "tool_calls", "tool_call_id"]) {
      if (message[key] !== undefined) item[key] = message[key];
    }
    keep.unshift(item);
  }
  return keep;
}

function seedForRequest(value) {
  if (value === null || value === "" || value === undefined) return null;
  const text = String(value);
  if (!validSeed(text)) return null;
  const number = Number(text);
  return Number.isSafeInteger(number) ? number : BigInt(text).toString();
}

function buildRequestBody(modelName, messages, currentSettings) {
  const body = {
    model: modelName,
    messages,
    stream: true,
    stream_options: { include_usage: true },
    temperature: currentSettings.temp,
    top_p: currentSettings.topp,
    top_k: currentSettings.topk,
  };
  if (currentSettings.thinking) body.reasoning_effort = currentSettings.thinking;
  if (currentSettings.max !== null && currentSettings.max !== "" && currentSettings.max !== undefined) body.max_tokens = Number(currentSettings.max);
  if (currentSettings.seed !== null && currentSettings.seed !== "") {
    const seed = seedForRequest(currentSettings.seed);
    if (seed !== null) body.seed = seed;
  }
  return body;
}

function serializeRequestBody(body) {
  if (typeof body.seed === "string" && /^-?\d+$/.test(body.seed)) {
    const rest = Object.assign({}, body);
    delete rest.seed;
    const json = JSON.stringify(rest);
    return json.slice(0, -1) + (json === "{}" ? "" : ",") + `"seed":${body.seed}}`;
  }
  return JSON.stringify(body);
}

function validSeed(value) {
  const text = String(value);
  if (!/^-?\d+$/.test(text)) return false;
  try {
    const seed = BigInt(text);
    return seed >= -(1n << 63n) && seed <= (1n << 63n) - 1n;
  } catch (e) {
    return false;
  }
}

function parseSseData(block) {
  const data = [];
  for (const line of String(block).split(/\r\n|\n|\r/)) {
    if (!line || line.startsWith(":")) continue;
    const colon = line.indexOf(":");
    const field = colon < 0 ? line : line.slice(0, colon);
    let value = colon < 0 ? "" : line.slice(colon + 1);
    if (value.startsWith(" ")) value = value.slice(1);
    if (field === "data") data.push(value);
  }
  return data.length ? data.join("\n") : null;
}

function createSseParser(onData) {
  const decoder = new TextDecoder();
  let line = "", afterCR = false;
  const lines = [];
  function dispatch() {
    const data = parseSseData(lines.join("\n"));
    lines.length = 0;
    if (data !== null) onData(data);
  }
  function read(text) {
    for (const ch of text) {
      if (afterCR && ch === "\n") {
        afterCR = false;
        continue;
      }
      afterCR = ch === "\r";
      if (afterCR || ch === "\n") {
        if (line) lines.push(line);
        else dispatch();
        line = "";
      } else line += ch;
    }
  }
  return {
    push(value) { read(decoder.decode(value, { stream: true })); },
    flush() {
      read(decoder.decode());
      if (line) lines.push(line);
      line = "";
      dispatch();
    },
  };
}

function consumeSseData(data, a, state) {
  if (!data || data.trim() === "[DONE]") return;
  let value;
  try { value = JSON.parse(data); } catch (e) { return; }
  if (!value || typeof value !== "object") return;
  if (value.error) throw new Error(value.error.message || "Stream failed");
  const now = Date.now();
  if (state.firstAt === null) state.firstAt = now;
  state.lastAt = now;
  const usage = value.usage || (value.choices && value.choices[0] && value.choices[0].usage);
  if (usage && typeof usage.completion_tokens === "number" && Number.isFinite(usage.completion_tokens)) {
    state.usageTokens = usage.completion_tokens;
  }
  const delta = value.choices && value.choices[0] && value.choices[0].delta;
  if (delta && typeof delta.reasoning_content === "string") {
    a.thinking += delta.reasoning_content;
    state.chars += delta.reasoning_content.length;
  }
  if (delta && typeof delta.content === "string") {
    a.text += delta.content;
    state.chars += delta.content.length;
  }
  state.estimatedTokens = Math.round(state.chars / 4);
  paintLive(a, state);
}

function requestSpeed(state) {
  if (!state) return null;
  if (state.speed) return state.speed;
  const tokens = state.usageTokens !== null ? state.usageTokens : state.estimatedTokens;
  if (!tokens || state.firstAt === null) return null;
  const seconds = Math.max((Date.now() - state.firstAt) / 1000, 0.001);
  return { tokens, seconds, tok_s: tokens / seconds, est: state.usageTokens === null, requestId: state.id };
}

function finalizeSpeed(state) {
  const speed = requestSpeed(state);
  state.speed = speed;
  return speed;
}

async function streamReply(response, a, state) {
  const reader = response.body.getReader();
  const parser = createSseParser((data) => consumeSseData(data, a, state));
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      parser.push(value);
    }
    parser.flush();
  } finally {
    await reader.cancel().catch(() => {});
  }
  finalizeSpeed(state);
}

async function apiFetch(url, options = {}) {
  const headers = new Headers(options.headers || {});
  if (uiApiKey) headers.set("Authorization", `Bearer ${uiApiKey}`);
  return fetch(url, Object.assign({}, options, { headers }));
}

async function generateReply() {
  const requestChat = chat;
  const body = buildRequestBody(model, trimmedMessages(), settings);
  const a = { role: "assistant", text: "", thinking: "", time: Date.now() };
  requestChat.messages.push(a);
  const state = {
    id: "r" + Date.now().toString(36) + Math.random().toString(36).slice(2, 7),
    ctrl: new AbortController(),
    chat: requestChat,
    assistant: a,
    liveEl: null,
    chars: 0,
    usageTokens: null,
    estimatedTokens: 0,
    firstAt: null,
    lastAt: null,
    speed: null,
  };
  busy = state;
  setBusy(true);
  renderChat();
  state.liveEl = $("chat").lastElementChild;
  try {
    const response = await apiFetch("/v1/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: serializeRequestBody(body),
      signal: state.ctrl.signal,
    });
    if (!response.ok) {
      let message = `HTTP ${response.status}`;
      try { const value = await response.json(); message = value.error?.message || value.message || message; } catch (e) {}
      throw new Error(message);
    }
    await streamReply(response, a, state);
  } catch (e) {
    if (e.name === "AbortError") {
      if (!a.text && !a.thinking) requestChat.messages = requestChat.messages.filter((m) => m !== a);
    } else {
      toast("error", "Request failed", e.message);
      const index = requestChat.messages.indexOf(a);
      if (index >= 0 && !a.text && !a.thinking) requestChat.messages.splice(index, 1);
    }
  } finally {
    a.time = Date.now();
    const speed = finalizeSpeed(state);
    if (speed && busy === state && chats.includes(requestChat)) speedByChat.set(requestChat.id, speed);
    if (chats.includes(requestChat)) saveChat(requestChat);
    if (busy === state) {
      busy = null;
      state.liveEl = null;
      setBusy(false);
    }
    if (chat === requestChat) renderChat();
    renderSidebar();
  }
}

async function send() {
  if (busy) { toast("warn", "Still writing", "Stop the answer first."); return; }
  const text = $("input").value.trim();
  if (!text) return;
  if (!chat) newChat();
  chat.messages.push({ role: "user", text, time: Date.now() });
  $("input").value = "";
  autosize();
  saveChat();
  renderChat();
  renderSidebar();
  await generateReply();
}

function setBusy(on) {
  $("stop-btn").hidden = !on;
  $("send-btn").disabled = !!on;
  $("input").disabled = false;
}

const gib = (b) => (typeof b === "number" && Number.isFinite(b) ? (b / 1073741824).toFixed(1) : "—");
const intv = (n) => (typeof n === "number" && Number.isFinite(n) ? Math.round(n).toString() : "—");

function makeMetricTile(title, rows, sub) {
  const card = document.createElement("div");
  card.className = "st-card metric-card";
  const heading = document.createElement("span");
  heading.className = "card-title";
  heading.textContent = title;
  card.append(heading);
  for (const row of rows) {
    const line = document.createElement("div");
    line.className = "metric-row";
    const label = document.createElement("span");
    label.className = "metric-label";
    label.textContent = String(row[0]);
    const value = document.createElement("span");
    value.className = "metric-value";
    value.textContent = String(row[1]);
    line.append(label, value);
    card.append(line);
  }
  if (sub) {
    const description = document.createElement("p");
    description.className = "muted small metric-sub";
    description.textContent = sub;
    card.append(description);
  }
  return card;
}

function renderMonitor(j, speed) {
  const cards = Array.isArray(j.cards) ? j.cards : [];
  const speedRows = speed && speed.tokens
    ? [["tok/s", (Math.round(speed.tok_s * 10) / 10).toFixed(1)]]
    : [["tok/s", "—"]];
  const speedSub = speed && speed.tokens
    ? `last request · ${speed.est ? "≈" : ""}${speed.tokens} tok / ${Math.round(speed.seconds * 10) / 10}s`
    : busy ? "collecting request usage…" : "no request yet";
  const tiles = [
    makeMetricTile("Speed", speedRows, speedSub),
    makeMetricTile("GPU load", cards.length ? cards.map((c) => [c.name, typeof c.gpu_busy === "number" ? `${intv(c.gpu_busy)}%` : "—"]) : [["—", "—"]]),
    makeMetricTile("VRAM", cards.length ? cards.map((c) => [c.name, `${gib(c.vram_used)} / ${gib(c.vram_total)} GiB`]) : [["—", "—"]]),
    makeMetricTile("GPU temp", cards.length ? cards.map((c) => [c.name, typeof c.temp_c === "number" ? `${Math.round(c.temp_c)} °C` : "—"]) : [["—", "—"]]),
    makeMetricTile("Power", cards.length ? cards.map((c) => [c.name, typeof c.power_w === "number" ? `${Math.round(c.power_w)} W` : "—"]) : [["—", "—"]]),
  ];
  $("metrics").replaceChildren(...tiles);
}

async function monitorTick() {
  try {
    const response = await apiFetch("/api/monitor", { cache: "no-store" });
    if (response.status === 401 || response.status === 403) {
      renderMonitor({}, null);
      setPill("error", "auth required");
    } else {
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const j = await response.json();
      setPill(j.ok ? (j.busy ? "busy" : "idle") : "error", j.ok ? (j.busy ? "Generating" : "Ready") : "shelf down");
      renderMonitor(j, busy ? requestSpeed(busy) : speedByChat.get(chatId));
    }
  } catch (e) {
    setPill("error", "shelf down");
  }
  clearTimeout(monitorTick._t);
  monitorTick._t = setTimeout(monitorTick, 3000);
}

function setPill(state, text) {
  const p = $("pill");
  p.dataset.state = state;
  $("pill-text").textContent = text;
}

function applyTheme() {
  const dark = document.documentElement.dataset.theme === "dark";
  $("theme-icon").setAttribute("href", `web/sprite.svg#${dark ? "i-sun" : "i-moon"}`);
}

function setTab(name) {
  document.querySelectorAll(".st-tab").forEach((button) => {
    const on = button.dataset.tab === name;
    button.setAttribute("aria-selected", String(on));
    $(`view-${button.dataset.tab}`).hidden = !on;
  });
}

function renderReasoningEfforts() {
  const group = $("s-thinking");
  group.replaceChildren();
  for (const value of reasoningEfforts) {
    const button = document.createElement("button");
    button.type = "button";
    button.setAttribute("role", "radio");
    button.dataset.v = value;
    button.textContent = value;
    const selected = value === settings.thinking;
    button.setAttribute("aria-checked", String(selected));
    button.dataset.active = selected ? "true" : "false";
    group.append(button);
  }
  group.parentElement.hidden = reasoningEfforts.length === 0;
  $("o-thinking").textContent = settings.thinking || "";
}

function drawSampling() {
  $("s-temp").value = settings.temp;
  $("o-temp").textContent = String(settings.temp);
  $("s-topp").value = settings.topp;
  $("o-topp").textContent = String(settings.topp);
  $("s-topk").value = settings.topk;
  $("o-topk").textContent = String(settings.topk);
  $("s-max").value = settings.max === null || settings.max === "" ? "" : String(settings.max);
  $("s-seed").value = settings.seed === null || settings.seed === "" || settings.seed === undefined ? "" : String(settings.seed);
  renderReasoningEfforts();
}

function applySampling() {
  const rawSeed = $("s-seed").value;
  if (rawSeed !== "" && !validSeed(rawSeed)) {
    toast("warn", "Invalid seed", "Enter a signed 64-bit integer.");
    return;
  }
  settings = {
    thinking: (document.querySelector("#s-thinking [aria-checked=true]") || { dataset: { v: reasoningEfforts[0] } }).dataset.v,
    temp: +$("s-temp").value,
    topp: +$("s-topp").value,
    topk: +$("s-topk").value,
    max: $("s-max").value ? +$("s-max").value : null,
    seed: rawSeed === "" ? null : rawSeed,
  };
  const key = $("s-api-key").value;
  if (uiApiKey !== key) {
    uiApiKey = key;
    checkShelf();
  }
  store.set("sampling", settings);
  drawSampling();
}

function reasoningEffortsFromMeta(meta) {
  const reasoning = meta && meta.reasoning && typeof meta.reasoning === "object" ? meta.reasoning : {};
  if (reasoning.enabled === false) return [];
  const values = reasoning.reasoning_efforts || reasoning.supported_reasoning_efforts || meta?.reasoning_efforts;
  return Array.isArray(values) && values.length && values.every((value) => typeof value === "string" && value)
    ? values
    : null;
}

function applyReasoningMeta(meta) {
  const reasoning = meta && meta.reasoning && typeof meta.reasoning === "object" ? meta.reasoning : {};
  const values = reasoningEffortsFromMeta(meta);
  let changed = false;
  if (values && values.join("\u0000") !== reasoningEfforts.join("\u0000")) {
    reasoningEfforts = values;
    changed = true;
  }
  const defaultValue = reasoning.default_reasoning_effort || meta?.default_reasoning_effort;
  if (reasoningEfforts.length === 0) settings.thinking = null;
  else if (!reasoningEfforts.includes(settings.thinking)) {
    settings.thinking = reasoningEfforts.includes(defaultValue) ? defaultValue : reasoningEfforts[0];
    changed = true;
  }
  if (changed) drawSampling();
}

function wire() {
  $("composer").addEventListener("submit", (event) => { event.preventDefault(); send(); });
  $("input").addEventListener("input", autosize);
  $("input").addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      event.target.form.dispatchEvent(new Event("submit", { cancelable: true }));
    }
  });
  $("stop-btn").onclick = () => { if (busy) busy.ctrl.abort(); };
  $("sidebar-new").onclick = () => { newChat(); renderChat(); renderSidebar(); };
  $("sidebar-search").addEventListener("input", renderSidebar);
  $("sidebar-toggle").onclick = () => {
    const sidebar = $("sidebar");
    sidebar.dataset.open = sidebar.dataset.open === "true" ? "false" : "true";
    $("sidebar-toggle").setAttribute("aria-expanded", sidebar.dataset.open);
  };
  $("sidebar-list").addEventListener("click", (event) => {
    const row = event.target.closest(".chat-item");
    if (!row) return;
    if (event.target.closest("[data-delete]")) { deleteChat(row.dataset.id); return; }
    openChat(row.dataset.id);
  });
  $("tab-btn-chat").onclick = () => setTab("chat");
  $("tab-btn-monitor").onclick = () => setTab("monitor");
  $("theme-btn").onclick = () => {
    const theme = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = theme;
    try { localStorage.setItem("shelf.theme", theme); } catch (e) {}
    applyTheme();
  };
  const drawer = $("drawer");
  const openDrawer = (on) => {
    drawer.dataset.open = String(on);
    drawer.setAttribute("aria-hidden", String(!on));
    $("scrim").hidden = !on;
  };
  $("sampling-btn").onclick = () => { drawSampling(); openDrawer(true); };
  $("drawer-close").onclick = () => { applySampling(); openDrawer(false); };
  $("scrim").onclick = () => { applySampling(); openDrawer(false); };
  $("s-apply").onclick = () => { applySampling(); openDrawer(false); };
  $("s-reset").onclick = () => {
    settings = { thinking: reasoningEfforts[0] || null, temp: 1, topp: 1, topk: 64, max: null, seed: null };
    store.set("sampling", settings);
    drawSampling();
  };
  $("s-thinking").addEventListener("click", (event) => {
    const button = event.target.closest("[data-v]");
    if (!button) return;
    document.querySelectorAll("#s-thinking [data-v]").forEach((item) => item.setAttribute("aria-checked", String(item === button)));
    $("o-thinking").textContent = button.dataset.v;
  });
  ["s-temp", "s-topp", "s-topk"].forEach((id) => $(id).addEventListener("input", () => {
    const output = { "s-temp": "o-temp", "s-topp": "o-topp", "s-topk": "o-topk" }[id];
    $(output).textContent = $(id).value;
  }));
}

async function checkShelf() {
  try {
    const [modelsResponse, metaResponse] = await Promise.all([
      apiFetch("/v1/models", { cache: "no-store" }),
      apiFetch("/v1/meta", { cache: "no-store" }),
    ]);
    if (modelsResponse.ok) {
      const value = await modelsResponse.json();
      if (value.data && value.data.length) model = value.data[0].id;
      $("brand").textContent = model;
    }
    if (metaResponse.ok) applyReasoningMeta(await metaResponse.json());
    if (!modelsResponse.ok && !metaResponse.ok) setPill("error", modelsResponse.status === 401 ? "auth required" : "shelf down");
    else setPill("idle", "Ready");
  } catch (e) {
    setPill("error", "shelf down");
  }
}

async function boot() {
  applyTheme();
  drawSampling();
  if (chatStore) {
    await Promise.race([chatStore.start().catch(() => {}), new Promise((resolve) => setTimeout(resolve, 3000))]);
  }
  try {
    chats = chatStore && chatStore.usable
      ? await Promise.race([chatStore.all(), new Promise((resolve) => setTimeout(() => resolve([]), 4000))])
      : [];
  } catch (e) { chats = []; }
  chats.forEach((c) => { c.messages = c.messages || []; });
  chat = chats.find((c) => c.id === store.get("chatId", "")) || chats[0] || newChat();
  chatId = chat.id;
  wire();
  renderChat();
  renderSidebar();
  checkShelf();
  monitorTick();
  setInterval(checkShelf, 15000);
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = {
    createSseParser,
    parseSseData,
    buildRequestBody,
    serializeRequestBody,
    validSeed,
    reasoningEffortsFromMeta,
    consumeSseData,
    makeMetricTile,
    requestSpeed,
  };
}

if (typeof window !== "undefined" && typeof document !== "undefined") boot();
