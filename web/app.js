// JagX AI 2.9 Pro Studio — Frontend Application (Zero frameworks, XSS-safe rendering, live SSE streaming)
import { mountDrivingSim } from "/driving_sim.js";

const state = {
  convId: null,
  mode: "auto",
  temp: 0.35,
  streaming: false,
  trainPoll: null,
  status: null,
  selectedToken: null,
  simMounted: false,
};

const $ = (id) => document.getElementById(id);

function esc(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

// Lightweight safe Markdown renderer (escapes all HTML first!)
function renderMd(raw) {
  const text = String(raw ?? "");
  const blocks = [];
  const withPlaceholders = text.replace(/```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g, (_, lang, code) => {
    const idx = blocks.length;
    blocks.push(`<pre><code class="lang-${esc(lang || "text")}">${esc(code.trimEnd())}</code></pre>`);
    return `@@CODEBLOCK_${idx}@@`;
  });

  const lines = withPlaceholders.split("\n");
  let out = [];
  let inList = false;

  const fmtInline = (ln) => {
    let s = esc(ln);
    s = s.replace(/`([^`]+)`/g, "<code>$1</code>");
    s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/(^|[\s(])_([^_]+)_(?=[\s).,!?]|$)/g, "$1<em>$2</em>");
    return s;
  };

  for (const ln of lines) {
    if (/^@@CODEBLOCK_\d+@@$/.test(ln.trim())) {
      if (inList) { out.push("</ul>"); inList = false; }
      const idx = parseInt(ln.match(/\d+/)[0], 10);
      out.push(blocks[idx]);
      continue;
    }
    if (ln.startsWith("### ")) {
      if (inList) { out.push("</ul>"); inList = false; }
      out.push(`<h3>${fmtInline(ln.slice(4))}</h3>`);
      continue;
    }
    if (ln.startsWith("> ")) {
      if (inList) { out.push("</ul>"); inList = false; }
      out.push(`<blockquote>${fmtInline(ln.slice(2))}</blockquote>`);
      continue;
    }
    if (/^\s*[-*]\s+/.test(ln)) {
      if (!inList) { out.push("<ul>"); inList = true; }
      const item = ln.replace(/^\s*[-*]\s+/, "").replace(/^\[ \]\s*/, "☐ ");
      out.push(`<li>${fmtInline(item)}</li>`);
      continue;
    }
    if (inList) { out.push("</ul>"); inList = false; }
    if (ln.trim() === "") {
      out.push("<div style='height:6px'></div>");
    } else {
      out.push(`<div>${fmtInline(ln)}</div>`);
    }
  }
  if (inList) out.push("</ul>");
  return out.join("");
}

function renderLossSvg(points, labelKey = "train_loss", valKey = "val_loss", stepKey = "global_step") {
  if (!points || points.length === 0) {
    return `<div style="color:#64748b;font-size:12px">No training steps recorded yet.</div>`;
  }
  const w = 680, h = 210, pl = 48, pr = 18, pt = 22, pb = 30;
  const cw = w - pl - pr, ch = h - pt - pb;
  const trVals = points.map((p) => Number(p[labelKey] ?? p.train_loss ?? 0)).filter((v) => v >= 0);
  const vlVals = points.map((p) => Number(p[valKey] ?? p.val_loss ?? -1)).filter((v) => v >= 0);
  const all = [...trVals, ...vlVals];
  if (!all.length) return `<div style="color:#64748b">No finite loss data.</div>`;
  const maxY = Math.max(...all) * 1.05;
  const minY = Math.max(0, Math.min(...all) * 0.9);
  const spanY = Math.max(0.1, maxY - minY);
  const xAt = (i) => pl + (points.length === 1 ? cw / 2 : (i / (points.length - 1)) * cw);
  const yAt = (v) => pt + ch - ((v - minY) / spanY) * ch;

  const trPath = points.map((p, i) => `${i === 0 ? "M" : "L"}${xAt(i).toFixed(1)},${yAt(Number(p[labelKey] ?? p.train_loss)).toFixed(1)}`).join(" ");
  const vlPts = points.map((p, i) => ({ i, v: Number(p[valKey] ?? p.val_loss ?? -1) })).filter((x) => x.v >= 0);
  const vlPath = vlPts.map((p, k) => `${k === 0 ? "M" : "L"}${xAt(p.i).toFixed(1)},${yAt(p.v).toFixed(1)}`).join(" ");

  let grid = "";
  for (let k = 0; k <= 4; k++) {
    const gy = pt + (ch * k) / 4;
    const gv = maxY - (spanY * k) / 4;
    grid += `<line x1="${pl}" y1="${gy}" x2="${w - pr}" y2="${gy}" stroke="#1e293b" stroke-width="1"/>`;
    grid += `<text x="${pl - 6}" y="${gy + 4}" text-anchor="end" fill="#64748b" font-size="10">${gv.toFixed(2)}</text>`;
  }
  const s0 = points[0][stepKey] ?? points[0].step ?? 0;
  const s1 = points[points.length - 1][stepKey] ?? points[points.length - 1].step ?? 0;
  return `<svg viewBox="0 0 ${w} ${h}" style="width:100%;height:auto;max-height:220px;font-family:ui-monospace,monospace">
    ${grid}
    <path d="${trPath}" fill="none" stroke="#22d3ee" stroke-width="2.2" stroke-linejoin="round"/>
    ${vlPath ? `<path d="${vlPath}" fill="none" stroke="#f59e0b" stroke-width="2" stroke-dasharray="5 3" stroke-linejoin="round"/>` : ""}
    <text x="${pl}" y="${h - 8}" fill="#64748b" font-size="10">step ${s0}</text>
    <text x="${w - pr}" y="${h - 8}" text-anchor="end" fill="#64748b" font-size="10">step ${s1}</text>
    <rect x="${w - 170}" y="4" width="10" height="4" fill="#22d3ee"/><text x="${w - 156}" y="10" fill="#cbd5e1" font-size="10">Train</text>
    <rect x="${w - 105}" y="4" width="10" height="4" fill="#f59e0b"/><text x="${w - 91}" y="10" fill="#cbd5e1" font-size="10">Val</text>
  </svg>`;
}

// View switching
const viewMeta = {
  chat: ["Studio Chat", "Independent 4.20M C++17 Transformer + Native Pro Engines"],
  images: ["Image Studio", "Procedural SVG scenes & pure-Python raster PNG fractals — zero external image APIs"],
  web: ["Web Research", "SSRF-guarded live Wikipedia & DuckDuckGo research + safe URL reader"],
  driving: ["AutoDrive Sim", "Educational 2D LiDAR + PID + AEB simulation — NOT for real vehicles"],
  lab: ["Neural Lab", "Live SFT fine-tuning studio & byte-level BPE tokenizer inspector"],
  memory: ["Memory (RAG)", "Hybrid BM25 + TF-IDF cosine local document index"],
  code: ["Code Sandbox", "Isolated Python execution with AST bug detector & 24 code recipes"],
  benchmarks: ["Benchmarks & Transparency", "Real measured metrics, gradient checks & honest scope note"],
};

function switchView(name) {
  document.querySelectorAll(".nav-btn").forEach((b) => b.classList.toggle("active", b.dataset.view === name));
  document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${name}`));
  const [title, sub] = viewMeta[name] || viewMeta.chat;
  $("viewTitle").textContent = title;
  $("viewSubtitle").textContent = sub;
  $("sidebar").classList.remove("open");
  if (name === "lab") { loadTrainPanel(); runTokenize(); }
  if (name === "memory") loadMemory();
  if (name === "benchmarks") loadBenchmarks();
  if (name === "driving" && !state.simMounted) {
    mountDrivingSim($("drivingSimHost"));
    state.simMounted = true;
  }
}

// Status & Threads
async function loadStatus() {
  try {
    const r = await fetch("/api/status");
    const d = await r.json();
    state.status = d;
    const eng = d.engine || {};
    $("engineDot").classList.toggle("ok", !!eng.ready);
    $("engineStatusText").textContent = eng.ready
      ? `Online · ${eng.model_file || "jagx-2.9"}`
      : "Engine loading...";
    $("paramChip").textContent = eng.params ? `${(eng.params / 1e6).toFixed(2)}M params` : "— params";
    $("stepChip").textContent = eng.step != null ? `Step ${eng.step}` : "Step —";
    if (d.architecture_svg && $("archSvgBox")) {
      $("archSvgBox").innerHTML = d.architecture_svg;
    }
  } catch {
    $("engineStatusText").textContent = "Server offline";
  }
}

async function loadThreads() {
  const r = await fetch("/api/conversations");
  const d = await r.json();
  const list = $("threadList");
  list.innerHTML = "";
  for (const c of d.conversations || []) {
    const div = document.createElement("div");
    div.className = "thread-item" + (c.id === state.convId ? " active" : "");
    div.innerHTML = `<span class="thread-title">${esc(c.title)}</span><button class="thread-del" title="Delete">×</button>`;
    div.querySelector(".thread-title").onclick = () => openThread(c.id);
    div.querySelector(".thread-del").onclick = async (e) => {
      e.stopPropagation();
      await fetch(`/api/conversations/${c.id}`, { method: "DELETE" });
      if (state.convId === c.id) { state.convId = null; clearChatUI(); }
      loadThreads();
    };
    list.appendChild(div);
  }
}

function clearChatUI() {
  $("messagesList").innerHTML = "";
  $("welcomeCard").style.display = "";
}

async function openThread(cid) {
  const r = await fetch(`/api/conversations/${cid}`);
  if (!r.ok) return;
  const c = await r.json();
  state.convId = c.id;
  $("welcomeCard").style.display = c.messages.length ? "none" : "";
  $("messagesList").innerHTML = "";
  for (const m of c.messages) {
    appendMessageEl(m.role, m.content, m.meta || {});
  }
  scrollChatBottom();
  loadThreads();
  switchView("chat");
}

function scrollChatBottom() {
  const sc = $("chatScroll");
  sc.scrollTop = sc.scrollHeight;
}

function routeLabel(route) {
  const map = {
    web: ["Live Web Research", true],
    image: ["Procedural Image Studio", true],
    workflow: ["Multi-Step Workflow", true],
    driving: ["Safety Notice · Sim Only", true],
    math: ["Native Math Engine", true],
    code: ["Native Code Engine", true],
    data: ["Native Data Engine", true],
    visual: ["Native Visual Studio", true],
    plan: ["Native Planner", true],
    rag: ["RAG + Neural", false],
    hybrid: ["Hybrid RAG + Neural", false],
    neural: ["JagX-2.9 Pro Weights", false],
    reason: ["Neural Reasoning", false],
  };
  return map[route] || [route || "JagX-2.9 Pro", false];
}

function appendMessageEl(role, content, meta = {}) {
  $("welcomeCard").style.display = "none";
  const wrap = document.createElement("div");
  wrap.className = `msg ${role}`;
  if (role === "user") {
    wrap.innerHTML = `<div class="msg-bubble">${esc(content).replace(/\n/g, "<br>")}</div>`;
  } else {
    const [lbl, isNative] = routeLabel(meta.route);
    const ms = meta.elapsed_ms ? `<span>${meta.elapsed_ms} ms</span>` : "";
    let html = `<div class="msg-head"><strong>JagX AI 2.9 Pro</strong><span class="route-tag ${isNative ? "native" : ""}">${esc(lbl)}</span>${ms}</div>`;
    if (meta.think) {
      html += `<details class="think-box"><summary>Reasoning / Execution Note</summary><div style="margin-top:4px">${esc(meta.think)}</div></details>`;
    }
    html += `<div class="msg-bubble">${renderMd(content)}</div>`;
    if (meta.artifacts && meta.artifacts.length) {
      for (const art of meta.artifacts) {
        if (art.type === "svg") {
          html += `<div class="artifact-inline"><div class="artifact-bar"><span>${esc(art.title || "SVG")}</span><span>Native SVG</span></div><div class="artifact-svg-pad">${art.content}</div></div>`;
        } else if (art.type === "png") {
          html += `<div class="artifact-inline"><div class="artifact-bar"><span>${esc(art.title || "PNG Artwork")}</span><a class="web-res-link" download="jagx-art.png" href="${art.content}">Download PNG</a></div><div class="artifact-svg-pad"><img alt="${esc(art.title || "JagX Artwork")}" src="${art.content}"/></div></div>`;
        } else if (art.type === "html") {
          const blob = new Blob([art.content], { type: "text/html" });
          const url = URL.createObjectURL(blob);
          html += `<div class="artifact-inline"><div class="artifact-bar"><span>${esc(art.title || "HTML Preview")}</span><span>Sandboxed</span></div><iframe sandbox="allow-scripts" src="${url}"></iframe></div>`;
        }
      }
    }
    html += `<div class="msg-actions"><button class="mini-btn copy-btn">Copy</button><button class="mini-btn inspect-btn">Inspect Trace &amp; Tokens</button></div>`;
    wrap.innerHTML = html;
    wrap.querySelector(".copy-btn").onclick = () => navigator.clipboard.writeText(content);
    wrap.querySelector(".inspect-btn").onclick = () => renderInspector(meta);
  }
  $("messagesList").appendChild(wrap);
  return wrap;
}

function renderInspector(meta) {
  document.querySelector(".chat-layout").classList.remove("no-inspector");
  const body = $("inspectorBody");
  const parts = [];
  if (meta.trace && meta.trace.length) {
    parts.push(`<div class="section-label">Execution Trace</div>`);
    for (const tr of meta.trace) {
      parts.push(`<div class="trace-card"><strong>${esc(tr.step)}</strong><div>${esc(tr.detail)}</div></div>`);
    }
  }
  if (meta.sources && meta.sources.length) {
    parts.push(`<div class="section-label" style="margin-top:6px">Memory Sources (BM25/TF-IDF)</div>`);
    for (const s of meta.sources) {
      parts.push(`<div class="trace-card"><strong>${esc(s.title)} · score ${s.score}</strong><div style="color:#94a3b8">${esc((s.content || "").slice(0, 140))}...</div></div>`);
    }
  }
  if (meta.token_log && meta.token_log.length) {
    parts.push(`<div class="section-label" style="margin-top:6px">Neural Token Logprobs (click token)</div>`);
    parts.push(`<div class="token-prob-grid" id="inspTokGrid"></div><div id="inspTop5"></div>`);
  }
  if (!parts.length) {
    body.innerHTML = `<div class="empty-hint">No trace metadata recorded for this message.</div>`;
    return;
  }
  body.innerHTML = parts.join("");
  const grid = $("inspTokGrid");
  if (grid && meta.token_log) {
    meta.token_log.forEach((tk, idx) => {
      const btn = document.createElement("button");
      btn.className = "tok-prob-btn";
      btn.textContent = tk.piece === "\n" ? "↵" : tk.piece;
      btn.title = `p=${(tk.p * 100).toFixed(1)}%`;
      btn.onclick = () => {
        grid.querySelectorAll(".tok-prob-btn").forEach((x) => x.classList.remove("active"));
        btn.classList.add("active");
        const top5Html = (tk.top5 || []).map((c) => {
          const pct = (c.p * 100).toFixed(1);
          const pdisp = c.piece === "\n" ? "↵" : (c.piece || " ");
          return `<div class="prob-bar-row"><span>${esc(pdisp)}</span><div class="prob-track"><div class="prob-fill" style="width:${Math.min(100, c.p * 100)}%"></div></div><span>${pct}%</span></div>`;
        }).join("");
        $("inspTop5").innerHTML = `<div class="trace-card" style="margin-top:8px"><strong>Token #${idx + 1} Top-5 Softmax</strong>${top5Html}</div>`;
      };
      grid.appendChild(btn);
    });
    if (grid.firstChild) grid.firstChild.click();
  }
}

// Streaming chat submit
async function sendChat(promptText, forcedMode = null) {
  const msg = promptText.trim();
  if (!msg || state.streaming) return;
  state.streaming = true;
  $("sendBtn").disabled = true;
  const activeMode = forcedMode || state.mode;
  appendMessageEl("user", msg);
  scrollChatBottom();

  const asstWrap = appendMessageEl("assistant", "…", { route: activeMode });
  const bubble = asstWrap.querySelector(".msg-bubble");
  const headTag = asstWrap.querySelector(".route-tag");
  let acc = "";
  let liveMeta = { route: activeMode, trace: [], sources: [], artifacts: [], token_log: [] };

  try {
    const resp = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        conversation_id: state.convId,
        message: msg,
        mode: activeMode,
        temp: state.temp,
      }),
    });
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += dec.decode(value, { stream: true });
      const parts = buffer.split("\n\n");
      buffer = parts.pop() || "";
      for (const block of parts) {
        const lines = block.split("\n");
        let ev = "message";
        let dataStr = "";
        for (const l of lines) {
          if (l.startsWith("event:")) ev = l.slice(6).trim();
          else if (l.startsWith("data:")) dataStr += l.slice(5).trim();
        }
        if (!dataStr) continue;
        const payload = JSON.parse(dataStr);
        if (ev === "meta") {
          state.convId = payload.conversation_id;
          liveMeta.route = payload.route;
          const [lbl, isNat] = routeLabel(payload.route);
          headTag.textContent = lbl;
          headTag.classList.toggle("native", isNat);
        } else if (ev === "trace") {
          liveMeta.trace.push(payload);
        } else if (ev === "chunk") {
          acc += payload.text;
          bubble.innerHTML = renderMd(acc);
          scrollChatBottom();
        } else if (ev === "done") {
          liveMeta = payload.meta || liveMeta;
          // Re-render final finalized message cleanly with artifacts & think box
          asstWrap.remove();
          appendMessageEl("assistant", payload.message.content, liveMeta);
          renderInspector(liveMeta);
          scrollChatBottom();
          loadThreads();
          loadStatus();
        }
      }
    }
  } catch (err) {
    bubble.textContent = "Error: " + err.message;
  } finally {
    state.streaming = false;
    $("sendBtn").disabled = false;
  }
}

// Neural Lab (Training + Tokenizer)
async function loadTrainPanel() {
  const r = await fetch("/api/train");
  const d = await r.json();
  const st = d.status || {};
  $("trainStatusBar").textContent = st.message || "Ready";
  $("startTrainBtn").disabled = !!st.running;
  $("liveLossChart").innerHTML = renderLossSvg(st.loss_history || [], "train_loss", "val_loss", "step");
  const list = $("customExList");
  list.innerHTML = "";
  for (const ex of d.custom_examples || []) {
    const item = document.createElement("div");
    item.className = "mini-item";
    item.innerHTML = `<div class="mini-item-head"><strong>${esc(ex.user_prompt)}</strong><button class="mini-btn del">Delete</button></div><div class="muted">${esc(ex.assistant_reply)}</div>`;
    item.querySelector(".del").onclick = async () => {
      await fetch(`/api/train/examples/${ex.id}`, { method: "DELETE" });
      loadTrainPanel();
    };
    list.appendChild(item);
  }
  if (st.running && !state.trainPoll) {
    state.trainPoll = setInterval(pollTraining, 1000);
  }
}

async function pollTraining() {
  const r = await fetch("/api/train");
  const d = await r.json();
  const st = d.status || {};
  $("trainStatusBar").textContent = st.message || "Running...";
  $("liveLossChart").innerHTML = renderLossSvg(st.loss_history || [], "train_loss", "val_loss", "step");
  if (!st.running) {
    clearInterval(state.trainPoll);
    state.trainPoll = null;
    $("startTrainBtn").disabled = false;
    loadStatus();
  }
}

async function runTokenize() {
  const text = $("tokInput").value;
  const r = await fetch("/api/tokenize", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });
  const d = await r.json();
  $("tokMeta").textContent = `${d.token_count} tokens · ${d.text_bytes} bytes · ${d.bytes_per_token} B/tok · lossless=${d.roundtrip_ok}`;
  const chips = $("tokChips");
  chips.innerHTML = d.tokens.map((t) => {
    const p = t.piece.replace(/\n/g, "↵").replace(/ /g, "·");
    return `<span class="tok-chip ${t.is_special ? "special" : ""}" title="hex: ${esc(t.hex)}">${esc(p)}<small>${t.id}</small></span>`;
  }).join("");
}

// Memory RAG Panel
async function loadMemory() {
  const r = await fetch("/api/memory");
  const d = await r.json();
  const box = $("memDocsList");
  const all = [...(d.user || []).map((x) => ({ ...x, _src: "User" })), ...(d.builtin || []).map((x) => ({ ...x, _src: "Built-in" }))];
  box.innerHTML = "";
  for (const doc of all) {
    const el = document.createElement("div");
    el.className = "doc-card";
    el.innerHTML = `<div class="mini-item-head"><h4>${esc(doc.title)}</h4><span class="route-tag ${doc._src === "User" ? "native" : ""}">${esc(doc._src)}</span></div><p>${esc((doc.content || "").slice(0, 160))}...</p>${doc._src === "User" ? `<button class="mini-btn" style="margin-top:6px">Remove</button>` : ""}`;
    if (doc._src === "User") {
      el.querySelector(".mini-btn").onclick = async () => {
        await fetch(`/api/memory/${doc.id}`, { method: "DELETE" });
        loadMemory();
        loadStatus();
      };
    }
    box.appendChild(el);
  }
}

async function searchMemory() {
  const q = $("memSearchInput").value.trim();
  if (!q) return;
  const r = await fetch(`/api/memory?q=${encodeURIComponent(q)}`);
  const d = await r.json();
  $("memSearchResults").innerHTML = (d.results || []).length
    ? d.results.map((h) => `<div class="mini-item"><div class="mini-item-head"><strong>${esc(h.title)}</strong><span class="chip-stat accent">${h.score}</span></div><div class="muted">BM25 ${h.bm25} · Cosine ${h.cosine}</div><div>${esc(h.content.slice(0, 180))}...</div></div>`).join("")
    : `<div class="muted">No matching chunks found.</div>`;
}

// Benchmarks Panel
async function loadBenchmarks() {
  const r = await fetch("/api/benchmarks");
  if (!r.ok) { $("disclosureText").textContent = "Benchmarks file not yet generated."; return; }
  const b = await r.json();
  $("disclosureText").textContent = b.disclosure || "";
  const ne = b.neural_eval || {};
  const nt = b.native_tools || {};
  const gc = b.grad_check || {};
  $("benchMetrics").innerHTML = [
    ["Parameters", (ne.model_info?.params || 0).toLocaleString()],
    ["Val Loss (random 6.93)", ne.val_loss],
    ["Val Perplexity", ne.val_perplexity],
    ["KV-Cache Decode", `${ne.decode_tok_per_sec} tok/s`],
    ["Grad Check", gc.passed ? "PASS" : "FAIL", gc.max_abs != null ? `max ${gc.max_abs.toExponential(1)}` : ""],
    ["KV-Cache Diff", gc.kv_cache_max_diff?.toExponential(1) ?? "—", ""],
    ["BPE Round-Trip", b.bpe_roundtrip_passed ? "100%" : "Fail", "lossless"],
    ["Native Tools", `${nt.passed}/${nt.total}`, `${nt.pass_rate_pct}%`],
  ].map(([k, v, sub]) => `<div class="metric-tile"><div class="metric-val">${esc(v)}</div><div class="metric-lbl">${esc(k)}${sub ? ` · ${esc(sub)}` : ""}</div></div>`).join("");

  const combined = [...(b.pretrain_curve || []), ...(b.sft_curve || [])];
  $("benchLossChart").innerHTML = renderLossSvg(combined, "train_loss", "val_loss", "global_step");

  $("gradCheckBox").innerHTML = `<table><thead><tr><th>Tensor</th><th>Max Abs</th><th>Max Rel</th></tr></thead><tbody>` +
    (gc.tensors || []).map((t) => `<tr><td>${esc(t.name)}</td><td style="font-family:var(--mono)">${Number(t.max_abs).toExponential(2)}</td><td style="font-family:var(--mono)">${Number(t.max_rel).toExponential(2)}</td></tr>`).join("") +
    `</tbody></table>`;

  $("toolBenchBox").innerHTML = `<table><thead><tr><th>Suite</th><th>Test</th><th>Status</th><th>Detail</th></tr></thead><tbody>` +
    (nt.tests || []).map((t) => `<tr><td>${esc(t.suite)}</td><td>${esc(t.name)}</td><td class="${t.passed ? "badge-pass" : "badge-fail"}">${t.passed ? "PASS" : "FAIL"}</td><td style="font-family:var(--mono)">${esc(t.detail)}</td></tr>`).join("") +
    `</tbody></table>`;
}

// Wire Events
document.querySelectorAll(".nav-btn").forEach((b) => b.onclick = () => switchView(b.dataset.view));
document.querySelectorAll(".mode-pill").forEach((b) => {
  b.onclick = () => {
    document.querySelectorAll(".mode-pill").forEach((x) => x.classList.remove("active"));
    b.classList.add("active");
    state.mode = b.dataset.mode;
  };
});
document.querySelectorAll(".starter-btn").forEach((b) => {
  b.onclick = () => {
    const mode = b.dataset.mode || "auto";
    document.querySelectorAll(".mode-pill").forEach((x) => x.classList.toggle("active", x.dataset.mode === mode));
    state.mode = mode;
    sendChat(b.dataset.prompt, mode);
  };
});

$("tempSlider").oninput = (e) => {
  state.temp = parseFloat(e.target.value);
  $("tempVal").textContent = state.temp.toFixed(2);
};
$("newChatBtn").onclick = () => { state.convId = null; clearChatUI(); switchView("chat"); loadThreads(); };
$("inspectorToggle").onclick = () => document.querySelector(".chat-layout").classList.toggle("no-inspector");
$("inspectorClose").onclick = () => document.querySelector(".chat-layout").classList.add("no-inspector");
$("mobileMenuBtn").onclick = () => $("sidebar").classList.toggle("open");
$("themeToggle").onclick = () => {
  const cur = document.documentElement.getAttribute("data-theme");
  document.documentElement.setAttribute("data-theme", cur === "dark" ? "light" : "dark");
};

$("chatInput").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    const v = $("chatInput").value;
    $("chatInput").value = "";
    sendChat(v);
  }
});
$("chatForm").onsubmit = (e) => {
  e.preventDefault();
  const v = $("chatInput").value;
  $("chatInput").value = "";
  sendChat(v);
};

$("trainExForm").onsubmit = async (e) => {
  e.preventDefault();
  await fetch("/api/train/examples", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ user: $("txUser").value, think: $("txThink").value, assistant: $("txAsst").value }),
  });
  $("txUser").value = ""; $("txThink").value = ""; $("txAsst").value = "";
  loadTrainPanel();
  loadStatus();
};
$("startTrainBtn").onclick = async () => {
  $("startTrainBtn").disabled = true;
  const r = await fetch("/api/train/start", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ steps: Number($("trainSteps").value), lr: Number($("trainLr").value), batch: 6 }),
  });
  if (r.ok) {
    if (state.trainPoll) clearInterval(state.trainPoll);
    state.trainPoll = setInterval(pollTraining, 900);
    pollTraining();
  } else {
    $("startTrainBtn").disabled = false;
  }
};
$("tokInput").addEventListener("input", () => runTokenize());

$("memForm").onsubmit = async (e) => {
  e.preventDefault();
  await fetch("/api/memory", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title: $("memTitle").value, category: $("memCat").value, tags: $("memTags").value, content: $("memContent").value }),
  });
  $("memTitle").value = ""; $("memTags").value = ""; $("memContent").value = "";
  loadMemory();
  loadStatus();
};
$("memSearchBtn").onclick = searchMemory;
$("memSearchInput").addEventListener("keydown", (e) => { if (e.key === "Enter") searchMemory(); });

$("runCodeBtn").onclick = async () => {
  $("codeOutput").textContent = "Running in sandbox...";
  const r = await fetch("/api/run-code", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ code: $("codeEditor").value }),
  });
  const d = await r.json();
  $("codeOutput").textContent = (d.stdout || "") + (d.stderr ? `\n[STDERR]\n${d.stderr}` : "") || "(no output)";
  const a = d.analysis || {};
  $("codeAnalysis").innerHTML = a.valid
    ? `<div class="badge-pass">Valid Python AST · ${d.elapsed_ms} ms</div>
       <div style="margin-top:6px">Complexity: <b>${a.complexity}</b> · Lines: <b>${a.lines}</b></div>
       <div>Functions: <code>${esc((a.functions || []).join(", ") || "none")}</code></div>
       <div>Imports: <code>${esc((a.imports || []).join(", ") || "none")}</code></div>
       ${(a.issues || []).length ? `<div style="color:#fbbf24;margin-top:6px">${a.issues.map(esc).join("<br>")}</div>` : ""}`
    : `<div class="badge-fail">${esc(a.error || "Invalid")}</div>`;
};

// Image Studio
async function genImage() {
  const prompt = $("imgPrompt").value.trim();
  const style = $("imgStyle").value;
  if (!prompt) return;
  $("imgPreviewBox").innerHTML = "Synthesizing local artwork...";
  $("imgMetaRow").textContent = "";
  try {
    const r = await fetch("/api/image", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt, style }),
    });
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const d = await r.json();
    if (d.kind === "png") {
      $("imgPreviewBox").innerHTML = `<img alt="${esc(d.title)}" src="${d.data_url}" style="max-width:100%;width:560px;border-radius:10px" />`;
      $("imgMetaRow").innerHTML = `<span>${esc(d.disclosure)}</span><a class="btn-secondary" style="text-decoration:none" download="jagx-art.png" href="${d.data_url}">Download PNG</a>`;
    } else if (d.svg) {
      $("imgPreviewBox").innerHTML = d.svg;
      const svgUrl = URL.createObjectURL(new Blob([d.svg], { type: "image/svg+xml" }));
      $("imgMetaRow").innerHTML = `<span>${esc(d.disclosure)}</span><a class="btn-secondary" style="text-decoration:none" download="jagx-art.svg" href="${svgUrl}">Download SVG</a>`;
    }
  } catch (err) {
    $("imgPreviewBox").innerHTML = `<div class="badge-fail">Image request failed (${esc(err.message)}).</div>`;
  }
}
$("imgGenBtn").onclick = genImage;
document.querySelectorAll(".img-preset").forEach((b) => {
  b.onclick = () => {
    $("imgPrompt").value = b.dataset.p;
    $("imgStyle").value = b.dataset.s || "auto";
    genImage();
  };
});

// Web Research
async function doWebSearch() {
  const q = $("webSearchInput").value.trim();
  if (!q) return;
  $("webSearchResults").innerHTML = `<div class="muted">Searching open web APIs...</div>`;
  try {
    const r = await fetch("/api/web-search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: q, max_results: 5 }),
    });
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const d = await r.json();
    if (!d.ok) {
      $("webSearchResults").innerHTML = `<div class="mini-item">${esc(d.offline_notice || d.error || "No results")}</div>`;
      return;
    }
    $("webSearchResults").innerHTML = d.results.map((it) => {
      const safeUrl = /^https?:\/\//i.test(it.url) ? it.url : "";
      return `<div class="mini-item"><div class="mini-item-head">${safeUrl ? `<a class="web-res-link" target="_blank" rel="noopener noreferrer" href="${esc(safeUrl)}">${esc(it.title)}</a>` : `<strong>${esc(it.title)}</strong>`}<span class="route-tag">${esc(it.source)}</span></div><div class="muted">${esc(it.snippet.slice(0, 260))}</div></div>`;
    }).join("");
  } catch (err) {
    $("webSearchResults").innerHTML = `<div class="mini-item badge-fail">Search failed (${esc(err.message)}).</div>`;
  }
}
$("webSearchBtn").onclick = doWebSearch;
$("webSearchInput").addEventListener("keydown", (e) => { if (e.key === "Enter") doWebSearch(); });

$("webFetchBtn").onclick = async () => {
  const url = $("webUrlInput").value.trim();
  if (!url) return;
  $("webFetchOut").textContent = "Fetching safely (SSRF checks active)...";
  try {
    const r = await fetch("/api/fetch-url", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url }),
    });
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const d = await r.json();
    $("webFetchOut").textContent = d.ok ? `[${d.title}] (${d.bytes_read} bytes)\n\n${d.content}` : `Blocked / Error: ${d.error}`;
  } catch (err) {
    $("webFetchOut").textContent = `Fetch error: ${err.message}`;
  }
};

// Boot
loadStatus();
loadThreads();
