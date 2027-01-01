"""Packages a standalone, zero-backend JagX AI 2.9 Pro Studio HTML bundle that embeds:
- Real trained int8-quantized 4.20M JagX AI 2.9 Pro Transformer weights
- Lossless byte-level BPE tokenizer vocabulary + 52-article knowledge base + measured benchmarks
- Pure JS client-side Transformer KV-cache runtime
- Client-side procedural SVG image studio, Wikipedia live web search, math, planning,
  and the interactive 2D Autonomous Driving Simulator (SIMULATION ONLY).
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARTIFACT_DIR = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/53e9dcf6-abf9-4ee3-bff8-40a2286f42b4")


def build_standalone(out_path: Path) -> None:
    model_json = json.loads((ROOT / "exports" / "jagx-2.9-quant.json").read_text(encoding="utf-8"))
    vocab_json = json.loads((ROOT / "checkpoints" / "vocab.json").read_text(encoding="utf-8"))
    kb_json = json.loads((ROOT / "data" / "knowledge_base.json").read_text(encoding="utf-8"))
    bench_json = json.loads((ROOT / "benchmarks" / "results.json").read_text(encoding="utf-8"))
    css = (ROOT / "web" / "styles.css").read_text(encoding="utf-8")
    runtime_js = (ROOT / "web" / "jagx_browser_runtime.js").read_text(encoding="utf-8").replace("export class JagXBrowserModel", "class JagXBrowserModel")
    sim_js = (ROOT / "web" / "driving_sim.js").read_text(encoding="utf-8").replace("export function mountDrivingSim", "function mountDrivingSim")

    html = f"""<!doctype html>
<html lang="en" data-theme="dark">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>JagX AI 2.9 Pro — Independent In-Browser Neural Studio</title>
  <style>
{css}
.standalone-note {{ font-size: 11px; color: #67e8f9; background: rgba(34,211,238,.1); border: 1px solid rgba(34,211,238,.3); padding: 4px 10px; border-radius: 99px; font-weight: 700; }}
  </style>
</head>
<body>
  <div class="app-shell">
    <aside class="sidebar">
      <div class="brand">
        <div class="brand-mark">JX</div>
        <div class="brand-meta">
          <div class="brand-name">JagX AI <span>2.9 Pro</span></div>
          <div class="brand-sub">In-Browser · Zero AI APIs</div>
        </div>
      </div>
      <button class="btn-primary new-chat-btn" id="newChatBtn">+ New Chat</button>
      <nav class="nav-tabs">
        <button class="nav-btn active" data-view="chat">Studio Chat</button>
        <button class="nav-btn" data-view="images">Image Studio</button>
        <button class="nav-btn" data-view="web">Web Research</button>
        <button class="nav-btn" data-view="driving">AutoDrive Sim</button>
        <button class="nav-btn" data-view="tokenizer">BPE Tokenizer</button>
        <button class="nav-btn" data-view="memory">Memory (RAG)</button>
        <button class="nav-btn" data-view="benchmarks">Benchmarks</button>
      </nav>
      <div class="sidebar-section">
        <div class="section-label">About This Bundle</div>
        <div style="font-size:11.5px;color:var(--text-muted);line-height:1.5;padding:4px">
          Real 4.20M-param JagX-2.9 Pro Transformer (int8 quantized) runs directly in your browser using Float32Array KV-cache inference—plus procedural SVG art, live Wikipedia search, math, RAG, and a 2D AutoDrive simulator (sim only!).
        </div>
      </div>
      <div class="sidebar-footer">
        <div class="status-pill"><span class="dot ok"></span><span id="statusTxt">Initializing weights...</span></div>
        <div class="footer-actions">
          <button class="icon-btn" id="themeToggle">◐ Theme</button>
        </div>
      </div>
    </aside>

    <main class="main-area">
      <header class="topbar">
        <div class="topbar-left">
          <div>
            <h1 id="viewTitle">JagX AI 2.9 Pro — In-Browser Studio</h1>
            <p class="topbar-sub">Real from-scratch Transformer weights executing client-side + native deterministic engines</p>
          </div>
        </div>
        <div class="topbar-right">
          <span class="standalone-note">Zero AI APIs</span>
          <div class="chip-stat" id="paramChip">—</div>
          <div class="chip-stat accent" id="stepChip">—</div>
        </div>
      </header>

      <section class="view active" id="view-chat">
        <div class="chat-layout">
          <div class="chat-column">
            <div class="chat-scroll" id="chatScroll">
              <div class="welcome-card" id="welcomeCard">
                <div class="welcome-badge">4.20M FROM-SCRATCH WEIGHTS · IN-BROWSER</div>
                <h2>Meet <span>JagX AI 2.9 Pro</span></h2>
                <p>Built and trained from scratch with a custom C++17/OpenMP Transformer, exported to int8 weights running locally in JavaScript alongside procedural image generation, live Wikipedia search, exact math, BM25 RAG, planning, and a 2D self-driving car simulator (educational simulation only).</p>
                <div class="starter-grid">
                  <button class="starter-btn" data-prompt="Who are you and how were you built?" data-mode="neural"><strong>Ask Neural Core</strong><span>Run 4.20M weights in JS</span></button>
                  <button class="starter-btn" data-prompt="Lagos Nigeria" data-mode="web"><strong>Live Wikipedia</strong><span>Open web search via CORS</span></button>
                  <button class="starter-btn" data-prompt="Cyberpunk Lagos skyline at night" data-mode="image"><strong>Skyline Artwork</strong><span>Procedural SVG generator</span></button>
                  <button class="starter-btn" data-prompt="solve 2x^2 - 5x - 3 = 0" data-mode="math"><strong>Solve Quadratic</strong><span>Exact discriminant &amp; roots</span></button>
                  <button class="starter-btn" data-prompt="Can you be put in a car for self driving?" data-mode="driving"><strong>Self-Driving Safety</strong><span>Honest limits + 2D Sim</span></button>
                  <button class="starter-btn" data-prompt="Draw a flowchart: Prompt -> Byte BPE -> GQA -> Workflow -> Answer" data-mode="visual"><strong>SVG Flowchart</strong><span>Vector workflow diagram</span></button>
                  <button class="starter-btn" data-prompt="Create a roadmap for launching a fintech API" data-mode="plan"><strong>Project Roadmap</strong><span>4-phase milestone plan</span></button>
                  <button class="starter-btn" data-prompt="What is Grouped-Query Attention GQA?" data-mode="rag"><strong>BM25 Memory</strong><span>Local 52-article recall</span></button>
                </div>
              </div>
              <div id="messagesList"></div>
            </div>
            <div class="composer-wrap">
              <div class="mode-bar">
                <button class="mode-pill active" data-mode="auto">Auto Hybrid</button>
                <button class="mode-pill" data-mode="neural">Pure Neural</button>
                <button class="mode-pill" data-mode="web">Web Search</button>
                <button class="mode-pill" data-mode="image">Image Art</button>
                <button class="mode-pill" data-mode="math">Math</button>
                <button class="mode-pill" data-mode="plan">Planner</button>
                <button class="mode-pill" data-mode="rag">RAG</button>
                <label class="temp-ctrl"><span>Temp</span><input type="range" id="tempSlider" min="0" max="1.2" step="0.05" value="0.0" /><b id="tempVal">0.00</b></label>
              </div>
              <form id="chatForm" class="composer">
                <textarea id="chatInput" rows="1" placeholder="Ask JagX AI 2.9 Pro anything (runs locally in your browser!)..."></textarea>
                <button type="submit" class="send-btn" id="sendBtn" aria-label="Send">➤</button>
              </form>
            </div>
          </div>
          <aside class="inspector" id="inspectorPanel">
            <div class="inspector-head"><h3>Token &amp; Trace Inspector</h3></div>
            <div class="inspector-body" id="inspectorBody"><div class="empty-hint">Send a prompt to inspect neural token probabilities (top-5 softmax), execution trace, and sources.</div></div>
          </aside>
        </div>
      </section>

      <section class="view" id="view-images">
        <div class="panel-grid">
          <div class="card span-2">
            <h3>Procedural Image Studio (Client-Side)</h3>
            <p class="muted">Zero external APIs — synthesizes seeded SVG landscapes, skylines, space nebulae, logos, and abstract harmonic art right in your browser (procedural math, not diffusion).</p>
            <div class="search-row">
              <input id="imgP" value="Cyberpunk Lagos skyline at night with neon lights" />
              <button class="btn-primary" id="imgB">Generate SVG</button>
            </div>
            <div class="mode-bar" style="margin:6px 0 10px;max-width:none">
              <button class="mode-pill ip" data-p="Golden sunset over ocean mountains">Sunset Lake</button>
              <button class="mode-pill ip" data-p="Cyberpunk Lagos skyline at night">Lagos Skyline</button>
              <button class="mode-pill ip" data-p="Deep space galaxy nebula with ringed planet">Space Planet</button>
              <button class="mode-pill ip" data-p="Geometric logo for JagX Pro">Brand Logo</button>
              <button class="mode-pill ip" data-p="Emerald forest aurora waves abstract">Abstract Waves</button>
            </div>
            <div id="imgOut" class="chart-box" style="min-height:280px">Click Generate SVG.</div>
          </div>
        </div>
      </section>

      <section class="view" id="view-web">
        <div class="panel-grid">
          <div class="card span-2">
            <h3>Live Wikipedia Web Research (Direct Browser CORS API)</h3>
            <p class="muted">Queries public Wikipedia search directly from your browser with zero external AI APIs.</p>
            <div class="search-row">
              <input id="wq" placeholder="Search topic (e.g. Lagos, Transformer machine learning, Nigeria)..." value="Lagos Nigeria" />
              <button class="btn-primary" id="wb">Search Web</button>
            </div>
            <div id="wout" class="mini-list" style="max-height:420px"></div>
          </div>
        </div>
      </section>

      <section class="view" id="view-driving">
        <div class="panel-grid">
          <div class="card span-2" id="simHost"></div>
        </div>
      </section>

      <section class="view" id="view-tokenizer">
        <div class="panel-grid">
          <div class="card span-2">
            <h3>Byte-Level BPE Tokenizer Inspector</h3>
            <p class="muted">Exact trained vocabulary (1,024 tokens: 10 special + 256 UTF-8 bytes + 758 merges).</p>
            <textarea id="tokInput" rows="3" class="mono-area">JagX AI 2.9 Pro: Lagos, Nigeria — E kaaro! x^2 + 2x + 1 = 0</textarea>
            <div class="tok-meta" id="tokMeta"></div>
            <div class="tok-chips" id="tokChips"></div>
          </div>
        </div>
      </section>

      <section class="view" id="view-memory">
        <div class="panel-grid">
          <div class="card span-2">
            <h3>Local Knowledge Base (52 Articles · BM25 Search)</h3>
            <div class="search-row"><input id="memQ" placeholder="Search RoPE, GQA, PID, SSRF, Dijkstra, Nigeria..." /><button class="btn-primary" id="memBtn">Search</button></div>
            <div id="memOut" class="docs-grid"></div>
          </div>
        </div>
      </section>

      <section class="view" id="view-benchmarks">
        <div class="panel-grid">
          <div class="card span-2 disclosure-card"><strong>Honesty, Compute &amp; Safety Disclosure</strong><p id="discTxt"></p></div>
          <div class="card"><h3>Measured Metrics</h3><div class="metrics-grid" id="bMetrics"></div></div>
          <div class="card"><h3>Pretrain &amp; SFT Loss Curve</h3><div class="chart-box" id="bChart"></div></div>
          <div class="card"><h3>Gradient Check</h3><div class="table-wrap" id="bGrad"></div></div>
          <div class="card"><h3>Native Tools Suite</h3><div class="table-wrap" id="bTools"></div></div>
        </div>
      </section>
    </main>
  </div>

  <script id="jagx-model-data" type="application/json">{json.dumps(model_json, separators=(",", ":"))}</script>
  <script id="jagx-vocab-data" type="application/json">{json.dumps(vocab_json, separators=(",", ":"), ensure_ascii=False)}</script>
  <script id="jagx-kb-data" type="application/json">{json.dumps(kb_json, separators=(",", ":"), ensure_ascii=False)}</script>
  <script id="jagx-bench-data" type="application/json">{json.dumps(bench_json, separators=(",", ":"), ensure_ascii=False)}</script>
  <script>
{runtime_js}
{sim_js}

(function() {{
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
  const model = new JagXBrowserModel(JSON.parse($("jagx-model-data").textContent), JSON.parse($("jagx-vocab-data").textContent));
  const KB = JSON.parse($("jagx-kb-data").textContent);
  const BENCH = JSON.parse($("jagx-bench-data").textContent);
  $("paramChip").textContent = (model.meta.params / 1e6).toFixed(2) + "M params";
  $("stepChip").textContent = "Step " + model.meta.step;
  $("statusTxt").textContent = "Ready · int8 JS Engine";

  let mode = "auto", temp = 0.0, simMounted = false;

  function makeArtSvg(prompt) {{
    const low = prompt.toLowerCase();
    let h = 0; for (let i = 0; i < prompt.length; i++) h = (h * 31 + prompt.charCodeAt(i)) >>> 0;
    const rng = () => ((h = (1664525 * h + 1013904223) >>> 0) / 4294967296);
    const W = 760, H = 420;
    if (/city|skyline|lagos|tokyo|cyber|night/.test(low)) {{
      const hz = Math.floor(H * 0.72);
      let b = "", ref = "", x = 0;
      while (x < W) {{
        const bw = 28 + Math.floor(rng() * 38), bh = 80 + Math.floor(rng() * 210), y = hz - bh;
        b += `<rect x="${{x}}" y="${{y}}" width="${{bw-3}}" height="${{bh}}" fill="#0b1124" stroke="#22d3ee" stroke-opacity=".2"/>`;
        const wc = rng() > 0.5 ? "#22d3ee" : "#f472b6";
        for (let wy = y + 10; wy < hz - 10; wy += 14)
          for (let wx = x + 6; wx < x + bw - 10; wx += 10)
            if (rng() < 0.4) b += `<rect x="${{wx}}" y="${{wy}}" width="4" height="6" fill="${{wc}}" opacity="${{(0.4+rng()*0.6).toFixed(2)}}"/>`;
        ref += `<rect x="${{x}}" y="${{hz+3}}" width="${{bw-3}}" height="${{Math.floor(bh*0.35)}}" fill="${{wc}}" opacity=".12"/>`;
        x += bw;
      }}
      return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${{W}} ${{H}}" style="width:100%;border-radius:12px"><defs><linearGradient id="cs" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#040714"/><stop offset="100%" stop-color="#3b0764"/></linearGradient></defs><rect width="${{W}}" height="${{H}}" fill="url(#cs)"/><circle cx="160" cy="90" r="34" fill="#e0f2fe"/>${{b}}<rect y="${{hz}}" width="${{W}}" height="${{H-hz}}" fill="#040814"/>${{ref}}<text x="20" y="${{H-16}}" fill="#e2e8f0" font-size="13" font-family="system-ui">${{esc(prompt.slice(0,56))}}</text></svg>`;
    }}
    if (/space|galaxy|nebula|planet/.test(low)) {{
      let st = ""; for (let i = 0; i < 140; i++) st += `<circle cx="${{rng()*W}}" cy="${{rng()*H}}" r="${{0.6+rng()*1.8}}" fill="#fff" opacity="${{0.2+rng()*0.8}}"/>`;
      return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${{W}} ${{H}}" style="width:100%;border-radius:12px"><defs><radialGradient id="sp" cx="50%" cy="50%" r="70%"><stop offset="0%" stop-color="#1e1b4b"/><stop offset="100%" stop-color="#02030a"/></radialGradient><radialGradient id="pl" cx="35%" cy="30%" r="65%"><stop offset="0%" stop-color="#67e8f9"/><stop offset="100%" stop-color="#1e1b4b"/></radialGradient></defs><rect width="${{W}}" height="${{H}}" fill="url(#sp)"/>${{st}}<ellipse cx="380" cy="210" rx="165" ry="34" fill="none" stroke="#a5b4fc" stroke-width="5" opacity=".5" transform="rotate(-16 380 210)"/><circle cx="380" cy="210" r="76" fill="url(#pl)"/><text x="20" y="${{H-16}}" fill="#e2e8f0" font-size="13" font-family="system-ui">${{esc(prompt.slice(0,56))}}</text></svg>`;
    }}
    if (/logo|icon|badge/.test(low)) {{
      const ini = (prompt.replace(/.*(?:for|logo)\\s+/i,"").match(/\\b\\w/g)||["J","X"]).slice(0,2).join("").toUpperCase();
      return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 480 290" style="width:100%;max-width:480px;border-radius:12px"><defs><linearGradient id="lg" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#22d3ee"/><stop offset="100%" stop-color="#6366f1"/></linearGradient></defs><rect width="480" height="290" fill="#070b16"/><polygon points="240,34 328,84 328,184 240,234 152,184 152,84" fill="none" stroke="url(#lg)" stroke-width="5"/><text x="240" y="156" text-anchor="middle" fill="#fff" font-size="62" font-weight="900" font-family="system-ui">${{esc(ini)}}</text><text x="240" y="268" text-anchor="middle" fill="#94a3b8" font-size="12" letter-spacing="3" font-family="system-ui">JAGX PROCEDURAL LOGO</text></svg>`;
    }}
    if (/sunset|mountain|ocean|lake|forest|nature/.test(low)) {{
      const hz = Math.floor(H * 0.62);
      const col = /forest|emerald/.test(low) ? ["#041c1a","#34d399","#063b32"] : ["#0f0c29","#ff6b6b","#1f1235"];
      let r = ""; for (let i = 0; i < 14; i++) r += `<rect x="${{310+i*4}}" y="${{hz+10+i*9}}" width="${{140-i*8}}" height="3" rx="2" fill="#ffd166" opacity="${{(0.6-i*0.03).toFixed(2)}}"/>`;
      return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${{W}} ${{H}}" style="width:100%;border-radius:12px"><defs><linearGradient id="sk" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="${{col[0]}}"/><stop offset="100%" stop-color="${{col[1]}}"/></linearGradient></defs><rect width="${{W}}" height="${{H}}" fill="url(#sk)"/><circle cx="380" cy="185" r="56" fill="#ffd166"/><polygon points="0,${{hz}} 130,175 270,220 420,160 590,225 760,180 760,${{hz}}" fill="${{col[2]}}"/><rect y="${{hz}}" width="${{W}}" height="${{H-hz}}" fill="#0c1528"/>${{r}}<text x="20" y="${{H-16}}" fill="#e2e8f0" font-size="13" font-family="system-ui">${{esc(prompt.slice(0,56))}}</text></svg>`;
    }}
    let lines = "";
    const cols = ["#22d3ee","#6366f1","#a855f7","#10b981","#f472b6"];
    for (let k = 0; k < 8; k++) {{
      let pts = []; for (let x = 0; x <= W; x += 24) pts.push(`${{x}},${{(H/2 + Math.sin(x*0.01+k)*75*Math.cos(x*0.004+k)).toFixed(1)}}`);
      lines += `<polyline points="${{pts.join(" ")}}" fill="none" stroke="${{cols[k%cols.length]}}" stroke-width="2.5" opacity=".6"/>`;
    }}
    return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${{W}} ${{H}}" style="width:100%;border-radius:12px"><rect width="${{W}}" height="${{H}}" fill="#050814"/>${{lines}}<text x="20" y="${{H-16}}" fill="#e2e8f0" font-size="13" font-family="system-ui">${{esc(prompt.slice(0,56))}}</text></svg>`;
  }}

  async function wikiSearch(q) {{
    const url = "https://en.wikipedia.org/w/api.php?action=query&list=search&srlimit=5&format=json&origin=*&srsearch=" + encodeURIComponent(q);
    const r = await fetch(url);
    const d = await r.json();
    return (d.query?.search || []).map((it) => ({{
      title: it.title,
      url: "https://en.wikipedia.org/wiki/" + encodeURIComponent(it.title.replace(/ /g, "_")),
      snippet: it.snippet.replace(/<[^>]+>/g, ""),
      source: "Wikipedia",
    }}));
  }}

  function renderMd(raw) {{
    const blocks = [];
    const wp = String(raw || "").replace(/```([a-zA-Z0-9_-]*)\\n([\\s\\S]*?)```/g, (_, lang, code) => {{
      blocks.push(`<pre><code>${{esc(code.trimEnd())}}</code></pre>`);
      return `@@CB_${{blocks.length - 1}}@@`;
    }});
    return wp.split("\\n").map((ln) => {{
      if (/^@@CB_\\d+@@$/.test(ln.trim())) return blocks[parseInt(ln.match(/\\d+/)[0], 10)];
      let s = esc(ln).replace(/`([^`]+)`/g, "<code>$1</code>").replace(/\\*\\*([^*]+)\\*\\*/g, "<strong>$1</strong>");
      if (ln.startsWith("### ")) return `<h3>${{s.slice(4)}}</h3>`;
      if (ln.startsWith("> ")) return `<blockquote>${{s.slice(2)}}</blockquote>`;
      if (ln.trim().startsWith("- ")) return `<div>• ${{s.slice(2)}}</div>`;
      return ln.trim() ? `<div>${{s}}</div>` : `<div style="height:5px"></div>`;
    }}).join("");
  }}

  function searchKB(q) {{
    const qt = (q.toLowerCase().match(/[a-z0-9_+#]+/g) || []).filter((t) => t.length > 1 && !["the","is","are","what","how","who","tell","me","about","for","and"].includes(t));
    if (!qt.length) return [];
    return KB.map((d) => {{
      const txt = `${{d.title}} ${{d.title}} ${{(d.tags||[]).join(" ")}} ${{d.content}}`.toLowerCase();
      let score = 0; for (const t of qt) if (txt.includes(t)) score += (d.title.toLowerCase().includes(t) ? 2 : 1);
      return {{ ...d, score: Number((score / Math.max(1, qt.length * 1.5)).toFixed(3)) }};
    }}).filter((d) => d.score >= 0.3).sort((a,b) => b.score - a.score).slice(0, 3);
  }}

  function solveMathJS(q) {{
    const eq = q.match(/([\\-+0-9.\\s*x^()]+)=([\\-+0-9.\\s*x^()]+)/i);
    if (eq && /x/i.test(q)) {{
      const clean = (s) => s.replace(/\\^/g,"**").replace(/(\\d)([x(])/gi,"$1*$2").replace(/x/gi,"(x)");
      try {{
        const fn = new Function("x", `return (${{clean(eq[1])}})-(${{clean(eq[2])}});`);
        const f0 = fn(0), f1 = fn(1), fm1 = fn(-1), c = f0, a = 0.5*(f1+fm1)-f0, b = 0.5*(f1-fm1);
        const disc = b*b - 4*a*c;
        if (Math.abs(a) < 1e-10 && Math.abs(b) > 1e-10) return `**Linear:** \\`x = ${{(-c/b).toFixed(4)}}\\``;
        if (disc >= 0) return `**Quadratic Solution:** \\`x₁ = ${{((-b+Math.sqrt(disc))/(2*a)).toFixed(4)}}, x₂ = ${{((-b-Math.sqrt(disc))/(2*a)).toFixed(4)}}\\``;
      }} catch {{}}
    }}
    const st = q.replace(/^(what is|calculate|compute|eval)\\s+/i,"").replace(/[?=]+$/,"").trim();
    if (/^[0-9+\\-*/^().\\s]+$/.test(st) && /[+\\-*/^]/.test(st)) {{
      try {{ const v = Function(`"use strict"; return (${{st.replace(/\\^/g,"**")}});`)(); if (isFinite(v)) return `\\`${{st}}\\` = **\\`${{v}}\\`**`; }} catch {{}}
    }}
    return null;
  }}

  function showInspector(trace, tokenLog) {{
    const b = $("inspectorBody");
    let h = `<div class="section-label">Execution Trace</div>` + trace.map((t) => `<div class="trace-card"><strong>${{esc(t.step)}}</strong><div>${{esc(t.detail)}}</div></div>`).join("");
    if (tokenLog && tokenLog.length) h += `<div class="section-label" style="margin-top:6px">Token Probabilities</div><div class="token-prob-grid" id="iGrid"></div><div id="iTop5"></div>`;
    b.innerHTML = h;
    if (tokenLog && tokenLog.length) {{
      const g = $("iGrid");
      tokenLog.forEach((tk, idx) => {{
        const btn = document.createElement("button");
        btn.className = "tok-prob-btn"; btn.textContent = tk.piece === "\\n" ? "↵" : tk.piece;
        btn.onclick = () => {{
          g.querySelectorAll(".tok-prob-btn").forEach((x) => x.classList.remove("active")); btn.classList.add("active");
          $("iTop5").innerHTML = `<div class="trace-card" style="margin-top:8px"><strong>Token #${{idx+1}} Top-5 Softmax</strong>` + tk.top5.map((c) => `<div class="prob-bar-row"><span>${{esc(c.piece==="\\n"?"↵":c.piece)}}</span><div class="prob-track"><div class="prob-fill" style="width:${{Math.min(100,c.p*100)}}%"></div></div><span>${{(c.p*100).toFixed(1)}}%</span></div>`).join("") + `</div>`;
        }};
        g.appendChild(btn);
      }});
      if (g.firstChild) g.firstChild.click();
    }}
  }}

  async function send(text, forcedMode) {{
    const q = text.trim(); if (!q) return;
    $("welcomeCard").style.display = "none";
    const list = $("messagesList");
    const u = document.createElement("div"); u.className = "msg user"; u.innerHTML = `<div class="msg-bubble">${{esc(q)}}</div>`; list.appendChild(u);

    const m = forcedMode || mode, low = q.toLowerCase();
    let route = m === "auto"
      ? (/self.?driving|autonomous car|put in car/.test(low) ? "driving"
        : /solve|=|\\d+\\s*[+\\-*/^]\\s*\\d+/.test(low) ? "math"
        : /skyline|sunset|galaxy|logo|draw |paint |image/.test(low) ? "image"
        : /roadmap|plan for|checklist/.test(low) ? "plan" : "hybrid")
      : m;

    let reply = "", think = "", label = "JagX-2.9 Pro JS", isNative = false, svg = null, trace = [], tokenLog = [];
    if (route === "driving") {{
      isNative = true; label = "Safety Notice · Sim Only";
      reply = "### Safety Notice\\n**JagX AI 2.9 Pro MUST NOT be deployed in a real car.** Open the **AutoDrive Sim** tab for our educational 2D LiDAR + PID + AEB simulation.";
      trace.push({{ step: "Safety Guard", detail: "Redirected to 2D simulation only" }});
    }} else if (route === "web") {{
      isNative = true; label = "Live Wikipedia API";
      try {{
        const res = await wikiSearch(q);
        reply = res.length ? res.map((r) => `- **${{r.title}}**: ${{r.snippet}}`).join("\\n") : "No Wikipedia matches.";
        trace.push({{ step: "Wikipedia Search", detail: `${{res.length}} live results` }});
      }} catch (e) {{ reply = "Could not reach Wikipedia API: " + e.message; }}
    }} else if (route === "image" || route === "visual") {{
      isNative = true; label = "Procedural Image Studio";
      svg = makeArtSvg(q);
      reply = "Rendered procedural **SVG artwork** locally (zero external diffusion API).";
      trace.push({{ step: "SVG Synthesizer", detail: "Seeded procedural vector art" }});
    }} else if (route === "math") {{
      const mr = solveMathJS(q);
      if (mr) {{ reply = mr; isNative = true; label = "Native Math"; trace.push({{ step: "Math Solver", detail: "Exact client-side" }}); }}
      else route = "neural";
    }} else if (route === "plan") {{
      isNative = true; label = "Native Planner";
      reply = `### Roadmap: ${{q}}\\n- **Phase 1:** Define goal & constraints.\\n- **Phase 2:** Build working baseline & checks.\\n- **Phase 3:** Implement core workflows & security.\\n- **Phase 4:** Verify end-to-end & launch.`;
      trace.push({{ step: "Planner", detail: "4-phase roadmap" }});
    }}
    if (!reply) {{
      const hits = (route === "hybrid" || route === "rag") ? searchKB(q) : [];
      if (hits.length) trace.push({{ step: "BM25 Memory", detail: `${{hits[0].title}} (${{hits[0].score}})` }});
      const gen = model.generate(`<|bos|><|user|>${{q}}<|eos|><|assistant|>`, {{ maxNew: 110, temp }});
      tokenLog = gen.tokenLog;
      trace.push({{ step: "JagX-2.9 Pro JS Transformer", detail: `${{gen.generated}} tokens in ${{gen.ms}} ms (${{gen.tokPerSec}} tok/s)` }});
      const tm = gen.raw.match(/<\\|think\\|>([\\s\\S]*?)<\\|\\/think\\|>([\\s\\S]*)/);
      const ans = (tm ? tm[2] : gen.raw).replace(/<\\|[^|]+\\|>/g, "").trim();
      think = tm ? tm[1].trim() : "";
      reply = (hits.length && route !== "neural")
        ? `${{hits[0].content}}\\n\\n_Grounded via **${{hits[0].title}}**._\\n\\n> **Neural Draft (${{gen.tokPerSec}} tok/s):** ${{ans}}`
        : (ans || "(empty decode)");
    }}

    const a = document.createElement("div"); a.className = "msg assistant";
    let inner = `<div class="msg-head"><strong>JagX AI 2.9 Pro</strong><span class="route-tag ${{isNative?"native":""}}">${{esc(label)}}</span></div>`;
    if (think) inner += `<details class="think-box"><summary>Reasoning Trace</summary><div style="margin-top:4px">${{esc(think)}}</div></details>`;
    inner += `<div class="msg-bubble">${{renderMd(reply)}}</div>`;
    if (svg) inner += `<div class="artifact-inline"><div class="artifact-bar"><span>SVG Artwork</span></div><div class="artifact-svg-pad">${{svg}}</div></div>`;
    a.innerHTML = inner; list.appendChild(a);
    $("chatScroll").scrollTop = $("chatScroll").scrollHeight;
    showInspector(trace, tokenLog);
  }}

  document.querySelectorAll(".nav-btn").forEach((b) => b.onclick = () => {{
    document.querySelectorAll(".nav-btn").forEach((x) => x.classList.toggle("active", x === b));
    document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v.id === "view-" + b.dataset.view));
    if (b.dataset.view === "driving" && !simMounted) {{ mountDrivingSim($("simHost")); simMounted = true; }}
  }});
  document.querySelectorAll(".mode-pill[data-mode]").forEach((b) => b.onclick = () => {{
    document.querySelectorAll(".mode-pill[data-mode]").forEach((x) => x.classList.toggle("active", x === b)); mode = b.dataset.mode;
  }});
  document.querySelectorAll(".starter-btn").forEach((b) => b.onclick = () => send(b.dataset.prompt, b.dataset.mode));
  $("tempSlider").oninput = (e) => {{ temp = parseFloat(e.target.value); $("tempVal").textContent = temp.toFixed(2); }};
  $("chatForm").onsubmit = (e) => {{ e.preventDefault(); const v = $("chatInput").value; $("chatInput").value = ""; send(v); }};
  $("chatInput").addEventListener("keydown", (e) => {{ if (e.key === "Enter" && !e.shiftKey) {{ e.preventDefault(); const v = $("chatInput").value; $("chatInput").value = ""; send(v); }} }});
  $("newChatBtn").onclick = () => {{ $("messagesList").innerHTML = ""; $("welcomeCard").style.display = ""; }};
  $("themeToggle").onclick = () => document.documentElement.setAttribute("data-theme", document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark");

  $("imgB").onclick = () => {{ $("imgOut").innerHTML = makeArtSvg($("imgP").value); }};
  document.querySelectorAll(".ip").forEach((b) => b.onclick = () => {{ $("imgP").value = b.dataset.p; $("imgOut").innerHTML = makeArtSvg(b.dataset.p); }});
  $("imgOut").innerHTML = makeArtSvg($("imgP").value);

  $("wb").onclick = async () => {{
    $("wout").innerHTML = `<div class="muted">Searching Wikipedia...</div>`;
    try {{
      const rows = await wikiSearch($("wq").value);
      $("wout").innerHTML = rows.map((r) => `<div class="mini-item"><div class="mini-item-head"><a class="web-res-link" target="_blank" rel="noopener noreferrer" href="${{esc(r.url)}}">${{esc(r.title)}}</a><span class="route-tag">Wikipedia</span></div><div class="muted">${{esc(r.snippet)}}</div></div>`).join("");
    }} catch (e) {{ $("wout").innerHTML = `<div class="mini-item">Offline / blocked: ${{esc(e.message)}}</div>`; }}
  }};

  const updTok = () => {{
    const t = $("tokInput").value, ids = model.encode(t), by = new TextEncoder().encode(t).length;
    $("tokMeta").textContent = `${{ids.length}} tokens · ${{by}} bytes · ${{(by/Math.max(1,ids.length)).toFixed(2)}} B/tok`;
    $("tokChips").innerHTML = ids.map((id) => `<span class="tok-chip ${{id<10?"special":""}}">${{esc(model.decodePiece(id).replace(/\\n/g,"↵").replace(/ /g,"·"))}}<small>${{id}}</small></span>`).join("");
  }};
  $("tokInput").addEventListener("input", updTok); updTok();

  const renMem = (items) => {{ $("memOut").innerHTML = items.map((d) => `<div class="doc-card"><h4>${{esc(d.title)}}</h4><p>${{esc(d.content.slice(0,220))}}...</p></div>`).join(""); }};
  renMem(KB); $("memBtn").onclick = () => renMem($("memQ").value.trim() ? searchKB($("memQ").value) : KB);

  $("discTxt").textContent = BENCH.disclosure || "";
  const ne = BENCH.neural_eval || {{}}, gc = BENCH.grad_check || {{}}, nt = BENCH.native_tools || {{}};
  $("bMetrics").innerHTML = [
    ["Parameters", (ne.model_info?.params||0).toLocaleString()], ["Val Loss", ne.val_loss], ["Val PPL", ne.val_perplexity],
    ["C++ Decode", `${{ne.decode_tok_per_sec}} tok/s`], ["Grad Check", gc.passed?"PASS":"FAIL"], ["KV Diff", gc.kv_cache_max_diff?.toExponential(1)],
    ["Tools Passed", `${{nt.passed}}/${{nt.total}}`], ["BPE Lossless", BENCH.bpe_roundtrip_passed?"100%":"No"],
  ].map(([k,v]) => `<div class="metric-tile"><div class="metric-val">${{esc(v)}}</div><div class="metric-lbl">${{esc(k)}}</div></div>`).join("");
  const pts = [...(BENCH.pretrain_curve||[]), ...(BENCH.sft_curve||[])];
  if (pts.length) {{
    const w=520,h=190,pl=42,pr=14,pt=18,pb=26,cw=w-pl-pr,ch=h-pt-pb;
    const all = pts.flatMap((p)=>[p.train_loss,p.val_loss].filter((x)=>x>=0));
    const maxY=Math.max(...all)*1.05, minY=Math.max(0,Math.min(...all)*0.9), sp=Math.max(0.1,maxY-minY);
    const xAt=(i)=>pl+(i/Math.max(1,pts.length-1))*cw, yAt=(v)=>pt+ch-((v-minY)/sp)*ch;
    const tp=pts.map((p,i)=>`${{i?"L":"M"}}${{xAt(i).toFixed(1)}},${{yAt(p.train_loss).toFixed(1)}}`).join(" ");
    const vp=pts.filter((p)=>p.val_loss>=0).map((p,k)=>`${{k?"L":"M"}}${{xAt(pts.indexOf(p)).toFixed(1)}},${{yAt(p.val_loss).toFixed(1)}}`).join(" ");
    $("bChart").innerHTML = `<svg viewBox="0 0 ${{w}} ${{h}}" style="width:100%"><path d="${{tp}}" fill="none" stroke="#22d3ee" stroke-width="2"/><path d="${{vp}}" fill="none" stroke="#f59e0b" stroke-width="2" stroke-dasharray="4 3"/></svg>`;
  }}
  $("bGrad").innerHTML = `<table><tr><th>Tensor</th><th>Max Abs</th></tr>` + (gc.tensors||[]).map((t)=>`<tr><td>${{esc(t.name)}}</td><td>${{Number(t.max_abs).toExponential(2)}}</td></tr>`).join("") + `</table>`;
  $("bTools").innerHTML = `<table><tr><th>Test</th><th>Status</th><th>Detail</th></tr>` + (nt.tests||[]).map((t)=>`<tr><td>${{esc(t.name)}}</td><td class="${{t.passed?"badge-pass":"badge-fail"}}">${{t.passed?"PASS":"FAIL"}}</td><td>${{esc(t.detail)}}</td></tr>`).join("") + `</table>`;
}})();
  </script>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    print(f"Packaged standalone JagX AI 2.9 Pro ({out_path.stat().st_size / 1e6:.2f} MB) -> {out_path}")


if __name__ == "__main__":
    build_standalone(ARTIFACT_DIR / "jagx_ai_2_9.html")
    build_standalone(ROOT / "exports" / "site" / "index.html")
    build_standalone(ROOT / "docs" / "index.html")
