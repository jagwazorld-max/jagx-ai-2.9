"""JagX AI 2.9 - Native parametric SVG & interactive HTML visual studio engine."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from native_tools.image_engine import synthesize_image


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def make_architecture_svg() -> str:
    return '''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 780 265" style="width:100%;max-width:780px;background:#090e1a;border-radius:14px;border:1px solid #1e293b;font-family:system-ui,sans-serif">
  <defs>
    <linearGradient id="g1" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#06b6d4"/><stop offset="100%" stop-color="#6366f1"/></linearGradient>
    <marker id="ar" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto"><path d="M0,0 L0,6 L6,3 z" fill="#38bdf8"/></marker>
  </defs>
  <text x="24" y="30" fill="#f8fafc" font-size="15" font-weight="700">JagX AI 2.9 Pro — Hybrid Independent Architecture</text>
  <g transform="translate(24,54)">
    <rect width="122" height="66" rx="10" fill="#0f172a" stroke="#38bdf8" stroke-width="1.5"/>
    <text x="61" y="28" text-anchor="middle" fill="#f8fafc" font-size="12" font-weight="700">Byte BPE</text>
    <text x="61" y="46" text-anchor="middle" fill="#94a3b8" font-size="10">1,024 lossless</text>
    <line x1="122" y1="33" x2="152" y2="33" stroke="#38bdf8" stroke-width="1.5" marker-end="url(#ar)"/>
    <rect width="144" height="66" x="156" rx="10" fill="#0f172a" stroke="#6366f1" stroke-width="1.5"/>
    <text x="228" y="24" text-anchor="middle" fill="#f8fafc" font-size="12" font-weight="700">6× Transformer</text>
    <text x="228" y="40" text-anchor="middle" fill="#a5b4fc" font-size="10">RoPE · RMSNorm</text>
    <text x="228" y="54" text-anchor="middle" fill="#94a3b8" font-size="10">SwiGLU · GQA</text>
    <line x1="300" y1="33" x2="330" y2="33" stroke="#38bdf8" stroke-width="1.5" marker-end="url(#ar)"/>
    <rect x="334" width="130" height="66" rx="10" fill="#0f172a" stroke="#22d3ee" stroke-width="1.5"/>
    <text x="399" y="28" text-anchor="middle" fill="#f8fafc" font-size="12" font-weight="700">KV Cache</text>
    <text x="399" y="46" text-anchor="middle" fill="#94a3b8" font-size="10">Tied LM Head</text>
    <line x1="464" y1="33" x2="494" y2="33" stroke="#38bdf8" stroke-width="1.5" marker-end="url(#ar)"/>
    <rect x="498" width="128" height="66" rx="10" fill="#0f172a" stroke="#10b981" stroke-width="1.5"/>
    <text x="562" y="28" text-anchor="middle" fill="#f8fafc" font-size="12" font-weight="700">Workflow</text>
    <text x="562" y="46" text-anchor="middle" fill="#6ee7b7" font-size="10">Multi-Step Trace</text>
    <rect x="646" width="84" height="172" rx="10" fill="url(#g1)"/>
    <text x="688" y="78" text-anchor="middle" fill="#062030" font-size="13" font-weight="800">JagX</text>
    <text x="688" y="96" text-anchor="middle" fill="#062030" font-size="12" font-weight="800">2.9 Pro</text>
    <text x="688" y="114" text-anchor="middle" fill="#062030" font-size="10" font-weight="700">Unified</text>
    <rect x="0" y="92" width="120" height="80" rx="10" fill="#111827" stroke="#f59e0b" stroke-width="1.2"/>
    <text x="60" y="122" text-anchor="middle" fill="#fde68a" font-size="11" font-weight="700">Math &amp; Code</text>
    <text x="60" y="140" text-anchor="middle" fill="#94a3b8" font-size="9.5">AST · Sandbox</text>
    <text x="60" y="155" text-anchor="middle" fill="#94a3b8" font-size="9.5">24+ Recipes</text>
    <rect x="130" y="92" width="120" height="80" rx="10" fill="#111827" stroke="#38bdf8" stroke-width="1.2"/>
    <text x="190" y="122" text-anchor="middle" fill="#7dd3fc" font-size="11" font-weight="700">Live Web</text>
    <text x="190" y="140" text-anchor="middle" fill="#94a3b8" font-size="9.5">SSRF-Guarded</text>
    <text x="190" y="155" text-anchor="middle" fill="#94a3b8" font-size="9.5">Wiki + DDG</text>
    <rect x="260" y="92" width="120" height="80" rx="10" fill="#111827" stroke="#a855f7" stroke-width="1.2"/>
    <text x="320" y="122" text-anchor="middle" fill="#d8b4fe" font-size="11" font-weight="700">Image Studio</text>
    <text x="320" y="140" text-anchor="middle" fill="#94a3b8" font-size="9.5">SVG Scenes</text>
    <text x="320" y="155" text-anchor="middle" fill="#94a3b8" font-size="9.5">Pure PNG Fractal</text>
    <rect x="390" y="92" width="112" height="80" rx="10" fill="#111827" stroke="#10b981" stroke-width="1.2"/>
    <text x="446" y="122" text-anchor="middle" fill="#6ee7b7" font-size="11" font-weight="700">BM25 RAG</text>
    <text x="446" y="140" text-anchor="middle" fill="#94a3b8" font-size="9.5">Local Memory</text>
    <text x="446" y="155" text-anchor="middle" fill="#94a3b8" font-size="9.5">+ SQLite</text>
    <rect x="512" y="92" width="114" height="80" rx="10" fill="#111827" stroke="#ef4444" stroke-width="1.2"/>
    <text x="569" y="122" text-anchor="middle" fill="#fca5a5" font-size="11" font-weight="700">AutoDrive Sim</text>
    <text x="569" y="140" text-anchor="middle" fill="#94a3b8" font-size="9.5">LiDAR · PID</text>
    <text x="569" y="155" text-anchor="middle" fill="#94a3b8" font-size="9.5">Sim Only!</text>
  </g>
</svg>'''


def make_flowchart_svg(title: str, steps: List[str]) -> str:
    steps = [s.strip()[:26] for s in steps if s.strip()][:6]
    if not steps:
        steps = ["Define Goal", "Design Core", "Build & Train", "Verify", "Launch"]
    box_w, gap = 118, 22
    w = max(560, 48 + len(steps) * box_w + (len(steps) - 1) * gap)
    h = 165
    nodes = []
    for i, st in enumerate(steps):
        x = 24 + i * (box_w + gap)
        stroke = "#22d3ee" if i % 2 == 0 else "#818cf8"
        nodes.append(
            f'<rect x="{x}" y="62" width="{box_w}" height="64" rx="10" fill="#0f172a" stroke="{stroke}" stroke-width="1.6"/>'
            f'<text x="{x + box_w/2}" y="86" text-anchor="middle" fill="#38bdf8" font-size="10" font-weight="700">STEP {i+1}</text>'
            f'<text x="{x + box_w/2}" y="106" text-anchor="middle" fill="#f8fafc" font-size="11">{_esc(st)}</text>'
        )
        if i + 1 < len(steps):
            nodes.append(f'<line x1="{x + box_w}" y1="94" x2="{x + box_w + gap - 4}" y2="94" stroke="#64748b" stroke-width="1.8" marker-end="url(#flArr)"/>')
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" style="width:100%;max-width:{w}px;background:#090e1a;border-radius:14px;border:1px solid #1e293b;font-family:system-ui,sans-serif">'
        f'<defs><marker id="flArr" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto"><path d="M0,0 L0,6 L6,3 z" fill="#94a3b8"/></marker></defs>'
        f'<text x="24" y="34" fill="#f8fafc" font-size="14" font-weight="700">{_esc(title)}</text>'
        + "".join(nodes) + "</svg>"
    )


def make_landing_card_html(title: str) -> str:
    st = _esc(title)
    return f'''<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><style>
body{{margin:0;min-height:100vh;display:grid;place-items:center;background:radial-gradient(circle at 20% 20%,#0e7490,#090e1a 55%,#1e1b4b);font-family:system-ui,sans-serif;color:#f8fafc}}
.hero{{max-width:560px;padding:42px;border-radius:22px;background:rgba(15,23,42,.74);border:1px solid rgba(148,163,184,.25);box-shadow:0 24px 80px rgba(0,0,0,.5)}}
.badge{{display:inline-block;padding:5px 12px;border-radius:99px;background:rgba(34,211,238,.15);color:#67e8f9;font-size:12px;font-weight:700}}
h1{{margin:16px 0 12px;font-size:36px;line-height:1.1;background:linear-gradient(90deg,#f8fafc,#67e8f9);-webkit-background-clip:text;-webkit-text-fill-color:transparent}}
p{{color:#cbd5e1;line-height:1.6;margin:0 0 24px}}
.cta{{padding:12px 24px;border-radius:12px;background:linear-gradient(90deg,#06b6d4,#6366f1);color:#fff;font-weight:700;border:0;cursor:pointer}}
</style></head>
<body><div class="hero"><span class="badge">LIVE PREVIEW · JAGX STUDIO</span><h1>{st}</h1>
<p>Generated natively by JagX AI 2.9 Pro with zero external AI or image APIs.</p>
<button class="cta" onclick="this.textContent='Launched!'">Get Started</button></div></body></html>'''


def generate_visual(query: str) -> Optional[Dict[str, Any]]:
    low = query.lower()
    if any(k in low for k in ("architecture diagram", "diagram of jagx", "jagx diagram", "model diagram")):
        return {"kind": "svg", "svg": make_architecture_svg(), "markdown": "Generated **JagX AI 2.9 Pro Hybrid Architecture** diagram natively in SVG."}
    if "flowchart" in low or "workflow diagram" in low:
        after = re.split(r"[:\-]", query, maxsplit=1)
        items = [s.strip() for s in re.split(r"->|→|,|;", after[1] if len(after) > 1 else "") if s.strip()]
        if len(items) < 2:
            items = ["Input Prompt", "Byte BPE", "Router / Core", "Verify", "Output"]
        return {"kind": "svg", "svg": make_flowchart_svg("JagX Flowchart", items), "markdown": f"Rendered **{len(items[:6])}-step SVG flowchart** natively."}
    if any(k in low for k in ("landing page", "hero card", "ui mockup", "webpage", "website mockup")):
        title = re.sub(r".*(?:for|called|named|titled)\s+", "", query, flags=re.I).strip(" .") or "JagX Product"
        html = make_landing_card_html(title[:48])
        return {"kind": "html", "preview_html": html, "code": html, "markdown": f"Built a live **HTML/CSS hero mockup** for **{title[:48]}**."}
    # Delegate scenes / artwork / logos / PNG fractals to image_engine
    img = synthesize_image(query)
    if img["kind"] == "png":
        return {"kind": "png", "data_url": img["data_url"], "title": img["title"], "markdown": f"Rendered **PNG fractal/plasma artwork** natively (`{img['width']}×{img['height']}`).\n\n_{img['disclosure']}_"}
    return {"kind": "svg", "svg": img["svg"], "title": img["title"], "markdown": f"Generated procedural **{img['scene']} SVG artwork** natively.\n\n_{img['disclosure']}_"}
