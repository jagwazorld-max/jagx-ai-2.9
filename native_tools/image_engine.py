"""JagX AI 2.9 - Procedural Native Image & Artwork Synthesis Engine (Pure Python SVG + PNG rasterizer!).

Generates crisp, high-resolution, original artwork completely locally with ZERO external image APIs:
- Scenic landscapes (mountains, sunset/sunrise, ocean reflections, moon, stars, clouds, trees)
- Cyberpunk / futuristic city skylines (e.g. Lagos night skyline, neon towers, reflections, moon)
- Cosmic space nebulae & galaxies (radial gradients, starfields, planets with rings, orbits)
- Mathematical fractal & abstract fluid art (deterministic seeded harmonic waves, Lissajous, Voronoi-style rings)
- Brand logos & sleek vector icons
- Real pure-Python PNG byte rasterizer (uses stdlib zlib + struct — zero Pillow needed!)
  so every image can be viewed inline OR downloaded directly as PNG or SVG!
"""
from __future__ import annotations

import base64
import hashlib
import math
import random
import re
import struct
import zlib
from typing import Any, Dict, List, Tuple


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def _seed(prompt: str) -> int:
    return int(hashlib.sha256(prompt.strip().lower().encode("utf-8")).hexdigest()[:12], 16)


def _palette_from_prompt(prompt: str) -> Dict[str, Any]:
    low = prompt.lower()
    if any(k in low for k in ("sunset", "gold", "warm", "fire", "autumn", "desert")):
        return {"sky1": "#0f0c29", "sky2": "#7b2cbf", "sky3": "#ff6b6b", "sun": "#ffd166", "acc": "#f59e0b", "fg1": "#1f1235", "fg2": "#12091f", "water": "#1e1640", "name": "sunset"}
    if any(k in low for k in ("forest", "green", "nature", "jungle", "emerald", "leaf")):
        return {"sky1": "#041c1a", "sky2": "#0d4f45", "sky3": "#34d399", "sun": "#fef08a", "acc": "#10b981", "fg1": "#063b32", "fg2": "#03221d", "water": "#064e3b", "name": "emerald"}
    if any(k in low for k in ("cyber", "neon", "tokyo", "lagos", "night", "future", "city", "skyline")):
        return {"sky1": "#050714", "sky2": "#141438", "sky3": "#3b0764", "sun": "#22d3ee", "acc": "#f472b6", "fg1": "#0b1026", "fg2": "#050814", "water": "#0a1628", "name": "cyber"}
    if any(k in low for k in ("ocean", "sea", "blue", "ice", "arctic", "snow", "mountain")):
        return {"sky1": "#020617", "sky2": "#0c4a6e", "sky3": "#38bdf8", "sun": "#e0f2fe", "acc": "#22d3ee", "fg1": "#0f2942", "fg2": "#071726", "water": "#082f49", "name": "ocean"}
    if any(k in low for k in ("space", "galaxy", "nebula", "planet", "star", "cosmos", "moon")):
        return {"sky1": "#02030a", "sky2": "#111033", "sky3": "#311056", "sun": "#c4b5fd", "acc": "#22d3ee", "fg1": "#0f172a", "fg2": "#020617", "water": "#090b1f", "name": "cosmos"}
    return {"sky1": "#070b18", "sky2": "#172554", "sky3": "#0e7490", "sun": "#67e8f9", "acc": "#818cf8", "fg1": "#0f172a", "fg2": "#070b14", "water": "#082032", "name": "aurora"}


def _scene_landscape(prompt: str, pal: Dict[str, Any], rng: random.Random, W: int = 800, H: int = 480) -> str:
    horizon = int(H * 0.63)
    sun_x = rng.randint(int(W * 0.28), int(W * 0.72))
    sun_y = rng.randint(int(H * 0.24), int(H * 0.48))
    sun_r = rng.randint(46, 72)

    stars = "".join(
        f'<circle cx="{rng.randint(0, W)}" cy="{rng.randint(0, horizon - 30)}" r="{rng.uniform(0.6, 2.0):.2f}" fill="#fff" opacity="{rng.uniform(0.25, 0.95):.2f}"/>'
        for _ in range(95)
    )
    # Layered mountain ridges
    def ridge(base_y: int, amp: int, step: int, color: str, rough: float = 1.0) -> str:
        pts = [f"0,{horizon}"]
        y = base_y
        for x in range(0, W + step, step):
            y = max(int(H * 0.28), min(horizon - 6, base_y - int(abs(math.sin(x * 0.008 * rough + rng.random() * 0.4)) * amp) - rng.randint(-12, 22)))
            pts.append(f"{x},{y}")
        pts.append(f"{W},{horizon}")
        return f'<polygon points="{" ".join(pts)}" fill="{color}"/>'

    m1 = ridge(horizon - 18, 120, 48, pal["fg1"], 0.9)
    m2 = ridge(horizon - 4, 80, 38, pal["fg2"], 1.35)
    # Water reflection ripples
    ripples = "".join(
        f'<rect x="{sun_x - max(8, int(sun_r * (1.2 - i * 0.04))) + rng.randint(-8, 8)}" y="{horizon + 8 + i * 9}" '
        f'width="{max(16, int(sun_r * 2.2 * (1.0 - i * 0.035)))}" height="3" rx="1.5" fill="{pal["sun"]}" opacity="{max(0.08, 0.65 - i * 0.03):.2f}"/>'
        for i in range(17)
    )
    # Soft clouds
    clouds = "".join(
        f'<ellipse cx="{rng.randint(40, W - 40)}" cy="{rng.randint(50, horizon - 110)}" rx="{rng.randint(50, 115)}" ry="{rng.randint(10, 22)}" fill="{pal["sun"]}" opacity="0.10"/>'
        for _ in range(7)
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">'
        f'<defs>'
        f'<linearGradient id="sky" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0%" stop-color="{pal["sky1"]}"/><stop offset="55%" stop-color="{pal["sky2"]}"/><stop offset="100%" stop-color="{pal["sky3"]}"/></linearGradient>'
        f'<radialGradient id="halo" cx="50%" cy="50%" r="50%">'
        f'<stop offset="0%" stop-color="{pal["sun"]}" stop-opacity="0.7"/><stop offset="100%" stop-color="{pal["sun"]}" stop-opacity="0"/></radialGradient>'
        f'<linearGradient id="water" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0%" stop-color="{pal["sky3"]}" stop-opacity="0.45"/><stop offset="100%" stop-color="{pal["water"]}"/></linearGradient>'
        f'</defs>'
        f'<rect width="{W}" height="{H}" fill="url(#sky)"/>'
        f'{stars}{clouds}'
        f'<circle cx="{sun_x}" cy="{sun_y}" r="{sun_r * 2.5}" fill="url(#halo)"/>'
        f'<circle cx="{sun_x}" cy="{sun_y}" r="{sun_r}" fill="{pal["sun"]}"/>'
        f'{m1}{m2}'
        f'<rect x="0" y="{horizon}" width="{W}" height="{H - horizon}" fill="url(#water)"/>'
        f'{ripples}'
        f'<text x="24" y="{H - 18}" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="13" opacity="0.75">{_esc(prompt[:62])}</text>'
        f'<text x="{W - 24}" y="{H - 18}" text-anchor="end" fill="#94a3b8" font-family="ui-monospace,monospace" font-size="10">JagX Procedural Canvas</text>'
        f'</svg>'
    )


def _scene_city(prompt: str, pal: Dict[str, Any], rng: random.Random, W: int = 800, H: int = 480) -> str:
    horizon = int(H * 0.72)
    stars = "".join(
        f'<circle cx="{rng.randint(0, W)}" cy="{rng.randint(0, horizon - 120)}" r="{rng.uniform(0.6, 1.8):.2f}" fill="#fff" opacity="{rng.uniform(0.25, 0.9):.2f}"/>'
        for _ in range(70)
    )
    buildings = []
    reflections = []
    x = 0
    while x < W:
        bw = rng.randint(28, 68)
        bh = rng.randint(90, 275)
        y = horizon - bh
        col = rng.choice(["#0b1124", "#0f172a", "#111827", "#090f1f"])
        buildings.append(f'<rect x="{x}" y="{y}" width="{bw - 3}" height="{bh}" fill="{col}" stroke="{pal["sun"]}" stroke-opacity="0.18" stroke-width="1"/>')
        # Lit windows grid
        win_col = rng.choice([pal["sun"], pal["acc"], "#fde68a", "#67e8f9"])
        for wy in range(y + 12, horizon - 10, 14):
            for wx in range(x + 6, x + bw - 12, 10):
                if rng.random() < 0.42:
                    buildings.append(f'<rect x="{wx}" y="{wy}" width="5" height="7" fill="{win_col}" opacity="{rng.uniform(0.35, 0.95):.2f}"/>')
        if rng.random() < 0.35:
            buildings.append(f'<line x1="{x + bw/2:.0f}" y1="{y}" x2="{x + bw/2:.0f}" y2="{y - rng.randint(18, 42)}" stroke="{pal["acc"]}" stroke-width="1.5"/>')
            buildings.append(f'<circle cx="{x + bw/2:.0f}" cy="{y - 26}" r="2.2" fill="{pal["acc"]}"/>')
        reflections.append(f'<rect x="{x}" y="{horizon + 3}" width="{bw - 3}" height="{int(bh * 0.42)}" fill="{win_col}" opacity="0.10"/>')
        x += bw
    moon_x, moon_y = rng.randint(110, W - 110), rng.randint(65, 130)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">'
        f'<defs><linearGradient id="csky" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0%" stop-color="{pal["sky1"]}"/><stop offset="65%" stop-color="{pal["sky2"]}"/><stop offset="100%" stop-color="{pal["sky3"]}"/></linearGradient>'
        f'<radialGradient id="mglow" cx="50%" cy="50%" r="50%"><stop offset="0%" stop-color="{pal["sun"]}" stop-opacity="0.5"/><stop offset="100%" stop-color="{pal["sun"]}" stop-opacity="0"/></radialGradient>'
        f'</defs>'
        f'<rect width="{W}" height="{H}" fill="url(#csky)"/>'
        f'{stars}'
        f'<circle cx="{moon_x}" cy="{moon_y}" r="90" fill="url(#mglow)"/>'
        f'<circle cx="{moon_x}" cy="{moon_y}" r="36" fill="#e0f2fe"/>'
        f'{"".join(buildings)}'
        f'<rect x="0" y="{horizon}" width="{W}" height="{H - horizon}" fill="#040814"/>'
        f'{"".join(reflections)}'
        f'<line x1="0" y1="{horizon}" x2="{W}" y2="{horizon}" stroke="{pal["sun"]}" stroke-opacity="0.5" stroke-width="1.5"/>'
        f'<text x="24" y="{H - 18}" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="13" opacity="0.8">{_esc(prompt[:62])}</text>'
        f'<text x="{W - 24}" y="{H - 18}" text-anchor="end" fill="#64748b" font-family="ui-monospace,monospace" font-size="10">JagX Procedural City</text>'
        f'</svg>'
    )


def _scene_cosmos(prompt: str, pal: Dict[str, Any], rng: random.Random, W: int = 800, H: int = 480) -> str:
    stars = "".join(
        f'<circle cx="{rng.randint(0, W)}" cy="{rng.randint(0, H)}" r="{rng.uniform(0.5, 2.3):.2f}" fill="#fff" opacity="{rng.uniform(0.2, 0.98):.2f}"/>'
        for _ in range(180)
    )
    nebulas = "".join(
        f'<ellipse cx="{rng.randint(80, W - 80)}" cy="{rng.randint(60, H - 60)}" rx="{rng.randint(120, 260)}" ry="{rng.randint(55, 130)}" '
        f'fill="{rng.choice([pal["sun"], pal["acc"], "#a855f7", "#38bdf8"])}" opacity="0.14" transform="rotate({rng.randint(-35, 35)} {W/2:.0f} {H/2:.0f})"/>'
        for _ in range(6)
    )
    px, py, pr = W // 2 + rng.randint(-90, 90), H // 2 + rng.randint(-30, 30), rng.randint(64, 92)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">'
        f'<defs>'
        f'<radialGradient id="bg" cx="50%" cy="50%" r="75%"><stop offset="0%" stop-color="{pal["sky2"]}"/><stop offset="100%" stop-color="#020309"/></radialGradient>'
        f'<radialGradient id="planet" cx="35%" cy="32%" r="65%"><stop offset="0%" stop-color="{pal["sun"]}"/><stop offset="55%" stop-color="#4f46e5"/><stop offset="100%" stop-color="#0f0728"/></radialGradient>'
        f'</defs>'
        f'<rect width="{W}" height="{H}" fill="url(#bg)"/>{nebulas}{stars}'
        f'<ellipse cx="{px}" cy="{py}" rx="{int(pr * 2.15)}" ry="{int(pr * 0.45)}" fill="none" stroke="{pal["sun"]}" stroke-width="6" stroke-opacity="0.45" transform="rotate(-18 {px} {py})"/>'
        f'<circle cx="{px}" cy="{py}" r="{pr}" fill="url(#planet)"/>'
        f'<ellipse cx="{px}" cy="{py}" rx="{int(pr * 2.15)}" ry="{int(pr * 0.45)}" fill="none" stroke="{pal["acc"]}" stroke-width="2" stroke-dasharray="14 8" stroke-opacity="0.7" transform="rotate(-18 {px} {py})"/>'
        f'<text x="24" y="{H - 18}" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="13" opacity="0.8">{_esc(prompt[:62])}</text>'
        f'<text x="{W - 24}" y="{H - 18}" text-anchor="end" fill="#64748b" font-family="ui-monospace,monospace" font-size="10">JagX Procedural Cosmos</text>'
        f'</svg>'
    )


def _scene_abstract(prompt: str, pal: Dict[str, Any], rng: random.Random, W: int = 800, H: int = 480) -> str:
    # Parametric harmonic ribbon curves + luminous orbs
    ribbons = []
    colors = [pal["sun"], pal["acc"], "#38bdf8", "#a855f7", "#34d399", "#f472b6"]
    for idx in range(10):
        col = colors[idx % len(colors)]
        pts = []
        freq = 0.008 + idx * 0.0018
        phase = rng.uniform(0, math.tau)
        amp = 45 + idx * 14
        cy = H * 0.5 + (idx - 5) * 14
        for x in range(0, W + 20, 20):
            y = cy + math.sin(x * freq + phase) * amp * math.cos(x * 0.003 + idx)
            pts.append(f"{x},{y:.1f}")
        ribbons.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{col}" stroke-width="{rng.uniform(1.6, 4.2):.1f}" stroke-opacity="0.48"/>')
    orbs = "".join(
        f'<circle cx="{rng.randint(60, W - 60)}" cy="{rng.randint(60, H - 60)}" r="{rng.randint(18, 80)}" fill="{rng.choice(colors)}" fill-opacity="0.16" stroke="{rng.choice(colors)}" stroke-opacity="0.4"/>'
        for _ in range(14)
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">'
        f'<rect width="{W}" height="{H}" fill="#050814"/>'
        f'{orbs}{"".join(ribbons)}'
        f'<text x="24" y="{H - 18}" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="13" opacity="0.82">{_esc(prompt[:62])}</text>'
        f'<text x="{W - 24}" y="{H - 18}" text-anchor="end" fill="#64748b" font-family="ui-monospace,monospace" font-size="10">JagX Procedural Abstract</text>'
        f'</svg>'
    )


def _scene_logo(prompt: str, pal: Dict[str, Any], W: int = 480, H: int = 320) -> str:
    label = re.sub(r".*(?:logo|icon|badge|emblem)\s+(?:for|called|named)?\s*", "", prompt, flags=re.I).strip(" .") or "JAGX"
    initials = "".join(w[0].upper() for w in re.findall(r"[A-Za-z0-9]+", label)[:2]) or "JX"
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">'
        f'<defs><linearGradient id="lg" x1="0" y1="0" x2="1" y2="1">'
        f'<stop offset="0%" stop-color="{pal["sun"]}"/><stop offset="100%" stop-color="{pal["acc"]}"/></linearGradient></defs>'
        f'<rect width="{W}" height="{H}" fill="#070b16"/>'
        f'<polygon points="240,44 334,98 334,206 240,260 146,206 146,98" fill="none" stroke="url(#lg)" stroke-width="5"/>'
        f'<polygon points="240,68 312,110 312,194 240,236 168,194 168,110" fill="url(#lg)" fill-opacity="0.16"/>'
        f'<text x="240" y="170" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="68" font-weight="900" letter-spacing="-2">{_esc(initials)}</text>'
        f'<text x="240" y="295" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="14" font-weight="700" letter-spacing="3">{_esc(label[:26].upper())}</text>'
        f'</svg>'
    )


def render_fractal_png_b64(prompt: str, width: int = 320, height: int = 200) -> str:
    """Pure-Python stdlib PNG generator rendering a Julia fractal / plasma artwork from prompt seed."""
    sd = _seed(prompt)
    rng = random.Random(sd)
    low = prompt.lower()
    # Select artistic Julia constant based on seed
    presets = [(-0.70176, -0.3842), (-0.8, 0.156), (0.285, 0.01), (-0.4, 0.6), (-0.7269, 0.1889)]
    cr, ci = presets[sd % len(presets)]
    hue_shift = rng.uniform(0, 6.28)
    is_plasma = any(k in low for k in ("plasma", "wave", "sunset", "ocean", "aurora"))

    raw = bytearray()
    for y in range(height):
        raw.append(0)  # PNG filter type None
        ny = (y / height - 0.5) * 2.4
        for x in range(width):
            nx = (x / width - 0.5) * 3.6
            if is_plasma:
                v = (
                    math.sin(nx * 2.2 + hue_shift)
                    + math.sin(ny * 2.6 - hue_shift * 0.5)
                    + math.sin((nx + ny) * 1.8)
                    + math.sin(math.hypot(nx, ny) * 3.0)
                ) * 0.25 + 0.5
                t = max(0.0, min(1.0, v))
            else:
                zr, zi = nx, ny
                it = 0
                max_it = 36
                while zr * zr + zi * zi <= 4.0 and it < max_it:
                    zr, zi = zr * zr - zi * zi + cr, 2.0 * zr * zi + ci
                    it += 1
                t = it / max_it
            r = int(255 * (0.5 + 0.5 * math.cos(6.283 * (t * 0.9 + 0.0 + hue_shift * 0.1))))
            g = int(255 * (0.5 + 0.5 * math.cos(6.283 * (t * 0.9 + 0.33 + hue_shift * 0.1))))
            b = int(255 * (0.5 + 0.5 * math.cos(6.283 * (t * 0.9 + 0.67 + hue_shift * 0.1))))
            raw.extend((r, g, b))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(bytes(raw), level=6))
    png += chunk(b"IEND", b"")
    return base64.b64encode(png).decode("ascii")


def synthesize_image(prompt: str, style: str = "auto") -> Dict[str, Any]:
    """Synthesizes an original SVG scene or raster PNG fractal/plasma image locally."""
    pal = _palette_from_prompt(prompt)
    rng = random.Random(_seed(prompt))
    low = (style + " " + prompt).lower()

    if style == "png" or any(k in low for k in ("fractal", "julia", "plasma", "raster", "png")):
        b64 = render_fractal_png_b64(prompt)
        return {
            "kind": "png",
            "title": prompt[:48] or "JagX Fractal Render",
            "data_url": f"data:image/png;base64,{b64}",
            "width": 320,
            "height": 200,
            "disclosure": "Generated locally by JagX Procedural PNG Rasterizer (pure math/zlib — zero external diffusion API).",
        }
    if any(k in low for k in ("logo", "icon", "badge", "emblem")):
        svg = _scene_logo(prompt, pal)
        kind = "logo"
    elif any(k in low for k in ("city", "skyline", "lagos", "tokyo", "cyber", "street", "night", "building")):
        svg = _scene_city(prompt, pal, rng)
        kind = "cityscape"
    elif any(k in low for k in ("space", "galaxy", "nebula", "planet", "cosmos", "star", "orbit")):
        svg = _scene_cosmos(prompt, pal, rng)
        kind = "cosmos"
    elif any(k in low for k in ("sunset", "mountain", "landscape", "ocean", "forest", "lake", "beach", "nature", "sunrise")):
        svg = _scene_landscape(prompt, pal, rng)
        kind = "landscape"
    else:
        svg = _scene_abstract(prompt, pal, rng)
        kind = "abstract"

    return {
        "kind": "svg",
        "scene": kind,
        "title": prompt[:48] or f"JagX {kind.title()} Artwork",
        "svg": svg,
        "disclosure": "Generated locally by JagX Procedural Artwork Engine (deterministic seeded vector/math synthesis — not a diffusion model).",
    }
