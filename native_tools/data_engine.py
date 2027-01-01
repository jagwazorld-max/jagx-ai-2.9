"""JagX AI 2.9 - Native Data Analysis Engine (CSV/JSON parser, summary stats, anomalies, SVG charts)."""
from __future__ import annotations

import csv
import io
import json
import math
import re
from typing import Any, Dict, List, Optional


def _svg_bar_chart(title: str, labels: List[str], values: List[float]) -> str:
    w, h = 640, 290
    pad_l, pad_r, pad_t, pad_b = 54, 24, 48, 54
    cw = w - pad_l - pad_r
    ch = h - pad_t - pad_b
    vmax = max(max(values), 1e-9)
    vmin = min(0.0, min(values))
    span = max(vmax - vmin, 1e-9)
    n = max(1, len(values))
    gap = 10
    bw = max(12.0, (cw - gap * (n - 1)) / n)
    bars = []
    for i, (lbl, val) in enumerate(zip(labels, values)):
        x = pad_l + i * (bw + gap)
        bh = ((val - vmin) / span) * ch
        y = pad_t + ch - bh
        short = str(lbl)[:10]
        bars.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{max(2.0, bh):.1f}" rx="6" fill="url(#jagxBar)"/>'
            f'<text x="{x + bw/2:.1f}" y="{y - 6:.1f}" text-anchor="middle" fill="#cbd5e1" font-size="11">{val:.3g}</text>'
            f'<text x="{x + bw/2:.1f}" y="{h - 26}" text-anchor="middle" fill="#94a3b8" font-size="11">{short}</text>'
        )
    grid = []
    for k in range(5):
        gy = pad_t + ch * (k / 4.0)
        gv = vmax - (span * k / 4.0)
        grid.append(
            f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{w - pad_r}" y2="{gy:.1f}" stroke="#1e293b" stroke-width="1"/>'
            f'<text x="{pad_l - 8}" y="{gy + 4:.1f}" text-anchor="end" fill="#64748b" font-size="10">{gv:.3g}</text>'
        )
    safe_title = title.replace("<", "&lt;").replace(">", "&gt;")
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" style="width:100%;max-width:{w}px;background:#0b1120;border-radius:14px;border:1px solid #1e293b;font-family:system-ui,sans-serif">'
        f'<defs><linearGradient id="jagxBar" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0%" stop-color="#22d3ee"/><stop offset="100%" stop-color="#6366f1"/></linearGradient></defs>'
        f'<text x="{pad_l}" y="28" fill="#f8fafc" font-size="14" font-weight="700">{safe_title}</text>'
        + "".join(grid) + "".join(bars) + "</svg>"
    )


def analyze_data(text: str) -> Optional[Dict[str, Any]]:
    raw = text.strip()
    # Try JSON array extraction
    jm = re.search(r"(\[[\s\S]*\])", raw)
    if jm:
        try:
            obj = json.loads(jm.group(1))
            if isinstance(obj, list) and obj:
                if all(isinstance(x, (int, float)) for x in obj):
                    vals = [float(x) for x in obj]
                    labels = [str(i + 1) for i in range(len(vals))]
                    mean = sum(vals) / len(vals)
                    std = math.sqrt(sum((v - mean) ** 2 for v in vals) / len(vals))
                    return {
                        "kind": "numeric_series",
                        "count": len(vals),
                        "stats": {"mean": round(mean, 4), "std": round(std, 4), "min": min(vals), "max": max(vals), "sum": round(sum(vals), 4)},
                        "svg": _svg_bar_chart("Series Analysis", labels[:18], vals[:18]),
                        "markdown": f"Analyzed **{len(vals)}** numbers — mean `{mean:.4g}`, std `{std:.4g}`, min `{min(vals)}`, max `{max(vals)}`, sum `{sum(vals):.4g}`.",
                    }
                if all(isinstance(x, dict) for x in obj):
                    keys = list(obj[0].keys())
                    num_cols = [k for k in keys if all(isinstance(r.get(k), (int, float)) for r in obj)]
                    label_col = next((k for k in keys if k not in num_cols), keys[0])
                    svg = None
                    summary_lines = [f"Parsed **{len(obj)}** JSON records with columns: `{', '.join(keys)}`."]
                    for nc in num_cols:
                        vals = [float(r[nc]) for r in obj]
                        mean = sum(vals) / len(vals)
                        std = math.sqrt(sum((v - mean) ** 2 for v in vals) / len(vals))
                        anomalies = [str(r.get(label_col, idx)) for idx, (r, v) in enumerate(zip(obj, vals)) if std > 0 and abs(v - mean) > 2.0 * std]
                        summary_lines.append(f"- **{nc}**: mean `{mean:.3g}`, min `{min(vals):.3g}`, max `{max(vals):.3g}`, sum `{sum(vals):.3g}`" + (f" (outliers: {', '.join(anomalies)})" if anomalies else ""))
                        if svg is None:
                            svg = _svg_bar_chart(f"{nc} by {label_col}", [str(r.get(label_col, i)) for i, r in enumerate(obj[:18])], vals[:18])
                    return {"kind": "json_table", "rows": len(obj), "columns": keys, "svg": svg, "markdown": "\n".join(summary_lines)}
        except Exception:
            pass

    # Try CSV block (>= 2 lines with commas)
    lines = [ln.strip() for ln in raw.splitlines() if "," in ln and not ln.lower().startswith(("analyze", "chart", "plot"))]
    if len(lines) >= 2:
        try:
            reader = list(csv.DictReader(io.StringIO("\n".join(lines))))
            if reader and len(reader[0]) >= 2:
                cols = list(reader[0].keys())
                num_cols = []
                for c in cols:
                    try:
                        [float(r[c]) for r in reader if r.get(c, "").strip() != ""]
                        num_cols.append(c)
                    except ValueError:
                        pass
                if num_cols:
                    label_col = next((c for c in cols if c not in num_cols), cols[0])
                    nc = num_cols[0]
                    vals = [float(r[nc]) for r in reader]
                    labels = [str(r.get(label_col, i)) for i, r in enumerate(reader)]
                    mean = sum(vals) / len(vals)
                    md = [f"Parsed **{len(reader)}** CSV rows across columns `{', '.join(cols)}`."]
                    for c in num_cols:
                        vs = [float(r[c]) for r in reader]
                        m = sum(vs) / len(vs)
                        md.append(f"- **{c}**: mean `{m:.3g}`, min `{min(vs):.3g}`, max `{max(vs):.3g}`, sum `{sum(vs):.3g}`")
                    return {
                        "kind": "csv_table",
                        "rows": len(reader),
                        "columns": cols,
                        "svg": _svg_bar_chart(f"{nc} by {label_col}", labels[:18], vals[:18]),
                        "markdown": "\n".join(md),
                    }
        except Exception:
            pass
    return None
