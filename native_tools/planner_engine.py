"""JagX AI 2.9 Pro - Native structured project planner and upgraded hybrid intent router."""
from __future__ import annotations

import re
from typing import Any, Dict


def make_plan(goal: str) -> Dict[str, Any]:
    clean = re.sub(
        r"^(?:create|make|build|write|give me)\s+(?:a\s+)?(?:plan|roadmap|checklist|strategy)\s+(?:for|to)\s+",
        "", goal.strip(), flags=re.I,
    ).strip(" .") or "your goal"
    phases = [
        {"phase": "1. Define & Scope", "window": "Day 1", "tasks": [f"Write measurable success criteria for: {clean}", "Identify target users, constraints, safety checks, and key risks", "Lock a focused MVP before adding extras"]},
        {"phase": "2. Architecture & Baseline", "window": "Days 2–3", "tasks": ["Design clean module boundaries, API contracts, and data schema", "Build an end-to-end working baseline", "Add automated unit & sanity checks early"]},
        {"phase": "3. Core Implementation", "window": "Days 4–7", "tasks": ["Implement primary user workflows cleanly", "Add input validation, SSRF/XSS/timeout guards, and clear errors", "Instrument latency, error, and accuracy metrics"]},
        {"phase": "4. Verify & Launch", "window": "Days 8–10", "tasks": ["Run automated + visual QA across desktop and mobile", "Polish typography, contrast, and README docs", "Ship v1, gather real feedback, and iterate"]},
    ]
    md = [f"### Structured Roadmap: {clean}", ""]
    for p in phases:
        md.append(f"**{p['phase']}** _({p['window']})_")
        for t in p["tasks"]:
            md.append(f"- [ ] {t}")
        md.append("")
    return {"kind": "plan", "goal": clean, "phases": phases, "markdown": "\n".join(md).strip()}


def route_intent(query: str, requested_mode: str = "auto") -> str:
    mode = (requested_mode or "auto").lower()
    if mode in ("neural", "math", "code", "visual", "image", "data", "plan", "rag", "reason", "web", "workflow", "driving"):
        return mode

    low = query.lower().strip()
    # Self-driving car inquiries -> safe simulation disclosure + AutoDrive tab cue
    if any(k in low for k in ("self driving", "self-driving", "autonomous car", "drive a car", "put in car", "autopilot")):
        return "driving"
    # Direct URL reading or explicit web search
    if re.search(r"https?://\S+", query) or any(k in low for k in ("search the web", "search online", "look up ", "google ", "latest news", "search internet", "connect to internet", "find online")):
        return "web"
    # Compound complex multi-step requests (hit >= 2 distinct action domains)
    hits = 0
    if any(k in low for k in ("code", "python", "script", "api", "sql", "function")): hits += 1
    if any(k in low for k in ("plan", "roadmap", "checklist", "strategy")): hits += 1
    if any(k in low for k in ("draw", "diagram", "flowchart", "image", "logo", "mockup")): hits += 1
    if any(k in low for k in ("search", "research", "online")): hits += 1
    if re.search(r"(\d+\s*%\s*of|\d+\s*[+\-*/^]\s*\d+|compound interest|solve\s)", low): hits += 1
    if hits >= 2 and len(query.split()) >= 8:
        return "workflow"
    # Fenced Python code -> sandbox
    if "```" in query:
        return "code"
    # Structured CSV/JSON payloads
    if re.search(r"\[\s*\{", query) or (len([ln for ln in query.splitlines() if "," in ln]) >= 2 and any(k in low for k in ("analyze", "csv", "chart", "data", "stats", "table", "plot"))):
        return "data"
    # Image / Drawing generation
    if any(k in low for k in ("generate image", "generate an image", "create image", "draw ", "paint ", "artwork", "sunset", "skyline", "fractal", "julia", "plasma", "galaxy", "nebula", "logo", "svg", "flowchart", "architecture diagram", "jagx diagram", "landing page", "hero card", "ui mockup")):
        return "image" if any(k in low for k in ("image", "paint", "artwork", "sunset", "skyline", "fractal", "julia", "plasma", "galaxy", "nebula", "logo", "draw a")) and "flowchart" not in low and "diagram" not in low and "landing" not in low else "visual"
    # Math expressions, equations, conversions, calculus, finance
    if re.search(r"(\d+\s*%\s*of\s*\d+|convert\s+-?\d|derivative\s+of|integrat(?:e|ion)|compound\s+interest|is\s+\d+\s+prime|factor(?:ize)?\s+\d+|solve\s+.*=|x\^2|\b(?:mean|median|std|variance)\b.*\d)", low):
        return "math"
    if re.fullmatch(r"[\s0-9a-zA-Z_+\-*/^().,×÷−π?=]+", query.strip()) and re.search(r"[+\-*/^×÷−]", query) and re.search(r"\d", query):
        return "math"
    # Code synthesis / templates
    if any(k in low for k in ("write a python", "python function", "python script", "binary search", "merge sort", "dijkstra", "bfs", "knapsack", "lru cache", "sql query", "todo app", "code for", "api handler", "bash script", "rust ", "c++ ", "react component", "javascript fetch", "unit test", "password hash", "sqlite crud", "linear regression", "pid controller")):
        return "code"
    # Planning / roadmaps
    if any(k in low for k in ("plan for", "roadmap for", "launch checklist", "project plan", "study plan", "strategy for")):
        return "plan"
    return "hybrid"
