"""JagX AI 2.9 Pro - Multi-Step Complex Workflow Orchestrator.

Detects compound requests (combining math + code + diagram + plan + web research)
and chains multiple native engines together sequentially, emitting transparent trace steps.
"""
from __future__ import annotations

import re
from typing import Any, Callable, Dict, List

from native_tools.code_engine import synthesize_or_run
from native_tools.math_engine import solve_math
from native_tools.planner_engine import make_plan
from native_tools.visual_engine import generate_visual
from native_tools.web_engine import web_search


def run_complex_workflow(
    query: str,
    emit_trace: Callable[[Dict[str, str]], None],
    emit_artifact: Callable[[Dict[str, Any]], None],
) -> Dict[str, Any]:
    low = query.lower()
    sections: List[str] = ["### Complex Multi-Step Workflow Report", ""]
    steps_run: List[str] = []
    sources: List[Dict[str, Any]] = []
    artifacts: List[Dict[str, Any]] = []

    # Step 1: Web research if requested or factual lookup needed
    if any(k in low for k in ("search", "web", "latest", "research", "internet", "online", "look up")):
        clean_q = re.sub(r"\b(and|also|then|draw|code|plan|calculate|write)\b.*", "", query, flags=re.I).strip() or query
        ws = web_search(clean_q[:90], max_results=3)
        emit_trace({"step": "Step · Web Research", "detail": f"{len(ws['results'])} live source(s)" if ws["ok"] else "Offline/unavailable"})
        steps_run.append("web")
        if ws["ok"]:
            sections.append("#### 1. Live Web Findings")
            for r in ws["results"]:
                sections.append(f"- **[{r['title']}]({r['url']})** _{r['source']}_: {r['snippet'][:220]}...")
                sources.append({"title": r["title"], "url": r["url"], "content": r["snippet"], "score": 1.0, "source": r["source"]})
            sections.append("")

    # Step 2: Math / Budget / Calculation
    if re.search(r"(\d+\s*[+\-*/^%]\s*\d+|solve|compound interest|convert\s+\d|mean|budget)", low):
        mr = solve_math(query)
        if mr:
            emit_trace({"step": "Step · Math Solver", "detail": f"{mr['kind']} = {mr['result']}"})
            steps_run.append("math")
            sections.append("#### Exact Math Result")
            sections.append(mr["summary"])
            for s in mr["steps"]:
                sections.append(f"- {s}")
            sections.append("")

    # Step 3: Code synthesis + sandbox verification
    if any(k in low for k in ("code", "python", "function", "script", "api", "sql", "pid", "algorithm", "build")):
        cr = synthesize_or_run(query)
        if cr:
            emit_trace({"step": "Step · Code Engine", "detail": f"{cr['title']} ({cr['language']})"})
            steps_run.append("code")
            sections.append(f"#### Code Deliverable: {cr['title']}")
            sections.append(f"```{cr['language']}\n{cr['code']}\n```")
            if cr.get("execution"):
                ex = cr["execution"]
                out = (ex["stdout"] or ex["stderr"] or "(no output)").strip()
                sections.append(f"**Sandbox Output ({ex['elapsed_ms']} ms):**\n```text\n{out}\n```")
            if cr.get("preview_html"):
                art = {"type": "html", "title": cr["title"], "content": cr["preview_html"]}
                artifacts.append(art); emit_artifact(art)
            sections.append("")

    # Step 4: Visual diagram or artwork
    if any(k in low for k in ("draw", "diagram", "flowchart", "image", "picture", "art", "logo", "skyline", "mockup", "landing")):
        vr = generate_visual(query)
        if vr:
            emit_trace({"step": "Step · Visual/Image Studio", "detail": f"Rendered {vr['kind']}"})
            steps_run.append("visual")
            sections.append("#### Visual Output")
            sections.append(vr["markdown"])
            if vr.get("svg"):
                art = {"type": "svg", "title": vr.get("title", "SVG Visual"), "content": vr["svg"]}
                artifacts.append(art); emit_artifact(art)
            elif vr.get("data_url"):
                art = {"type": "png", "title": vr.get("title", "PNG Artwork"), "content": vr["data_url"]}
                artifacts.append(art); emit_artifact(art)
            elif vr.get("preview_html"):
                art = {"type": "html", "title": "HTML Mockup", "content": vr["preview_html"]}
                artifacts.append(art); emit_artifact(art)
            sections.append("")

    # Step 5: Structured Roadmap / Plan
    if any(k in low for k in ("plan", "roadmap", "strategy", "checklist", "launch", "steps", "build")):
        pr = make_plan(query)
        emit_trace({"step": "Step · Planner", "detail": f"{len(pr['phases'])}-phase roadmap"})
        steps_run.append("plan")
        sections.append(pr["markdown"])

    return {
        "steps_run": steps_run,
        "sources": sources,
        "artifacts": artifacts,
        "markdown": "\n".join(sections).strip(),
    }
