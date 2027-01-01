"""JagX AI 2.9 Pro - Honest automated benchmark and verification suite.
Tests:
1. Finite-difference gradient check & KV-cache equivalence (from engine)
2. BPE lossless round-trip encoding
3. Neural checkpoint validation perplexity (on held-out val.txt)
4. Native Pro tool suite (21 checks): math, algebra, calculus, units, stats,
   code sandbox, import guard, AST bug detection, Dijkstra, PID sim code,
   BM25 RAG recall, JSON/SVG charting, planning, SVG skyline art,
   pure-Python PNG fractal rasterizer, SSRF guard, live web search, and multi-step workflow.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine"))
sys.path.insert(0, str(ROOT))

from bpe import JagXBPE  # noqa: E402
from native_tools.code_engine import analyze_python, run_python_sandbox, synthesize_or_run  # noqa: E402
from native_tools.data_engine import analyze_data  # noqa: E402
from native_tools.image_engine import synthesize_image  # noqa: E402
from native_tools.knowledge_engine import HybridRetriever  # noqa: E402
from native_tools.math_engine import solve_math  # noqa: E402
from native_tools.planner_engine import make_plan  # noqa: E402
from native_tools.web_engine import fetch_url_text, web_search  # noqa: E402
from native_tools.workflow_engine import run_complex_workflow  # noqa: E402


def eval_neural_val(engine_bin: Path, model_path: Path, tok: JagXBPE, val_text_path: Path) -> Dict[str, Any]:
    val_text = val_text_path.read_text(encoding="utf-8")
    ids = tok.encode(val_text, allow_special=True)
    proc = subprocess.Popen(
        [str(engine_bin), "--serve", str(model_path)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    assert proc.stdin and proc.stdout
    ready = json.loads(proc.stdout.readline())
    proc.stdin.write(json.dumps({"cmd": "eval", "ids": ids[:4096]}) + "\n")
    proc.stdin.flush()
    ev = json.loads(proc.stdout.readline())
    prompt_ids = tok.encode("<|bos|><|user|>Who are you?<|eos|><|assistant|>", allow_special=True)
    proc.stdin.write(json.dumps({
        "cmd": "generate", "prompt_ids": prompt_ids,
        "stop_ids": [tok.special_to_id["<|eos|>"]], "max_new": 120, "temp": 0.0,
    }) + "\n")
    proc.stdin.flush()
    gen_ids: List[int] = []
    done_ev: Dict[str, Any] = {}
    while True:
        ln = proc.stdout.readline()
        if not ln:
            break
        obj = json.loads(ln)
        if obj["event"] == "token":
            gen_ids.append(int(obj["id"]))
        elif obj["event"] == "done":
            done_ev = obj
            break
    proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
    proc.stdin.flush()
    proc.wait(timeout=5)
    return {
        "model_info": ready,
        "val_loss": round(float(ev["loss"]), 4),
        "val_perplexity": round(float(ev["ppl"]), 2),
        "val_tokens_evaluated": int(ev["tokens"]),
        "random_baseline_loss": round(math.log(ready["vocab_size"]), 4),
        "sample_prompt": "Who are you?",
        "sample_neural_output": tok.decode(gen_ids),
        "decode_tok_per_sec": round(float(done_ev.get("tok_per_sec", 0.0)), 1),
    }


def run_benchmarks(model_path: Path | None = None) -> Dict[str, Any]:
    t0 = time.perf_counter()
    engine_bin = ROOT / "engine" / "jagx_engine"
    if model_path is None:
        sft_path = ROOT / "checkpoints" / "jagx-2.9.jagx"
        base_path = ROOT / "checkpoints" / "jagx-2.9-base.jagx"
        model_path = sft_path if sft_path.exists() else base_path

    tok = JagXBPE.load(ROOT / "checkpoints" / "vocab.json")
    grad_path = ROOT / "benchmarks" / "grad_check.json"
    grad_check = json.loads(grad_path.read_text()) if grad_path.exists() else {}

    rt_samples = [
        "JagX AI 2.9 Pro — built from scratch!",
        "Nigeria: E kaaro! Daalu! Nagode! How far?",
        "def f(x): return x**2 + 2*x + 1  # ∑π🚀",
    ]
    bpe_ok = all(tok.decode(tok.encode(s)) == s for s in rt_samples)

    tests: List[Dict[str, Any]] = []

    def check(suite: str, name: str, passed: bool, detail: str) -> None:
        tests.append({"suite": suite, "name": name, "passed": bool(passed), "detail": detail[:120]})

    # Math
    m1 = solve_math("2*(15 + 7)^2 - 10")
    check("math", "AST Arithmetic", bool(m1 and m1["result"] == "958"), str(m1["result"] if m1 else None))
    m2 = solve_math("solve x^2 - 5x + 6 = 0")
    check("math", "Quadratic Solver", bool(m2 and "3" in m2["result"] and "2" in m2["result"]), str(m2["result"] if m2 else None))
    m3 = solve_math("derivative of x^3 + 2x at x=3")
    check("math", "Numerical Derivative", bool(m3 and abs(float(m3["result"]) - 29.0) < 1e-3), str(m3["result"] if m3 else None))
    m4 = solve_math("integrate x^2 from 0 to 3")
    check("math", "Simpson Integral", bool(m4 and abs(float(m4["result"]) - 9.0) < 1e-3), str(m4["result"] if m4 else None))
    m5 = solve_math("convert 100 C to F")
    check("math", "Unit Conversion", bool(m5 and "212" in m5["result"]), str(m5["result"] if m5 else None))
    m6 = solve_math("is 97 prime")
    check("math", "Prime Factorization", bool(m6 and "Prime" in m6["result"]), str(m6["result"] if m6 else None))
    m7 = solve_math("mean and std of 10, 20, 30, 40")
    check("math", "Statistics", bool(m7 and "mean=25" in m7["result"]), str(m7["result"] if m7 else None))
    m8 = solve_math("15% of 240")
    check("math", "Percentage", bool(m8 and m8["result"] == "36"), str(m8["result"] if m8 else None))

    # Code & AST
    c1 = run_python_sandbox("print(sum(i*i for i in range(1, 6)))")
    check("code", "Python Sandbox Run", bool(c1["ok"] and c1["stdout"].strip() == "55"), c1["stdout"].strip() or c1["stderr"])
    c2 = run_python_sandbox("import subprocess\nprint(1)")
    check("code", "Sandbox Import Block", bool(not c2["ok"] and "blocked" in c2["stderr"]), c2["stderr"])
    c3 = analyze_python("def add(x, items=[]):\n    items.append(x)\n    return items\n")
    check("code", "AST Mutable Default Bug", any("mutable default" in i for i in c3["issues"]), "; ".join(c3["issues"]))
    c4 = synthesize_or_run("Write Python Dijkstra shortest path")
    check("code", "Dijkstra Run Verified", bool(c4 and c4["execution"] and c4["execution"]["ok"] and "Abuja" in c4["execution"]["stdout"]), c4["execution"]["stdout"].strip()[:80] if c4 and c4["execution"] else "none")
    c5 = synthesize_or_run("Python PID lane keeping controller")
    check("code", "PID Sim Code Verified", bool(c5 and c5["execution"] and c5["execution"]["ok"] and "offset=" in c5["execution"]["stdout"]), "ok" if c5 and c5["execution"] and c5["execution"]["ok"] else "fail")

    # Retrieval
    kb = json.loads((ROOT / "data" / "knowledge_base.json").read_text(encoding="utf-8"))
    ret = HybridRetriever()
    ret.index(kb)
    hits1 = ret.search("What is Grouped-Query Attention GQA?")
    check("rag", "BM25/TF-IDF Recall (GQA)", bool(hits1 and hits1[0]["id"] == "gqa-explained"), hits1[0]["id"] if hits1 else "none")
    hits2 = ret.search("capital city of Nigeria and WAT timezone")
    check("rag", "BM25/TF-IDF Recall (Nigeria)", bool(hits2 and hits2[0]["id"] in ("nigeria-west-africa", "world-capitals")), hits2[0]["id"] if hits2 else "none")

    # Data, Planning, Image, Web, Workflow
    d1 = analyze_data('[{"city":"Lagos","rev":120},{"city":"Abuja","rev":95},{"city":"Kano","rev":60}]')
    check("data", "JSON Table + SVG Chart", bool(d1 and d1["rows"] == 3 and "<svg" in d1["svg"]), d1["kind"] if d1 else "none")
    p1 = make_plan("launch JagX AI Pro")
    check("plan", "Structured Roadmap", bool(len(p1["phases"]) == 4), f"{len(p1['phases'])} phases")
    im1 = synthesize_image("Cyberpunk Lagos skyline at night")
    check("image", "Procedural SVG Skyline", bool(im1["kind"] == "svg" and "<svg" in im1["svg"]), im1.get("scene", ""))
    im2 = synthesize_image("Colorful Julia fractal art", style="png")
    check("image", "Pure-Python PNG Raster", bool(im2["kind"] == "png" and im2["data_url"].startswith("data:image/png;base64,")), f"{len(im2['data_url'])} chars")
    ssrf = fetch_url_text("http://127.0.0.1:8787/api/status")
    check("web", "SSRF Guard (127.0.0.1)", bool(not ssrf["ok"] and "SSRF" in ssrf.get("error", "")), ssrf.get("error", ""))
    ws = web_search("Nigeria", max_results=2)
    check("web", "Live Web Search (Open API)", bool(ws["ok"] and len(ws["results"]) >= 1), f"{len(ws['results'])} hits" if ws["ok"] else (ws.get("offline_notice") or "err"))
    wf = run_complex_workflow("Build a plan for a fintech API, write SQLite CRUD code, and draw a flowchart", lambda t: None, lambda a: None)
    check("workflow", "Multi-Step Orchestrator", bool(len(wf["steps_run"]) >= 3), ", ".join(wf["steps_run"]))

    neural = eval_neural_val(engine_bin, model_path, tok, ROOT / "data" / "val.txt")
    passed_count = sum(1 for t in tests if t["passed"])

    def read_jsonl(p: Path) -> List[Dict[str, Any]]:
        if not p.exists():
            return []
        rows = []
        for ln in p.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if ln.startswith("{"):
                try:
                    obj = json.loads(ln)
                    if obj.get("event") == "step":
                        rows.append(obj)
                except Exception:
                    pass
        return rows

    report = {
        "edition": "JagX AI 2.9 Pro",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "model_file": model_path.name,
        "bpe_roundtrip_passed": bpe_ok,
        "grad_check": grad_check,
        "neural_eval": neural,
        "native_tools": {
            "passed": passed_count,
            "total": len(tests),
            "pass_rate_pct": round(100.0 * passed_count / max(1, len(tests)), 1),
            "tests": tests,
        },
        "pretrain_curve": read_jsonl(ROOT / "benchmarks" / "pretrain_log.jsonl"),
        "sft_curve": read_jsonl(ROOT / "benchmarks" / "sft_log.jsonl"),
        "disclosure": (
            "JagX AI 2.9 Pro is a 4.20M-parameter from-scratch CPU Transformer combined with native deterministic "
            "engines (math, 24+ code recipes, AST bug checker, SSRF-guarded live web search, procedural SVG/PNG "
            "image synthesis, BM25 RAG, multi-step workflows) plus an educational 2D self-driving car simulator "
            "(SIMULATION ONLY — NOT certified or safe for real vehicles). It does NOT compete with frontier GPU "
            "clusters or diffusion models; every metric is measured directly on this machine."
        ),
    }
    (ROOT / "benchmarks" / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    r = run_benchmarks()
    print(json.dumps({
        "edition": r["edition"],
        "params": r["neural_eval"]["model_info"]["params"],
        "grad_passed": r["grad_check"].get("passed"),
        "bpe_ok": r["bpe_roundtrip_passed"],
        "val_loss": r["neural_eval"]["val_loss"],
        "val_ppl": r["neural_eval"]["val_perplexity"],
        "decode_tok_s": r["neural_eval"]["decode_tok_per_sec"],
        "tools_passed": f"{r['native_tools']['passed']}/{r['native_tools']['total']}",
        "failed": [t for t in r["native_tools"]["tests"] if not t["passed"]],
    }, indent=2))
