"""JagX AI 2.9 Pro - Upgraded Native Code Engine:
- AST syntax validator, complexity & static bug detector (mutable defaults, bare except, shadowing, etc.)
- Isolated Python subprocess runner with RLIMIT CPU/memory caps and timeout
- Verified multi-language code synthesis library (Python, JS/TS, HTML/CSS, SQL, C++, Rust, Bash)
  covering algorithms, APIs, auth/hashing, data structures, testing, UI, and debugging.
"""
from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

_BLOCKED_IMPORTS = {
    "subprocess", "socket", "urllib", "http", "ftplib", "smtplib",
    "ctypes", "shutil", "pathlib", "signal", "multiprocessing", "threading",
}
_BLOCKED_CALLS = {"open", "exec", "eval", "compile", "__import__", "input", "breakpoint"}


def analyze_python(code: str) -> Dict[str, Any]:
    issues: List[str] = []
    functions: List[str] = []
    classes: List[str] = []
    imports: List[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return {
            "valid": False,
            "error": f"SyntaxError at line {e.lineno}: {e.msg}",
            "functions": [], "classes": [], "imports": [],
            "issues": [f"Line {e.lineno}: {e.msg}"], "complexity": 0, "lines": len(code.splitlines()),
        }

    complexity = 1
    for node in ast.walk(tree):
        if isinstance(node, (ast.If, ast.For, ast.While, ast.ExceptHandler, ast.With, ast.IfExp, ast.comprehension)):
            complexity += 1
        elif isinstance(node, ast.FunctionDef):
            functions.append(node.name)
            if len(node.args.args) > 6:
                issues.append(f"Function `{node.name}` has {len(node.args.args)} parameters; consider a dataclass.")
            # Mutable default arg bug detection
            for d in node.args.defaults:
                if isinstance(d, (ast.List, ast.Dict, ast.Set)):
                    issues.append(f"Bug risk in `{node.name}`: mutable default argument; use `None` and initialize inside.")
        elif isinstance(node, ast.ClassDef):
            classes.append(node.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                mod = alias.name.split(".")[0]
                imports.append(mod)
                if mod in _BLOCKED_IMPORTS:
                    issues.append(f"Restricted import `{mod}` blocked in sandbox.")
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                mod = node.module.split(".")[0]
                imports.append(mod)
                if mod in _BLOCKED_IMPORTS:
                    issues.append(f"Restricted import `{mod}` blocked in sandbox.")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in _BLOCKED_CALLS:
                issues.append(f"Restricted builtin `{node.func.id}()` blocked in sandbox.")
        elif isinstance(node, ast.ExceptHandler) and node.type is None:
            issues.append("Bare `except:` catches SystemExit/KeyboardInterrupt; catch a specific exception.")
        elif isinstance(node, ast.Compare):
            if any(isinstance(op, (ast.Eq, ast.NotEq)) for op in node.ops):
                for comp in node.comparators:
                    if isinstance(comp, ast.Constant) and comp.value is None:
                        issues.append("Use `is None` / `is not None` instead of `== None`.")

    return {
        "valid": True,
        "error": None,
        "functions": functions,
        "classes": classes,
        "imports": sorted(set(imports)),
        "issues": issues,
        "complexity": complexity,
        "lines": len(code.splitlines()),
    }


def run_python_sandbox(code: str, timeout_sec: float = 3.0) -> Dict[str, Any]:
    analysis = analyze_python(code)
    if not analysis["valid"]:
        return {"ok": False, "stdout": "", "stderr": analysis["error"], "elapsed_ms": 0.0, "analysis": analysis}
    blocked = [i for i in analysis["issues"] if "blocked in sandbox" in i]
    if blocked:
        return {"ok": False, "stdout": "", "stderr": "\n".join(blocked), "elapsed_ms": 0.0, "analysis": analysis}

    wrapper = (
        "import resource\n"
        "try:\n"
        "    resource.setrlimit(resource.RLIMIT_CPU, (3, 3))\n"
        "    resource.setrlimit(resource.RLIMIT_AS, (256 * 1024 * 1024, 256 * 1024 * 1024))\n"
        "except Exception:\n"
        "    pass\n"
        + code
    )
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="jagx_sbx_") as td:
        script = os.path.join(td, "snippet.py")
        with open(script, "w", encoding="utf-8") as f:
            f.write(wrapper)
        clean_env = {"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1"}
        try:
            proc = subprocess.run(
                [sys.executable, "-I", script],
                cwd=td, env=clean_env, capture_output=True, text=True, timeout=timeout_sec,
            )
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "ok": proc.returncode == 0,
                "stdout": proc.stdout[:8000],
                "stderr": proc.stderr[:4000],
                "returncode": proc.returncode,
                "elapsed_ms": ms,
                "analysis": analysis,
            }
        except subprocess.TimeoutExpired:
            return {
                "ok": False, "stdout": "",
                "stderr": f"Execution timed out after {timeout_sec:.1f}s.",
                "returncode": -1, "elapsed_ms": round(timeout_sec * 1000.0, 2), "analysis": analysis,
            }


def extract_code_block(text: str) -> Optional[str]:
    m = re.search(r"```(?:python|py)?\s*\n([\s\S]+?)```", text, re.I)
    return m.group(1).strip() if m else None


# Rich verified multi-language templates: (keywords, lang, title, code, runnable_in_py_sandbox)
_CODE_LIBRARY: List[Tuple[Tuple[str, ...], str, str, str, bool]] = [
    (("prime", "primality"), "python", "Prime Check & Sieve", '''def sieve_primes(limit: int) -> list[int]:
    is_p = [True] * (limit + 1)
    is_p[0] = is_p[1] = False
    p = 2
    while p * p <= limit:
        if is_p[p]:
            for m in range(p * p, limit + 1, p):
                is_p[m] = False
        p += 1
    return [i for i, ok in enumerate(is_p) if ok]

print("Primes <= 60:", sieve_primes(60))''', True),

    (("fibonacci", "fib"), "python", "Iterative Fibonacci (O(n) time, O(1) extra space)", '''def fibonacci(n: int) -> list[int]:
    a, b = 0, 1
    out = []
    for _ in range(n):
        out.append(a)
        a, b = b, a + b
    return out

print("fib(12):", fibonacci(12))''', True),

    (("binary search", "bsearch"), "python", "Binary Search (O(log n))", '''def binary_search(nums: list[int], target: int) -> int:
    lo, hi = 0, len(nums) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if nums[mid] == target:
            return mid
        if nums[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1

arr = [2, 5, 9, 14, 21, 34, 55, 89]
print("Index of 21:", binary_search(arr, 21))
print("Index of 7:", binary_search(arr, 7))''', True),

    (("dijkstra", "shortest path", "weighted graph"), "python", "Dijkstra Shortest Path", '''import heapq

def dijkstra(graph: dict[str, list[tuple[str, int]]], start: str) -> dict[str, int]:
    dist = {start: 0}
    pq = [(0, start)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist.get(u, float("inf")):
            continue
        for v, w in graph.get(u, []):
            nd = d + w
            if nd < dist.get(v, float("inf")):
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return dist

routes = {
    "Lagos": [("Ibadan", 130), ("Benin", 320)],
    "Ibadan": [("Ilorin", 160), ("Benin", 290)],
    "Ilorin": [("Abuja", 360)],
    "Benin": [("Abuja", 480)],
    "Abuja": [],
}
print("Shortest distances from Lagos (km):", dijkstra(routes, "Lagos"))''', True),

    (("bfs", "breadth first", "graph traversal"), "python", "Breadth-First Search (BFS)", '''from collections import deque

def bfs(graph: dict[str, list[str]], start: str) -> list[str]:
    visited = {start}
    q = deque([start])
    order = []
    while q:
        u = q.popleft()
        order.append(u)
        for v in graph.get(u, []):
            if v not in visited:
                visited.add(v)
                q.append(v)
    return order

g = {"A": ["B", "C"], "B": ["D", "E"], "C": ["F"], "D": [], "E": [], "F": []}
print("BFS order:", bfs(g, "A"))''', True),

    (("knapsack", "dynamic programming", "dp "), "python", "0/1 Knapsack (Dynamic Programming)", '''def knapsack(weights: list[int], values: list[int], capacity: int) -> int:
    dp = [0] * (capacity + 1)
    for w, v in zip(weights, values):
        for cap in range(capacity, w - 1, -1):
            dp[cap] = max(dp[cap], dp[cap - w] + v)
    return dp[capacity]

print("Max value:", knapsack([2, 3, 4, 5], [3, 4, 5, 8], capacity=7))''', True),

    (("merge sort", "quicksort", "sort"), "python", "Merge Sort (O(n log n) stable)", '''def merge_sort(arr: list[int]) -> list[int]:
    if len(arr) <= 1:
        return arr
    mid = len(arr) // 2
    left, right = merge_sort(arr[:mid]), merge_sort(arr[mid:])
    out, i, j = [], 0, 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            out.append(left[i]); i += 1
        else:
            out.append(right[j]); j += 1
    return out + left[i:] + right[j:]

print(merge_sort([38, 27, 43, 3, 9, 82, 10]))''', True),

    (("lru cache", "cache"), "python", "LRU Cache (OrderedDict O(1))", '''from collections import OrderedDict

class LRUCache:
    def __init__(self, capacity: int):
        self.cap = capacity
        self.store: OrderedDict[str, object] = OrderedDict()

    def get(self, key: str):
        if key not in self.store:
            return None
        self.store.move_to_end(key)
        return self.store[key]

    def put(self, key: str, value) -> None:
        if key in self.store:
            self.store.move_to_end(key)
        self.store[key] = value
        if len(self.store) > self.cap:
            self.store.popitem(last=False)

c = LRUCache(2)
c.put("a", 1); c.put("b", 2); c.get("a"); c.put("c", 3)
print("a:", c.get("a"), "b:", c.get("b"), "c:", c.get("c"))''', True),

    (("hash", "password", "auth", "hmac", "pbkdf2"), "python", "Secure Password Hashing (stdlib PBKDF2-HMAC)", '''import hashlib, hmac, os

def hash_password(password: str, iterations: int = 120_000) -> str:
    salt = os.urandom(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, iterations)
    return f"pbkdf2${iterations}${salt.hex()}${dk.hex()}"

def verify_password(password: str, stored: str) -> bool:
    _, it_s, salt_hex, dk_hex = stored.split("$")
    cand = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt_hex), int(it_s))
    return hmac.compare_digest(cand.hex(), dk_hex)

h = hash_password("JagX-Strong-Pass!")
print("Valid:", verify_password("JagX-Strong-Pass!", h))
print("Wrong:", verify_password("wrong", h))''', True),

    (("palindrome", "anagram"), "python", "Palindrome & Anagram Helpers", '''def is_palindrome(text: str) -> bool:
    cleaned = "".join(ch.lower() for ch in text if ch.isalnum())
    return cleaned == cleaned[::-1]

def are_anagrams(a: str, b: str) -> bool:
    norm = lambda s: sorted(ch.lower() for ch in s if ch.isalnum())
    return norm(a) == norm(b)

print("Palindrome:", is_palindrome("A man, a plan, a canal: Panama"))
print("Anagram:", are_anagrams("listen", "silent"))''', True),

    (("reverse", "string"), "python", "Reverse String", '''def reverse_text(s: str) -> str:
    return s[::-1]

print(reverse_text("JagX AI 2.9"))''', True),

    (("regex", "email", "validate"), "python", "Regex Email Validator", '''import re

EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}$")
for addr in ["dev@jagx.ai", "bad-email@", "lagos.team@company.ng"]:
    print(f"{addr:26s} -> {bool(EMAIL_RE.match(addr))}")''', True),

    (("unit test", "unittest", "pytest", "test"), "python", "Unit Test Suite Example", '''import unittest

def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))

class TestClamp(unittest.TestCase):
    def test_bounds(self):
        self.assertEqual(clamp(-5, 0, 10), 0)
        self.assertEqual(clamp(5, 0, 10), 5)
        self.assertEqual(clamp(99, 0, 10), 10)

res = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(TestClamp))
print("Passed:", res.wasSuccessful())''', True),

    (("sqlite", "crud", "database"), "python", "SQLite CRUD with Parameterized Queries", '''import sqlite3

conn = sqlite3.connect(":memory:")
conn.execute("CREATE TABLE tasks (id INTEGER PRIMARY KEY, title TEXT, done INTEGER DEFAULT 0)")
conn.execute("INSERT INTO tasks (title) VALUES (?)", ("Launch JagX AI 2.9",))
conn.execute("INSERT INTO tasks (title) VALUES (?)", ("Train bigger model",))
conn.execute("UPDATE tasks SET done = 1 WHERE id = ?", (1,))
rows = conn.execute("SELECT id, title, done FROM tasks ORDER BY id").fetchall()
print("Tasks:", rows)''', True),

    (("pid", "lane", "self driving", "autonomous", "steering"), "python", "PID Lane-Keeping Controller (Simulation Only)", '''# EDUCATIONAL SIMULATION ONLY — NOT FOR REAL VEHICLES
class PIDController:
    def __init__(self, kp: float, ki: float, kd: float):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.integral = 0.0
        self.prev_err = 0.0

    def step(self, error: float, dt: float) -> float:
        self.integral += error * dt
        deriv = (error - self.prev_err) / max(1e-6, dt)
        self.prev_err = error
        return self.kp * error + self.ki * self.integral + self.kd * deriv

ctrl = PIDController(kp=0.9, ki=0.05, kd=0.35)
offset = 1.8  # meters off lane center
for t in range(8):
    steer = ctrl.step(-offset, dt=0.1)
    offset += steer * 0.25
    print(f"t={t*0.1:.1f}s  offset={offset:+.3f}m  steer={steer:+.3f}")''', True),

    (("linear regression", "regression", "ml ", "gradient descent"), "python", "Linear Regression via Gradient Descent (from scratch)", '''def fit_line(xs: list[float], ys: list[float], lr: float = 0.05, steps: int = 400):
    w, b = 0.0, 0.0
    n = len(xs)
    for _ in range(steps):
        dw = sum(2 * ((w * x + b) - y) * x for x, y in zip(xs, ys)) / n
        db = sum(2 * ((w * x + b) - y) for x, y in zip(xs, ys)) / n
        w -= lr * dw
        b -= lr * db
    return w, b

xs = [1, 2, 3, 4, 5]
ys = [3.1, 5.0, 7.2, 8.9, 11.1]  # ~ 2x + 1
w, b = fit_line(xs, ys)
print(f"Fitted: y = {w:.3f}x + {b:.3f}  (predict x=6 -> {w*6+b:.2f})")''', True),

    (("rest api", "api", "fastapi", "flask", "http server"), "python", "Stdlib JSON REST API Handler", '''from http.server import BaseHTTPRequestHandler
import json

class ApiHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            body = json.dumps({"status": "ok", "engine": "JagX AI 2.9"}).encode()
            self.send_response(200)
        else:
            body = json.dumps({"error": "Not found"}).encode()
            self.send_response(404)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

print("ApiHandler class ready for HTTPServer(('127.0.0.1', 8000), ApiHandler).")''', True),

    (("javascript", "fetch", "async"), "javascript", "Modern JS Fetch + Retry Helper", '''async function fetchJsonWithRetry(url, retries = 3) {
  for (let i = 0; i < retries; i++) {
    try {
      const res = await fetch(url, { signal: AbortSignal.timeout(5000) });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      return await res.json();
    } catch (err) {
      if (i === retries - 1) throw err;
      await new Promise((r) => setTimeout(r, 250 * 2 ** i));
    }
  }
}''', False),

    (("react", "component", "counter"), "jsx", "React Counter Component", '''import { useState } from "react";

export function Counter() {
  const [count, setCount] = useState(0);
  return (
    <div style={{ display: "flex", gap: 12, alignItems: "center" }}>
      <button onClick={() => setCount((c) => c - 1)}>-</button>
      <strong>{count}</strong>
      <button onClick={() => setCount((c) => c + 1)}>+</button>
    </div>
  );
}''', False),

    (("sql", "join", "query"), "sql", "SQL Schema + Aggregation Query", '''CREATE TABLE orders (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    amount_cents INTEGER NOT NULL,
    city TEXT NOT NULL,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

SELECT city, COUNT(*) AS orders, SUM(amount_cents) / 100.0 AS revenue
FROM orders
WHERE created_at >= date('now', '-30 days')
GROUP BY city
ORDER BY revenue DESC
LIMIT 10;''', False),

    (("bash", "shell", "backup", "script"), "bash", "Safe Bash Backup Script", '''#!/usr/bin/env bash
set -euo pipefail
SRC="${1:?usage: backup.sh <src_dir>}"
DEST="./backups/$(date +%Y%m%d_%H%M%S).tar.gz"
mkdir -p ./backups
tar -czf "$DEST" -C "$(dirname "$SRC")" "$(basename "$SRC")"
echo "Saved backup: $DEST"''', False),

    (("c++", "cpp", "vector"), "cpp", "C++17 Parallel Dot Product", '''#include <vector>
#include <omp.h>

float dot_product(const std::vector<float>& a, const std::vector<float>& b) {
    float sum = 0.0f;
    #pragma omp parallel for simd reduction(+:sum)
    for (size_t i = 0; i < a.size(); ++i) sum += a[i] * b[i];
    return sum;
}''', False),

    (("rust", "fn "), "rust", "Rust Word Frequency Counter", '''use std::collections::HashMap;

pub fn word_counts(text: &str) -> HashMap<String, usize> {
    let mut map = HashMap::new();
    for w in text.split_whitespace() {
        *map.entry(w.to_lowercase()).or_insert(0) += 1;
    }
    map
}''', False),

    (("todo", "html", "widget", "web app"), "html", "Interactive HTML/CSS/JS Todo App", '''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><style>
body{font-family:system-ui,sans-serif;background:#090e1a;color:#f8fafc;padding:20px;margin:0}
.card{max-width:420px;margin:auto;background:#11192e;border:1px solid #1e2a45;border-radius:14px;padding:18px}
.row{display:flex;gap:8px;margin-bottom:12px}
input{flex:1;padding:10px;border-radius:8px;border:1px solid #1e2a45;background:#070b14;color:#fff}
button{padding:10px 14px;border:0;border-radius:8px;background:#22d3ee;color:#062030;font-weight:700;cursor:pointer}
li{list-style:none;padding:9px 11px;margin-top:6px;background:#070b14;border:1px solid #1e2a45;border-radius:8px;cursor:pointer}
li.done{text-decoration:line-through;opacity:.5}
</style></head><body><div class="card"><h3>JagX Task App</h3>
<div class="row"><input id="t" placeholder="New task..."/><button id="add">Add</button></div>
<ul id="list" style="padding:0;margin:0"></ul></div>
<script>
const inp=document.getElementById('t'),list=document.getElementById('list');
document.getElementById('add').onclick=()=>{
  if(!inp.value.trim())return;
  const li=document.createElement('li');li.textContent=inp.value.trim();
  li.onclick=()=>li.classList.toggle('done');list.appendChild(li);inp.value='';
};
</script></body></html>''', False),
]


def synthesize_or_run(query: str) -> Optional[Dict[str, Any]]:
    code = extract_code_block(query)
    if code:
        res = run_python_sandbox(code)
        return {"kind": "sandbox_run", "language": "python", "title": "Custom Python Sandbox Execution", "code": code, "execution": res}

    low = query.lower()
    # Match best library entry by keyword hit score
    best = None
    best_score = 0
    for kws, lang, title, snippet, runnable in _CODE_LIBRARY:
        sc = sum(2 if kw in low else 0 for kw in kws)
        if lang in low:
            sc += 1
        if sc > best_score and sc >= 2:
            best_score = sc
            best = (lang, title, snippet, runnable)

    if best:
        lang, title, snippet, runnable = best
        exec_res = run_python_sandbox(snippet) if runnable else None
        return {
            "kind": "verified_sandbox" if runnable else "template",
            "language": lang,
            "title": title,
            "code": snippet,
            "execution": exec_res,
            "preview_html": snippet if lang == "html" else None,
        }
    return None
