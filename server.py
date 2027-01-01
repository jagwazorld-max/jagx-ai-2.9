"""JagX AI 2.9 - Zero-dependency HTTP/SSE full-stack server with SQLite persistence,
persistent C++ Transformer inference daemon, live background fine-tuning, and native tool router.
"""
from __future__ import annotations

import json
import mimetypes
import os
import re
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "engine"))
sys.path.insert(0, str(ROOT))

from bpe import JagXBPE, write_sft_bin  # noqa: E402
from native_tools.code_engine import run_python_sandbox, synthesize_or_run  # noqa: E402
from native_tools.data_engine import analyze_data  # noqa: E402
from native_tools.knowledge_engine import HybridRetriever  # noqa: E402
from native_tools.math_engine import solve_math  # noqa: E402
from native_tools.planner_engine import make_plan, route_intent  # noqa: E402
from native_tools.visual_engine import generate_visual, make_architecture_svg  # noqa: E402
from native_tools.image_engine import synthesize_image  # noqa: E402
from native_tools.web_engine import extract_first_url, fetch_url_text, web_search  # noqa: E402
from native_tools.workflow_engine import run_complex_workflow  # noqa: E402

ENGINE_BIN = ROOT / "engine" / "jagx_engine"
VOCAB_PATH = ROOT / "checkpoints" / "vocab.json"
MODEL_PATH = ROOT / "checkpoints" / "jagx-2.9.jagx"
BASE_MODEL_PATH = ROOT / "checkpoints" / "jagx-2.9-base.jagx"
DB_PATH = ROOT / "data" / "jagx.db"
WEB_DIR = ROOT / "web"
BENCH_PATH = ROOT / "benchmarks" / "results.json"
JS_EXPORT_PATH = ROOT / "exports" / "jagx-2.9-quant.json"


class EngineDaemon:
    """Manages a persistent `jagx_engine --serve` subprocess for instant KV-cache generation."""

    def __init__(self, model_path: Path, tok: JagXBPE) -> None:
        self.model_path = model_path
        self.tok = tok
        self.proc: Optional[subprocess.Popen[str]] = None
        self.lock = threading.Lock()
        self.info: Dict[str, Any] = {}
        self._start()

    def _active_path(self) -> Path:
        if self.model_path.exists():
            return self.model_path
        return BASE_MODEL_PATH

    def _start(self) -> None:
        mp = self._active_path()
        if not mp.exists() or not ENGINE_BIN.exists():
            self.info = {"ready": False, "error": "Model checkpoint not found"}
            return
        self.proc = subprocess.Popen(
            [str(ENGINE_BIN), "--serve", str(mp)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        line = self.proc.stdout.readline() if self.proc.stdout else ""
        if line:
            self.info = json.loads(line)
            self.info["ready"] = True
            self.info["model_file"] = mp.name
        else:
            self.info = {"ready": False, "error": "Engine exited on startup"}

    def reload(self, path: Optional[Path] = None) -> Dict[str, Any]:
        with self.lock:
            target = path or self._active_path()
            if self.proc is None or self.proc.poll() is not None:
                self.model_path = target
                self._start()
                return self.info
            assert self.proc.stdin and self.proc.stdout
            self.proc.stdin.write(json.dumps({"cmd": "reload", "path": str(target)}) + "\n")
            self.proc.stdin.flush()
            res = json.loads(self.proc.stdout.readline())
            self.proc.stdin.write(json.dumps({"cmd": "info"}) + "\n")
            self.proc.stdin.flush()
            inf = json.loads(self.proc.stdout.readline())
            self.info = {**inf, "ready": bool(res.get("ok")), "model_file": target.name}
            return self.info

    def generate_stream(
        self,
        prompt_text: str,
        max_new: int = 128,
        temp: float = 0.65,
        top_p: float = 0.90,
        top_k: int = 40,
        rep_pen: float = 1.08,
    ) -> Generator[Dict[str, Any], None, None]:
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                self._start()
            if not self.proc or not self.proc.stdin or not self.proc.stdout:
                yield {"event": "error", "message": "Neural engine unavailable"}
                return
            prompt_ids = self.tok.encode(prompt_text, allow_special=True)
            stop_ids = [self.tok.special_to_id["<|eos|>"], self.tok.special_to_id["<|user|>"]]
            req = {
                "cmd": "generate",
                "prompt_ids": prompt_ids,
                "stop_ids": stop_ids,
                "max_new": max(8, min(200, int(max_new))),
                "temp": max(0.0, min(2.0, float(temp))),
                "top_p": max(0.1, min(1.0, float(top_p))),
                "top_k": max(1, min(128, int(top_k))),
                "rep_pen": max(1.0, min(1.5, float(rep_pen))),
            }
            self.proc.stdin.write(json.dumps(req) + "\n")
            self.proc.stdin.flush()
            while True:
                line = self.proc.stdout.readline()
                if not line:
                    yield {"event": "error", "message": "Engine closed unexpectedly"}
                    break
                ev = json.loads(line)
                if ev["event"] == "token":
                    tid = int(ev["id"])
                    piece = self.tok.decode_piece(tid)
                    top5 = [
                        {"id": int(t["id"]), "piece": self.tok.decode_piece(int(t["id"])), "p": round(float(t["p"]), 4)}
                        for t in ev.get("top5", [])
                    ]
                    yield {
                        "event": "token",
                        "id": tid,
                        "piece": piece,
                        "p": round(float(ev["p"]), 4),
                        "top5": top5,
                        "is_special": tid in self.tok.id_to_special,
                    }
                else:
                    yield ev
                    break


class JagXStore:
    """Thread-safe SQLite store for conversations, messages, memory docs, and custom training pairs."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.lock = threading.Lock()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(str(self.db_path))
        c.row_factory = sqlite3.Row
        return c

    def _init_db(self) -> None:
        with self._conn() as c:
            c.executescript("""
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    mode TEXT DEFAULT 'auto',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    conv_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    meta_json TEXT DEFAULT '{}',
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS memory_docs (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    category TEXT DEFAULT 'User Note',
                    tags TEXT DEFAULT '',
                    content TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS custom_training (
                    id TEXT PRIMARY KEY,
                    user_prompt TEXT NOT NULL,
                    think_text TEXT DEFAULT '',
                    assistant_reply TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
            """)

    def list_conversations(self) -> List[Dict[str, Any]]:
        with self.lock, self._conn() as c:
            rows = c.execute("SELECT * FROM conversations ORDER BY updated_at DESC LIMIT 60").fetchall()
            return [dict(r) for r in rows]

    def create_conversation(self, title: str = "New Chat", mode: str = "auto") -> Dict[str, Any]:
        cid = uuid.uuid4().hex[:12]
        now = time.time()
        with self.lock, self._conn() as c:
            c.execute("INSERT INTO conversations (id, title, mode, created_at, updated_at) VALUES (?,?,?,?,?)",
                      (cid, title[:80], mode, now, now))
        return {"id": cid, "title": title[:80], "mode": mode, "created_at": now, "updated_at": now, "messages": []}

    def get_conversation(self, cid: str) -> Optional[Dict[str, Any]]:
        with self.lock, self._conn() as c:
            row = c.execute("SELECT * FROM conversations WHERE id=?", (cid,)).fetchone()
            if not row:
                return None
            msgs = c.execute("SELECT * FROM messages WHERE conv_id=? ORDER BY created_at ASC", (cid,)).fetchall()
            out = dict(row)
            out["messages"] = [{**dict(m), "meta": json.loads(m["meta_json"] or "{}")} for m in msgs]
            return out

    def delete_conversation(self, cid: str) -> None:
        with self.lock, self._conn() as c:
            c.execute("DELETE FROM messages WHERE conv_id=?", (cid,))
            c.execute("DELETE FROM conversations WHERE id=?", (cid,))

    def add_message(self, cid: str, role: str, content: str, meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        mid = uuid.uuid4().hex[:12]
        now = time.time()
        with self.lock, self._conn() as c:
            c.execute("INSERT INTO messages (id, conv_id, role, content, meta_json, created_at) VALUES (?,?,?,?,?,?)",
                      (mid, cid, role, content, json.dumps(meta or {}, ensure_ascii=False), now))
            c.execute("UPDATE conversations SET updated_at=? WHERE id=?", (now, cid))
        return {"id": mid, "conv_id": cid, "role": role, "content": content, "meta": meta or {}, "created_at": now}

    def update_title(self, cid: str, title: str) -> None:
        with self.lock, self._conn() as c:
            c.execute("UPDATE conversations SET title=?, updated_at=? WHERE id=?", (title[:72], time.time(), cid))

    def list_memory(self) -> List[Dict[str, Any]]:
        with self.lock, self._conn() as c:
            return [dict(r) for r in c.execute("SELECT * FROM memory_docs ORDER BY created_at DESC").fetchall()]

    def add_memory(self, title: str, content: str, category: str = "User Note", tags: str = "") -> Dict[str, Any]:
        did = "mem-" + uuid.uuid4().hex[:8]
        now = time.time()
        with self.lock, self._conn() as c:
            c.execute("INSERT INTO memory_docs (id, title, category, tags, content, created_at) VALUES (?,?,?,?,?,?)",
                      (did, title[:120], category[:40], tags[:200], content[:25000], now))
        return {"id": did, "title": title[:120], "category": category[:40], "tags": tags[:200], "content": content[:25000], "source": "user", "created_at": now}

    def delete_memory(self, did: str) -> None:
        with self.lock, self._conn() as c:
            c.execute("DELETE FROM memory_docs WHERE id=?", (did,))

    def list_training(self) -> List[Dict[str, Any]]:
        with self.lock, self._conn() as c:
            return [dict(r) for r in c.execute("SELECT * FROM custom_training ORDER BY created_at DESC").fetchall()]

    def add_training(self, user_prompt: str, assistant_reply: str, think_text: str = "") -> Dict[str, Any]:
        tid = uuid.uuid4().hex[:10]
        now = time.time()
        with self.lock, self._conn() as c:
            c.execute("INSERT INTO custom_training (id, user_prompt, think_text, assistant_reply, created_at) VALUES (?,?,?,?,?)",
                      (tid, user_prompt[:2000], think_text[:600], assistant_reply[:4000], now))
        return {"id": tid, "user_prompt": user_prompt, "think_text": think_text, "assistant_reply": assistant_reply, "created_at": now}

    def delete_training(self, tid: str) -> None:
        with self.lock, self._conn() as c:
            c.execute("DELETE FROM custom_training WHERE id=?", (tid,))


class TrainingManager:
    """Runs live incremental SFT fine-tuning of JagX-2.9 in the background and streams progress."""

    def __init__(self, tok: JagXBPE, store: JagXStore, engine: EngineDaemon) -> None:
        self.tok = tok
        self.store = store
        self.engine = engine
        self.lock = threading.Lock()
        self.state: Dict[str, Any] = {
            "running": False,
            "mode": "idle",
            "step": 0,
            "total_steps": 0,
            "loss_history": [],
            "message": "Ready",
            "last_completed": None,
        }

    def status(self) -> Dict[str, Any]:
        with self.lock:
            return json.loads(json.dumps(self.state))

    def start_finetune(self, steps: int = 30, lr: float = 8e-4, batch: int = 6) -> Dict[str, Any]:
        with self.lock:
            if self.state["running"]:
                return {"started": False, "error": "Training already in progress"}
            self.state = {
                "running": True,
                "mode": "sft-finetune",
                "step": 0,
                "total_steps": max(5, min(200, steps)),
                "loss_history": [],
                "message": "Packing dataset...",
                "last_completed": self.state.get("last_completed"),
            }
        t = threading.Thread(target=self._run_worker, args=(max(5, min(200, steps)), max(1e-5, min(1e-2, lr)), max(2, min(16, batch))), daemon=True)
        t.start()
        return {"started": True}

    def _run_worker(self, steps: int, lr: float, batch: int) -> None:
        try:
            # Combine base sft_train.jsonl + user custom_training rows (weighted 3x so new facts stick!)
            examples = []
            sft_base = ROOT / "data" / "sft_train.jsonl"
            if sft_base.exists():
                for ln in sft_base.read_text(encoding="utf-8").splitlines():
                    if ln.strip():
                        obj = json.loads(ln)
                        examples.append((obj["user"], obj.get("think", ""), obj["assistant"]))
            custom = self.store.list_training()
            for _ in range(3):
                for row in custom:
                    examples.append((row["user_prompt"], row["think_text"] or "Recall user-trained knowledge.", row["assistant_reply"]))

            encoded = []
            for u, th, a in examples:
                prefix = f"<|bos|><|user|>{u}<|eos|><|assistant|>"
                target = f"<|think|>{th}<|/think|>{a}<|eos|>"
                pids = self.tok.encode(prefix, allow_special=True)
                tids = self.tok.encode(target, allow_special=True)
                full = pids + tids
                if len(full) > 257:
                    if len(pids) >= 240:
                        continue
                    full = pids + tids[:256 - len(pids)] + [self.tok.special_to_id["<|eos|>"]]
                if len(full) < 4:
                    continue
                x = full[:-1]
                y = [-100] * (len(pids) - 1) + full[len(pids):]
                encoded.append((x, y))

            bin_path = ROOT / "data" / "sft_live.bin"
            write_sft_bin(encoded, bin_path)
            out_path = ROOT / "checkpoints" / "jagx-2.9.jagx"
            resume_path = out_path if out_path.exists() else BASE_MODEL_PATH
            tmp_out = ROOT / "checkpoints" / "jagx-2.9-live-tmp.jagx"

            cmd = [
                str(ENGINE_BIN), "--train",
                "--resume", str(resume_path),
                "--out", str(tmp_out),
                "--data", str(bin_path),
                "--val", str(ROOT / "data" / "sft_val.bin"),
                "--sft",
                "--steps", str(steps),
                "--batch", str(batch),
                "--lr", str(lr),
                "--min-lr", str(lr * 0.15),
                "--warmup", str(max(2, steps // 10)),
                "--eval-every", str(max(1, min(5, steps // 8))),
                "--save-every", "0",
            ]
            with self.lock:
                self.state["message"] = f"Fine-tuning on {len(encoded)} examples ({len(custom)} custom)..."
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
            assert proc.stdout
            for line in proc.stdout:
                line = line.strip()
                if not line.startswith("{"):
                    continue
                ev = json.loads(line)
                if ev.get("event") == "step":
                    with self.lock:
                        self.state["step"] = ev["step"]
                        self.state["total_steps"] = ev["total_steps"]
                        self.state["loss_history"].append({
                            "step": ev["step"],
                            "global_step": ev["global_step"],
                            "train_loss": round(float(ev["train_loss"]), 4),
                            "val_loss": round(float(ev["val_loss"]), 4),
                            "tok_per_sec": round(float(ev["tok_per_sec"]), 1),
                        })
                        self.state["message"] = f"Step {ev['step']}/{ev['total_steps']} · loss {ev['train_loss']:.3f} · {ev['tok_per_sec']:.0f} tok/s"
            rc = proc.wait()
            if rc == 0 and tmp_out.exists():
                os.replace(tmp_out, out_path)
                info = self.engine.reload(out_path)
                # Refresh quantized export asynchronously
                subprocess.run([str(ENGINE_BIN), "--export-js", str(out_path), str(JS_EXPORT_PATH)], check=False, stdout=subprocess.DEVNULL)
                with self.lock:
                    self.state["running"] = False
                    self.state["last_completed"] = time.strftime("%H:%M:%S")
                    self.state["message"] = f"Complete! Hot-reloaded step {info.get('step', '?')}."
            else:
                err = proc.stderr.read() if proc.stderr else "unknown error"
                with self.lock:
                    self.state["running"] = False
                    self.state["message"] = f"Training failed (rc={rc}): {err[:200]}"
        except Exception as e:
            with self.lock:
                self.state["running"] = False
                self.state["message"] = f"Error: {e}"


# Global application state
TOK = JagXBPE.load(VOCAB_PATH)
STORE = JagXStore(DB_PATH)
ENGINE = EngineDaemon(MODEL_PATH, TOK)
TRAINER = TrainingManager(TOK, STORE, ENGINE)
BUILTIN_KB: List[Dict[str, Any]] = json.loads((ROOT / "data" / "knowledge_base.json").read_text(encoding="utf-8"))
RETRIEVER = HybridRetriever()


def rebuild_retriever() -> None:
    docs = [{**d, "source": "builtin"} for d in BUILTIN_KB]
    for m in STORE.list_memory():
        docs.append({
            "id": m["id"],
            "title": m["title"],
            "category": m["category"],
            "tags": [t.strip() for t in (m["tags"] or "").split(",") if t.strip()],
            "content": m["content"],
            "source": "user",
        })
    RETRIEVER.index(docs)


rebuild_retriever()


def _parse_think_and_answer(raw: str) -> tuple[str, str]:
    m = re.search(r"<\|think\|>([\s\S]*?)<\|/think\|>([\s\S]*)", raw)
    if m:
        ans = m.group(2).replace("<|eos|>", "").replace("<|user|>", "").replace("<|assistant|>", "").strip()
        return m.group(1).strip(), ans
    cleaned = raw
    for sp in ["<|bos|>", "<|eos|>", "<|user|>", "<|assistant|>", "<|think|>", "<|/think|>", "<|pad|>"]:
        cleaned = cleaned.replace(sp, "")
    return "", cleaned.strip()


def _sse(event: str, data: Dict[str, Any]) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode("utf-8")


class JagXHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        return  # quiet clean logs

    def _send_json(self, obj: Any, status: int = 200) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length > 2_000_000:
            raise ValueError("Payload too large")
        raw = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path == "/api/status":
            stats_path = ROOT / "data" / "dataset_stats.json"
            ds = json.loads(stats_path.read_text()) if stats_path.exists() else {}
            self._send_json({
                "name": "JagX AI 2.9 Pro",
                "engine": ENGINE.info,
                "training": TRAINER.status(),
                "dataset": ds,
                "memory_builtin_count": len(BUILTIN_KB),
                "memory_user_count": len(STORE.list_memory()),
                "custom_training_count": len(STORE.list_training()),
                "cpu_count": os.cpu_count() or 1,
                "has_js_export": JS_EXPORT_PATH.exists(),
                "architecture_svg": make_architecture_svg(),
            })
            return

        if path == "/api/conversations":
            self._send_json({"conversations": STORE.list_conversations()})
            return

        if path.startswith("/api/conversations/"):
            cid = path.split("/")[-1]
            conv = STORE.get_conversation(cid)
            if not conv:
                self._send_json({"error": "Not found"}, 404)
                return
            self._send_json(conv)
            return

        if path == "/api/memory":
            q = (qs.get("q") or [""])[0].strip()
            if q:
                self._send_json({"results": RETRIEVER.search(q, top_k=6, min_score=0.05)})
                return
            self._send_json({"builtin": BUILTIN_KB, "user": STORE.list_memory()})
            return

        if path == "/api/train":
            self._send_json({"status": TRAINER.status(), "custom_examples": STORE.list_training()})
            return

        if path == "/api/benchmarks":
            if BENCH_PATH.exists():
                self._send_json(json.loads(BENCH_PATH.read_text(encoding="utf-8")))
            else:
                self._send_json({"error": "Benchmarks not yet generated"}, 404)
            return

        if path == "/api/model/export":
            kind = (qs.get("kind") or ["quant"])[0]
            if kind == "checkpoint":
                target = MODEL_PATH if MODEL_PATH.exists() else BASE_MODEL_PATH
                ctype = "application/octet-stream"
                fname = target.name
            elif kind == "vocab":
                target = VOCAB_PATH
                ctype = "application/json"
                fname = "jagx-2.9-vocab.json"
            else:
                target = JS_EXPORT_PATH
                ctype = "application/json"
                fname = "jagx-2.9-quant.json"
            if not target.exists():
                self._send_json({"error": "Export file missing"}, 404)
                return
            data = target.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Disposition", f'attachment; filename="{fname}"')
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        # Serve static frontend files from web/
        rel = "index.html" if path in ("/", "") else path.lstrip("/")
        fpath = (WEB_DIR / rel).resolve()
        if not str(fpath).startswith(str(WEB_DIR.resolve())) or not fpath.is_file():
            fpath = WEB_DIR / "index.html"
        if not fpath.is_file():
            self._send_json({"error": "Frontend not found"}, 404)
            return
        mime, _ = mimetypes.guess_type(str(fpath))
        data = fpath.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", f"{mime or 'application/octet-stream'}" + ("; charset=utf-8" if mime and mime.startswith(("text/", "application/javascript", "application/json")) else ""))
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_DELETE(self) -> None:
        path = urlparse(self.path).path
        if path.startswith("/api/conversations/"):
            STORE.delete_conversation(path.split("/")[-1])
            self._send_json({"ok": True})
            return
        if path.startswith("/api/memory/"):
            STORE.delete_memory(path.split("/")[-1])
            rebuild_retriever()
            self._send_json({"ok": True})
            return
        if path.startswith("/api/train/examples/"):
            STORE.delete_training(path.split("/")[-1])
            self._send_json({"ok": True})
            return
        self._send_json({"error": "Not found"}, 404)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            body = self._read_json()
        except Exception as e:
            self._send_json({"error": str(e)}, 400)
            return

        if path == "/api/conversations":
            self._send_json(STORE.create_conversation(body.get("title", "New Chat"), body.get("mode", "auto")))
            return

        if path == "/api/tokenize":
            text = str(body.get("text", ""))[:8000]
            tokens = TOK.inspect(text)
            self._send_json({
                "text_bytes": len(text.encode("utf-8")),
                "token_count": len(tokens),
                "bytes_per_token": round(len(text.encode("utf-8")) / max(1, len(tokens)), 3),
                "tokens": tokens,
                "roundtrip_ok": TOK.decode([int(t["id"]) for t in tokens]) == text,
            })
            return

        if path == "/api/run-code":
            code = str(body.get("code", ""))[:12000]
            self._send_json(run_python_sandbox(code))
            return

        if path == "/api/web-search":
            q = str(body.get("query", "")).strip()[:200]
            self._send_json(web_search(q, max_results=int(body.get("max_results", 5))))
            return

        if path == "/api/fetch-url":
            url = str(body.get("url", "")).strip()[:500]
            self._send_json(fetch_url_text(url))
            return

        if path == "/api/image":
            prompt = str(body.get("prompt", "")).strip()[:300]
            style = str(body.get("style", "auto")).strip()
            if not prompt:
                self._send_json({"error": "prompt is required"}, 400)
                return
            self._send_json(synthesize_image(prompt, style=style))
            return

        if path == "/api/memory":
            title = str(body.get("title", "")).strip()
            content = str(body.get("content", "")).strip()
            if not title or not content:
                self._send_json({"error": "title and content are required"}, 400)
                return
            doc = STORE.add_memory(title, content, str(body.get("category", "User Note")), str(body.get("tags", "")))
            rebuild_retriever()
            self._send_json(doc)
            return

        if path == "/api/train/examples":
            u = str(body.get("user", "")).strip()
            a = str(body.get("assistant", "")).strip()
            th = str(body.get("think", "")).strip()
            if not u or not a:
                self._send_json({"error": "user and assistant fields are required"}, 400)
                return
            self._send_json(STORE.add_training(u, a, th))
            return

        if path == "/api/train/start":
            res = TRAINER.start_finetune(
                steps=int(body.get("steps", 30)),
                lr=float(body.get("lr", 8e-4)),
                batch=int(body.get("batch", 6)),
            )
            self._send_json(res, 200 if res.get("started") else 409)
            return

        if path == "/api/chat":
            self._handle_chat_sse(body)
            return

        self._send_json({"error": "Not found"}, 404)

    def _handle_chat_sse(self, body: Dict[str, Any]) -> None:
        query = str(body.get("message", "")).strip()
        if not query:
            self._send_json({"error": "Empty message"}, 400)
            return
        req_mode = str(body.get("mode", "auto"))
        temp = float(body.get("temp", 0.55))
        top_p = float(body.get("top_p", 0.90))
        max_new = int(body.get("max_new", 180))
        cid = body.get("conversation_id")

        if not cid or not STORE.get_conversation(cid):
            conv = STORE.create_conversation(query[:52], req_mode)
            cid = conv["id"]
        else:
            conv_obj = STORE.get_conversation(cid)
            if conv_obj and conv_obj["title"] in ("New Chat", ""):
                STORE.update_title(cid, query[:52])

        STORE.add_message(cid, "user", query, {"mode": req_mode})

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        def emit(ev: str, payload: Dict[str, Any]) -> None:
            try:
                self.wfile.write(_sse(ev, payload))
                self.wfile.flush()
            except BrokenPipeError:
                pass

        t0 = time.perf_counter()
        route = route_intent(query, req_mode)
        emit("meta", {"conversation_id": cid, "route": route, "requested_mode": req_mode})

        trace: List[Dict[str, str]] = []
        token_log: List[Dict[str, Any]] = []
        artifacts: List[Dict[str, Any]] = []
        sources: List[Dict[str, Any]] = []
        final_text = ""
        think_text = ""

        # --- Deterministic Native Tool Routes ---
        if route == "driving":
            trace.append({"step": "Safety Guard · AutoDrive", "detail": "Blocked real-vehicle claim; directed to 2D Simulator"})
            emit("trace", trace[-1])
            final_text = (
                "### Safety Notice: Self-Driving Cars\n\n"
                "**JagX AI 2.9 Pro MUST NOT be put in a real car.** Real autonomous driving requires "
                "ISO 26262 safety-certified hardware, redundant LiDAR/radar/camera perception stacks, "
                "real-time deterministic operating systems, and extensive road validation.\n\n"
                "Instead, open the **AutoDrive Sim** tab in the left sidebar to explore our educational "
                "**2D Autonomous Driving Simulator** featuring:\n"
                "- 7-ray simulated LiDAR rangefinder\n"
                "- PID lane-keeping steering controller\n"
                "- Obstacle detection & automated lane-change planner\n"
                "- Traffic-light perception & Automatic Emergency Braking (AEB)\n\n"
                "Try asking the **Code Lab** for `PID controller` to inspect and run the Python steering loop."
            )
            think_text = "Enforced honest safety boundary: never claim uncertified software can drive a real vehicle."
            emit("chunk", {"text": final_text})

        if route == "web" and not final_text:
            url = extract_first_url(query)
            if url:
                trace.append({"step": "Web Fetch (SSRF-Guarded)", "detail": url})
                emit("trace", trace[-1])
                res = fetch_url_text(url)
                if res.get("ok"):
                    sources = [{"title": res["title"], "url": res["url"], "content": res["content"], "score": 1.0, "source": "Web Fetch"}]
                    emit("sources", {"sources": sources})
                    final_text = f"### Fetched Page: {res['title']}\n\n{res['content'][:1600]}\n\n_Source: {res['url']} ({res['bytes_read']} bytes read)_"
                    think_text = "Fetched public URL via SSRF-guarded HTTP client with HTML tag stripping."
                else:
                    final_text = f"Could not fetch `{url}`: {res.get('error', 'unknown error')}"
            else:
                clean_q = re.sub(r"^(?:search the web for|search online for|search internet for|look up|google|find online)\s*", "", query, flags=re.I).strip() or query
                trace.append({"step": "Live Web Research", "detail": f"Wikipedia + DuckDuckGo: {clean_q[:60]}"})
                emit("trace", trace[-1])
                ws = web_search(clean_q, max_results=5)
                if ws["ok"]:
                    sources = [{"title": r["title"], "url": r["url"], "content": r["snippet"], "score": 1.0, "source": r["source"]} for r in ws["results"]]
                    emit("sources", {"sources": sources})
                    lines = [f"### Live Web Research: {clean_q}", ""]
                    for r in ws["results"]:
                        lines.append(f"- **{r['title']}** _{r['source']}_ — {r['snippet'][:300]}  \n  `{r['url']}`")
                    final_text = "\n".join(lines)
                    think_text = f"Retrieved {len(ws['results'])} live public source(s) safely with zero external AI APIs."
                else:
                    final_text = ws.get("offline_notice") or "No live search results found."
            emit("chunk", {"text": final_text})

        if route == "workflow" and not final_text:
            def _emit_tr(t: Dict[str, str]) -> None:
                trace.append(t); emit("trace", t)
            def _emit_ar(a: Dict[str, Any]) -> None:
                artifacts.append(a); emit("artifact", a)
            wf = run_complex_workflow(query, _emit_tr, _emit_ar)
            if wf["sources"]:
                sources.extend(wf["sources"])
                emit("sources", {"sources": sources})
            final_text = wf["markdown"]
            think_text = f"Executed compound multi-step workflow across {len(wf['steps_run'])} native subsystem(s): {', '.join(wf['steps_run'])}."
            emit("chunk", {"text": final_text})

        if route == "image" and not final_text:
            img = synthesize_image(query)
            trace.append({"step": "Procedural Image Studio", "detail": f"Synthesized {img['kind']} ({img.get('scene', 'fractal')})"})
            emit("trace", trace[-1])
            if img["kind"] == "png":
                art = {"type": "png", "title": img["title"], "content": img["data_url"]}
                artifacts.append(art); emit("artifact", art)
                final_text = f"Generated **PNG artwork** locally (`{img['width']}×{img['height']}`).\n\n_{img['disclosure']}_"
            else:
                art = {"type": "svg", "title": img["title"], "content": img["svg"]}
                artifacts.append(art); emit("artifact", art)
                final_text = f"Generated procedural **{img['scene']} artwork** locally.\n\n_{img['disclosure']}_"
            think_text = "Synthesized local procedural image with deterministic seeded math (zero external diffusion API)."
            emit("chunk", {"text": final_text})

        if route == "math":
            res = solve_math(query)
            if res:
                trace.append({"step": "Native Math Engine", "detail": f"AST/symbolic solver ({res['kind']})"})
                emit("trace", trace[-1])
                final_text = res["summary"] + "\n\n**Steps:**\n" + "\n".join(f"- {s}" for s in res["steps"])
                think_text = f"Detected mathematical problem ({res['kind']}). Executed exact deterministic AST/numerical solver instead of approximate neural prediction."
                emit("chunk", {"text": final_text})
            else:
                route = "neural"

        if route == "code" and not final_text:
            res = synthesize_or_run(query)
            if res:
                lang = res["language"]
                trace.append({"step": "Native Code Engine", "detail": f"{res['kind']} ({lang})"})
                emit("trace", trace[-1])
                parts = [f"```{lang}\n{res['code']}\n```"]
                ex = res.get("execution")
                if ex:
                    trace.append({"step": "Python Sandbox", "detail": f"{'OK' if ex['ok'] else 'Error'} in {ex['elapsed_ms']} ms"})
                    emit("trace", trace[-1])
                    out_txt = (ex["stdout"] or ex["stderr"] or "(no output)").strip()
                    parts.append(f"\n**Sandbox Output ({ex['elapsed_ms']} ms):**\n```text\n{out_txt}\n```")
                    an = ex.get("analysis", {})
                    if an.get("valid"):
                        parts.append(f"_AST check: valid syntax · cyclomatic complexity `{an.get('complexity')}` · lines `{an.get('lines')}`_")
                if res.get("preview_html"):
                    artifacts.append({"type": "html", "title": "Interactive UI Preview", "content": res["preview_html"]})
                    emit("artifact", artifacts[-1])
                final_text = "\n".join(parts)
                think_text = "Routed to Native Code Engine for AST syntax validation and isolated timeout-guarded Python execution."
                emit("chunk", {"text": final_text})
            else:
                route = "hybrid"

        if route == "data" and not final_text:
            res = analyze_data(query)
            if res:
                trace.append({"step": "Native Data Engine", "detail": f"Parsed {res['kind']}"})
                emit("trace", trace[-1])
                if res.get("svg"):
                    artifacts.append({"type": "svg", "title": "Generated Data Chart", "content": res["svg"]})
                    emit("artifact", artifacts[-1])
                final_text = res["markdown"]
                think_text = "Structured CSV/JSON detected. Computed summary statistics, outlier checks, and SVG visualization deterministically."
                emit("chunk", {"text": final_text})
            else:
                route = "hybrid"

        if route == "visual" and not final_text:
            res = generate_visual(query)
            if res:
                trace.append({"step": "Native Visual Studio", "detail": f"Rendered {res['kind']}"})
                emit("trace", trace[-1])
                if res.get("svg"):
                    artifacts.append({"type": "svg", "title": res.get("title", "Generated SVG Visual"), "content": res["svg"]})
                    emit("artifact", artifacts[-1])
                elif res.get("data_url"):
                    artifacts.append({"type": "png", "title": res.get("title", "Generated PNG Artwork"), "content": res["data_url"]})
                    emit("artifact", artifacts[-1])
                elif res.get("preview_html"):
                    artifacts.append({"type": "html", "title": "Live HTML/CSS Preview", "content": res["preview_html"]})
                    emit("artifact", artifacts[-1])
                final_text = res["markdown"]
                think_text = "Synthesized procedural SVG/HTML visual natively with zero external image generation APIs."
                emit("chunk", {"text": final_text})
            else:
                route = "hybrid"

        if route == "plan" and not final_text:
            res = make_plan(query)
            trace.append({"step": "Native Planner Engine", "detail": f"Structured {len(res['phases'])}-phase roadmap"})
            emit("trace", trace[-1])
            final_text = res["markdown"]
            think_text = "Decomposed request into phased roadmap with milestones and checklist tasks."
            emit("chunk", {"text": final_text})

        # --- Hybrid RAG + Neural OR Pure Neural Transformer ---
        if not final_text:
            if route in ("hybrid", "rag"):
                hits = RETRIEVER.search(query, top_k=3, min_score=0.22)
                if hits:
                    sources = hits
                    trace.append({
                        "step": "BM25/TF-IDF Memory",
                        "detail": f"Matched {len(hits)} doc(s): " + ", ".join(f"{h['title']} ({h['score']})" for h in hits[:2]),
                    })
                    emit("trace", trace[-1])
                    emit("sources", {"sources": hits})

            # Always run our real trained C++ JagX-2.9 Transformer weights!
            trace.append({
                "step": "JagX-2.9 Neural Core",
                "detail": f"KV-cache decode · temp={temp:.2f} · top_p={top_p:.2f} · {ENGINE.info.get('params', 0):,} params",
            })
            emit("trace", trace[-1])

            prompt_fmt = f"<|bos|><|user|>{query}<|eos|><|assistant|>"
            raw_pieces: List[str] = []
            gen_stats: Dict[str, Any] = {}
            in_think = False
            think_buf: List[str] = []
            ans_buf: List[str] = []

            for ev in ENGINE.generate_stream(prompt_fmt, max_new=max_new, temp=temp, top_p=top_p):
                if ev["event"] == "token":
                    piece = ev["piece"]
                    raw_pieces.append(piece)
                    if not ev.get("is_special"):
                        token_log.append({"piece": piece, "p": ev["p"], "top5": ev["top5"]})
                    if piece == "<|think|>":
                        in_think = True
                        continue
                    if piece == "<|/think|>":
                        in_think = False
                        emit("think", {"text": "".join(think_buf).strip()})
                        continue
                    if piece in ("<|eos|>", "<|user|>", "<|assistant|>", "<|bos|>", "<|pad|>"):
                        continue
                    if in_think:
                        think_buf.append(piece)
                    else:
                        ans_buf.append(piece)
                        if route == "neural" or route == "reason" or not sources:
                            emit("chunk", {"text": piece})
                elif ev["event"] == "done":
                    gen_stats = ev
                elif ev["event"] == "error":
                    trace.append({"step": "Engine Notice", "detail": ev["message"]})

            parsed_think, parsed_ans = _parse_think_and_answer("".join(raw_pieces))
            think_text = parsed_think or "".join(think_buf).strip()

            if route in ("hybrid", "rag") and sources:
                top_doc = sources[0]
                # Present grounded retrieval answer clearly AND show the raw neural model output honestly!
                grounded = f"{top_doc['content']}\n\n_Grounded via native BM25/TF-IDF memory (**{top_doc['title']}**, score `{top_doc['score']}`)._"
                if parsed_ans:
                    grounded += f"\n\n> **JagX-2.9 Neural Draft** _({gen_stats.get('tok_per_sec', 0):.0f} tok/s, {len(token_log)} tokens)_: {parsed_ans}"
                final_text = grounded
                emit("chunk", {"text": final_text})
            else:
                final_text = parsed_ans or "".join(ans_buf).strip() or "(Empty neural decode — try raising max tokens or fine-tuning in Neural Lab.)"

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        meta = {
            "route": route,
            "requested_mode": req_mode,
            "think": think_text,
            "trace": trace,
            "sources": sources,
            "artifacts": artifacts,
            "token_log": token_log[:120],
            "elapsed_ms": elapsed_ms,
            "engine_step": ENGINE.info.get("step", 0),
        }
        msg = STORE.add_message(cid, "assistant", final_text, meta)
        emit("done", {"conversation_id": cid, "message": msg, "meta": meta})


def main() -> None:
    port = int(os.environ.get("JAGX_PORT", "8787"))
    host = os.environ.get("JAGX_HOST", "127.0.0.1")
    server = ThreadingHTTPServer((host, port), JagXHandler)
    print(f"JagX AI 2.9 Studio server listening at http://{host}:{port} (model: {ENGINE.info.get('model_file', 'none')}, params: {ENGINE.info.get('params', 0):,})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
