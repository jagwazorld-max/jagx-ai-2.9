# JagX AI 2.9 Pro — Independent From-Scratch Neural Studio

**JagX AI 2.9 Pro** is an independent, zero-API multipurpose AI workbench built and trained from scratch — with **no external LLM APIs**, **no downloaded pretrained weights**, and **no ML framework dependencies**.

## Live Features
- **Custom C++17 / OpenMP Transformer (`engine/jagx_train.cpp`)** — **4,197,632 parameters (4.20M)** with **RoPE**, **RMSNorm**, **SwiGLU**, **Grouped-Query Attention (GQA 8:2)**, weight tying, **KV-cache** decoding, hand-written analytical backprop (verified via central finite-difference gradient check), AdamW, cosine LR decay, and int8 browser export.
- **Lossless Byte-Level BPE Tokenizer (`engine/bpe.py`)** — 10 special tokens + 256 raw UTF-8 bytes + 758 learned merges (`vocab_size=1024`).
- **Upgraded Coding Engine (`native_tools/code_engine.py`)** — 24+ verified multi-language recipes (Python, JS, React/JSX, SQL, C++, Rust, Bash, HTML), AST static bug detector (catches mutable default arguments, bare `except:`, `== None`), and isolated subprocess Python sandbox (`RLIMIT_CPU`, `RLIMIT_AS`, blocked imports, timeout).
- **Live Internet Research (`native_tools/web_engine.py`)** — SSRF-guarded search across Wikipedia REST & DuckDuckGo Instant Answer APIs plus public URL reading (blocks loopback/private/link-local IPs, enforces timeouts & size caps, strips HTML safely).
- **Procedural Image & Artwork Studio (`native_tools/image_engine.py`)** — Deterministic seeded SVG landscapes, cyberpunk skylines, space nebulae, logos, abstract waves, plus a pure-Python stdlib **PNG rasterizer** for Julia fractals and plasma waves (zero external image/diffusion APIs).
- **Multi-Step Complex Workflow Orchestrator (`native_tools/workflow_engine.py`)** — Chains Web Research + Exact Math + Code Sandbox + Visual/Image Studio + Phased Planner for compound prompts.
- **2D Autonomous Driving Simulation Lab (`web/driving_sim.js`)** — Interactive browser simulator with 7-ray simulated LiDAR, PID lane-keeping steering, traffic-light perception, obstacle lane changes, and AEB emergency braking.
- **Local Hybrid RAG Memory (`native_tools/knowledge_engine.py`)** — Pure-Python BM25 + TF-IDF cosine search across 52 built-in articles + user-uploaded notes.
- **Live Fine-Tuning Neural Lab** — Add custom Q&A pairs, run real C++ AdamW SFT backpropagation in the background, watch live loss curves drop, and hot-reload updated weights.
- **Standalone Browser Runtime (`web/jagx_browser_runtime.js` & `exports/site/index.html`)** — Executes the exported int8-quantized JagX-2.9 Pro weights directly in JavaScript (`Float32Array`) with zero backend required!

## Honesty, Scope & Safety Disclosures
1. **Compute Scale:** Frontier commercial LLMs and diffusion image generators train on thousands of GPUs with trillions of tokens/images. **JagX AI 2.9 Pro** is genuinely trained on a **4-core CPU** in minutes at **4.20M parameters**, paired with deterministic native engines. All benchmarks are measured directly on this machine.
2. **Image Synthesis:** Procedural vector/math synthesis (`SVG` and fractal/plasma `PNG`) — NOT a photorealistic diffusion model.
3. **Self-Driving Safety:** The **AutoDrive Sim** tab is strictly an **educational 2D simulation**. It is **NOT ISO 26262 certified**, has no redundant hardware sensors or real-time OS guarantees, and **MUST NEVER be deployed inside a real vehicle**.

## Quick Start
```bash
# 1. Compile the C++17 / OpenMP engine
make -C engine -j4

# 2. Verify gradients & KV-cache equivalence
./engine/jagx_engine --grad-check

# 3. Rebuild expanded corpus & tokenizer (optional)
python3 data/build_corpus_pro.py

# 4. Run full benchmark suite (22 checks + neural validation)
python3 native_tools/evaluator.py

# 5. Launch JagX AI 2.9 Pro Studio
python3 server.py
# Open http://127.0.0.1:8787
```

## Static GitHub Pages Bundle
The self-contained browser build lives at `docs/index.html` (and `exports/site/index.html`). It runs int8-quantized JagX-2.9 Pro weights, BPE tokenization, BM25 search, math, SVG/flowchart art, and the 2D AutoDrive simulator entirely client-side!
