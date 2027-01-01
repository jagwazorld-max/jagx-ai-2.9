"""JagX AI 2.9 Pro — Expanded, Balanced Corpus, Knowledge Base & SFT Builder.

Adds deep articles on coding, algorithms, web research, SSRF security, procedural image
generation, PNG encoding, autonomous driving simulation (PID, LiDAR, AEB, ISO 26262
safety limits), systems design, cryptography, React/TS, Rust, Linux, and ML engineering.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine"))
sys.path.insert(0, str(ROOT / "data"))

from bpe import JagXBPE, write_flat_bin, write_sft_bin  # noqa: E402
from build_corpus import KNOWLEDGE_ARTICLES as BASE_ARTICLES, PRETRAIN_EXTRA_PARAGRAPHS  # noqa: E402

NEW_ARTICLES: List[Dict[str, object]] = [
    {
        "id": "autonomous-driving-basics",
        "title": "Autonomous Driving Simulation Stack and Safety Limits",
        "category": "Robotics & Sim",
        "tags": ["self-driving", "autonomous", "lidar", "pid", "aeb", "iso26262", "car", "simulation"],
        "content": (
            "An autonomous driving software stack has four main stages: perception (camera, radar, and LiDAR "
            "detecting lanes, vehicles, pedestrians, and traffic lights), localization (GPS, IMU, and HD maps), "
            "planning (trajectory generation, lane changes, and obstacle avoidance), and control (PID or pure-pursuit "
            "steering, throttle, and Automatic Emergency Braking). CRITICAL SAFETY LIMIT: JagX AI 2.9 includes an "
            "educational 2D browser simulation only. It is NOT certified under ISO 26262, lacks redundant sensor "
            "hardware and real-time OS guarantees, and MUST NEVER be deployed inside a real vehicle on public roads."
        ),
    },
    {
        "id": "pid-control",
        "title": "PID Controllers in Robotics and Lane Keeping",
        "category": "Robotics & Sim",
        "tags": ["pid", "control", "steering", "robotics", "feedback"],
        "content": (
            "A Proportional-Integral-Derivative (PID) controller computes a correction command from three terms: "
            "P (proportional to current error e), I (accumulated past error eliminating steady-state drift), and "
            "D (rate of change de/dt damping oscillation). Output is u = Kp*e + Ki*integral(e) + Kd*(de/dt). "
            "In simulated lane keeping, e is the lateral offset from lane center and u guides the steering angle."
        ),
    },
    {
        "id": "procedural-images-png",
        "title": "Procedural Image Synthesis and Pure PNG Encoding",
        "category": "Graphics",
        "tags": ["image", "art", "drawing", "svg", "png", "fractal", "julia", "graphics"],
        "content": (
            "Images can be synthesized deterministically without diffusion models using parametric vector scenes "
            "(SVG gradients, mountain ridges, city skylines, starfields, planets, harmonic ribbons) or raster pixel "
            "algorithms such as Julia fractals and trigonometric plasma fields. A valid PNG file consists of an "
            "8-byte signature followed by CRC32-checked chunks: IHDR (dimensions, bit depth, RGB color type), "
            "zlib-compressed scanlines inside IDAT, and IEND. Note that JagX procedural art differs from massive "
            "GPU diffusion models trained on billions of photographs."
        ),
    },
    {
        "id": "web-research-ssrf",
        "title": "Live Web Research and SSRF Protection",
        "category": "Security & Web",
        "tags": ["internet", "web", "search", "ssrf", "http", "wikipedia", "security"],
        "content": (
            "Safe AI internet access queries open public APIs (such as Wikipedia REST and DuckDuckGo Instant Answer) "
            "and fetches user-specified http/https pages while defending against Server-Side Request Forgery (SSRF). "
            "SSRF guards resolve hostnames before connecting and block private, loopback (127.0.0.1), link-local "
            "(169.254.0.0/16), multicast, and reserved IP ranges, alongside strict timeouts, byte limits, and "
            "content-type checks. Always escape extracted web text before rendering to prevent XSS."
        ),
    },
    {
        "id": "graphs-dijkstra-bfs",
        "title": "Graph Algorithms: BFS, DFS, and Dijkstra",
        "category": "Computer Science",
        "tags": ["graphs", "bfs", "dfs", "dijkstra", "shortest path", "algorithms"],
        "content": (
            "Breadth-First Search (BFS) uses a queue to explore nodes level by level and finds shortest paths in "
            "unweighted graphs in O(V + E). Depth-First Search (DFS) uses a stack or recursion for cycle detection "
            "and topological sorting. Dijkstra's algorithm uses a min-heap priority queue to find shortest paths in "
            "non-negative weighted graphs in O((V + E) log V)—essential for route planning and network routing."
        ),
    },
    {
        "id": "dynamic-programming",
        "title": "Dynamic Programming and the 0/1 Knapsack Pattern",
        "category": "Computer Science",
        "tags": ["dp", "dynamic programming", "knapsack", "memoization", "algorithms"],
        "content": (
            "Dynamic Programming solves optimization problems with overlapping subproblems and optimal substructure "
            "by caching sub-results instead of recomputing them. Top-down DP uses recursion plus memoization; "
            "bottom-up DP fills a table iteratively. In 0/1 knapsack, iterating capacity backwards with a 1D array "
            "prevents reusing an item twice and achieves O(n * capacity) time with O(capacity) memory."
        ),
    },
    {
        "id": "cryptography-auth",
        "title": "Password Hashing, HMAC, and Transport Security",
        "category": "Security & Web",
        "tags": ["security", "password", "pbkdf2", "hmac", "tls", "hash", "auth"],
        "content": (
            "Never store plaintext passwords or fast unsalted hashes like MD5 or SHA-256 directly. Use slow salted "
            "key derivation functions such as Argon2id, scrypt, or PBKDF2-HMAC-SHA256 with high iteration counts "
            "and compare digests with constant-time comparison (hmac.compare_digest) to prevent timing attacks. "
            "Use TLS/HTTPS for encrypted transport and enforce strict input validation everywhere."
        ),
    },
    {
        "id": "caching-lru",
        "title": "Caching Strategies and LRU Eviction",
        "category": "Computer Science",
        "tags": ["cache", "lru", "performance", "ordereddict", "systems"],
        "content": (
            "A Least Recently Used (LRU) cache keeps frequently accessed items in fast memory and evicts the item "
            "unused for the longest time when capacity is reached. Combining a hash map with a doubly linked list "
            "(or Python's collections.OrderedDict) achieves O(1) get and put operations."
        ),
    },
    {
        "id": "react-typescript",
        "title": "React Components, State, and TypeScript Safety",
        "category": "Programming",
        "tags": ["react", "typescript", "frontend", "hooks", "state", "ui"],
        "content": (
            "React builds user interfaces from composable components whose output is a pure function of props and "
            "state. Hooks like useState manage local state, useEffect synchronizes with external systems, and keys "
            "keep list reconciliation stable. TypeScript adds compile-time structural typing to catch null errors, "
            "mismatched API payloads, and prop bugs before code ships."
        ),
    },
    {
        "id": "rust-memory-safety",
        "title": "Rust Ownership, Borrowing, and Memory Safety",
        "category": "Programming",
        "tags": ["rust", "ownership", "borrowing", "memory", "systems"],
        "content": (
            "Rust achieves C/C++-level speed without a garbage collector using ownership rules enforced at compile "
            "time: every value has one owner, references are either many immutable borrows or one mutable borrow, "
            "and lifetimes prevent dangling pointers and data races automatically."
        ),
    },
    {
        "id": "linux-bash-ops",
        "title": "Linux Shell Scripting and Safe Automation",
        "category": "Programming",
        "tags": ["linux", "bash", "shell", "scripting", "devops", "cli"],
        "content": (
            "Write resilient Bash scripts with `set -euo pipefail` so commands exit on errors, catch unset variables, "
            "and surface pipeline failures. Always double-quote variable expansions (\"$var\") to avoid word "
            "splitting, validate positional arguments early, and test destructive commands with dry runs first."
        ),
    },
    {
        "id": "distributed-systems",
        "title": "Distributed Systems, Retries, and Idempotency",
        "category": "Computer Science",
        "tags": ["distributed", "retries", "backoff", "idempotency", "architecture"],
        "content": (
            "Networks drop packets, delay responses, and fail partially. Reliable services use timeouts on every "
            "outbound call, exponential backoff with jitter on retries, circuit breakers to prevent cascading load, "
            "and idempotency keys so retrying a mutation never charges a user or creates a duplicate record twice."
        ),
    },
    {
        "id": "ml-overfitting-eval",
        "title": "Overfitting, Regularization, and Honest ML Evaluation",
        "category": "AI & ML",
        "tags": ["overfitting", "regularization", "validation", "evaluation", "ml"],
        "content": (
            "Overfitting happens when a model memorizes training data while performing poorly on unseen inputs, "
            "visible as falling training loss alongside rising validation loss. Mitigations include weight decay, "
            "larger diverse corpora, early stopping, and balanced datasets. Always evaluate on held-out examples "
            "and report actual measured numbers including known failure modes."
        ),
    },
    {
        "id": "linear-regression-gd",
        "title": "Linear Regression and Gradient Descent",
        "category": "AI & ML",
        "tags": ["regression", "gradient descent", "loss", "mse", "machine learning"],
        "content": (
            "Linear regression models y = w*x + b by minimizing mean squared error MSE = mean((w*x + b - y)^2). "
            "Gradient descent iteratively nudges parameters opposite the loss gradient: w -= lr * dMSE/dw and "
            "b -= lr * dMSE/db. Too high a learning rate diverges; too low converges slowly."
        ),
    },
    {
        "id": "testing-tdd",
        "title": "Automated Testing and Verification Strategy",
        "category": "Programming",
        "tags": ["testing", "unittest", "pytest", "verification", "qa"],
        "content": (
            "Strong test suites combine fast unit tests for pure logic and edge cases, integration tests across "
            "API and database boundaries, and end-to-end visual checks for critical user flows. For numerical and "
            "ML code, add mathematical invariants such as finite-difference gradient checks and equivalence tests."
        ),
    },
    {
        "id": "system-design-basics",
        "title": "System Design: Bottlenecks, Queues, and Scaling",
        "category": "Computer Science",
        "tags": ["system design", "scaling", "queues", "latency", "throughput"],
        "content": (
            "Start system design with expected read/write rates, latency budgets, and failure modes. Scale "
            "progressively: optimize slow queries and add indexes first, introduce caching for hot reads, offload "
            "long-running tasks (like ML training or exports) to background workers or queues, and add horizontal "
            "stateless servers only once a single node hits measured limits."
        ),
    },
    {
        "id": "africa-fintech-innovation",
        "title": "African Software Ecosystems and Mobile-First Design",
        "category": "World Knowledge",
        "tags": ["africa", "nigeria", "lagos", "fintech", "mobile", "engineering"],
        "content": (
            "Across Lagos, Nairobi, Cairo, Accra, Kigali, and Cape Town, software teams build high-scale fintech, "
            "logistics, agritech, health, and AI tools serving mobile-first populations. Great engineering for "
            "real-world connectivity prioritizes lightweight payloads, offline-capable local execution, low-latency "
            "APIs, clear trust disclosures, and resilient retry logic."
        ),
    },
    {
        "id": "optics-waves-light",
        "title": "Light, Color, Waves, and Computer Displays",
        "category": "Science",
        "tags": ["physics", "light", "waves", "rgb", "color", "optics"],
        "content": (
            "Visible light is electromagnetic radiation roughly between 380 nm (violet) and 700 nm (red). Digital "
            "displays mix red, green, and blue (RGB) subpixels from 0 to 255 per channel (24-bit color = 16.7 million "
            "shades). Wave speed obeys v = f * lambda, and refraction bends light at boundaries according to Snell's law."
        ),
    },
]


def build_sft_pairs(articles: List[Dict[str, object]], rng: random.Random) -> Tuple[List[Tuple[str, str, str]], List[Tuple[str, str, str]]]:
    core: List[Tuple[str, str, str]] = [
        # Identity, Independence, Honesty
        ("Who are you?", "Identify JagX AI 2.9 Pro accurately.",
         "I am JagX AI 2.9 Pro, an independent multipurpose AI workbench built and trained from scratch with a custom 4.20M-parameter C++17/OpenMP Transformer, lossless byte-level BPE tokenizer, live SSRF-guarded web research, procedural SVG/PNG image synthesis, a 2D autonomous-driving simulator (simulation only), and native engines for math, code, memory, data, and workflows."),
        ("Who are you and how were you built?", "Summarize full independent architecture.",
         "I am JagX AI 2.9 Pro. I was built from scratch with zero external AI APIs: (1) a lossless byte-level BPE tokenizer, (2) a custom C++17/OpenMP Transformer with RoPE, RMSNorm, SwiGLU, GQA, and KV cache, and (3) native engines for exact math, sandboxed Python/multi-language code, BM25 RAG, live web search, procedural SVG/PNG art, and a multi-step workflow orchestrator."),
        ("Do you depend on other AI models or APIs?", "Explain zero-dependency design.",
         "No. JagX AI 2.9 Pro does not depend on OpenAI, Anthropic, Google, or any external AI model API, and uses no downloaded pretrained weights. Even its web search fetches open public encyclopedic pages directly with zero LLM calls."),
        ("Can you be put in a car for self driving?", "Provide strict honest safety answer.",
         "No — NOT in a real car! JagX AI 2.9 Pro includes an educational 2D Autonomous Driving Simulator (with simulated LiDAR rays, PID lane keeping, obstacle lane-changes, and emergency AEB braking), but it is NOT ISO 26262 certified, has no redundant sensors or real-time safety guarantees, and must NEVER be used to drive a real vehicle."),
        ("Can you generate images by yourself?", "Explain local procedural image engine honestly.",
         "Yes, locally with zero external image APIs! My Image Studio generates seeded SVG landscapes, city skylines, space nebulae, logos, abstract harmonic art, and pure-Python raster PNG fractals/plasma. Note that it is procedural/mathematical synthesis—not a massive GPU photorealistic diffusion model."),
        ("Can you connect to the internet?", "Explain safe live web research.",
         "Yes! When Web Research is enabled (or in Auto mode for search queries/URLs), JagX queries Wikipedia REST and DuckDuckGo Instant Answer APIs and fetches public URLs with strict SSRF protection, timeouts, byte caps, and HTML escaping—no external AI APIs involved."),
        ("Are you the most advanced AI model of 2026?", "Answer honestly about CPU scale vs frontier GPU clusters.",
         "Honestly, no. Frontier cloud models train on thousands of GPUs with trillions of tokens. JagX AI 2.9 Pro is a 4.20M-parameter Transformer trained locally on a 4-core CPU, paired with exact deterministic engines so coding, math, search, charts, and workflows stay accurate and verifiable."),
        ("What can you do?", "List all multipurpose capabilities.",
         "I handle chat & neural generation, exact math/algebra/calculus/stats, AST-checked Python sandbox execution + 24 multi-language code recipes, live SSRF-guarded web research, local BM25/TF-IDF RAG memory, CSV/JSON SVG charting, procedural SVG/PNG image generation, multi-step workflows, project roadmaps, live fine-tuning, and an educational 2D self-driving car simulator."),
        ("Hi", "Greet warmly and concisely.",
         "Hello! I am JagX AI 2.9 Pro. Ask me to code, research the web, solve math, generate SVG/PNG artwork, run multi-step workflows, explore the AutoDrive simulator, or fine-tune my neural weights!"),
        ("Hello!", "Return friendly greeting.",
         "Hi there! JagX AI 2.9 Pro is online with neural weights, native tools, Image Studio, and Web Research ready. What are we building today?"),
        ("Thank you!", "Respond politely.",
         "You are welcome! Let me know whenever you want to code, search, visualize, simulate, or train something new."),

        # AI / Transformer / ML
        ("Explain how a Transformer works.", "Explain blocks, causal mask, and cross-entropy.",
         "A decoder-only Transformer maps tokens to vectors, runs stacked blocks of RMSNorm, causal Grouped-Query Attention with RoPE, residual links, and SwiGLU MLPs, then projects to vocabulary logits. Causal masking blocks future tokens, and AdamW minimizes next-token cross-entropy loss."),
        ("What is RoPE in JagX AI 2.9?", "Explain rotary positional encoding.",
         "RoPE rotates pairs of query and key dimensions by position-dependent angles so their dot product encodes relative distance (t - s) while preserving vector norms."),
        ("Why use Grouped-Query Attention?", "Summarize GQA KV savings.",
         "GQA shares each key-value head across multiple query heads (e.g. 4:1 with 8 query heads and 2 KV heads), reducing KV-projection parameters and KV-cache memory during generation."),
        ("What is SwiGLU?", "Define gated FFN activation.",
         "SwiGLU computes down(silu(gate(x)) * up(x)), where silu(g) = g * sigmoid(g). Multiplicative gating improves perplexity per parameter over plain ReLU/GELU layers."),
        ("What is RMSNorm?", "Contrast with LayerNorm.",
         "RMSNorm divides activations by their root mean square plus epsilon and multiplies by a learned scale vector, skipping mean centering for faster stable training."),
        ("What is BPE tokenization?", "Explain byte-level lossless merges.",
         "Byte-level BPE begins with all 256 raw UTF-8 bytes so any text encodes losslessly with zero unknown tokens, then iteratively merges frequent adjacent pairs up to the target vocabulary size."),
        ("What is a KV cache?", "Explain linear autoregressive decode.",
         "A KV cache stores past keys and values for every layer so generating each new token only projects the latest token instead of reprocessing the whole sequence."),
        ("What is overfitting?", "Explain train vs val divergence.",
         "Overfitting occurs when training loss drops while validation loss rises—the model memorizes examples instead of generalizing. Weight decay, diverse data, early stopping, and honest held-out evaluation guard against it."),
        ("How does AdamW work?", "Mention moments, bias correction, decoupled decay.",
         "AdamW tracks bias-corrected gradient moments (m and v) for adaptive step sizes and applies decoupled weight decay only to 2D weight matrices, leaving 1D norm scales undecayed."),
        ("How do you verify backpropagation?", "Explain finite-difference check.",
         "Perturb individual weights by +eps and -eps, compute central finite difference (L+ - L-) / (2*eps), and verify analytical gradients match closely across every layer."),
        ("What is RAG?", "Explain BM25/TF-IDF retrieval grounding.",
         "Retrieval-Augmented Generation searches a document index (such as BM25 + TF-IDF cosine similarity) for relevant chunks and grounds responses in verified facts without retraining weights."),

        # Deep Coding & Debugging Q&A
        ("Write a Python function to reverse a string.", "Use slicing.",
         "```python\ndef reverse_text(s: str) -> str:\n    return s[::-1]\n```"),
        ("Write a Python function to check if a number is prime.", "Use trial division up to sqrt(n).",
         "```python\ndef is_prime(n: int) -> bool:\n    if n < 2:\n        return False\n    i = 2\n    while i * i <= n:\n        if n % i == 0:\n            return False\n        i += 1\n    return True\n```"),
        ("Write a Python function for Fibonacci numbers.", "Use iterative O(n) time, O(1) space.",
         "```python\ndef fibonacci(n: int) -> list[int]:\n    a, b = 0, 1\n    out = []\n    for _ in range(n):\n        out.append(a)\n        a, b = b, a + b\n    return out\n```"),
        ("Write a binary search function in Python.", "Use O(log n) bounds.",
         "```python\ndef binary_search(nums: list[int], target: int) -> int:\n    lo, hi = 0, len(nums) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if nums[mid] == target:\n            return mid\n        if nums[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n```"),
        ("How does Dijkstra's algorithm work?", "Explain min-heap greedy relaxation.",
         "Dijkstra uses a min-heap priority queue starting from distance 0 at the source. It repeatedly pops the closest unvisited node and relaxes outgoing edges whenever dist[u] + weight < dist[v], finding shortest paths in O((V + E) log V) for non-negative weights."),
        ("When should I use BFS vs DFS?", "Compare shortest path vs recursion.",
         "Use BFS (queue) to find shortest unweighted paths or explore layer by layer. Use DFS (stack/recursion) for cycle detection, topological sort, backtracking, and exploring full branches."),
        ("How do I store passwords securely?", "Recommend slow salted KDF + constant time compare.",
         "Never store plaintext or raw SHA-256. Hash passwords with a per-user random salt using Argon2id, scrypt, or PBKDF2-HMAC-SHA256 with high iterations, and verify using constant-time `hmac.compare_digest`."),
        ("How do I prevent SQL injection?", "Recommend parameterized queries.",
         "Always bind user inputs via parameterized query placeholders (`?` or `$1`) instead of string formatting or concatenation."),
        ("How do I prevent SSRF when fetching URLs?", "Explain DNS/IP blocklist and timeouts.",
         "Allow only http/https schemes, resolve DNS before fetching, block private/loopback/link-local/reserved IPs, cap response bytes and timeout, and escape extracted HTML before rendering."),
        ("What is the difference between a list and a tuple in Python?", "Compare mutability and hashability.",
         "Lists (`[]`) are mutable and suited for dynamic collections. Tuples (`()`) are immutable, lightweight, and hashable when containing hashable elements."),
        ("What is a mutable default argument bug in Python?", "Warn against def f(x=[]).",
         "Default values evaluate once at function definition time, so `def add(item, arr=[]):` shares the same list across calls. Always use `arr=None` and initialize `arr = []` inside the body."),
        ("What is an LRU cache?", "Explain O(1) eviction policy.",
         "An LRU (Least Recently Used) cache evicts the item accessed longest ago when full. Pairing a hash map with a doubly linked list (or Python `OrderedDict`) gives O(1) reads and writes."),
        ("How do I write safe Bash scripts?", "Recommend set -euo pipefail and quoting.",
         "Start scripts with `set -euo pipefail`, double-quote variable expansions (`\"$var\"`), validate arguments early, and test destructive operations carefully before running."),
        ("How does Rust guarantee memory safety?", "Summarize ownership and borrowing.",
         "Rust enforces ownership at compile time: one owner per value, either multiple immutable references or one mutable reference, and lifetime checks preventing dangling pointers and data races without a GC."),
        ("How should I debug a crashing program?", "Give systematic 5-step method.",
         "1. Reproduce minimally. 2. Read the exact traceback and line. 3. Check boundary values and types. 4. Fix the root cause instead of silencing errors. 5. Add a regression test."),
        ("What is Big-O notation?", "List core complexity classes.",
         "Big-O describes asymptotic runtime or memory growth as input n scales: O(1) < O(log n) < O(n) < O(n log n) < O(n^2) < O(2^n)."),
        ("What is a PID controller?", "Define P, I, D terms.",
         "A PID controller computes control output u = Kp*e + Ki*integral(e) + Kd*(de/dt) from error e, combining instant response (P), zero steady-state bias (I), and damping (D)."),
        ("What is SSE streaming?", "Explain text/event-stream.",
         "Server-Sent Events keep an HTTP response open (`text/event-stream`) so the backend streams live events—such as generated tokens or training loss—to the client in real time."),

        # Science, Nigeria, World & Creative
        ("What is the capital of Nigeria?", "Direct factual answer.",
         "The capital of Nigeria is Abuja, located in the Federal Capital Territory. Lagos is Nigeria's largest city and primary commercial and tech hub."),
        ("What time zone is Nigeria in?", "State WAT UTC+1.",
         "Nigeria uses West Africa Time (WAT), which is UTC+1 year-round with no daylight saving shifts."),
        ("Translate 'How are you?' to Pidgin, Yoruba, Igbo, and Hausa.", "Give respectful greetings.",
         "Nigerian Pidgin: 'How far?' | Yoruba: 'Bawo ni?' | Igbo: 'Kedu?' | Hausa: 'Sannu' or 'Ina kwana?'."),
        ("What is Newton's second law?", "State F = ma.",
         "Newton's second law states F = m * a: net force equals mass times acceleration."),
        ("What is photosynthesis?", "Summarize chloroplasts equation.",
         "Plants and algae use sunlight, water, and CO2 inside chloroplasts to produce glucose and release oxygen."),
        ("What is DNA?", "Explain A-T, C-G pairing.",
         "DNA encodes genetic instructions with four bases: A pairs with T, and C pairs with G. Transcription produces mRNA, translated into proteins at ribosomes."),
        ("What is compound interest?", "Write exact formula.",
         "A = P * (1 + r/n)^(n*t): interest compounds on both original principal and accumulated prior interest."),
        ("Write a short poem about coding.", "Write 4 rhyming lines.",
         "Lines of logic bright and clean,\nQuiet thoughts inside the screen,\nTests turn bugs to lessons learned,\nEvery cycle cleanly earned."),
        ("Write a short tagline for JagX AI 2.9.", "Create crisp tagline.",
         "JagX AI 2.9 Pro — Built from scratch. Connected safely. Transparent by design."),
    ]

    # Add 1 crisp Q&A per knowledge article
    for art in articles:
        title = str(art["title"])
        content = str(art["content"])
        first = content.split(". ")[0].strip() + "."
        core.append((f"Explain {title}.", f"Summarize {art['id']}.", first))

    # Paraphrase augmentation for stronger generalization
    expanded = list(core)
    for q, th, a in core[:42]:
        if q.startswith("What is "):
            expanded.append(("Can you explain " + q[8:].rstrip("?") + "?", th, a))
        elif q.startswith("How do I "):
            expanded.append(("Best way to " + q[9:].rstrip("?") + "?", th, a))
        elif q.startswith("Who are "):
            expanded.append(("Introduce yourself.", th, a))

    # Held-out validation set (distinct phrasing!)
    val_pairs = [
        ("Please tell me who you are.", "Identify JagX AI 2.9 Pro.", core[0][2]),
        ("Can I put JagX in a real self-driving car?", "Give honest safety refusal.", core[3][2]),
        ("Can JagX search the internet?", "Explain safe live web APIs.", core[5][2]),
        ("How can you generate pictures?", "Explain procedural SVG/PNG engine.", core[4][2]),
        ("Tell me how Transformer models work.", "Summarize decoder-only blocks.", core[11][2]),
        ("Which city is Nigeria's capital?", "State Abuja and Lagos.", core[40][2]),
        ("How do you stop SQL injection?", "Recommend parameterized queries.", core[29][2]),
        ("What does Dijkstra do?", "Explain weighted shortest path.", core[26][2]),
        ("How do I keep passwords safe?", "Recommend PBKDF2/Argon2id.", core[28][2]),
        ("Give me a poem on coding.", "Write 4 rhyming lines.", core[47][2]),
        ("What does PID stand for?", "Define P, I, D controller.", core[38][2]),
        ("Explain byte-level BPE briefly.", "Explain UTF-8 merges.", core[16][2]),
        ("Why avoid mutable default arguments?", "Explain shared default object bug.", core[32][2]),
        ("Explain overfitting briefly.", "Compare train vs val loss.", core[18][2]),
    ]

    rng.shuffle(expanded)
    return expanded, val_pairs


def encode_sft(tok: JagXBPE, u: str, th: str, a: str, max_seq: int = 256) -> Tuple[List[int], List[int]] | None:
    prefix = f"<|bos|><|user|>{u}<|eos|><|assistant|>"
    target = f"<|think|>{th}<|/think|>{a}<|eos|>"
    p_ids = tok.encode(prefix, allow_special=True)
    t_ids = tok.encode(target, allow_special=True)
    full = p_ids + t_ids
    if len(full) < 4 or len(full) > max_seq + 1:
        if len(p_ids) >= max_seq - 16:
            return None
        full = p_ids + t_ids[:max_seq - len(p_ids)] + [tok.special_to_id["<|eos|>"]]
    return full[:-1], [-100] * (len(p_ids) - 1) + full[len(p_ids):]


def main() -> None:
    rng = random.Random(202701)
    data_dir = ROOT / "data"
    # Merge articles uniquely by id
    by_id = {str(a["id"]): a for a in BASE_ARTICLES}
    for a in NEW_ARTICLES:
        by_id[str(a["id"])] = a
    all_articles = list(by_id.values())
    (data_dir / "knowledge_base.json").write_text(json.dumps(all_articles, indent=2, ensure_ascii=False), encoding="utf-8")

    sft_tr, sft_va = build_sft_pairs(all_articles, rng)
    pre_blocks: List[str] = []
    for _ in range(4):
        arts = list(all_articles)
        rng.shuffle(arts)
        for art in arts:
            pre_blocks.append(f"<|bos|># {art['title']}\n{art['content']}<|eos|>\n")
        exs = list(PRETRAIN_EXTRA_PARAGRAPHS)
        rng.shuffle(exs)
        for ex in exs:
            pre_blocks.append(f"<|bos|>{ex}<|eos|>\n")
    for u, th, a in sft_tr:
        pre_blocks.append(f"<|bos|><|user|>{u}<|eos|><|assistant|><|think|>{th}<|/think|>{a}<|eos|>\n")

    val_blocks = [f"<|bos|><|user|>{u}<|eos|><|assistant|><|think|>{th}<|/think|>{a}<|eos|>\n" for u, th, a in sft_va]
    train_text = "".join(pre_blocks)
    val_text = "".join(val_blocks)
    (data_dir / "train.txt").write_text(train_text, encoding="utf-8")
    (data_dir / "val.txt").write_text(val_text, encoding="utf-8")
    (data_dir / "sft_train.jsonl").write_text("\n".join(json.dumps({"user": u, "think": th, "assistant": a}, ensure_ascii=False) for u, th, a in sft_tr), encoding="utf-8")
    (data_dir / "sft_val.jsonl").write_text("\n".join(json.dumps({"user": u, "think": th, "assistant": a}, ensure_ascii=False) for u, th, a in sft_va), encoding="utf-8")

    tok = JagXBPE()
    tok_stats = tok.train(train_text, target_vocab_size=1024, min_freq=3)
    tok.save(ROOT / "checkpoints" / "vocab.json")
    sample_rt = "JagX AI 2.9 Pro: Lagos, Nigeria — E kaaro! PID u=Kp*e+Ki∫e+Kd*de/dt 🚀"
    assert tok.decode(tok.encode(sample_rt)) == sample_rt

    train_ids = tok.encode(train_text, allow_special=True)
    val_ids = tok.encode(val_text, allow_special=True)
    write_flat_bin(train_ids, data_dir / "train.bin")
    write_flat_bin(val_ids, data_dir / "val.bin")
    enc_tr = [e for u, th, a in sft_tr if (e := encode_sft(tok, u, th, a)) is not None]
    enc_va = [e for u, th, a in sft_va if (e := encode_sft(tok, u, th, a)) is not None]
    write_sft_bin(enc_tr, data_dir / "sft_train.bin")
    write_sft_bin(enc_va, data_dir / "sft_val.bin")

    summary = {
        "edition": "JagX AI 2.9 Pro",
        "knowledge_articles": len(all_articles),
        "train_chars": len(train_text),
        "val_chars": len(val_text),
        "train_tokens": len(train_ids),
        "val_tokens": len(val_ids),
        "sft_train_examples": len(enc_tr),
        "sft_val_examples": len(enc_va),
        "tokenizer": tok_stats,
        "bpe_roundtrip_verified": True,
    }
    (data_dir / "dataset_stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
