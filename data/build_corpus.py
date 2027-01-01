"""Builds the original, curated JagX AI 2.9 pretraining corpus, SFT instruction dataset,
validation splits, and BM25/TF-IDF local knowledge base.

Zero external APIs, zero downloaded pretrained data — 100% original curated content.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine"))
from bpe import JagXBPE, write_flat_bin, write_sft_bin  # noqa: E402

KNOWLEDGE_ARTICLES: List[Dict[str, object]] = [
    {
        "id": "jagx-identity",
        "title": "JagX AI 2.9 Architecture and Identity",
        "category": "JagX AI",
        "tags": ["jagx", "identity", "architecture", "transformer", "independent"],
        "content": (
            "JagX AI 2.9 is an independent, multipurpose AI workbench built and trained from scratch "
            "without relying on third-party AI APIs or downloaded pretrained weights. Its neural core "
            "is a modern decoder-only Transformer written in C++17 with OpenMP parallelization and SIMD "
            "auto-vectorization. It uses Rotary Positional Embeddings (RoPE), RMSNorm, SwiGLU feed-forward "
            "layers, Grouped-Query Attention (GQA), weight tying between token embeddings and the output "
            "projection, KV-cache autoregressive decoding, and AdamW optimization with cosine learning-rate decay. "
            "For tokenization, JagX AI 2.9 uses a lossless byte-level BPE tokenizer trained from scratch with "
            "special chat and reasoning markers. To handle exact computation reliably on CPU hardware, JagX "
            "combines the trained neural model with native deterministic engines for exact mathematics, "
            "sandboxed Python execution, local BM25/TF-IDF memory retrieval, CSV/JSON data analysis, SVG/HTML "
            "visual generation, and structured planning."
        ),
    },
    {
        "id": "jagx-honest-limits",
        "title": "JagX AI 2.9 Scope, Compute Scale, and Transparency",
        "category": "JagX AI",
        "tags": ["transparency", "benchmarks", "limits", "honesty", "cpu"],
        "content": (
            "Transparency is a core principle of JagX AI 2.9. Frontier commercial language models are trained "
            "on thousands of GPUs over months using trillions of tokens. JagX AI 2.9 is trained locally on a "
            "4-core CPU machine in minutes with approximately 2.5 million parameters and a compact curated corpus. "
            "Because of that compute scale, its pure neural weights cannot match trillion-parameter cloud models "
            "on broad open-domain world knowledge or long-horizon reasoning. Every metric shown in the Benchmarks "
            "tab—including finite-difference gradient checks, KV-cache equivalence error, validation perplexity, "
            "and native tool pass rates—is genuinely measured on this machine. The web studio clearly labels "
            "whether an answer comes from neural weights, deterministic native engines, or a hybrid trace."
        ),
    },
    {
        "id": "transformer-overview",
        "title": "How Decoder-Only Transformers Work",
        "category": "AI & ML",
        "tags": ["transformer", "attention", "llm", "deep learning", "nlp"],
        "content": (
            "A decoder-only Transformer predicts the next token in a sequence given all previous tokens. "
            "First, integer token IDs are mapped to dense vectors using an embedding table. Next, a stack "
            "of identical blocks applies pre-normalization, causal multi-head self-attention, a residual "
            "connection, a second normalization, a gated feed-forward network, and another residual connection. "
            "Causal masking ensures position t only attends to positions 0 through t, preventing information "
            "leakage from future tokens. After the final block, RMSNorm stabilizes activations and a linear "
            "projection maps hidden states to vocabulary logits. During training, cross-entropy loss compares "
            "predicted logits with the true next tokens, and backpropagation computes exact gradients to update "
            "all parameters via AdamW."
        ),
    },
    {
        "id": "rope-explained",
        "title": "Rotary Positional Embeddings (RoPE)",
        "category": "AI & ML",
        "tags": ["rope", "positions", "embeddings", "attention"],
        "content": (
            "Rotary Positional Embeddings encode token position directly inside query and key vectors "
            "by rotating pairs of coordinates by an angle proportional to the token index and inverse "
            "wavelength frequency. When computing the dot product between a rotated query at position t "
            "and a rotated key at position s, the result naturally depends on the relative offset (t - s). "
            "RoPE avoids adding fixed position vectors to embeddings, generalizes smoothly across sequence "
            "lengths within context, and preserves vector norms because rotation matrices are orthogonal."
        ),
    },
    {
        "id": "gqa-explained",
        "title": "Grouped-Query Attention (GQA) and KV Cache",
        "category": "AI & ML",
        "tags": ["gqa", "kv-cache", "attention", "inference", "speed"],
        "content": (
            "Grouped-Query Attention shares each key and value head across multiple query heads. For example, "
            "with 6 query heads and 2 key-value heads, each KV head serves a group of 3 query heads. This cuts "
            "KV-projection parameters and KV-cache memory by a factor of three while keeping expressive query "
            "diversity. During autoregressive generation, caching past K and V vectors avoids recomputing earlier "
            "tokens at every step, reducing generation complexity per new token from quadratic to linear in context length."
        ),
    },
    {
        "id": "swiglu-rmsnorm",
        "title": "RMSNorm and SwiGLU Feed-Forward Networks",
        "category": "AI & ML",
        "tags": ["rmsnorm", "swiglu", "silu", "normalization", "mlp"],
        "content": (
            "RMSNorm normalizes a vector by dividing by its root mean square plus a small epsilon and multiplying "
            "by a learned scale vector, skipping mean centering to reduce computation while keeping training stable. "
            "SwiGLU replaces a standard single-activation MLP with two parallel projections: a gate path passed "
            "through SiLU (x * sigmoid(x)) and an up-projection path multiplied element-wise before a down-projection. "
            "This multiplicative gating lets the network route features dynamically and consistently improves "
            "language modeling perplexity per parameter."
        ),
    },
    {
        "id": "bpe-tokenization",
        "title": "Byte-Level Byte-Pair Encoding (BPE)",
        "category": "AI & ML",
        "tags": ["bpe", "tokenizer", "utf8", "subword", "nlp"],
        "content": (
            "Byte-Pair Encoding starts with raw UTF-8 bytes as base tokens so that any Unicode character, symbol, "
            "accent, or code token can be represented losslessly with zero unknown tokens. On a training corpus, "
            "BPE repeatedly finds the most frequent adjacent pair of tokens and merges them into a new token ID "
            "until reaching the target vocabulary size. Common words and English suffixes compress into single tokens, "
            "shortening sequences and allowing a fixed context window to cover more text."
        ),
    },
    {
        "id": "adamw-cosine",
        "title": "AdamW Optimizer, Gradient Clipping, and Cosine Schedule",
        "category": "AI & ML",
        "tags": ["adamw", "optimizer", "learning-rate", "training", "backpropagation"],
        "content": (
            "AdamW tracks exponential moving averages of gradients (first moment m) and squared gradients "
            "(second moment v) with bias correction to adapt step sizes per parameter. Unlike classic L2 regularization, "
            "AdamW decouples weight decay so 2D weight matrices shrink smoothly without distorting adaptive variance "
            "estimates; 1D normalization scales typically receive zero weight decay. Gradient clipping caps the global "
            "L2 norm to prevent exploding updates. A linear warmup raises the learning rate safely from zero, "
            "followed by cosine decay down to a small minimum learning rate for stable convergence."
        ),
    },
    {
        "id": "rag-bm25",
        "title": "Retrieval-Augmented Generation (RAG) and BM25",
        "category": "AI & ML",
        "tags": ["rag", "bm25", "tfidf", "search", "memory"],
        "content": (
            "Retrieval-Augmented Generation grounds responses by searching an external or local document store "
            "for relevant chunks before composing an answer. BM25 scores documents by balancing term frequency "
            "saturation (parameter k1), document length normalization (parameter b), and inverse document frequency "
            "(IDF). Combining BM25 with TF-IDF cosine similarity lets a local AI recall uploaded notes, manuals, "
            "and facts accurately without retraining the neural weights on every update."
        ),
    },
    {
        "id": "python-basics",
        "title": "Python Programming Essentials",
        "category": "Programming",
        "tags": ["python", "coding", "functions", "lists", "dicts", "async"],
        "content": (
            "Python emphasizes readability, dynamic typing, and rich standard libraries. Core building blocks "
            "include lists for ordered mutable sequences, tuples for immutable records, sets for unique membership, "
            "and dictionaries for fast hash-table lookup. List comprehensions write concise transformations, "
            "context managers (with statements) ensure files and sockets close safely, and type hints improve "
            "maintainability. Use dataclasses for structured data, pathlib for cross-platform paths, and pytest "
            "or unittest for automated verification."
        ),
    },
    {
        "id": "javascript-web",
        "title": "Modern JavaScript, HTML, and CSS",
        "category": "Programming",
        "tags": ["javascript", "html", "css", "frontend", "web", "dom"],
        "content": (
            "Modern web applications separate semantic structure (HTML5), visual styling (CSS Grid, Flexbox, "
            "custom properties), and interactive logic (ES modules, async/await, Fetch API, EventSource for SSE). "
            "Accessible interfaces use proper button and label semantics, sufficient color contrast, keyboard "
            "navigation, and responsive layouts that adapt smoothly from phones to wide desktop monitors. "
            "TypedArrays and Float32Array enable numeric computing and neural inference directly in the browser."
        ),
    },
    {
        "id": "sql-databases",
        "title": "SQL and Relational Database Design",
        "category": "Programming",
        "tags": ["sql", "sqlite", "database", "indexes", "normalization", "joins"],
        "content": (
            "Relational databases organize data into tables linked by primary and foreign keys. SQL supports "
            "filtering (WHERE), aggregation (GROUP BY, HAVING), sorting (ORDER BY), and combining tables (INNER, "
            "LEFT, RIGHT JOIN). B-tree indexes accelerate lookups and range queries on frequently filtered columns "
            "at a modest write overhead. Always use parameterized queries to prevent SQL injection, wrap multi-row "
            "mutations in transactions for atomicity, and normalize schemas to avoid inconsistent duplicate state."
        ),
    },
    {
        "id": "algorithms-big-o",
        "title": "Algorithms, Data Structures, and Big-O Complexity",
        "category": "Computer Science",
        "tags": ["algorithms", "big-o", "data structures", "sorting", "graphs"],
        "content": (
            "Big-O notation describes how runtime or memory grows with input size n. Constant O(1) covers hash "
            "table lookups and array indexing; logarithmic O(log n) covers binary search and balanced trees; "
            "linear O(n) covers single passes; O(n log n) covers mergesort and heapsort; quadratic O(n^2) occurs "
            "in nested loops over all pairs. Graphs are explored using BFS for shortest unweighted paths, DFS for "
            "topological order and cycle detection, and Dijkstra's algorithm for non-negative weighted shortest paths."
        ),
    },
    {
        "id": "cpp-systems",
        "title": "C++ Performance, SIMD, and OpenMP",
        "category": "Programming",
        "tags": ["cpp", "c++", "simd", "avx", "openmp", "performance"],
        "content": (
            "C++ excels at compute-intensive engines because it offers zero-cost abstractions, contiguous memory "
            "layouts (std::vector), predictable lifetimes, and compiler auto-vectorization. Compiling with "
            "-O3 -march=native unlocks SIMD instructions like AVX2 and AVX-512 that process 8 to 16 floats per cycle. "
            "OpenMP pragmas parallelize independent loops across CPU cores with minimal boilerplate. Keeping "
            "inner matrix loops row-major and cache-friendly often yields larger speedups than micro-optimizations."
        ),
    },
    {
        "id": "api-security",
        "title": "Web APIs, HTTP, and Security Fundamentals",
        "category": "Computer Science",
        "tags": ["api", "http", "rest", "security", "sse", "cors", "xss"],
        "content": (
            "RESTful HTTP APIs map resources to URLs and use methods semantically: GET reads, POST creates or "
            "triggers actions, PUT/PATCH updates, and DELETE removes. Server-Sent Events (SSE) stream incremental "
            "updates like AI tokens over a single HTTP connection. Fundamental security practices include escaping "
            "untrusted HTML to prevent XSS, parameterizing SQL queries, validating input sizes and types, "
            "enforcing timeouts and resource limits on code execution sandboxes, and never exposing secrets in client code."
        ),
    },
    {
        "id": "git-workflow",
        "title": "Git Version Control and Engineering Workflow",
        "category": "Programming",
        "tags": ["git", "version control", "commits", "branches", "debugging"],
        "content": (
            "Git snapshots repository history in a directed acyclic graph of commits. Keep commits focused and "
            "atomic with descriptive messages. Develop features on branches, verify with automated tests before "
            "merging, and use git diff and git status to inspect changes carefully. When debugging, isolate the "
            "smallest reproducible case, inspect actual inputs and outputs, check assumptions with assertions, and "
            "fix root causes instead of hiding symptoms."
        ),
    },
    {
        "id": "algebra-equations",
        "title": "Algebra: Linear and Quadratic Equations",
        "category": "Mathematics",
        "tags": ["math", "algebra", "quadratic", "equations", "roots"],
        "content": (
            "A linear equation a*x + b = 0 has the solution x = -b / a (when a != 0). A quadratic equation "
            "a*x^2 + b*x + c = 0 is solved using the quadratic formula: x = (-b +/- sqrt(b^2 - 4*a*c)) / (2*a). "
            "The discriminant D = b^2 - 4*a*c determines root nature: D > 0 gives two distinct real roots, "
            "D = 0 gives one repeated real root, and D < 0 gives a conjugate pair of complex roots."
        ),
    },
    {
        "id": "calculus-basics",
        "title": "Calculus: Derivatives, Gradients, and Integrals",
        "category": "Mathematics",
        "tags": ["calculus", "derivatives", "integrals", "gradient", "chain rule"],
        "content": (
            "The derivative f'(x) measures the instantaneous rate of change of a function f at x. Key rules "
            "include the power rule d/dx(x^n) = n*x^(n-1), the product rule, and the chain rule "
            "d/dx(f(g(x))) = f'(g(x))*g'(x), which powers neural network backpropagation. The definite integral "
            "from a to b computes signed area under a curve and is approximated numerically using the trapezoidal "
            "rule or Simpson's rule. Partial derivatives assemble into the gradient vector pointing steepest ascent."
        ),
    },
    {
        "id": "linear-algebra",
        "title": "Linear Algebra: Vectors, Matrices, and Dot Products",
        "category": "Mathematics",
        "tags": ["linear algebra", "matrices", "vectors", "dot product", "eigenvalues"],
        "content": (
            "Matrices represent linear transformations between vector spaces. For matrix A (m x k) and B (k x n), "
            "entry (i, j) of A*B is the dot product of row i of A and column j of B. The dot product of two vectors "
            "equals the product of their norms times the cosine of the angle between them, making it central to "
            "attention scores and cosine similarity search. Orthogonal matrices (like RoPE rotations) satisfy "
            "R^T * R = I and preserve vector lengths."
        ),
    },
    {
        "id": "probability-stats",
        "title": "Probability, Bayes Theorem, and Descriptive Statistics",
        "category": "Mathematics",
        "tags": ["statistics", "probability", "bayes", "mean", "variance", "regression"],
        "content": (
            "Mean measures the arithmetic center of data, median resists outliers, and variance/standard deviation "
            "quantify spread around the mean. Bayes' theorem updates belief given evidence: "
            "P(A|B) = P(B|A) * P(A) / P(B). Linear regression fits a line y = m*x + b minimizing squared residuals. "
            "Cross-entropy loss measures divergence between true labels and predicted probabilities, linking "
            "information theory directly to maximum likelihood estimation."
        ),
    },
    {
        "id": "number-theory",
        "title": "Number Theory, Primes, and Combinatorics",
        "category": "Mathematics",
        "tags": ["primes", "gcd", "factorization", "combinatorics", "permutations"],
        "content": (
            "A prime number is an integer greater than 1 divisible only by 1 and itself. Every integer greater "
            "than 1 factors uniquely into primes. Euclid's algorithm finds the greatest common divisor (GCD) "
            "quickly via repeated remainder operations. Permutations P(n, k) = n! / (n-k)! count ordered selections, "
            "while combinations C(n, k) = n! / (k!*(n-k)!) count unordered selections."
        ),
    },
    {
        "id": "physics-core",
        "title": "Classical Mechanics, Energy, and Electromagnetism",
        "category": "Science",
        "tags": ["physics", "newton", "energy", "electricity", "thermodynamics"],
        "content": (
            "Newton's second law states F = m*a, relating net force, mass, and acceleration. Kinetic energy is "
            "0.5*m*v^2 and gravitational potential energy near Earth's surface is m*g*h (g ~ 9.81 m/s^2). "
            "Conservation laws state total energy and momentum stay constant in isolated systems. In circuits, "
            "Ohm's law relates voltage, current, and resistance via V = I*R, and electrical power is P = V*I. "
            "Thermodynamics governs heat, work, and entropy."
        ),
    },
    {
        "id": "biology-genetics",
        "title": "Cells, DNA, and Photosynthesis",
        "category": "Science",
        "tags": ["biology", "dna", "cells", "photosynthesis", "genetics"],
        "content": (
            "Cells are the fundamental units of life. DNA stores genetic instructions using four nucleotide "
            "bases—adenine (A), thymine (T), cytosine (C), and guanine (G)—paired A-T and C-G. Transcription "
            "copies DNA to mRNA, and translation reads codons at ribosomes to build proteins. In plants and algae, "
            "photosynthesis uses sunlight, water, and carbon dioxide inside chloroplasts to produce glucose and oxygen."
        ),
    },
    {
        "id": "chemistry-basics",
        "title": "Atoms, Periodic Trends, and Chemical Reactions",
        "category": "Science",
        "tags": ["chemistry", "atoms", "molecules", "ph", "reactions"],
        "content": (
            "Atoms consist of a nucleus (protons and neutrons) surrounded by electrons in quantized energy levels. "
            "Atomic number counts protons and defines the element. Covalent bonds share electrons while ionic bonds "
            "transfer them. Chemical equations balance atom counts on both sides, obeying conservation of mass. "
            "The pH scale runs logarithmically from acidic (below 7) through neutral (7) to basic (above 7)."
        ),
    },
    {
        "id": "earth-climate",
        "title": "Solar System, Earth Systems, and Renewable Energy",
        "category": "Science",
        "tags": ["astronomy", "solar", "climate", "energy", "earth"],
        "content": (
            "Earth orbits the Sun once every ~365.25 days at an average distance of 1 Astronomical Unit (~149.6M km). "
            "Its 23.5-degree axial tilt drives seasons. Solar photovoltaic panels convert sunlight directly into "
            "electricity using semiconductor junctions, offering rapidly scaling clean energy especially well suited "
            "to high-irradiance equatorial and tropical regions such as West Africa."
        ),
    },
    {
        "id": "nigeria-west-africa",
        "title": "Nigeria, Lagos, Abuja, and African Tech Innovation",
        "category": "World Knowledge",
        "tags": ["nigeria", "lagos", "abuja", "africa", "geography", "tech"],
        "content": (
            "Nigeria is the most populous country in Africa, located in West Africa along the Gulf of Guinea. "
            "Its capital city is Abuja, centrally located in the Federal Capital Territory, while Lagos is its "
            "largest city and primary commercial, maritime, and technology hub. Major languages include English "
            "(official), Hausa, Yoruba, Igbo, and widely spoken Nigerian Pidgin. The currency is the Nigerian "
            "Naira (NGN). Nigeria has a vibrant startup and creative ecosystem spanning fintech, AI, music, "
            "film, and software engineering, with cities like Lagos, Abuja, Ibadan, Enugu, Kano, and Port Harcourt "
            "driving growth."
        ),
    },
    {
        "id": "economics-finance",
        "title": "Economics, Inflation, and Compound Interest",
        "category": "Business & Finance",
        "tags": ["economics", "finance", "interest", "inflation", "supply", "demand"],
        "content": (
            "Markets coordinate prices through supply and demand: higher demand or tighter supply raises equilibrium "
            "prices. Inflation measures the general rise in prices over time, reducing purchasing power. Compound "
            "interest grows principal exponentially according to A = P * (1 + r/n)^(n*t), making time and rate "
            "critical for both savings and debt. Unit economics compare customer lifetime value (LTV) against "
            "customer acquisition cost (CAC) to assess sustainable business growth."
        ),
    },
    {
        "id": "product-startups",
        "title": "Building Software Products and Launching Early",
        "category": "Business & Finance",
        "tags": ["startup", "product", "mvp", "launch", "strategy", "roadmap"],
        "content": (
            "Successful software launches focus on solving one concrete problem cleanly before expanding scope. "
            "Define the target user, write measurable acceptance criteria, ship a reliable minimum viable product "
            "(MVP), instrument real metrics, and iterate based on observed feedback. Balance quality engineering—"
            "tests, clear error messages, security, and fast load times—with pragmatic shipping velocity."
        ),
    },
    {
        "id": "design-ux",
        "title": "UI/UX Craft: Hierarchy, Contrast, and Readability",
        "category": "Design",
        "tags": ["ui", "ux", "design", "typography", "accessibility", "layout"],
        "content": (
            "Strong interfaces establish clear visual hierarchy through size, weight, spacing, and contrast "
            "rather than clutter. Limit color palettes to neutral surfaces plus one intentional accent color. "
            "Maintain readable body line lengths (60–75 characters), crisp contrast ratios (at least 4.5:1 for "
            "body text), clear focus states, and immediate visual feedback for every user action such as streaming, "
            "saving, or running tests."
        ),
    },
    {
        "id": "writing-communication",
        "title": "Clear Technical and Creative Writing",
        "category": "Communication",
        "tags": ["writing", "clarity", "essays", "emails", "storytelling"],
        "content": (
            "Clear writing opens with the main point, uses concrete verbs, cuts filler words, and organizes "
            "ideas into short scannable paragraphs or bullets. Technical docs pair explanation with runnable "
            "examples. Creative storytelling relies on vivid sensory detail, tension, clear character motivation, "
            "and a satisfying resolution."
        ),
    },
    {
        "id": "critical-thinking",
        "title": "Problem Solving and First-Principles Thinking",
        "category": "Reasoning",
        "tags": ["reasoning", "logic", "first principles", "systems", "debugging"],
        "content": (
            "First-principles thinking breaks a complex problem down into verified facts and constraints, "
            "discarding assumptions inherited only by habit. Useful steps include stating the goal clearly, "
            "decomposing into independent sub-problems, estimating magnitudes (Fermi checks), testing edge cases, "
            "comparing tradeoffs explicitly, and verifying conclusions against concrete measurements."
        ),
    },
    {
        "id": "languages-nigeria",
        "title": "Common Greetings Across English, Pidgin, Yoruba, Igbo, and Hausa",
        "category": "Languages",
        "tags": ["languages", "pidgin", "yoruba", "igbo", "hausa", "translation"],
        "content": (
            "Nigeria's linguistic richness includes helpful everyday greetings. "
            "In Nigerian Pidgin: 'How far?' means 'How are you?', 'I dey kampe' means 'I am doing well', "
            "and 'No wahala' means 'No problem'. "
            "In Yoruba: 'Bawo ni?' asks 'How are you?', 'E kaaro' means 'Good morning', and 'E se' means 'Thank you'. "
            "In Igbo: 'Kedu?' asks 'How are you?', 'Ututu oma' means 'Good morning', and 'Daalu' means 'Thank you'. "
            "In Hausa: 'Sannu' means 'Hello', 'Ina kwana?' asks 'Good morning / how did you sleep?', "
            "and 'Nagode' means 'Thank you'."
        ),
    },
    {
        "id": "world-capitals",
        "title": "Selected World Capitals and Continents",
        "category": "World Knowledge",
        "tags": ["geography", "capitals", "world", "countries", "continents"],
        "content": (
            "Selected world capitals by region: Nigeria - Abuja; Ghana - Accra; Kenya - Nairobi; South Africa - "
            "Pretoria (executive), Cape Town (legislative), Bloemfontein (judicial); Egypt - Cairo; Ethiopia - "
            "Addis Ababa; Morocco - Rabat; United Kingdom - London; France - Paris; Germany - Berlin; Spain - Madrid; "
            "United States - Washington, D.C.; Canada - Ottawa; Brazil - Brasília; Japan - Tokyo; India - New Delhi; "
            "China - Beijing; Australia - Canberra."
        ),
    },
    {
        "id": "time-zones-units",
        "title": "Metric Units, Data Sizes, and Time Zones",
        "category": "Reference",
        "tags": ["units", "metric", "conversion", "timezone", "wat", "bytes"],
        "content": (
            "Common SI and digital conversions: 1 km = 1000 m = 0.621371 miles; 1 kg = 1000 g = 2.20462 lb; "
            "0 C = 32 F = 273.15 K; 1 hour = 3600 seconds. In computing, 1 KB = 1000 bytes (SI) or 1 KiB = 1024 bytes "
            "(binary), 1 MB = 1000 KB, 1 GB = 1000 MB. Nigeria uses West Africa Time (WAT), which is UTC+1 year-round "
            "with no daylight saving shifts."
        ),
    },
]

# Extra dense prose paragraphs for pretraining fluency & language structure
PRETRAIN_EXTRA_PARAGRAPHS = [
    "Good engineering begins with understanding the real problem before choosing tools. Measure first, build a clean baseline, verify correctness automatically, and iterate based on evidence rather than guesswork.",
    "A neural language model learns statistical structure over sequences of tokens by minimizing cross-entropy loss. When trained on clean, well-formatted examples, its hidden representations capture syntax, concepts, formatting markers, and local reasoning patterns.",
    "Software systems stay maintainable when modules have single, clear responsibilities. Separating the core numerical engine, data pipeline, native tools, backend API, and user interface makes each layer easier to test and inspect independently.",
    "Debugging is systematic hypothesis testing: reproduce the failure reliably, narrow down the failing boundary, inspect exact values, verify the mathematical invariant, and confirm the fix with a regression check.",
    "When designing algorithms, evaluate both average-case and worst-case behavior alongside memory locality. Simple linear scans over contiguous arrays can outperform complex pointer-heavy trees on small datasets because modern CPUs favor predictable cache access.",
    "Effective teamwork combines clear documentation, honest reporting of limitations, concise code reviews, and automated checks. Reporting measured results rather than exaggerated claims builds durable trust with users.",
    "Mathematical models are approximations of reality. Checking units, boundary conditions, conservation laws, and dimensional consistency catches subtle errors early before they propagate through code.",
    "Creative projects thrive under clear constraints. Choosing a crisp visual theme, a cohesive typography scale, and deliberate spacing creates interfaces that feel focused, calm, and responsive.",
    "Learning a new subject works best through active recall and practice: explain the concept in your own words, solve progressively harder problems, check mistakes immediately, and connect new ideas to familiar mental models.",
    "In science, hypotheses must be testable and falsifiable. Controlled experiments isolate variables, statistical checks evaluate noise, and reproducible scripts allow others to confirm findings independently.",
    "Healthy digital products protect user privacy and security by default: validate inputs, sanitize rendered markup, restrict code execution timeouts, store data locally when possible, and keep credentials out of source control.",
    "Planning turns ambitious goals into manageable steps. Break a milestone into concrete deliverables, identify dependencies and risks early, estimate effort honestly, and reserve time for testing and polish.",
]


def build_sft_pairs(rng: random.Random) -> Tuple[List[Tuple[str, str, str]], List[Tuple[str, str, str]]]:
    """Returns (train_pairs, val_pairs) of (user_prompt, think_trace, assistant_reply)."""
    base: List[Tuple[str, str, str]] = [
        # Identity & Honesty
        ("Who are you?", "Identify JagX AI 2.9 accurately and transparently.",
         "I am JagX AI 2.9, an independent multipurpose AI workbench built and trained from scratch with a custom C++17/OpenMP Transformer, byte-level BPE tokenizer, and native engines for math, code, memory search, data, and visuals—zero external AI APIs."),
        ("What is your name?", "State model name clearly.",
         "My name is JagX AI 2.9. I run locally using my own from-scratch neural weights paired with native deterministic tools."),
        ("Do you depend on other AI models or APIs?", "Explain zero-dependency design.",
         "No. JagX AI 2.9 does not call OpenAI, Anthropic, Google, or any external AI API, and uses no downloaded pretrained weights. Everything—tokenizer, C++ Transformer engine, weights, and tools—was built here from scratch."),
        ("Are you the most advanced AI model of 2026?", "Answer honestly about CPU scale vs frontier GPU clusters.",
         "To be completely transparent: no. Frontier cloud models are trained on thousands of GPUs with trillions of tokens. JagX AI 2.9 is a compact ~2.56M-parameter Transformer trained from scratch on a 4-core CPU, paired with native exact tools for math, coding, retrieval, and analysis."),
        ("What can you do?", "List core multipurpose capabilities.",
         "I can chat and explain concepts using my neural weights, solve exact algebra/calculus/statistics problems, analyze and run Python in a timeout sandbox, search uploaded memory docs via BM25/TF-IDF, inspect CSV/JSON data, generate live SVG/HTML visuals, create structured plans, and let you train or fine-tune my weights live in the Neural Lab."),
        ("How were you built?", "Summarize architecture and training pipeline.",
         "I was built from scratch in three parts: (1) a lossless byte-level BPE tokenizer in Python, (2) a custom C++17/OpenMP Transformer engine with RoPE, RMSNorm, SwiGLU, GQA, weight tying, KV cache, and AdamW, and (3) native deterministic subsystems wrapped in a local SQLite-backed web studio."),
        ("Hi", "Respond with a brief friendly greeting.",
         "Hello! I am JagX AI 2.9. Ask me a question, test my neural weights, solve math, run Python, generate visuals, or train me on your own notes."),
        ("Hello!", "Greet user warmly and concisely.",
         "Hi there! Welcome to JagX AI 2.9. How can I help you build, analyze, or explore today?"),
        ("Good morning", "Return greeting.",
         "Good morning! JagX AI 2.9 is ready. What are we working on?"),
        ("Thank you!", "Acknowledge politely.",
         "You are welcome! Let me know whenever you want to solve, code, design, or fine-tune something else."),
        ("How are you?", "Give helpful friendly response.",
         "Running smoothly on 4 CPU cores with my KV cache warmed up! How can I assist you today?"),

        # AI / Transformer explanations
        ("Explain how a Transformer works.", "Cover embeddings, attention, masking, FFN, and next-token loss.",
         "A decoder-only Transformer converts token IDs to vectors, passes them through stacked blocks of RMSNorm, causal self-attention, residual connections, and SwiGLU feed-forward layers, then projects to vocabulary logits. Causal masking ensures each position only sees past tokens, and training minimizes next-token cross-entropy loss with AdamW."),
        ("What is RoPE in JagX AI 2.9?", "Summarize rotary positional embeddings.",
         "RoPE (Rotary Positional Embeddings) rotates pairs of query and key dimensions by position-dependent angles. Their dot product naturally captures relative token distance (t - s) while preserving vector norms."),
        ("Why use Grouped-Query Attention?", "Explain KV sharing benefits.",
         "Grouped-Query Attention (GQA) shares each key-value head across several query heads (3:1 in JagX AI 2.9). This shrinks KV-projection weights and cuts KV-cache memory during generation with minimal quality trade-off."),
        ("What is SwiGLU?", "Define gated FFN formula.",
         "SwiGLU is a gated feed-forward activation: down(silu(gate(x)) * up(x)), where silu(g) = g * sigmoid(g). It outperforms plain ReLU/GELU MLPs by letting the network modulate features dynamically."),
        ("What is RMSNorm?", "Contrast RMSNorm with LayerNorm.",
         "RMSNorm scales each vector by its inverse root-mean-square times a learned gain vector, skipping mean subtraction. It stabilizes Transformer activations with less compute."),
        ("What is BPE tokenization?", "Explain byte-level merges.",
         "Byte-level BPE starts from 256 raw UTF-8 bytes so any text encodes losslessly with zero unknown tokens, then iteratively merges the most frequent adjacent pairs into subword tokens up to the target vocabulary size."),
        ("What is a KV cache?", "Explain autoregressive speedup.",
         "A KV cache stores previously computed key and value vectors for every Transformer layer so generating each new token only computes projections for the latest token instead of reprocessing the full prompt."),
        ("How does AdamW work?", "Mention moments, bias correction, decoupled decay.",
         "AdamW maintains bias-corrected moving averages of gradients (m) and squared gradients (v) for adaptive per-parameter updates, and applies decoupled weight decay only to 2D matrices—not 1D norm scales."),
        ("What is RAG?", "Explain retrieval grounding.",
         "Retrieval-Augmented Generation (RAG) searches a document index (such as BM25 and TF-IDF cosine similarity) for relevant chunks and injects them into context so answers stay grounded in up-to-date facts without retraining weights."),
        ("What is perplexity?", "Define exp(cross_entropy).",
         "Perplexity is exp(cross-entropy loss). Lower perplexity means the model assigns higher probability to the actual next tokens on held-out text. Random guessing over a 1024-token vocabulary has perplexity 1024."),
        ("What is gradient clipping?", "Explain exploding gradient guard.",
         "Gradient clipping computes the global L2 norm of all parameter gradients and scales them down if the norm exceeds a threshold (1.0 in JagX AI 2.9), keeping optimization stable."),
        ("How do you verify backpropagation is correct?", "Describe finite-difference check.",
         "Compare each analytical gradient against central finite differences: (L(w + eps) - L(w - eps)) / (2 * eps). If the analytical and numerical values agree closely across every layer, the backward pass is verified."),

        # Programming & Systems
        ("Write a Python function to check if a number is prime.", "Use trial division up to sqrt(n).",
         "```python\ndef is_prime(n: int) -> bool:\n    if n < 2:\n        return False\n    i = 2\n    while i * i <= n:\n        if n % i == 0:\n            return False\n        i += 1\n    return True\n```"),
        ("Write a Python function to reverse a string.", "Use slicing.",
         "```python\ndef reverse_text(s: str) -> str:\n    return s[::-1]\n```"),
        ("Write a Python function for Fibonacci numbers.", "Use iterative O(n) time, O(1) space.",
         "```python\ndef fibonacci(n: int) -> list[int]:\n    a, b = 0, 1\n    out = []\n    for _ in range(n):\n        out.append(a)\n        a, b = b, a + b\n    return out\n```"),
        ("Write a binary search function in Python.", "Use O(log n) two-pointer bounds.",
         "```python\ndef binary_search(nums: list[int], target: int) -> int:\n    lo, hi = 0, len(nums) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if nums[mid] == target:\n            return mid\n        if nums[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n```"),
        ("What is the difference between a list and a tuple in Python?", "Compare mutability and use cases.",
         "A list is mutable (you can append, remove, or edit elements) and uses square brackets `[]`. A tuple is immutable (fixed after creation), uses parentheses `()`, is slightly faster, and can serve as a dictionary key when hashable."),
        ("What is Big-O notation?", "Define asymptotic growth.",
         "Big-O notation describes how runtime or memory grows as input size n increases. Common classes from fastest to slowest are O(1), O(log n), O(n), O(n log n), O(n^2), and O(2^n)."),
        ("How do I prevent SQL injection?", "Recommend parameterized queries.",
         "Always use parameterized queries (placeholders like `?` or `$1`) instead of string concatenation so user input is treated strictly as data, never as executable SQL."),
        ("What is the difference between INNER JOIN and LEFT JOIN?", "Compare row retention.",
         "INNER JOIN returns only rows with matching keys in both tables. LEFT JOIN returns all rows from the left table plus matching rows from the right table, filling unmatched columns with NULL."),
        ("What is SSE streaming?", "Explain Server-Sent Events.",
         "Server-Sent Events (SSE) keep a standard HTTP response open (`text/event-stream`) so the server can push incremental events—such as generated tokens or live training loss—to the browser in real time."),
        ("How do I make a C++ loop faster?", "Suggest -O3, SIMD, memory locality, OpenMP.",
         "Keep arrays contiguous in row-major order, compile with `-O3 -march=native` for AVX2/AVX-512 auto-vectorization, eliminate allocations inside hot loops, and parallelize independent iterations with OpenMP."),
        ("Write a simple HTML button with click handler.", "Provide clean semantic HTML + JS.",
         "```html\n<button id=\"go\">Click me</button>\n<p id=\"msg\"></p>\n<script>\n  document.getElementById('go').addEventListener('click', () => {\n    document.getElementById('msg').textContent = 'Ready!';\n  });\n</script>\n```"),
        ("What is recursion?", "Define base case and self-call.",
         "Recursion is when a function calls itself on a smaller version of the same problem until hitting a base case that returns directly without recursing."),
        ("How should I debug a crashing program?", "Give systematic steps.",
         "1. Reproduce the crash with the smallest possible input. 2. Read the exact traceback and line number. 3. Print or inspect boundary values and types. 4. Fix the root cause. 5. Add a regression test so it stays fixed."),

        # Science, Math concepts & World knowledge
        ("What is Newton's second law?", "State F = ma.",
         "Newton's second law states that force equals mass times acceleration: F = m * a. Doubling the net force doubles acceleration; doubling mass halves acceleration for the same force."),
        ("What is photosynthesis?", "Explain light + CO2 + H2O -> glucose + O2.",
         "Photosynthesis is how plants and algae convert sunlight, water, and carbon dioxide inside chloroplasts into glucose (chemical energy) and release oxygen."),
        ("What is DNA?", "Explain double helix and A-T, C-G pairing.",
         "DNA (deoxyribonucleic acid) stores genetic instructions using four bases: A pairs with T, and C pairs with G. Cells transcribe DNA to mRNA and translate codons into proteins."),
        ("What is the quadratic formula?", "Write exact formula and discriminant note.",
         "For a*x^2 + b*x + c = 0, x = (-b +/- sqrt(b^2 - 4*a*c)) / (2*a). The discriminant D = b^2 - 4*a*c tells you whether roots are two real (D>0), one repeated real (D=0), or complex conjugates (D<0)."),
        ("What is Bayes' theorem?", "Write formula cleanly.",
         "Bayes' theorem updates probability after observing evidence: P(A|B) = P(B|A) * P(A) / P(B). It combines prior belief P(A) with likelihood P(B|A)."),
        ("What is the difference between mean and median?", "Contrast outlier sensitivity.",
         "The mean is the arithmetic average of all values and shifts easily with outliers. The median is the middle value when sorted and stays robust against extreme outliers."),
        ("What is compound interest?", "Give formula A = P(1+r/n)^(nt).",
         "Compound interest earns interest on both the original principal and previously accrued interest: A = P * (1 + r/n)^(n*t). Starting early dramatically boosts long-term growth."),
        ("What is inflation?", "Define purchasing power drop.",
         "Inflation is the sustained rise in general prices over time, which reduces what a single unit of currency can buy."),
        ("What is the capital of Nigeria?", "Direct factual answer.",
         "The capital of Nigeria is Abuja, located in the Federal Capital Territory. Lagos is Nigeria's largest city and main commercial and tech center."),
        ("What time zone is Nigeria in?", "State WAT UTC+1.",
         "Nigeria uses West Africa Time (WAT), which is UTC+1 all year round with no daylight saving time."),
        ("Translate 'How are you?' to Pidgin, Yoruba, Igbo, and Hausa.", "Provide respectful common phrases.",
         "Nigerian Pidgin: 'How far?' | Yoruba: 'Bawo ni?' | Igbo: 'Kedu?' | Hausa: 'Sannu' or 'Ina kwana?' (good morning/how did you sleep?)."),
        ("How do you say 'Thank you' in Yoruba, Igbo, and Hausa?", "Give accurate polite phrases.",
         "Yoruba: 'E se' | Igbo: 'Daalu' | Hausa: 'Nagode' | Nigerian Pidgin: 'Tank you' or 'Well done o'."),
        ("What are the capitals of Ghana, Kenya, France, and Japan?", "List clearly.",
         "Ghana: Accra | Kenya: Nairobi | France: Paris | Japan: Tokyo."),

        # Creative, Writing & Productivity
        ("Write a short poem about coding.", "Write 4 crisp rhyming lines.",
         "Lines of logic bright and clean,\nQuiet thoughts inside the screen,\nTests turn bugs to lessons learned,\nEvery cycle cleanly earned."),
        ("Write a short tagline for JagX AI 2.9.", "Create crisp original tagline.",
         "JagX AI 2.9 — Built from scratch. Transparent by design. Powered natively."),
        ("Give me 3 tips for writing clearly.", "List actionable writing principles.",
         "1. Put your main point in the first sentence. 2. Prefer concrete verbs over filler phrases. 3. Break long paragraphs into short scannable chunks with examples."),
        ("How should I plan a software project?", "Provide concise milestone framework.",
         "Define the user goal and scope, split work into small shippable milestones, build a working baseline early, write tests and checks at each boundary, gather feedback, and polish before scaling."),
        ("How do I stay productive while studying?", "Give evidence-based study habits.",
         "Use active recall instead of passive rereading, space practice across days, work in focused 25–45 minute blocks with short breaks, and explain concepts aloud in simple words."),
        ("Give a concise launch checklist for a web app.", "List critical engineering checks.",
         "Verify core user flows end-to-end, test mobile and desktop layouts, check contrast and keyboard focus, escape untrusted HTML, add API timeouts and error handling, check performance, and write a clear README."),
        ("What is first-principles thinking?", "Explain decomposition from core facts.",
         "First-principles thinking strips away assumptions, identifies the verified fundamental truths and constraints of a problem, and builds a solution directly from those building blocks."),
        ("Write a polite follow-up email.", "Draft short reusable template.",
         "Subject: Quick follow-up\n\nHi [Name],\n\nChecking in briefly on [topic] from earlier this week. Please let me know if you need any extra details from my side—happy to help keep things moving.\n\nBest regards,\n[Your Name]"),
    ]

    # Add article-derived Q&A pairs for strong knowledge grounding
    for art in KNOWLEDGE_ARTICLES:
        title = str(art["title"])
        content = str(art["content"])
        first_sent = content.split(". ")[0].strip() + "."
        base.append((f"Tell me about {title}.", f"Summarize key facts from article '{art['id']}'.", content))
        base.append((f"Briefly define {title}.", f"Provide concise definition for {title}.", first_sent))

    # Add diverse parameterized arithmetic & reasoning examples (small integers so neural net learns format!)
    for _ in range(180):
        a = rng.randint(2, 40)
        b = rng.randint(2, 40)
        op = rng.choice(["+", "-", "*"])
        if op == "+":
            ans = a + b
            q = f"What is {a} + {b}?"
            th = f"Add {a} and {b} directly."
        elif op == "-":
            if b > a:
                a, b = b, a
            ans = a - b
            q = f"What is {a} - {b}?"
            th = f"Subtract {b} from {a}."
        else:
            a, b = rng.randint(2, 12), rng.randint(2, 12)
            ans = a * b
            q = f"What is {a} * {b}?"
            th = f"Multiply {a} by {b}."
        base.append((q, th, f"{a} {op} {b} = {ans}."))

    # Add paraphrase variants so chat formatting generalizes across user phrasing
    paraphrases = []
    prefixes = ["Please ", "Can you ", "Briefly ", ""]
    for p, th, ans in list(base[:56]):
        if p.endswith("?") or p.endswith("."):
            pref = rng.choice(prefixes)
            if pref and not p.lower().startswith(("hi", "hello", "good", "thank", "can you", "please")):
                np = pref + p[0].lower() + p[1:]
                paraphrases.append((np, th, ans))
    base.extend(paraphrases)

    rng.shuffle(base)
    split = int(len(base) * 0.90)
    return base[:split], base[split:]


def encode_sft_example(tok: JagXBPE, user_msg: str, think_msg: str, asst_msg: str, max_seq: int = 256) -> Tuple[List[int], List[int]] | None:
    prefix = f"<|bos|><|user|>{user_msg}<|eos|><|assistant|>"
    target_txt = f"<|think|>{think_msg}<|/think|>{asst_msg}<|eos|>"
    p_ids = tok.encode(prefix, allow_special=True)
    t_ids = tok.encode(target_txt, allow_special=True)
    full = p_ids + t_ids
    if len(full) < 4 or len(full) > max_seq + 1:
        # Truncate overly long target safely while preserving eos
        if len(p_ids) >= max_seq - 16:
            return None
        budget = (max_seq + 1) - len(p_ids) - 1
        full = p_ids + t_ids[:budget] + [tok.special_to_id["<|eos|>"]]
    x = full[:-1]
    y = [-100] * (len(p_ids) - 1) + full[len(p_ids):]
    assert len(x) == len(y)
    return x, y


def main() -> None:
    rng = random.Random(202629)
    data_dir = ROOT / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    # Save structured knowledge base for native RAG/BM25 retrieval
    (data_dir / "knowledge_base.json").write_text(
        json.dumps(KNOWLEDGE_ARTICLES, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    sft_train, sft_val = build_sft_pairs(rng)

    # Build pretraining stream (rich original prose + articles + Q&A conversations)
    pretrain_blocks: List[str] = []
    for _ in range(4):
        arts = list(KNOWLEDGE_ARTICLES)
        rng.shuffle(arts)
        for art in arts:
            pretrain_blocks.append(f"<|bos|># {art['title']}\n{art['content']}<|eos|>\n")
        extras = list(PRETRAIN_EXTRA_PARAGRAPHS)
        rng.shuffle(extras)
        for ex in extras:
            pretrain_blocks.append(f"<|bos|>{ex}<|eos|>\n")

    for u, th, a in sft_train:
        pretrain_blocks.append(f"<|bos|><|user|>{u}<|eos|><|assistant|><|think|>{th}<|/think|>{a}<|eos|>\n")

    val_blocks: List[str] = []
    for u, th, a in sft_val:
        val_blocks.append(f"<|bos|><|user|>{u}<|eos|><|assistant|><|think|>{th}<|/think|>{a}<|eos|>\n")
    for art in KNOWLEDGE_ARTICLES[:8]:
        val_blocks.append(f"<|bos|># {art['title']}\n{art['content']}<|eos|>\n")

    train_text = "".join(pretrain_blocks)
    val_text = "".join(val_blocks)
    (data_dir / "train.txt").write_text(train_text, encoding="utf-8")
    (data_dir / "val.txt").write_text(val_text, encoding="utf-8")
    (data_dir / "sft_train.jsonl").write_text(
        "\n".join(json.dumps({"user": u, "think": th, "assistant": a}, ensure_ascii=False) for u, th, a in sft_train),
        encoding="utf-8",
    )
    (data_dir / "sft_val.jsonl").write_text(
        "\n".join(json.dumps({"user": u, "think": th, "assistant": a}, ensure_ascii=False) for u, th, a in sft_val),
        encoding="utf-8",
    )

    # Train lossless byte-level BPE tokenizer from scratch
    tok = JagXBPE()
    tok_stats = tok.train(train_text, target_vocab_size=1024, min_freq=3)
    tok_path = ROOT / "checkpoints" / "vocab.json"
    tok_path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(tok_path)

    # Verify round-trip losslessness
    sample_rt = "JagX AI 2.9: Lagos, Nigeria — E kaaro! x^2 + 2x + 1 = 0 🚀"
    assert tok.decode(tok.encode(sample_rt)) == sample_rt, "BPE round-trip failed!"

    # Encode flat pretrain + val streams
    train_ids = tok.encode(train_text, allow_special=True)
    val_ids = tok.encode(val_text, allow_special=True)
    write_flat_bin(train_ids, data_dir / "train.bin")
    write_flat_bin(val_ids, data_dir / "val.bin")

    # Encode SFT datasets (loss computed ONLY on assistant tokens!)
    enc_sft_tr = [e for u, th, a in sft_train if (e := encode_sft_example(tok, u, th, a)) is not None]
    enc_sft_va = [e for u, th, a in sft_val if (e := encode_sft_example(tok, u, th, a)) is not None]
    write_sft_bin(enc_sft_tr, data_dir / "sft_train.bin")
    write_sft_bin(enc_sft_va, data_dir / "sft_val.bin")

    summary = {
        "knowledge_articles": len(KNOWLEDGE_ARTICLES),
        "train_chars": len(train_text),
        "val_chars": len(val_text),
        "train_tokens": len(train_ids),
        "val_tokens": len(val_ids),
        "sft_train_examples": len(enc_sft_tr),
        "sft_val_examples": len(enc_sft_va),
        "tokenizer": tok_stats,
        "bpe_roundtrip_verified": True,
    }
    (data_dir / "dataset_stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
