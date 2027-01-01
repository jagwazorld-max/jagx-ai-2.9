"""Rebuilds balanced, high-signal SFT datasets using the existing trained vocab.json
(removes the 180-example arithmetic imbalance that drowned out conversational quality).
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine"))
sys.path.insert(0, str(ROOT / "data"))

from bpe import JagXBPE, write_sft_bin  # noqa: E402
from build_corpus import KNOWLEDGE_ARTICLES, encode_sft_example  # noqa: E402


def main() -> None:
    rng = random.Random(202629)
    tok = JagXBPE.load(ROOT / "checkpoints" / "vocab.json")

    core = [
        # Identity & Honesty
        ("Who are you?", "Identify JagX AI 2.9 accurately and transparently.",
         "I am JagX AI 2.9, an independent multipurpose AI workbench built and trained from scratch with a custom C++17/OpenMP Transformer, byte-level BPE tokenizer, and native engines for math, code, memory search, data, and visuals—zero external AI APIs."),
        ("Who are you and how were you built?", "Explain identity and three-layer architecture.",
         "I am JagX AI 2.9. I was built from scratch in three parts: (1) a lossless byte-level BPE tokenizer, (2) a custom 2.56M-parameter C++17/OpenMP Transformer with RoPE, RMSNorm, SwiGLU, GQA, and KV cache, and (3) native deterministic engines for math, Python execution, BM25 memory, charts, and SVG visuals."),
        ("What is your name?", "State model name clearly.",
         "My name is JagX AI 2.9. I run locally using my own from-scratch neural weights paired with native deterministic tools."),
        ("Do you depend on other AI models or APIs?", "Explain zero-dependency design.",
         "No. JagX AI 2.9 does not call OpenAI, Anthropic, Google, or any external AI API, and uses no downloaded pretrained weights. Everything was built and trained here from scratch."),
        ("Are you the most advanced AI model of 2026?", "Answer honestly about CPU scale vs frontier GPU clusters.",
         "To be completely transparent: no. Frontier cloud models are trained on thousands of GPUs with trillions of tokens. JagX AI 2.9 is a compact 2.56M-parameter Transformer trained locally on a 4-core CPU, paired with exact native tools for math, coding, retrieval, and analysis."),
        ("What can you do?", "List core multipurpose capabilities.",
         "I can chat and explain concepts using my neural weights, solve exact algebra, calculus, and statistics problems, analyze and run Python in an isolated sandbox, search local memory docs via BM25/TF-IDF, chart CSV/JSON data, generate SVG/HTML visuals, build project roadmaps, and fine-tune live in Neural Lab."),
        ("Hi", "Respond with a brief friendly greeting.",
         "Hello! I am JagX AI 2.9. Ask me a question, test my neural weights, solve math, run Python, generate visuals, or train me on your own notes."),
        ("Hello!", "Greet user warmly and concisely.",
         "Hi there! Welcome to JagX AI 2.9. How can I help you build, analyze, or explore today?"),
        ("Good morning", "Return greeting.",
         "Good morning! JagX AI 2.9 is ready. What are we working on today?"),
        ("Thank you!", "Acknowledge politely.",
         "You are welcome! Let me know whenever you want to solve, code, design, or fine-tune something else."),
        ("How are you?", "Give helpful friendly response.",
         "Running smoothly on 4 CPU cores with my KV cache warmed up! How can I assist you today?"),

        # AI / Transformer
        ("Explain how a Transformer works.", "Cover embeddings, causal attention, SwiGLU, and loss.",
         "A decoder-only Transformer converts token IDs to vectors, passes them through stacked blocks of RMSNorm, causal self-attention, residual connections, and SwiGLU feed-forward layers, then projects to vocabulary logits. Causal masking ensures each position only sees past tokens, and training minimizes next-token cross-entropy loss with AdamW."),
        ("What is RoPE in JagX AI 2.9?", "Summarize rotary positional embeddings.",
         "RoPE (Rotary Positional Embeddings) rotates pairs of query and key dimensions by position-dependent angles. Their dot product naturally captures relative token distance (t - s) while preserving vector norms."),
        ("Why use Grouped-Query Attention?", "Explain KV sharing benefits.",
         "Grouped-Query Attention (GQA) shares each key-value head across several query heads (3:1 in JagX AI 2.9). This shrinks KV-projection weights and cuts KV-cache memory during generation with minimal quality trade-off."),
        ("What is SwiGLU?", "Define gated FFN formula.",
         "SwiGLU is a gated feed-forward activation: down(silu(gate(x)) * up(x)), where silu(g) = g * sigmoid(g). It outperforms plain MLPs by letting the network modulate features dynamically."),
        ("What is RMSNorm?", "Contrast RMSNorm with LayerNorm.",
         "RMSNorm scales each vector by its inverse root-mean-square times a learned gain vector, skipping mean subtraction. It stabilizes Transformer activations with less compute."),
        ("What is BPE tokenization?", "Explain byte-level merges.",
         "Byte-level BPE starts from 256 raw UTF-8 bytes so any text encodes losslessly with zero unknown tokens, then iteratively merges the most frequent adjacent pairs into subword tokens up to the target vocabulary size."),
        ("What is a KV cache?", "Explain autoregressive speedup.",
         "A KV cache stores previously computed key and value vectors for every Transformer layer so generating each new token only computes projections for the latest token instead of reprocessing the full prompt."),
        ("How does AdamW work?", "Mention moments, bias correction, decoupled decay.",
         "AdamW maintains bias-corrected moving averages of gradients (m) and squared gradients (v) for adaptive per-parameter updates, and applies decoupled weight decay only to 2D matrices—not 1D norm scales."),
        ("What is RAG?", "Explain retrieval grounding.",
         "Retrieval-Augmented Generation (RAG) searches a document index (such as BM25 and TF-IDF cosine similarity) for relevant chunks and grounds answers in up-to-date facts without retraining weights."),
        ("What is perplexity?", "Define exp(cross_entropy).",
         "Perplexity is exp(cross-entropy loss). Lower perplexity means the model assigns higher probability to actual next tokens. Random guessing over a 1024-token vocabulary has perplexity 1024."),
        ("How do you verify backpropagation is correct?", "Describe finite-difference check.",
         "Compare each analytical gradient against central finite differences: (L(w + eps) - L(w - eps)) / (2 * eps). If analytical and numerical values agree closely across every layer, the backward pass is verified."),

        # Programming
        ("Write a Python function to check if a number is prime.", "Use trial division up to sqrt(n).",
         "```python\ndef is_prime(n: int) -> bool:\n    if n < 2:\n        return False\n    i = 2\n    while i * i <= n:\n        if n % i == 0:\n            return False\n        i += 1\n    return True\n```"),
        ("Write a Python function to reverse a string.", "Use slicing.",
         "```python\ndef reverse_text(s: str) -> str:\n    return s[::-1]\n```"),
        ("Write a Python function for Fibonacci numbers.", "Use iterative O(n) time, O(1) space.",
         "```python\ndef fibonacci(n: int) -> list[int]:\n    a, b = 0, 1\n    out = []\n    for _ in range(n):\n        out.append(a)\n        a, b = b, a + b\n    return out\n```"),
        ("Write a binary search function in Python.", "Use O(log n) two-pointer bounds.",
         "```python\ndef binary_search(nums: list[int], target: int) -> int:\n    lo, hi = 0, len(nums) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if nums[mid] == target:\n            return mid\n        if nums[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n```"),
        ("What is the difference between a list and a tuple in Python?", "Compare mutability and use cases.",
         "A list is mutable (you can append, remove, or edit elements) and uses `[]`. A tuple is immutable (fixed after creation), uses `()`, and can serve as a dictionary key when hashable."),
        ("What is Big-O notation?", "Define asymptotic growth.",
         "Big-O notation describes how runtime or memory grows with input size n. Common classes from fastest to slowest are O(1), O(log n), O(n), O(n log n), O(n^2), and O(2^n)."),
        ("How do I prevent SQL injection?", "Recommend parameterized queries.",
         "Always use parameterized queries (placeholders like `?` or `$1`) instead of string concatenation so user input is treated strictly as data, never as executable SQL."),
        ("What is SSE streaming?", "Explain Server-Sent Events.",
         "Server-Sent Events (SSE) keep a standard HTTP response open (`text/event-stream`) so the server can push incremental updates—such as generated tokens or live training loss—in real time."),
        ("What is recursion?", "Define base case and self-call.",
         "Recursion is when a function calls itself on a smaller version of the same problem until reaching a base case that returns directly."),
        ("How should I debug a crashing program?", "Give systematic steps.",
         "1. Reproduce the crash with the smallest possible input. 2. Read the exact traceback and line number. 3. Inspect boundary values and types. 4. Fix the root cause. 5. Add a regression test."),

        # Science, World Knowledge, Creativity
        ("What is the capital of Nigeria?", "Direct factual answer.",
         "The capital of Nigeria is Abuja, located in the Federal Capital Territory. Lagos is Nigeria's largest city and main commercial and technology hub."),
        ("What time zone is Nigeria in?", "State WAT UTC+1.",
         "Nigeria uses West Africa Time (WAT), which is UTC+1 all year round with no daylight saving time."),
        ("Translate 'How are you?' to Pidgin, Yoruba, Igbo, and Hausa.", "Provide respectful common phrases.",
         "Nigerian Pidgin: 'How far?' | Yoruba: 'Bawo ni?' | Igbo: 'Kedu?' | Hausa: 'Sannu' or 'Ina kwana?'."),
        ("What is Newton's second law?", "State F = ma.",
         "Newton's second law states that force equals mass times acceleration: F = m * a."),
        ("What is photosynthesis?", "Explain light + CO2 + H2O -> glucose + O2.",
         "Photosynthesis is how plants and algae convert sunlight, water, and carbon dioxide inside chloroplasts into glucose and release oxygen."),
        ("What is DNA?", "Explain A-T, C-G base pairing.",
         "DNA stores genetic instructions using four bases: A pairs with T, and C pairs with G. Cells transcribe DNA to mRNA and translate codons into proteins."),
        ("What is Bayes' theorem?", "Write formula cleanly.",
         "Bayes' theorem updates probability after observing evidence: P(A|B) = P(B|A) * P(A) / P(B)."),
        ("What is compound interest?", "Give formula.",
         "Compound interest earns interest on both principal and previously accrued interest: A = P * (1 + r/n)^(n*t)."),
        ("Write a short poem about coding.", "Write 4 crisp rhyming lines.",
         "Lines of logic bright and clean,\nQuiet thoughts inside the screen,\nTests turn bugs to lessons learned,\nEvery cycle cleanly earned."),
        ("Write a short tagline for JagX AI 2.9.", "Create crisp original tagline.",
         "JagX AI 2.9 — Built from scratch. Transparent by design. Powered natively."),
        ("Give me 3 tips for writing clearly.", "List actionable writing principles.",
         "1. Put your main point first. 2. Prefer concrete verbs over filler phrases. 3. Break long paragraphs into short scannable chunks with examples."),
        ("How should I plan a software project?", "Provide concise milestone framework.",
         "Define the user goal and scope, split work into small shippable milestones, build a working baseline early, test every boundary, gather feedback, and polish before scaling."),
    ]

    # Balanced knowledge articles (1 concise Q&A per article)
    for art in KNOWLEDGE_ARTICLES:
        title = str(art["title"])
        content = str(art["content"])
        first_sent = content.split(". ")[0].strip() + "."
        core.append((f"Tell me about {title}.", f"Summarize key facts from {art['id']}.", first_sent))

    # Held-out validation set (distinct phrasing of core concepts!)
    val_pairs = [
        ("Can you explain who you are?", "Identify JagX AI 2.9 clearly.", core[0][2]),
        ("Tell me how Transformer models work.", "Summarize decoder-only Transformer blocks.", core[11][2]),
        ("What does RoPE do?", "Explain rotary position embeddings.", core[12][2]),
        ("Why is Grouped-Query Attention useful?", "Summarize GQA KV-cache savings.", core[13][2]),
        ("Which city is Nigeria's capital?", "State Abuja and Lagos.", core[32][2]),
        ("How do you stop SQL injection?", "Recommend parameterized queries.", core[28][2]),
        ("Briefly explain what a KV cache is.", "Describe KV reuse across decode steps.", core[17][2]),
        ("Give me a poem on coding.", "Write 4 rhyming lines about coding.", core[40][2]),
        ("How does RMSNorm differ from LayerNorm?", "Mention skipping mean centering.", core[15][2]),
        ("Explain byte-level BPE briefly.", "Explain UTF-8 base tokens and merges.", core[16][2]),
    ]

    # Add gentle phrasing variants for training robustness
    expanded = list(core)
    for q, th, a in core[:35]:
        if q.startswith("What is "):
            expanded.append(("Explain " + q[8:].rstrip("?") + ".", th, a))
        elif q.startswith("Who are "):
            expanded.append(("Introduce yourself.", th, a))

    # Keep only 12 small arithmetic examples just so neural knows syntax without skewing behavior
    for a, b in [(2, 3), (4, 5), (7, 8), (10, 15), (9, 4), (12, 7)]:
        expanded.append((f"What is {a} + {b}?", f"Add {a} and {b}.", f"{a} + {b} = {a + b}. (For arbitrary math, switch to Math Lab!)"))

    rng.shuffle(expanded)
    (ROOT / "data" / "sft_train.jsonl").write_text(
        "\n".join(json.dumps({"user": u, "think": th, "assistant": a}, ensure_ascii=False) for u, th, a in expanded),
        encoding="utf-8",
    )
    (ROOT / "data" / "sft_val.jsonl").write_text(
        "\n".join(json.dumps({"user": u, "think": th, "assistant": a}, ensure_ascii=False) for u, th, a in val_pairs),
        encoding="utf-8",
    )

    tr_bin = [e for u, th, a in expanded if (e := encode_sft_example(tok, u, th, a)) is not None]
    va_bin = [e for u, th, a in val_pairs if (e := encode_sft_example(tok, u, th, a)) is not None]
    write_sft_bin(tr_bin, ROOT / "data" / "sft_train.bin")
    write_sft_bin(va_bin, ROOT / "data" / "sft_val.bin")
    print(json.dumps({"sft_train": len(tr_bin), "sft_val": len(va_bin)}, indent=2))


if __name__ == "__main__":
    main()
