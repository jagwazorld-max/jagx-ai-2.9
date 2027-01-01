"""JagX AI 2.9 - Native BM25 + TF-IDF hybrid retrieval engine (local RAG memory)."""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Dict, List, Tuple

TOKEN_RE = re.compile(r"[a-z0-9_+#]+")
STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "to", "of",
    "and", "or", "in", "on", "for", "with", "as", "by", "at", "from", "that",
    "this", "it", "its", "about", "what", "how", "why", "who", "when", "where",
    "can", "you", "me", "my", "your", "do", "does", "please", "tell", "explain",
    "give", "write", "make", "i", "we", "they", "have", "has", "had",
}


def tokenize(text: str) -> List[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]


class HybridRetriever:
    """Pure-Python BM25 + TF-IDF cosine hybrid search index."""

    def __init__(self) -> None:
        self.docs: List[Dict[str, Any]] = []
        self.doc_tokens: List[List[str]] = []
        self.doc_tf: List[Counter[str]] = []
        self.df: Counter[str] = Counter()
        self.avg_len: float = 1.0
        self.k1: float = 1.5
        self.b: float = 0.75

    def index(self, documents: List[Dict[str, Any]]) -> None:
        self.docs = list(documents)
        self.doc_tokens = []
        self.doc_tf = []
        self.df = Counter()
        for d in self.docs:
            tags = " ".join(d.get("tags", [])) if isinstance(d.get("tags"), list) else str(d.get("tags", ""))
            full = f"{d.get('title', '')} {d.get('title', '')} {tags} {d.get('content', '')}"
            toks = tokenize(full)
            tf = Counter(toks)
            self.doc_tokens.append(toks)
            self.doc_tf.append(tf)
            for term in tf:
                self.df[term] += 1
        total_len = sum(len(t) for t in self.doc_tokens)
        self.avg_len = (total_len / len(self.docs)) if self.docs else 1.0

    def search(self, query: str, top_k: int = 4, min_score: float = 0.12) -> List[Dict[str, Any]]:
        if not self.docs:
            return []
        q_toks = tokenize(query)
        if not q_toks:
            return []
        n = len(self.docs)
        q_tf = Counter(q_toks)
        scored: List[Tuple[float, float, float, int]] = []

        for idx, (toks, dtf) in enumerate(zip(self.doc_tokens, self.doc_tf)):
            dlen = len(toks)
            if dlen == 0:
                continue
            # BM25 score
            bm25 = 0.0
            for term in q_tf:
                f = dtf.get(term, 0)
                if f == 0:
                    continue
                df = self.df.get(term, 0)
                idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
                denom = f + self.k1 * (1.0 - self.b + self.b * (dlen / max(1e-6, self.avg_len)))
                bm25 += idf * ((f * (self.k1 + 1.0)) / denom)

            # TF-IDF cosine score
            dot = 0.0
            q_norm = 0.0
            d_norm = 0.0
            for term, qf in q_tf.items():
                idf = math.log((n + 1.0) / (self.df.get(term, 0) + 1.0)) + 1.0
                qw = qf * idf
                q_norm += qw * qw
                if term in dtf:
                    dot += qw * (dtf[term] * idf)
            for term, df_cnt in dtf.items():
                idf = math.log((n + 1.0) / (self.df.get(term, 0) + 1.0)) + 1.0
                dw = df_cnt * idf
                d_norm += dw * dw
            cos = dot / (math.sqrt(q_norm) * math.sqrt(d_norm) + 1e-9)

            # Normalize BM25 loosely and fuse
            bm25_norm = 1.0 - math.exp(-bm25 / 3.5)
            hybrid = 0.60 * bm25_norm + 0.40 * cos
            if hybrid >= min_score:
                scored.append((hybrid, bm25, cos, idx))

        scored.sort(key=lambda x: x[0], reverse=True)
        out = []
        for hybrid, bm25, cos, idx in scored[:top_k]:
            d = self.docs[idx]
            out.append({
                "id": d.get("id", str(idx)),
                "title": d.get("title", "Note"),
                "category": d.get("category", "Memory"),
                "source": d.get("source", "builtin"),
                "content": d.get("content", ""),
                "score": round(hybrid, 4),
                "bm25": round(bm25, 3),
                "cosine": round(cos, 3),
            })
        return out
