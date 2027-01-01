"""JagX AI 2.9 - From-scratch lossless byte-level BPE tokenizer.

Special tokens (0..9) + 256 raw UTF-8 byte tokens (10..265) + learned BPE merges.
Zero external tokenizer dependencies.
"""
from __future__ import annotations

import json
import re
import struct
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

SPECIAL_TOKENS = [
    "<|pad|>",       # 0
    "<|bos|>",       # 1
    "<|eos|>",       # 2
    "<|user|>",      # 3
    "<|assistant|>", # 4
    "<|system|>",    # 5
    "<|think|>",     # 6
    "<|/think|>",    # 7
    "<|tool|>",      # 8
    "<|/tool|>",     # 9
]
NUM_SPECIAL = len(SPECIAL_TOKENS)
BYTE_OFFSET = NUM_SPECIAL

# Clean regex pre-tokenizer (keeps leading spaces attached to words, separates digits & punctuation)
PRE_TOKEN_RE = re.compile(
    r" ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\r?\n+|\s+"
)
SPECIAL_RE = re.compile("(" + "|".join(re.escape(t) for t in SPECIAL_TOKENS) + ")")


def _readable_bytes(b: bytes) -> str:
    try:
        s = b.decode("utf-8")
        return s
    except UnicodeDecodeError:
        return "".join(f"\\x{x:02x}" for x in b)


class JagXBPE:
    def __init__(
        self,
        vocab_size: int = 1024,
        merges: Optional[List[Tuple[int, int]]] = None,
    ):
        self.special_to_id: Dict[str, int] = {t: i for i, t in enumerate(SPECIAL_TOKENS)}
        self.id_to_special: Dict[int, str] = {i: t for i, t in enumerate(SPECIAL_TOKENS)}
        self.merges: List[Tuple[int, int]] = merges or []
        self.merge_rank: Dict[Tuple[int, int], int] = {p: i for i, p in enumerate(self.merges)}
        self.id_to_bytes: Dict[int, bytes] = {BYTE_OFFSET + b: bytes([b]) for b in range(256)}
        self.vocab_size = max(vocab_size, BYTE_OFFSET + 256 + len(self.merges))
        self._rebuild_bytes()
        self._piece_cache: Dict[bytes, List[int]] = {}

    def _rebuild_bytes(self) -> None:
        self.id_to_bytes = {BYTE_OFFSET + b: bytes([b]) for b in range(256)}
        next_id = BYTE_OFFSET + 256
        for a, b in self.merges:
            self.id_to_bytes[next_id] = self.id_to_bytes[a] + self.id_to_bytes[b]
            next_id += 1
        self.vocab_size = next_id
        self.merge_rank = {p: i for i, p in enumerate(self.merges)}
        self._piece_cache = {}

    def train(self, text: str, target_vocab_size: int = 1024, min_freq: int = 3) -> Dict[str, object]:
        num_merges = max(0, target_vocab_size - (BYTE_OFFSET + 256))
        # Strip special tags when counting raw text merges
        clean = SPECIAL_RE.sub(" ", text)
        word_counts: Counter[Tuple[int, ...]] = Counter()
        for m in PRE_TOKEN_RE.finditer(clean):
            raw = m.group(0).encode("utf-8")
            if raw:
                word_counts[tuple(BYTE_OFFSET + b for b in raw)] += 1

        words = [[list(k), v] for k, v in word_counts.items()]
        merges: List[Tuple[int, int]] = []
        next_id = BYTE_OFFSET + 256

        # Initial pair frequencies
        pair_counts: Counter[Tuple[int, int]] = Counter()
        for seq, freq in words:
            for i in range(len(seq) - 1):
                pair_counts[(seq[i], seq[i + 1])] += freq

        for _ in range(num_merges):
            if not pair_counts:
                break
            best_pair, best_freq = pair_counts.most_common(1)[0]
            if best_freq < min_freq:
                break
            merges.append(best_pair)
            a, b = best_pair
            new_id = next_id
            next_id += 1

            # Update sequences that contain best_pair and incrementally adjust pair_counts
            for entry in words:
                seq, freq = entry[0], entry[1]
                if len(seq) < 2:
                    continue
                i = 0
                changed = False
                new_seq: List[int] = []
                n = len(seq)
                while i < n:
                    if i + 1 < n and seq[i] == a and seq[i + 1] == b:
                        new_seq.append(new_id)
                        i += 2
                        changed = True
                    else:
                        new_seq.append(seq[i])
                        i += 1
                if changed:
                    for j in range(len(seq) - 1):
                        pair_counts[(seq[j], seq[j + 1])] -= freq
                        if pair_counts[(seq[j], seq[j + 1])] <= 0:
                            del pair_counts[(seq[j], seq[j + 1])]
                    for j in range(len(new_seq) - 1):
                        pair_counts[(new_seq[j], new_seq[j + 1])] += freq
                    entry[0] = new_seq

        self.merges = merges
        self._rebuild_bytes()
        # Compression ratio check on sample
        sample = clean[:20000]
        raw_bytes = len(sample.encode("utf-8"))
        tok_count = len(self.encode(sample))
        return {
            "vocab_size": self.vocab_size,
            "num_merges": len(self.merges),
            "sample_bytes": raw_bytes,
            "sample_tokens": tok_count,
            "bytes_per_token": round(raw_bytes / max(1, tok_count), 3),
        }

    def _encode_piece(self, raw: bytes) -> List[int]:
        cached = self._piece_cache.get(raw)
        if cached is not None:
            return cached
        ids = [BYTE_OFFSET + b for b in raw]
        while len(ids) >= 2:
            best_rank = None
            best_pos = -1
            for i in range(len(ids) - 1):
                r = self.merge_rank.get((ids[i], ids[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_pos = i
            if best_pos == -1:
                break
            a, b = ids[best_pos], ids[best_pos + 1]
            merged = BYTE_OFFSET + 256 + self.merge_rank[(a, b)]
            ids[best_pos:best_pos + 2] = [merged]
        if len(self._piece_cache) < 32768:
            self._piece_cache[raw] = ids
        return ids

    def encode(self, text: str, allow_special: bool = True) -> List[int]:
        if not text:
            return []
        out: List[int] = []
        parts = SPECIAL_RE.split(text) if allow_special else [text]
        for part in parts:
            if not part:
                continue
            if allow_special and part in self.special_to_id:
                out.append(self.special_to_id[part])
                continue
            for m in PRE_TOKEN_RE.finditer(part):
                raw = m.group(0).encode("utf-8")
                if raw:
                    out.extend(self._encode_piece(raw))
        return out

    def decode_piece(self, tid: int) -> str:
        if tid in self.id_to_special:
            return self.id_to_special[tid]
        b = self.id_to_bytes.get(tid, b"")
        return _readable_bytes(b)

    def decode(self, ids: List[int], skip_special: bool = False) -> str:
        buf = bytearray()
        chunks: List[str] = []
        for tid in ids:
            if tid in self.id_to_special:
                if buf:
                    chunks.append(buf.decode("utf-8", errors="replace"))
                    buf.clear()
                if not skip_special:
                    chunks.append(self.id_to_special[tid])
            else:
                b = self.id_to_bytes.get(tid)
                if b:
                    buf.extend(b)
        if buf:
            chunks.append(buf.decode("utf-8", errors="replace"))
        return "".join(chunks)

    def inspect(self, text: str) -> List[Dict[str, object]]:
        ids = self.encode(text, allow_special=True)
        items = []
        for tid in ids:
            is_sp = tid in self.id_to_special
            b = b"" if is_sp else self.id_to_bytes.get(tid, b"")
            items.append({
                "id": tid,
                "piece": self.decode_piece(tid),
                "hex": b.hex() if b else "",
                "is_special": is_sp,
            })
        return items

    def save(self, path: str | Path) -> None:
        p = Path(path)
        payload = {
            "format": "jagx-bpe-v1",
            "vocab_size": self.vocab_size,
            "special_tokens": SPECIAL_TOKENS,
            "byte_offset": BYTE_OFFSET,
            "merges": [[a, b] for a, b in self.merges],
            "vocab_display": [self.decode_piece(i) for i in range(self.vocab_size)],
            "vocab_hex": [
                "" if i in self.id_to_special else self.id_to_bytes[i].hex()
                for i in range(self.vocab_size)
            ],
        }
        p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "JagXBPE":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        merges = [(int(a), int(b)) for a, b in data["merges"]]
        return cls(vocab_size=int(data["vocab_size"]), merges=merges)


def write_flat_bin(token_ids: List[int], path: str | Path) -> None:
    with open(path, "wb") as f:
        f.write(struct.pack(f"<{len(token_ids)}i", *token_ids))


def write_sft_bin(examples: List[Tuple[List[int], List[int]]], path: str | Path) -> None:
    with open(path, "wb") as f:
        f.write(struct.pack("<i", len(examples)))
        for x, y in examples:
            assert len(x) == len(y)
            f.write(struct.pack("<i", len(x)))
            f.write(struct.pack(f"<{len(x)}i", *x))
            f.write(struct.pack(f"<{len(y)}i", *y))
