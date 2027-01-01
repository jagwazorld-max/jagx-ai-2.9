// JagX AI 2.9 — Pure JavaScript Browser-Native Transformer Inference Runtime
// Executes the exact int8-quantized weights exported by `jagx_engine --export-js`
// with RoPE, RMSNorm, SwiGLU, GQA, weight tying, and KV cache directly in the browser!

function b64ToInt8(b64) {
  const bin = atob(b64);
  const out = new Int8Array(bin.length);
  for (let i = 0; i < bin.length; i++) {
    const v = bin.charCodeAt(i);
    out[i] = v > 127 ? v - 256 : v;
  }
  return out;
}

function dequantTensor(t) {
  const q = b64ToInt8(t.q);
  const f = new Float32Array(t.r * t.c);
  for (let r = 0; r < t.r; r++) {
    const s = t.s[r];
    const off = r * t.c;
    for (let c = 0; c < t.c; c++) f[off + c] = q[off + c] * s;
  }
  return f;
}

function rmsnorm(x, w, out, D, eps) {
  let ss = 0;
  for (let i = 0; i < D; i++) ss += x[i] * x[i];
  const inv = 1 / Math.sqrt(ss / D + eps);
  for (let i = 0; i < D; i++) out[i] = x[i] * inv * w[i];
}

function matvec(W, x, y, N, K) {
  for (let n = 0; n < N; n++) {
    let sum = 0;
    const off = n * K;
    for (let k = 0; k < K; k++) sum += W[off + k] * x[k];
    y[n] = sum;
  }
}

export class JagXBrowserModel {
  constructor(modelJson, vocabJson) {
    this.cfg = modelJson.config;
    this.meta = { step: modelJson.step, params: modelJson.params, tokens_seen: modelJson.tokens_seen, history: modelJson.history || [] };
    this.vocab = vocabJson;
    this.tokEmb = dequantTensor(modelJson.weights.tok_emb);
    this.normF = dequantTensor(modelJson.weights.norm_f);
    this.layers = modelJson.weights.layers.map((L) => ({
      norm1: dequantTensor(L.norm1),
      wq: dequantTensor(L.wq),
      wk: dequantTensor(L.wk),
      wv: dequantTensor(L.wv),
      wo: dequantTensor(L.wo),
      norm2: dequantTensor(L.norm2),
      w_gate: dequantTensor(L.w_gate),
      w_up: dequantTensor(L.w_up),
      w_down: dequantTensor(L.w_down),
    }));
    const hd = this.cfg.d_model / this.cfg.n_heads;
    const half = hd / 2;
    this.ropeCos = new Float32Array(this.cfg.max_seq * half);
    this.ropeSin = new Float32Array(this.cfg.max_seq * half);
    for (let p = 0; p < this.cfg.max_seq; p++) {
      for (let k = 0; k < half; k++) {
        const ang = p / Math.pow(this.cfg.rope_theta, (2 * k) / hd);
        this.ropeCos[p * half + k] = Math.cos(ang);
        this.ropeSin[p * half + k] = Math.sin(ang);
      }
    }
    this.mergeRank = new Map();
    vocabJson.merges.forEach(([a, b], idx) => this.mergeRank.set(`${a}:${b}`, idx));
    this.specialToId = {};
    vocabJson.special_tokens.forEach((s, i) => (this.specialToId[s] = i));
    this.encoder = new TextEncoder();
    this.decoder = new TextDecoder("utf-8", { fatal: false });
  }

  encode(text) {
    const bo = this.vocab.byte_offset;
    const spList = this.vocab.special_tokens;
    const spRe = new RegExp("(" + spList.map((s) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|") + ")");
    const preRe = / ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\r?\n+|\s+/g;
    const out = [];
    for (const part of text.split(spRe)) {
      if (!part) continue;
      if (part in this.specialToId) { out.push(this.specialToId[part]); continue; }
      const matches = part.match(preRe) || [];
      for (const m of matches) {
        let ids = Array.from(this.encoder.encode(m), (b) => bo + b);
        while (ids.length >= 2) {
          let bestR = Infinity, bestI = -1;
          for (let i = 0; i < ids.length - 1; i++) {
            const r = this.mergeRank.get(`${ids[i]}:${ids[i + 1]}`);
            if (r !== undefined && r < bestR) { bestR = r; bestI = i; }
          }
          if (bestI < 0) break;
          ids.splice(bestI, 2, bo + 256 + bestR);
        }
        for (const id of ids) out.push(id);
      }
    }
    return out;
  }

  decodePiece(id) {
    if (id < this.vocab.special_tokens.length) return this.vocab.special_tokens[id];
    return this.vocab.vocab_display[id] || "";
  }

  ropeApply(vec, pos, nH) {
    const hd = this.cfg.d_model / this.cfg.n_heads;
    const half = hd / 2;
    const off = pos * half;
    for (let h = 0; h < nH; h++) {
      const base = h * hd;
      for (let k = 0; k < half; k++) {
        const c = this.ropeCos[off + k], s = this.ropeSin[off + k];
        const x0 = vec[base + k], x1 = vec[base + k + half];
        vec[base + k] = x0 * c - x1 * s;
        vec[base + k + half] = x0 * s + x1 * c;
      }
    }
  }

  generate(promptText, { maxNew = 96, temp = 0.45, topP = 0.9, topK = 40, repPen = 1.08 } = {}) {
    const c = this.cfg;
    const D = c.d_model, FF = c.d_ff, V = c.vocab_size;
    const H = c.n_heads, Hkv = c.n_kv_heads, G = H / Hkv, hd = D / H, KVD = Hkv * hd;
    const scale = 1 / Math.sqrt(hd);
    const kvK = Array.from({ length: c.n_layers }, () => new Float32Array(c.max_seq * KVD));
    const kvV = Array.from({ length: c.n_layers }, () => new Float32Array(c.max_seq * KVD));
    const x = new Float32Array(D), xn = new Float32Array(D), q = new Float32Array(D);
    const attnOut = new Float32Array(D), proj = new Float32Array(D);
    const gate = new Float32Array(FF), up = new Float32Array(FF), act = new Float32Array(FF);
    const logits = new Float32Array(V), probs = new Float32Array(V), scores = new Float32Array(c.max_seq);

    const stepTok = (tid, pos) => {
      const eid = Math.max(0, Math.min(V - 1, tid)) * D;
      for (let i = 0; i < D; i++) x[i] = this.tokEmb[eid + i];
      for (let li = 0; li < c.n_layers; li++) {
        const L = this.layers[li];
        rmsnorm(x, L.norm1, xn, D, c.rms_eps);
        matvec(L.wq, xn, q, D, D);
        const ks = kvK[li].subarray(pos * KVD, (pos + 1) * KVD);
        const vs = kvV[li].subarray(pos * KVD, (pos + 1) * KVD);
        matvec(L.wk, xn, ks, KVD, D);
        matvec(L.wv, xn, vs, KVD, D);
        this.ropeApply(q, pos, H);
        this.ropeApply(ks, pos, Hkv);
        for (let h = 0; h < H; h++) {
          const kh = Math.floor(h / G);
          let mx = -Infinity;
          for (let s = 0; s <= pos; s++) {
            let dot = 0;
            const ko = s * KVD + kh * hd;
            const qo = h * hd;
            for (let d = 0; d < hd; d++) dot += q[qo + d] * kvK[li][ko + d];
            scores[s] = dot * scale;
            if (scores[s] > mx) mx = scores[s];
          }
          let denom = 0;
          for (let s = 0; s <= pos; s++) { scores[s] = Math.exp(scores[s] - mx); denom += scores[s]; }
          const invD = 1 / denom;
          const oo = h * hd;
          for (let d = 0; d < hd; d++) attnOut[oo + d] = 0;
          for (let s = 0; s <= pos; s++) {
            const p = scores[s] * invD;
            const vo = s * KVD + kh * hd;
            for (let d = 0; d < hd; d++) attnOut[oo + d] += p * kvV[li][vo + d];
          }
        }
        matvec(L.wo, attnOut, proj, D, D);
        for (let i = 0; i < D; i++) x[i] += proj[i];
        rmsnorm(x, L.norm2, xn, D, c.rms_eps);
        matvec(L.w_gate, xn, gate, FF, D);
        matvec(L.w_up, xn, up, FF, D);
        for (let i = 0; i < FF; i++) act[i] = (gate[i] / (1 + Math.exp(-gate[i]))) * up[i];
        matvec(L.w_down, act, proj, D, FF);
        for (let i = 0; i < D; i++) x[i] += proj[i];
      }
      rmsnorm(x, this.normF, xn, D, c.rms_eps);
      matvec(this.tokEmb, xn, logits, V, D);
    };

    const t0 = performance.now();
    let promptIds = this.encode(promptText);
    const maxP = Math.max(8, c.max_seq - Math.min(maxNew, 128));
    if (promptIds.length > maxP) promptIds = promptIds.slice(-maxP);
    const limit = Math.min(maxNew, c.max_seq - promptIds.length);
    const seen = new Int32Array(V);
    let pos = 0;
    for (const id of promptIds) { seen[id]++; stepTok(id, pos++); }

    const eos = this.specialToId["<|eos|>"];
    const usr = this.specialToId["<|user|>"];
    const idx = Array.from({ length: V }, (_, i) => i);
    const outPieces = [];
    const tokenLog = [];

    for (let g = 0; g < limit; g++) {
      if (repPen > 1.001) {
        for (let v = 0; v < V; v++) if (seen[v] > 0) logits[v] = logits[v] > 0 ? logits[v] / repPen : logits[v] * repPen;
      }
      const te = Math.max(1e-4, temp);
      let mx = logits[0];
      for (let v = 1; v < V; v++) if (logits[v] > mx) mx = logits[v];
      let sum = 0;
      for (let v = 0; v < V; v++) { probs[v] = Math.exp((logits[v] - mx) / te); sum += probs[v]; }
      for (let v = 0; v < V; v++) probs[v] /= sum;
      idx.sort((a, b) => probs[b] - probs[a]);
      let next = idx[0];
      if (temp > 1e-3) {
        let cum = 0, keep = 0;
        for (let j = 0; j < Math.min(topK, V); j++) { cum += probs[idx[j]]; keep++; if (cum >= topP) break; }
        const r = Math.random() * cum;
        let run = 0;
        for (let j = 0; j < keep; j++) { run += probs[idx[j]]; if (r <= run) { next = idx[j]; break; } }
      }
      const piece = this.decodePiece(next);
      outPieces.push(piece);
      if (next >= this.vocab.special_tokens.length) {
        tokenLog.push({
          piece,
          p: Number(probs[next].toFixed(4)),
          top5: idx.slice(0, 5).map((id) => ({ piece: this.decodePiece(id), p: Number(probs[id].toFixed(4)) })),
        });
      }
      if (next === eos || next === usr || pos >= c.max_seq - 1) break;
      seen[next]++;
      stepTok(next, pos++);
    }
    const ms = performance.now() - t0;
    return {
      raw: outPieces.join(""),
      tokenLog,
      generated: outPieces.length,
      ms: Number(ms.toFixed(1)),
      tokPerSec: Number((outPieces.length / Math.max(0.001, ms / 1000)).toFixed(1)),
    };
  }
}
