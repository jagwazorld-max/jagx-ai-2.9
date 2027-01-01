// JagX AI 2.9 - Custom From-Scratch C++17 / OpenMP Transformer Engine
// Architecture: Decoder-only Transformer with RoPE, RMSNorm, SwiGLU, GQA, Weight Tying, KV Cache.
// Zero external ML dependencies: hand-written forward pass, analytical backward pass, AdamW,
// finite-difference gradient checker, streaming KV-cache inference, and quantized JS export.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <omp.h>
#include <random>
#include <sstream>
#include <string>
#include <vector>
#include <chrono>

static constexpr uint32_t JAGX_MAGIC = 0x5847414A; // "JAGX"
static constexpr uint32_t JAGX_VERSION = 290;      // JagX 2.9

struct Config {
    int vocab_size = 1024;
    int d_model = 192;
    int n_layers = 6;
    int n_heads = 6;
    int n_kv_heads = 2;
    int d_ff = 512;
    int max_seq = 256;
    float rope_theta = 10000.0f;
    float rms_eps = 1e-5f;

    int head_dim() const { return d_model / n_heads; }
    int kv_dim() const { return n_kv_heads * head_dim(); }
    int group_size() const { return n_heads / n_kv_heads; }
};

struct Tensor {
    std::vector<float> data;
    bool is_matrix = false;
    int rows = 0;
    int cols = 0;
    Tensor() = default;
    void init(size_t n, bool mat = false, int r = 0, int c = 0) {
        data.assign(n, 0.0f);
        is_matrix = mat;
        rows = r;
        cols = c;
    }
    void zero() { std::fill(data.begin(), data.end(), 0.0f); }
    float* ptr() { return data.data(); }
    const float* ptr() const { return data.data(); }
    size_t size() const { return data.size(); }
};

// Base64 encoder for browser export
static std::string base64_encode(const uint8_t* data, size_t len) {
    static const char tbl[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    for (size_t i = 0; i < len; i += 3) {
        uint32_t v = uint32_t(data[i]) << 16;
        if (i + 1 < len) v |= uint32_t(data[i + 1]) << 8;
        if (i + 2 < len) v |= uint32_t(data[i + 2]);
        out.push_back(tbl[(v >> 18) & 63]);
        out.push_back(tbl[(v >> 12) & 63]);
        out.push_back((i + 1 < len) ? tbl[(v >> 6) & 63] : '=');
        out.push_back((i + 2 < len) ? tbl[v & 63] : '=');
    }
    return out;
}

static std::string json_escape(const std::string& s) {
    std::string o;
    for (unsigned char c : s) {
        if (c == '"') o += "\\\"";
        else if (c == '\\') o += "\\\\";
        else if (c == '\n') o += "\\n";
        else if (c == '\r') o += "\\r";
        else if (c == '\t') o += "\\t";
        else if (c < 0x20) {
            char buf[8];
            snprintf(buf, sizeof(buf), "\\u%04x", c);
            o += buf;
        } else o.push_back((char)c);
    }
    return o;
}

// Fast matrix ops (auto-vectorized by GCC with -O3 -march=native)
// Y[M, N] = X[M, K] @ W[N, K]^T (accumulate if accum=true)
static inline void matmul_nt(const float* X, const float* W, float* Y, int M, int N, int K, bool accum = false) {
    for (int m = 0; m < M; ++m) {
        const float* xrow = X + size_t(m) * K;
        float* yrow = Y + size_t(m) * N;
        for (int n = 0; n < N; ++n) {
            const float* wrow = W + size_t(n) * K;
            float sum = 0.0f;
            #pragma omp simd reduction(+:sum)
            for (int k = 0; k < K; ++k) {
                sum += xrow[k] * wrow[k];
            }
            yrow[n] = accum ? (yrow[n] + sum) : sum;
        }
    }
}

// Single-vector fast matvec y[N] = W[N, K] @ x[K]
static inline void matvec(const float* W, const float* x, float* y, int N, int K) {
    #pragma omp parallel for if(N >= 128) schedule(static)
    for (int n = 0; n < N; ++n) {
        const float* wrow = W + size_t(n) * K;
        float sum = 0.0f;
        #pragma omp simd reduction(+:sum)
        for (int k = 0; k < K; ++k) {
            sum += wrow[k] * x[k];
        }
        y[n] = sum;
    }
}

// dX[M, K] += dY[M, N] @ W[N, K]
static inline void matmul_nn_acc(const float* dY, const float* W, float* dX, int M, int N, int K) {
    for (int m = 0; m < M; ++m) {
        const float* dyrow = dY + size_t(m) * N;
        float* dxrow = dX + size_t(m) * K;
        for (int n = 0; n < N; ++n) {
            float g = dyrow[n];
            if (g == 0.0f) continue;
            const float* wrow = W + size_t(n) * K;
            #pragma omp simd
            for (int k = 0; k < K; ++k) {
                dxrow[k] += g * wrow[k];
            }
        }
    }
}

// dW[N, K] += dY[M, N]^T @ X[M, K]
static inline void matmul_tn_acc(const float* dY, const float* X, float* dW, int M, int N, int K) {
    for (int m = 0; m < M; ++m) {
        const float* dyrow = dY + size_t(m) * N;
        const float* xrow = X + size_t(m) * K;
        for (int n = 0; n < N; ++n) {
            float g = dyrow[n];
            if (g == 0.0f) continue;
            float* dwrow = dW + size_t(n) * K;
            #pragma omp simd
            for (int k = 0; k < K; ++k) {
                dwrow[k] += g * xrow[k];
            }
        }
    }
}

static inline void rmsnorm_fwd(const float* x, const float* w, float* y, float* inv_rms_out, int T, int D, float eps) {
    for (int t = 0; t < T; ++t) {
        const float* xr = x + size_t(t) * D;
        float* yr = y + size_t(t) * D;
        float ss = 0.0f;
        #pragma omp simd reduction(+:ss)
        for (int i = 0; i < D; ++i) ss += xr[i] * xr[i];
        float inv = 1.0f / std::sqrt(ss / float(D) + eps);
        if (inv_rms_out) inv_rms_out[t] = inv;
        #pragma omp simd
        for (int i = 0; i < D; ++i) yr[i] = xr[i] * inv * w[i];
    }
}

static inline void rmsnorm_bwd(const float* x, const float* w, const float* inv_rms,
                               const float* dy, float* dx, float* dw, int T, int D) {
    for (int t = 0; t < T; ++t) {
        const float* xr = x + size_t(t) * D;
        const float* dyr = dy + size_t(t) * D;
        float* dxr = dx + size_t(t) * D;
        float inv = inv_rms[t];
        float dot_ux = 0.0f;
        #pragma omp simd reduction(+:dot_ux)
        for (int i = 0; i < D; ++i) {
            dot_ux += (dyr[i] * w[i]) * xr[i];
        }
        float c = (dot_ux / float(D)) * inv * inv;
        #pragma omp simd
        for (int i = 0; i < D; ++i) {
            dw[i] += dyr[i] * xr[i] * inv;
            dxr[i] += inv * (dyr[i] * w[i] - xr[i] * c);
        }
    }
}

struct LayerWeights {
    Tensor norm1, wq, wk, wv, wo;
    Tensor norm2, w_gate, w_up, w_down;
};

struct LossPoint {
    int32_t step;
    float train_loss;
    float val_loss;
};

struct Model {
    Config cfg;
    Tensor tok_emb;
    std::vector<LayerWeights> layers;
    Tensor norm_f;
    // RoPE cos/sin tables [max_seq, head_dim/2]
    std::vector<float> rope_cos, rope_sin;
    // Training metadata
    int32_t step = 0;
    int64_t tokens_seen = 0;
    std::vector<LossPoint> history;

    void allocate(const Config& c) {
        cfg = c;
        int D = c.d_model, V = c.vocab_size, KVD = c.kv_dim(), FF = c.d_ff;
        tok_emb.init(size_t(V) * D, true, V, D);
        layers.resize(c.n_layers);
        for (auto& L : layers) {
            L.norm1.init(D, false, 1, D);
            L.wq.init(size_t(D) * D, true, D, D);
            L.wk.init(size_t(KVD) * D, true, KVD, D);
            L.wv.init(size_t(KVD) * D, true, KVD, D);
            L.wo.init(size_t(D) * D, true, D, D);
            L.norm2.init(D, false, 1, D);
            L.w_gate.init(size_t(FF) * D, true, FF, D);
            L.w_up.init(size_t(FF) * D, true, FF, D);
            L.w_down.init(size_t(D) * FF, true, D, FF);
        }
        norm_f.init(D, false, 1, D);
        build_rope();
    }

    void build_rope() {
        int hd = cfg.head_dim();
        int half = hd / 2;
        rope_cos.assign(size_t(cfg.max_seq) * half, 0.0f);
        rope_sin.assign(size_t(cfg.max_seq) * half, 0.0f);
        for (int pos = 0; pos < cfg.max_seq; ++pos) {
            for (int k = 0; k < half; ++k) {
                float freq = 1.0f / std::pow(cfg.rope_theta, float(2 * k) / float(hd));
                float ang = float(pos) * freq;
                rope_cos[size_t(pos) * half + k] = std::cos(ang);
                rope_sin[size_t(pos) * half + k] = std::sin(ang);
            }
        }
    }

    void init_random(uint64_t seed) {
        std::mt19937_64 rng(seed);
        auto fill_norm = [&](Tensor& t, float std_dev) {
            std::normal_distribution<float> dist(0.0f, std_dev);
            for (auto& v : t.data) v = dist(rng);
        };
        auto fill_ones = [&](Tensor& t) {
            std::fill(t.data.begin(), t.data.end(), 1.0f);
        };
        float emb_std = 0.02f;
        float res_scale = 1.0f / std::sqrt(float(2 * cfg.n_layers));
        fill_norm(tok_emb, emb_std);
        for (auto& L : layers) {
            fill_ones(L.norm1);
            fill_norm(L.wq, 1.0f / std::sqrt(float(cfg.d_model)));
            fill_norm(L.wk, 1.0f / std::sqrt(float(cfg.d_model)));
            fill_norm(L.wv, 1.0f / std::sqrt(float(cfg.d_model)));
            fill_norm(L.wo, res_scale / std::sqrt(float(cfg.d_model)));
            fill_ones(L.norm2);
            fill_norm(L.w_gate, 1.0f / std::sqrt(float(cfg.d_model)));
            fill_norm(L.w_up, 1.0f / std::sqrt(float(cfg.d_model)));
            fill_norm(L.w_down, res_scale / std::sqrt(float(cfg.d_ff)));
        }
        fill_ones(norm_f);
        step = 0;
        tokens_seen = 0;
        history.clear();
    }

    // Ordered parameter list (for AdamW, grad check, serialization)
    std::vector<Tensor*> param_ptrs() {
        std::vector<Tensor*> p;
        p.push_back(&tok_emb);
        for (auto& L : layers) {
            p.push_back(&L.norm1);
            p.push_back(&L.wq);
            p.push_back(&L.wk);
            p.push_back(&L.wv);
            p.push_back(&L.wo);
            p.push_back(&L.norm2);
            p.push_back(&L.w_gate);
            p.push_back(&L.w_up);
            p.push_back(&L.w_down);
        }
        p.push_back(&norm_f);
        return p;
    }

    std::vector<const Tensor*> param_ptrs() const {
        std::vector<const Tensor*> p;
        p.push_back(&tok_emb);
        for (auto& L : layers) {
            p.push_back(&L.norm1);
            p.push_back(&L.wq);
            p.push_back(&L.wk);
            p.push_back(&L.wv);
            p.push_back(&L.wo);
            p.push_back(&L.norm2);
            p.push_back(&L.w_gate);
            p.push_back(&L.w_up);
            p.push_back(&L.w_down);
        }
        p.push_back(&norm_f);
        return p;
    }

    size_t num_params() const {
        size_t total = 0;
        for (auto* t : param_ptrs()) total += t->size();
        return total;
    }

    void rope_apply(float* vec, int pos, int n_h, bool backward) const {
        int hd = cfg.head_dim();
        int half = hd / 2;
        const float* cs = rope_cos.data() + size_t(pos) * half;
        const float* sn = rope_sin.data() + size_t(pos) * half;
        for (int h = 0; h < n_h; ++h) {
            float* vh = vec + size_t(h) * hd;
            for (int k = 0; k < half; ++k) {
                float x0 = vh[k];
                float x1 = vh[k + half];
                float c = cs[k], s = sn[k];
                if (!backward) {
                    vh[k]        = x0 * c - x1 * s;
                    vh[k + half] = x0 * s + x1 * c;
                } else {
                    vh[k]        = x0 * c + x1 * s;
                    vh[k + half] = -x0 * s + x1 * c;
                }
            }
        }
    }

    bool save(const std::string& path) const {
        std::ofstream f(path, std::ios::binary);
        if (!f) return false;
        f.write((const char*)&JAGX_MAGIC, sizeof(JAGX_MAGIC));
        f.write((const char*)&JAGX_VERSION, sizeof(JAGX_VERSION));
        f.write((const char*)&cfg, sizeof(cfg));
        f.write((const char*)&step, sizeof(step));
        f.write((const char*)&tokens_seen, sizeof(tokens_seen));
        int32_t hlen = (int32_t)history.size();
        f.write((const char*)&hlen, sizeof(hlen));
        if (hlen > 0) f.write((const char*)history.data(), hlen * sizeof(LossPoint));
        for (auto* t : param_ptrs()) {
            f.write((const char*)t->ptr(), t->size() * sizeof(float));
        }
        return f.good();
    }

    bool load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        uint32_t magic = 0, ver = 0;
        f.read((char*)&magic, sizeof(magic));
        f.read((char*)&ver, sizeof(ver));
        if (magic != JAGX_MAGIC || ver != JAGX_VERSION) return false;
        Config c;
        f.read((char*)&c, sizeof(c));
        allocate(c);
        f.read((char*)&step, sizeof(step));
        f.read((char*)&tokens_seen, sizeof(tokens_seen));
        int32_t hlen = 0;
        f.read((char*)&hlen, sizeof(hlen));
        history.resize(std::max(0, hlen));
        if (hlen > 0) f.read((char*)history.data(), hlen * sizeof(LossPoint));
        for (auto* t : param_ptrs()) {
            f.read((char*)t->ptr(), t->size() * sizeof(float));
        }
        return f.good();
    }

    bool export_js_json(const std::string& path) const {
        std::ofstream f(path);
        if (!f) return false;
        auto write_quant = [&](const std::string& key, const Tensor& t, bool comma) {
            int rows = t.is_matrix ? t.rows : 1;
            int cols = t.is_matrix ? t.cols : (int)t.size();
            std::vector<int8_t> q(size_t(rows) * cols);
            std::vector<float> scales(rows);
            for (int r = 0; r < rows; ++r) {
                const float* row = t.ptr() + size_t(r) * cols;
                float amax = 0.0f;
                for (int c = 0; c < cols; ++c) amax = std::max(amax, std::fabs(row[c]));
                float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
                scales[r] = sc;
                float inv = 1.0f / sc;
                for (int c = 0; c < cols; ++c) {
                    int v = (int)std::lrintf(row[c] * inv);
                    v = std::max(-127, std::min(127, v));
                    q[size_t(r) * cols + c] = (int8_t)v;
                }
            }
            f << "\"" << key << "\":{\"r\":" << rows << ",\"c\":" << cols
              << ",\"q\":\"" << base64_encode((const uint8_t*)q.data(), q.size())
              << "\",\"s\":[";
            f << std::setprecision(6);
            for (int r = 0; r < rows; ++r) {
                if (r) f << ",";
                f << scales[r];
            }
            f << "]}" << (comma ? "," : "");
        };

        f << "{\"name\":\"JagX AI 2.9\",\"format\":\"jagx-int8-v1\",\"config\":{"
          << "\"vocab_size\":" << cfg.vocab_size
          << ",\"d_model\":" << cfg.d_model
          << ",\"n_layers\":" << cfg.n_layers
          << ",\"n_heads\":" << cfg.n_heads
          << ",\"n_kv_heads\":" << cfg.n_kv_heads
          << ",\"d_ff\":" << cfg.d_ff
          << ",\"max_seq\":" << cfg.max_seq
          << ",\"rope_theta\":" << cfg.rope_theta
          << ",\"rms_eps\":" << cfg.rms_eps
          << "},\"step\":" << step
          << ",\"tokens_seen\":" << tokens_seen
          << ",\"params\":" << num_params()
          << ",\"history\":[";
        for (size_t i = 0; i < history.size(); ++i) {
            if (i) f << ",";
            f << "{\"step\":" << history[i].step
              << ",\"train\":" << history[i].train_loss
              << ",\"val\":" << history[i].val_loss << "}";
        }
        f << "],\"weights\":{";
        write_quant("tok_emb", tok_emb, true);
        write_quant("norm_f", norm_f, true);
        f << "\"layers\":[";
        for (int i = 0; i < cfg.n_layers; ++i) {
            if (i) f << ",";
            const auto& L = layers[i];
            f << "{";
            write_quant("norm1", L.norm1, true);
            write_quant("wq", L.wq, true);
            write_quant("wk", L.wk, true);
            write_quant("wv", L.wv, true);
            write_quant("wo", L.wo, true);
            write_quant("norm2", L.norm2, true);
            write_quant("w_gate", L.w_gate, true);
            write_quant("w_up", L.w_up, true);
            write_quant("w_down", L.w_down, false);
            f << "}";
        }
        f << "]}}\n";
        return f.good();
    }
};

// Reusable per-sample workspace for forward + backward
struct SampleActs {
    int T = 0;
    std::vector<float> x_in;       // [T, D] before layer 0
    struct LayerActs {
        std::vector<float> x;        // [T, D] residual input to layer
        std::vector<float> inv1;     // [T]
        std::vector<float> xn1;      // [T, D]
        std::vector<float> q;        // [T, D] (after RoPE)
        std::vector<float> k;        // [T, KVD] (after RoPE)
        std::vector<float> v;        // [T, KVD]
        std::vector<float> probs;    // [H, T, T] lower triangular used
        std::vector<float> attn_out; // [T, D]
        std::vector<float> x_mid;    // [T, D] after attn residual
        std::vector<float> inv2;     // [T]
        std::vector<float> xn2;      // [T, D]
        std::vector<float> gate;     // [T, FF]
        std::vector<float> up;       // [T, FF]
        std::vector<float> act;      // [T, FF] silu(gate) * up
    };
    std::vector<LayerActs> layers;
    std::vector<float> x_pre_norm; // [T, D]
    std::vector<float> inv_f;      // [T]
    std::vector<float> x_final;    // [T, D]
    std::vector<float> logits;     // [T, V]

    void resize(const Config& c, int seq_len) {
        if (T == seq_len && (int)layers.size() == c.n_layers) return;
        T = seq_len;
        int D = c.d_model, KVD = c.kv_dim(), FF = c.d_ff, V = c.vocab_size, H = c.n_heads;
        x_in.resize(size_t(T) * D);
        layers.resize(c.n_layers);
        for (auto& L : layers) {
            L.x.resize(size_t(T) * D);
            L.inv1.resize(T);
            L.xn1.resize(size_t(T) * D);
            L.q.resize(size_t(T) * D);
            L.k.resize(size_t(T) * KVD);
            L.v.resize(size_t(T) * KVD);
            L.probs.resize(size_t(H) * T * T);
            L.attn_out.resize(size_t(T) * D);
            L.x_mid.resize(size_t(T) * D);
            L.inv2.resize(T);
            L.xn2.resize(size_t(T) * D);
            L.gate.resize(size_t(T) * FF);
            L.up.resize(size_t(T) * FF);
            L.act.resize(size_t(T) * FF);
        }
        x_pre_norm.resize(size_t(T) * D);
        inv_f.resize(T);
        x_final.resize(size_t(T) * D);
        logits.resize(size_t(T) * V);
    }
};

struct GradBuf {
    std::vector<Tensor> grads;
    void allocate(const Model& m) {
        auto ps = m.param_ptrs();
        grads.resize(ps.size());
        for (size_t i = 0; i < ps.size(); ++i) {
            grads[i].init(ps[i]->size(), ps[i]->is_matrix, ps[i]->rows, ps[i]->cols);
        }
    }
    void zero() {
        for (auto& g : grads) g.zero();
    }
    void add_from(const GradBuf& o) {
        for (size_t i = 0; i < grads.size(); ++i) {
            size_t n = grads[i].size();
            float* a = grads[i].ptr();
            const float* b = o.grads[i].ptr();
            #pragma omp simd
            for (size_t j = 0; j < n; ++j) a[j] += b[j];
        }
    }
    void scale(float s) {
        for (auto& g : grads) {
            size_t n = g.size();
            float* a = g.ptr();
            #pragma omp simd
            for (size_t j = 0; j < n; ++j) a[j] *= s;
        }
    }
    double norm_sq() const {
        double s = 0.0;
        for (const auto& g : grads) {
            for (float v : g.data) s += double(v) * double(v);
        }
        return s;
    }
};

// Returns (sum_loss, valid_token_count)
static std::pair<double, int> forward_sample(
    const Model& m, const int* tokens, const int* targets, int T,
    SampleActs& a, bool compute_loss = true)
{
    const Config& c = m.cfg;
    int D = c.d_model, KVD = c.kv_dim(), FF = c.d_ff, V = c.vocab_size;
    int H = c.n_heads, Hkv = c.n_kv_heads, G = c.group_size(), hd = c.head_dim();
    float attn_scale = 1.0f / std::sqrt(float(hd));

    a.resize(c, T);
    // Embedding lookup
    for (int t = 0; t < T; ++t) {
        int id = std::max(0, std::min(V - 1, tokens[t]));
        std::memcpy(a.x_in.data() + size_t(t) * D,
                    m.tok_emb.ptr() + size_t(id) * D,
                    size_t(D) * sizeof(float));
    }

    const float* cur_x = a.x_in.data();
    std::vector<float> tmp_proj(size_t(T) * D);
    std::vector<float> scores(T);

    for (int li = 0; li < c.n_layers; ++li) {
        const auto& L = m.layers[li];
        auto& LA = a.layers[li];
        std::memcpy(LA.x.data(), cur_x, size_t(T) * D * sizeof(float));

        rmsnorm_fwd(LA.x.data(), L.norm1.ptr(), LA.xn1.data(), LA.inv1.data(), T, D, c.rms_eps);
        matmul_nt(LA.xn1.data(), L.wq.ptr(), LA.q.data(), T, D, D);
        matmul_nt(LA.xn1.data(), L.wk.ptr(), LA.k.data(), T, KVD, D);
        matmul_nt(LA.xn1.data(), L.wv.ptr(), LA.v.data(), T, KVD, D);

        for (int t = 0; t < T; ++t) {
            m.rope_apply(LA.q.data() + size_t(t) * D, t, H, false);
            m.rope_apply(LA.k.data() + size_t(t) * KVD, t, Hkv, false);
        }

        // Causal GQA attention
        for (int h = 0; h < H; ++h) {
            int kh = h / G;
            for (int t = 0; t < T; ++t) {
                const float* qvec = LA.q.data() + size_t(t) * D + size_t(h) * hd;
                float mx = -std::numeric_limits<float>::infinity();
                for (int s = 0; s <= t; ++s) {
                    const float* kvec = LA.k.data() + size_t(s) * KVD + size_t(kh) * hd;
                    float dot = 0.0f;
                    #pragma omp simd reduction(+:dot)
                    for (int d = 0; d < hd; ++d) dot += qvec[d] * kvec[d];
                    float sc = dot * attn_scale;
                    scores[s] = sc;
                    if (sc > mx) mx = sc;
                }
                float denom = 0.0f;
                float* prow = LA.probs.data() + (size_t(h) * T + t) * T;
                for (int s = 0; s <= t; ++s) {
                    float e = std::exp(scores[s] - mx);
                    prow[s] = e;
                    denom += e;
                }
                float inv_d = 1.0f / denom;
                float* ovec = LA.attn_out.data() + size_t(t) * D + size_t(h) * hd;
                std::fill(ovec, ovec + hd, 0.0f);
                for (int s = 0; s <= t; ++s) {
                    float p = prow[s] * inv_d;
                    prow[s] = p;
                    const float* vvec = LA.v.data() + size_t(s) * KVD + size_t(kh) * hd;
                    #pragma omp simd
                    for (int d = 0; d < hd; ++d) ovec[d] += p * vvec[d];
                }
            }
        }

        // Wo projection + residual
        matmul_nt(LA.attn_out.data(), L.wo.ptr(), tmp_proj.data(), T, D, D);
        for (size_t i = 0; i < size_t(T) * D; ++i) LA.x_mid[i] = LA.x[i] + tmp_proj[i];

        // RMSNorm2 + SwiGLU FFN
        rmsnorm_fwd(LA.x_mid.data(), L.norm2.ptr(), LA.xn2.data(), LA.inv2.data(), T, D, c.rms_eps);
        matmul_nt(LA.xn2.data(), L.w_gate.ptr(), LA.gate.data(), T, FF, D);
        matmul_nt(LA.xn2.data(), L.w_up.ptr(), LA.up.data(), T, FF, D);
        size_t tff = size_t(T) * FF;
        #pragma omp simd
        for (size_t i = 0; i < tff; ++i) {
            float g = LA.gate[i];
            float sig = 1.0f / (1.0f + std::exp(-g));
            LA.act[i] = (g * sig) * LA.up[i];
        }
        matmul_nt(LA.act.data(), L.w_down.ptr(), tmp_proj.data(), T, D, FF);
        float* next_buf = (li + 1 < c.n_layers) ? a.layers[li + 1].x.data() : a.x_pre_norm.data();
        for (size_t i = 0; i < size_t(T) * D; ++i) next_buf[i] = LA.x_mid[i] + tmp_proj[i];
        cur_x = next_buf;
    }

    rmsnorm_fwd(a.x_pre_norm.data(), m.norm_f.ptr(), a.x_final.data(), a.inv_f.data(), T, D, c.rms_eps);
    matmul_nt(a.x_final.data(), m.tok_emb.ptr(), a.logits.data(), T, V, D);

    if (!compute_loss || !targets) return {0.0, 0};
    double loss_sum = 0.0;
    int valid = 0;
    for (int t = 0; t < T; ++t) {
        int tgt = targets[t];
        if (tgt < 0 || tgt >= V) continue;
        const float* lg = a.logits.data() + size_t(t) * V;
        float mx = lg[0];
        for (int v = 1; v < V; ++v) if (lg[v] > mx) mx = lg[v];
        double lse = 0.0;
        for (int v = 0; v < V; ++v) lse += std::exp(double(lg[v] - mx));
        loss_sum += (double(mx) + std::log(lse)) - double(lg[tgt]);
        ++valid;
    }
    return {loss_sum, valid};
}

// Backward pass accumulating into gb (already sized to m.param_ptrs()).
// Expects loss scaling factor `inv_norm` (e.g., 1.0f / total_valid_tokens_in_batch).
static void backward_sample(
    const Model& m, const int* tokens, const int* targets, int T,
    const SampleActs& a, GradBuf& gb, float inv_norm)
{
    const Config& c = m.cfg;
    int D = c.d_model, KVD = c.kv_dim(), FF = c.d_ff, V = c.vocab_size;
    int H = c.n_heads, Hkv = c.n_kv_heads, G = c.group_size(), hd = c.head_dim();
    float attn_scale = 1.0f / std::sqrt(float(hd));

    // Parameter index map: 0=tok_emb, per layer 1+li*9 + [0:n1,1:wq,2:wk,3:wv,4:wo,5:n2,6:wg,7:wu,8:wd], last=norm_f
    float* g_emb = gb.grads[0].ptr();
    float* g_normf = gb.grads.back().ptr();

    // 1. Cross-entropy grad wrt logits
    std::vector<float> dlogits(size_t(T) * V, 0.0f);
    for (int t = 0; t < T; ++t) {
        int tgt = targets[t];
        if (tgt < 0 || tgt >= V) continue;
        const float* lg = a.logits.data() + size_t(t) * V;
        float* dlg = dlogits.data() + size_t(t) * V;
        float mx = lg[0];
        for (int v = 1; v < V; ++v) if (lg[v] > mx) mx = lg[v];
        float sum = 0.0f;
        for (int v = 0; v < V; ++v) {
            float e = std::exp(lg[v] - mx);
            dlg[v] = e;
            sum += e;
        }
        float inv_s = inv_norm / sum;
        #pragma omp simd
        for (int v = 0; v < V; ++v) dlg[v] *= inv_s;
        dlg[tgt] -= inv_norm;
    }

    // 2. Tied lm_head backward
    std::vector<float> dx_final(size_t(T) * D, 0.0f);
    matmul_nn_acc(dlogits.data(), m.tok_emb.ptr(), dx_final.data(), T, V, D);
    matmul_tn_acc(dlogits.data(), a.x_final.data(), g_emb, T, V, D);

    // 3. Final RMSNorm backward
    std::vector<float> dx_cur(size_t(T) * D, 0.0f);
    rmsnorm_bwd(a.x_pre_norm.data(), m.norm_f.ptr(), a.inv_f.data(),
                dx_final.data(), dx_cur.data(), g_normf, T, D);

    std::vector<float> d_act(size_t(T) * FF), d_gate(size_t(T) * FF), d_up(size_t(T) * FF);
    std::vector<float> d_xn2(size_t(T) * D), d_xmid(size_t(T) * D);
    std::vector<float> d_attn(size_t(T) * D), d_q(size_t(T) * D);
    std::vector<float> d_k(size_t(T) * KVD), d_v(size_t(T) * KVD);
    std::vector<float> d_xn1(size_t(T) * D), d_prev(size_t(T) * D);
    std::vector<float> dprobs(T);

    // 4. Reverse layers
    for (int li = c.n_layers - 1; li >= 0; --li) {
        const auto& L = m.layers[li];
        const auto& LA = a.layers[li];
        size_t base = 1 + size_t(li) * 9;
        float* g_n1 = gb.grads[base + 0].ptr();
        float* g_wq = gb.grads[base + 1].ptr();
        float* g_wk = gb.grads[base + 2].ptr();
        float* g_wv = gb.grads[base + 3].ptr();
        float* g_wo = gb.grads[base + 4].ptr();
        float* g_n2 = gb.grads[base + 5].ptr();
        float* g_wg = gb.grads[base + 6].ptr();
        float* g_wu = gb.grads[base + 7].ptr();
        float* g_wd = gb.grads[base + 8].ptr();

        // Residual copy into d_xmid
        std::memcpy(d_xmid.data(), dx_cur.data(), size_t(T) * D * sizeof(float));

        // w_down backward
        std::fill(d_act.begin(), d_act.end(), 0.0f);
        matmul_nn_acc(dx_cur.data(), L.w_down.ptr(), d_act.data(), T, D, FF);
        matmul_tn_acc(dx_cur.data(), LA.act.data(), g_wd, T, D, FF);

        // SwiGLU backward
        size_t tff = size_t(T) * FF;
        #pragma omp simd
        for (size_t i = 0; i < tff; ++i) {
            float g = LA.gate[i];
            float u = LA.up[i];
            float sig = 1.0f / (1.0f + std::exp(-g));
            float silu = g * sig;
            float da = d_act[i];
            d_up[i] = da * silu;
            d_gate[i] = da * u * (sig + g * sig * (1.0f - sig));
        }

        // w_gate, w_up backward
        std::fill(d_xn2.begin(), d_xn2.end(), 0.0f);
        matmul_nn_acc(d_gate.data(), L.w_gate.ptr(), d_xn2.data(), T, FF, D);
        matmul_tn_acc(d_gate.data(), LA.xn2.data(), g_wg, T, FF, D);
        matmul_nn_acc(d_up.data(), L.w_up.ptr(), d_xn2.data(), T, FF, D);
        matmul_tn_acc(d_up.data(), LA.xn2.data(), g_wu, T, FF, D);

        // norm2 backward
        rmsnorm_bwd(LA.x_mid.data(), L.norm2.ptr(), LA.inv2.data(),
                    d_xn2.data(), d_xmid.data(), g_n2, T, D);

        // Attention residual into d_prev
        std::memcpy(d_prev.data(), d_xmid.data(), size_t(T) * D * sizeof(float));

        // wo backward
        std::fill(d_attn.begin(), d_attn.end(), 0.0f);
        matmul_nn_acc(d_xmid.data(), L.wo.ptr(), d_attn.data(), T, D, D);
        matmul_tn_acc(d_xmid.data(), LA.attn_out.data(), g_wo, T, D, D);

        // Causal GQA attention backward
        std::fill(d_q.begin(), d_q.end(), 0.0f);
        std::fill(d_k.begin(), d_k.end(), 0.0f);
        std::fill(d_v.begin(), d_v.end(), 0.0f);
        for (int h = 0; h < H; ++h) {
            int kh = h / G;
            for (int t = 0; t < T; ++t) {
                const float* do_vec = d_attn.data() + size_t(t) * D + size_t(h) * hd;
                const float* prow = LA.probs.data() + (size_t(h) * T + t) * T;
                float sum_pd = 0.0f;
                for (int s = 0; s <= t; ++s) {
                    const float* vvec = LA.v.data() + size_t(s) * KVD + size_t(kh) * hd;
                    float* dvvec = d_v.data() + size_t(s) * KVD + size_t(kh) * hd;
                    float p = prow[s];
                    float dp = 0.0f;
                    #pragma omp simd reduction(+:dp)
                    for (int d = 0; d < hd; ++d) {
                        dp += do_vec[d] * vvec[d];
                        dvvec[d] += p * do_vec[d];
                    }
                    dprobs[s] = dp;
                    sum_pd += p * dp;
                }
                const float* qvec = LA.q.data() + size_t(t) * D + size_t(h) * hd;
                float* dqvec = d_q.data() + size_t(t) * D + size_t(h) * hd;
                for (int s = 0; s <= t; ++s) {
                    float dscore = prow[s] * (dprobs[s] - sum_pd) * attn_scale;
                    const float* kvec = LA.k.data() + size_t(s) * KVD + size_t(kh) * hd;
                    float* dkvec = d_k.data() + size_t(s) * KVD + size_t(kh) * hd;
                    #pragma omp simd
                    for (int d = 0; d < hd; ++d) {
                        dqvec[d] += dscore * kvec[d];
                        dkvec[d] += dscore * qvec[d];
                    }
                }
            }
        }

        // RoPE backward
        for (int t = 0; t < T; ++t) {
            m.rope_apply(d_q.data() + size_t(t) * D, t, H, true);
            m.rope_apply(d_k.data() + size_t(t) * KVD, t, Hkv, true);
        }

        // wq, wk, wv backward
        std::fill(d_xn1.begin(), d_xn1.end(), 0.0f);
        matmul_nn_acc(d_q.data(), L.wq.ptr(), d_xn1.data(), T, D, D);
        matmul_tn_acc(d_q.data(), LA.xn1.data(), g_wq, T, D, D);
        matmul_nn_acc(d_k.data(), L.wk.ptr(), d_xn1.data(), T, KVD, D);
        matmul_tn_acc(d_k.data(), LA.xn1.data(), g_wk, T, KVD, D);
        matmul_nn_acc(d_v.data(), L.wv.ptr(), d_xn1.data(), T, KVD, D);
        matmul_tn_acc(d_v.data(), LA.xn1.data(), g_wv, T, KVD, D);

        // norm1 backward
        rmsnorm_bwd(LA.x.data(), L.norm1.ptr(), LA.inv1.data(),
                    d_xn1.data(), d_prev.data(), g_n1, T, D);

        dx_cur.swap(d_prev);
    }

    // 5. Embedding lookup backward
    for (int t = 0; t < T; ++t) {
        int id = std::max(0, std::min(V - 1, tokens[t]));
        float* ge = g_emb + size_t(id) * D;
        const float* dx = dx_cur.data() + size_t(t) * D;
        #pragma omp simd
        for (int i = 0; i < D; ++i) ge[i] += dx[i];
    }
}

// AdamW optimizer state
struct AdamW {
    std::vector<std::vector<float>> m, v;
    float beta1 = 0.9f, beta2 = 0.95f, eps = 1e-8f, wd = 0.05f;
    int64_t opt_step = 0;

    void allocate(const Model& mod) {
        auto ps = mod.param_ptrs();
        m.resize(ps.size());
        v.resize(ps.size());
        for (size_t i = 0; i < ps.size(); ++i) {
            m[i].assign(ps[i]->size(), 0.0f);
            v[i].assign(ps[i]->size(), 0.0f);
        }
        opt_step = 0;
    }

    void step(Model& mod, const GradBuf& gb, float lr) {
        ++opt_step;
        float bc1 = 1.0f - std::pow(beta1, float(opt_step));
        float bc2 = 1.0f - std::pow(beta2, float(opt_step));
        auto ps = mod.param_ptrs();
        for (size_t i = 0; i < ps.size(); ++i) {
            float* w = ps[i]->ptr();
            const float* g = gb.grads[i].ptr();
            float* mi = m[i].data();
            float* vi = v[i].data();
            float decay = ps[i]->is_matrix ? wd : 0.0f;
            size_t n = ps[i]->size();
            #pragma omp parallel for if(n >= 4096) schedule(static)
            for (size_t j = 0; j < n; ++j) {
                float gj = g[j];
                float mj = beta1 * mi[j] + (1.0f - beta1) * gj;
                float vj = beta2 * vi[j] + (1.0f - beta2) * gj * gj;
                mi[j] = mj;
                vi[j] = vj;
                float mhat = mj / bc1;
                float vhat = vj / bc2;
                float upd = mhat / (std::sqrt(vhat) + eps);
                w[j] -= lr * (upd + decay * w[j]);
            }
        }
    }
};

// KV-Cache fast autoregressive inference state
struct KVCache {
    int max_seq = 0, n_layers = 0, kv_dim = 0;
    std::vector<std::vector<float>> k, v;
    void allocate(const Config& c) {
        max_seq = c.max_seq;
        n_layers = c.n_layers;
        kv_dim = c.kv_dim();
        k.resize(n_layers);
        v.resize(n_layers);
        for (int i = 0; i < n_layers; ++i) {
            k[i].assign(size_t(max_seq) * kv_dim, 0.0f);
            v[i].assign(size_t(max_seq) * kv_dim, 0.0f);
        }
    }
};

static void forward_one_token(const Model& m, int token_id, int pos, KVCache& kv, std::vector<float>& logits_out) {
    const Config& c = m.cfg;
    int D = c.d_model, KVD = c.kv_dim(), FF = c.d_ff, V = c.vocab_size;
    int H = c.n_heads, Hkv = c.n_kv_heads, G = c.group_size(), hd = c.head_dim();
    float attn_scale = 1.0f / std::sqrt(float(hd));

    std::vector<float> x(D), xn(D), q(D), attn_out(D), proj(D);
    std::vector<float> gate(FF), up(FF), act(FF), scores(pos + 1);

    int id = std::max(0, std::min(V - 1, token_id));
    std::memcpy(x.data(), m.tok_emb.ptr() + size_t(id) * D, size_t(D) * sizeof(float));

    for (int li = 0; li < c.n_layers; ++li) {
        const auto& L = m.layers[li];
        rmsnorm_fwd(x.data(), L.norm1.ptr(), xn.data(), nullptr, 1, D, c.rms_eps);
        matvec(L.wq.ptr(), xn.data(), q.data(), D, D);
        float* k_slot = kv.k[li].data() + size_t(pos) * KVD;
        float* v_slot = kv.v[li].data() + size_t(pos) * KVD;
        matvec(L.wk.ptr(), xn.data(), k_slot, KVD, D);
        matvec(L.wv.ptr(), xn.data(), v_slot, KVD, D);

        m.rope_apply(q.data(), pos, H, false);
        m.rope_apply(k_slot, pos, Hkv, false);

        for (int h = 0; h < H; ++h) {
            int kh = h / G;
            const float* qvec = q.data() + size_t(h) * hd;
            float mx = -std::numeric_limits<float>::infinity();
            for (int s = 0; s <= pos; ++s) {
                const float* kvec = kv.k[li].data() + size_t(s) * KVD + size_t(kh) * hd;
                float dot = 0.0f;
                for (int d = 0; d < hd; ++d) dot += qvec[d] * kvec[d];
                float sc = dot * attn_scale;
                scores[s] = sc;
                if (sc > mx) mx = sc;
            }
            float denom = 0.0f;
            for (int s = 0; s <= pos; ++s) {
                scores[s] = std::exp(scores[s] - mx);
                denom += scores[s];
            }
            float inv_d = 1.0f / denom;
            float* ovec = attn_out.data() + size_t(h) * hd;
            std::fill(ovec, ovec + hd, 0.0f);
            for (int s = 0; s <= pos; ++s) {
                float p = scores[s] * inv_d;
                const float* vvec = kv.v[li].data() + size_t(s) * KVD + size_t(kh) * hd;
                for (int d = 0; d < hd; ++d) ovec[d] += p * vvec[d];
            }
        }

        matvec(L.wo.ptr(), attn_out.data(), proj.data(), D, D);
        for (int i = 0; i < D; ++i) x[i] += proj[i];

        rmsnorm_fwd(x.data(), L.norm2.ptr(), xn.data(), nullptr, 1, D, c.rms_eps);
        matvec(L.w_gate.ptr(), xn.data(), gate.data(), FF, D);
        matvec(L.w_up.ptr(), xn.data(), up.data(), FF, D);
        for (int i = 0; i < FF; ++i) {
            float g = gate[i];
            act[i] = (g / (1.0f + std::exp(-g))) * up[i];
        }
        matvec(L.w_down.ptr(), act.data(), proj.data(), D, FF);
        for (int i = 0; i < D; ++i) x[i] += proj[i];
    }

    rmsnorm_fwd(x.data(), m.norm_f.ptr(), xn.data(), nullptr, 1, D, c.rms_eps);
    logits_out.resize(V);
    matvec(m.tok_emb.ptr(), xn.data(), logits_out.data(), V, D);
}

// Binary token dataset loader: supports flat stream (pretrain) or packed examples (SFT)
struct SFTDataset {
    // Each example: pair of (tokens, targets) where target=-100 masks loss
    std::vector<std::vector<int32_t>> x, y;
};

static std::vector<int32_t> load_flat_tokens(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return {};
    f.seekg(0, std::ios::end);
    size_t sz = (size_t)f.tellg();
    f.seekg(0, std::ios::beg);
    std::vector<int32_t> buf(sz / sizeof(int32_t));
    f.read((char*)buf.data(), buf.size() * sizeof(int32_t));
    return buf;
}

static SFTDataset load_sft_bin(const std::string& path) {
    SFTDataset ds;
    std::ifstream f(path, std::ios::binary);
    if (!f) return ds;
    int32_t n = 0;
    f.read((char*)&n, sizeof(n));
    for (int i = 0; i < n; ++i) {
        int32_t len = 0;
        f.read((char*)&len, sizeof(len));
        if (len <= 0 || len > 4096) break;
        std::vector<int32_t> tx(len), ty(len);
        f.read((char*)tx.data(), len * sizeof(int32_t));
        f.read((char*)ty.data(), len * sizeof(int32_t));
        ds.x.push_back(std::move(tx));
        ds.y.push_back(std::move(ty));
    }
    return ds;
}

// Minimal JSON helpers for stdin daemon protocol
static std::vector<int> parse_json_int_array(const std::string& line, const std::string& key) {
    std::vector<int> out;
    std::string pat = "\"" + key + "\"";
    auto p = line.find(pat);
    if (p == std::string::npos) return out;
    p = line.find('[', p);
    if (p == std::string::npos) return out;
    auto e = line.find(']', p);
    if (e == std::string::npos) return out;
    std::string sub = line.substr(p + 1, e - p - 1);
    std::stringstream ss(sub);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        try { out.push_back(std::stoi(tok)); } catch (...) {}
    }
    return out;
}

static std::string parse_json_str(const std::string& line, const std::string& key, const std::string& def = "") {
    std::string pat = "\"" + key + "\"";
    auto p = line.find(pat);
    if (p == std::string::npos) return def;
    p = line.find(':', p + pat.size());
    if (p == std::string::npos) return def;
    p = line.find('"', p + 1);
    if (p == std::string::npos) return def;
    std::string val;
    for (size_t i = p + 1; i < line.size(); ++i) {
        if (line[i] == '\\' && i + 1 < line.size()) {
            char nc = line[++i];
            if (nc == 'n') val.push_back('\n');
            else if (nc == 't') val.push_back('\t');
            else val.push_back(nc);
        } else if (line[i] == '"') break;
        else val.push_back(line[i]);
    }
    return val;
}

static double parse_json_num(const std::string& line, const std::string& key, double def) {
    std::string pat = "\"" + key + "\"";
    auto p = line.find(pat);
    if (p == std::string::npos) return def;
    p = line.find(':', p + pat.size());
    if (p == std::string::npos) return def;
    ++p;
    while (p < line.size() && (line[p] == ' ' || line[p] == '\t')) ++p;
    try { return std::stod(line.substr(p)); } catch (...) { return def; }
}

// Finite-difference gradient check mode
static int run_grad_check() {
    Config c;
    c.vocab_size = 24;
    c.d_model = 16;
    c.n_layers = 2;
    c.n_heads = 4;
    c.n_kv_heads = 2;
    c.d_ff = 24;
    c.max_seq = 16;
    Model m;
    m.allocate(c);
    m.init_random(42);

    std::vector<int> tokens = {1, 5, 11, 3, 19, 7};
    std::vector<int> targets = {5, 11, -100, 19, 7, 2};
    int T = (int)tokens.size();

    SampleActs acts;
    auto [loss0, valid] = forward_sample(m, tokens.data(), targets.data(), T, acts, true);
    GradBuf gb;
    gb.allocate(m);
    gb.zero();
    backward_sample(m, tokens.data(), targets.data(), T, acts, gb, 1.0f / float(valid));

    auto ps = m.param_ptrs();
    const char* names[] = {"tok_emb", "norm1", "wq", "wk", "wv", "wo", "norm2", "w_gate", "w_up", "w_down", "norm_f"};
    std::mt19937 rng(7);
    double eps = 5e-4;
    double max_rel = 0.0, max_abs = 0.0;
    int checked = 0;

    std::cout << "{\"mode\":\"grad_check\",\"loss\":" << (loss0 / valid) << ",\"valid\":" << valid << ",\"tensors\":[";
    for (size_t i = 0; i < ps.size(); ++i) {
        std::uniform_int_distribution<size_t> dist(0, ps[i]->size() - 1);
        double t_max_rel = 0.0, t_max_abs = 0.0;
        int samples = std::min<size_t>(4, ps[i]->size());
        for (int s = 0; s < samples; ++s) {
            size_t idx = dist(rng);
            float orig = ps[i]->data[idx];
            ps[i]->data[idx] = float(double(orig) + eps);
            double lp = forward_sample(m, tokens.data(), targets.data(), T, acts, true).first / valid;
            ps[i]->data[idx] = float(double(orig) - eps);
            double lm = forward_sample(m, tokens.data(), targets.data(), T, acts, true).first / valid;
            ps[i]->data[idx] = orig;
            double fd = (lp - lm) / (2.0 * eps);
            double an = gb.grads[i].data[idx];
            double ab = std::fabs(fd - an);
            double rel = ab / std::max(5e-4, std::fabs(fd) + std::fabs(an));
            t_max_abs = std::max(t_max_abs, ab);
            t_max_rel = std::max(t_max_rel, rel);
            max_abs = std::max(max_abs, ab);
            max_rel = std::max(max_rel, rel);
            ++checked;
        }
        const char* tname = (i == 0) ? "tok_emb" : (i == ps.size() - 1 ? "norm_f" : names[1 + ((i - 1) % 9)]);
        if (i) std::cout << ",";
        std::cout << "{\"idx\":" << i << ",\"name\":\"" << tname << "\",\"max_abs\":" << t_max_abs << ",\"max_rel\":" << t_max_rel << "}";
    }
    // Also verify KV-cache single-token logits match full batched forward pass
    forward_sample(m, tokens.data(), targets.data(), T, acts, false);
    KVCache kv;
    kv.allocate(c);
    std::vector<float> kv_logits;
    double kv_max_diff = 0.0;
    for (int t = 0; t < T; ++t) {
        forward_one_token(m, tokens[t], t, kv, kv_logits);
        for (int v = 0; v < c.vocab_size; ++v) {
            kv_max_diff = std::max(kv_max_diff, std::fabs(double(kv_logits[v] - acts.logits[size_t(t) * c.vocab_size + v])));
        }
    }
    bool pass = max_abs < 2e-3 && max_rel < 2e-2 && kv_max_diff < 1e-4;
    std::cout << "],\"checked\":" << checked << ",\"max_abs\":" << max_abs << ",\"max_rel\":" << max_rel
              << ",\"kv_cache_max_diff\":" << kv_max_diff
              << ",\"passed\":" << (pass ? "true" : "false") << "}\n";
    return pass ? 0 : 1;
}

static int run_serve(const std::string& model_path) {
    Model m;
    if (!m.load(model_path)) {
        std::cerr << "Failed to load model: " << model_path << "\n";
        return 1;
    }
    std::mt19937_64 rng(std::chrono::high_resolution_clock::now().time_since_epoch().count());
    std::string line;
    std::cout << "{\"event\":\"ready\",\"params\":" << m.num_params()
              << ",\"vocab_size\":" << m.cfg.vocab_size
              << ",\"d_model\":" << m.cfg.d_model
              << ",\"n_layers\":" << m.cfg.n_layers
              << ",\"n_heads\":" << m.cfg.n_heads
              << ",\"n_kv_heads\":" << m.cfg.n_kv_heads
              << ",\"d_ff\":" << m.cfg.d_ff
              << ",\"max_seq\":" << m.cfg.max_seq
              << ",\"step\":" << m.step << "}" << std::endl;

    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::string cmd = parse_json_str(line, "cmd", "generate");
        if (cmd == "quit") break;
        if (cmd == "reload") {
            std::string p = parse_json_str(line, "path", model_path);
            bool ok = m.load(p);
            std::cout << "{\"event\":\"reloaded\",\"ok\":" << (ok ? "true" : "false")
                      << ",\"params\":" << m.num_params() << ",\"step\":" << m.step << "}" << std::endl;
            continue;
        }
        if (cmd == "info") {
            std::cout << "{\"event\":\"info\",\"params\":" << m.num_params()
                      << ",\"vocab_size\":" << m.cfg.vocab_size
                      << ",\"d_model\":" << m.cfg.d_model
                      << ",\"n_layers\":" << m.cfg.n_layers
                      << ",\"n_heads\":" << m.cfg.n_heads
                      << ",\"n_kv_heads\":" << m.cfg.n_kv_heads
                      << ",\"d_ff\":" << m.cfg.d_ff
                      << ",\"max_seq\":" << m.cfg.max_seq
                      << ",\"step\":" << m.step
                      << ",\"tokens_seen\":" << m.tokens_seen << "}" << std::endl;
            continue;
        }
        if (cmd == "eval") {
            auto ids = parse_json_int_array(line, "ids");
            if ((int)ids.size() < 2) {
                std::cout << "{\"event\":\"eval\",\"loss\":0,\"ppl\":1,\"tokens\":0}" << std::endl;
                continue;
            }
            int chunk = m.cfg.max_seq;
            double loss_sum = 0.0;
            int valid_sum = 0;
            SampleActs acts;
            for (size_t off = 0; off + 1 < ids.size(); off += chunk) {
                int len = (int)std::min<size_t>(chunk, ids.size() - 1 - off);
                std::vector<int> tx(len), ty(len);
                for (int i = 0; i < len; ++i) { tx[i] = ids[off + i]; ty[i] = ids[off + i + 1]; }
                auto [ls, v] = forward_sample(m, tx.data(), ty.data(), len, acts, true);
                loss_sum += ls;
                valid_sum += v;
            }
            double mean_l = valid_sum ? (loss_sum / valid_sum) : 0.0;
            std::cout << "{\"event\":\"eval\",\"loss\":" << mean_l
                      << ",\"ppl\":" << std::exp(std::min(20.0, mean_l))
                      << ",\"tokens\":" << valid_sum << "}" << std::endl;
            continue;
        }
        // Generate command
        auto prompt = parse_json_int_array(line, "prompt_ids");
        auto stop_ids = parse_json_int_array(line, "stop_ids");
        int max_new = (int)parse_json_num(line, "max_new", 120);
        float temp = (float)parse_json_num(line, "temp", 0.72);
        float top_p = (float)parse_json_num(line, "top_p", 0.90);
        int top_k = (int)parse_json_num(line, "top_k", 40);
        float rep_pen = (float)parse_json_num(line, "rep_pen", 1.08);
        int seed = (int)parse_json_num(line, "seed", -1);
        if (seed >= 0) rng.seed((uint64_t)seed);

        if (prompt.empty()) prompt.push_back(1);
        // Keep last max_seq - max_new tokens if prompt is too long
        int budget = std::max(8, m.cfg.max_seq - std::min(max_new, m.cfg.max_seq / 2));
        if ((int)prompt.size() > budget) {
            prompt.erase(prompt.begin(), prompt.end() - budget);
        }
        max_new = std::max(1, std::min(max_new, m.cfg.max_seq - (int)prompt.size()));

        auto t0 = std::chrono::steady_clock::now();
        KVCache kv;
        kv.allocate(m.cfg);
        std::vector<float> logits(m.cfg.vocab_size);
        std::vector<int> seen_counts(m.cfg.vocab_size, 0);

        int pos = 0;
        for (size_t i = 0; i < prompt.size(); ++i) {
            int tid = std::max(0, std::min(m.cfg.vocab_size - 1, prompt[i]));
            seen_counts[tid]++;
            forward_one_token(m, tid, pos++, kv, logits);
        }

        int gen_count = 0;
        std::vector<int> idx(m.cfg.vocab_size);
        std::iota(idx.begin(), idx.end(), 0);
        std::vector<float> probs(m.cfg.vocab_size);

        for (int g = 0; g < max_new; ++g) {
            // Apply subtle repetition penalty
            if (rep_pen > 1.001f) {
                for (int v = 0; v < m.cfg.vocab_size; ++v) {
                    if (seen_counts[v] > 0) {
                        if (logits[v] > 0) logits[v] /= rep_pen;
                        else logits[v] *= rep_pen;
                    }
                }
            }
            // Compute raw probabilities (with temperature for sampling)
            float t_eff = std::max(1e-4f, temp);
            float mx = logits[0];
            for (int v = 1; v < m.cfg.vocab_size; ++v) if (logits[v] > mx) mx = logits[v];
            float sum = 0.0f;
            for (int v = 0; v < m.cfg.vocab_size; ++v) {
                float e = std::exp((logits[v] - mx) / t_eff);
                probs[v] = e;
                sum += e;
            }
            for (int v = 0; v < m.cfg.vocab_size; ++v) probs[v] /= sum;

            // Sort indices by probability desc (only need top_k)
            int k_eff = std::max(1, std::min(top_k, m.cfg.vocab_size));
            std::partial_sort(idx.begin(), idx.begin() + std::max(k_eff, 5), idx.end(),
                              [&](int a, int b) { return probs[a] > probs[b]; });

            // Top-5 snapshot before nucleus truncation
            std::string top5 = "[";
            for (int j = 0; j < 5 && j < m.cfg.vocab_size; ++j) {
                if (j) top5 += ",";
                top5 += "{\"id\":" + std::to_string(idx[j]) + ",\"p\":" + std::to_string(probs[idx[j]]) + "}";
            }
            top5 += "]";

            int next_tok = idx[0];
            if (temp > 1e-3f) {
                float cum = 0.0f;
                int keep = 0;
                for (int j = 0; j < k_eff; ++j) {
                    cum += probs[idx[j]];
                    ++keep;
                    if (cum >= top_p) break;
                }
                std::uniform_real_distribution<float> u(0.0f, cum);
                float r = u(rng);
                float run = 0.0f;
                for (int j = 0; j < keep; ++j) {
                    run += probs[idx[j]];
                    if (r <= run) { next_tok = idx[j]; break; }
                }
            }

            ++gen_count;
            std::cout << "{\"event\":\"token\",\"id\":" << next_tok
                      << ",\"p\":" << probs[next_tok]
                      << ",\"top5\":" << top5 << "}" << std::endl;

            bool stop = false;
            for (int sid : stop_ids) if (next_tok == sid) { stop = true; break; }
            if (stop || pos >= m.cfg.max_seq - 1) break;
            seen_counts[next_tok]++;
            forward_one_token(m, next_tok, pos++, kv, logits);
        }

        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "{\"event\":\"done\",\"generated\":" << gen_count
                  << ",\"prompt_len\":" << prompt.size()
                  << ",\"ms\":" << ms
                  << ",\"tok_per_sec\":" << (gen_count / std::max(1e-4, ms / 1000.0)) << "}" << std::endl;
    }
    return 0;
}

static void print_usage() {
    std::cerr << "JagX AI 2.9 Engine\n"
              << "  --grad-check\n"
              << "  --train --out model.jagx [--resume model.jagx] --data train.bin [--val val.bin]\n"
              << "          [--sft] [--steps N] [--batch B] [--seq T] [--lr F] [--min-lr F] [--warmup N]\n"
              << "          [--wd F] [--clip F] [--eval-every N] [--save-every N] [--vocab V] [--d-model D]\n"
              << "          [--layers L] [--heads H] [--kv-heads KV] [--d-ff F] [--max-seq S] [--seed N]\n"
              << "  --serve model.jagx\n"
              << "  --export-js model.jagx out.json\n"
              << "  --info model.jagx\n";
}

int main(int argc, char** argv) {
    if (argc < 2) { print_usage(); return 1; }
    std::string mode = argv[1];

    if (mode == "--grad-check") return run_grad_check();
    if (mode == "--serve" && argc >= 3) return run_serve(argv[2]);
    if (mode == "--export-js" && argc >= 4) {
        Model m;
        if (!m.load(argv[2])) { std::cerr << "Load failed\n"; return 1; }
        bool ok = m.export_js_json(argv[3]);
        std::cout << "{\"exported\":" << (ok ? "true" : "false") << ",\"params\":" << m.num_params() << "}\n";
        return ok ? 0 : 1;
    }
    if (mode == "--info" && argc >= 3) {
        Model m;
        if (!m.load(argv[2])) { std::cerr << "Load failed\n"; return 1; }
        std::cout << "{\"params\":" << m.num_params()
                  << ",\"vocab_size\":" << m.cfg.vocab_size
                  << ",\"d_model\":" << m.cfg.d_model
                  << ",\"n_layers\":" << m.cfg.n_layers
                  << ",\"n_heads\":" << m.cfg.n_heads
                  << ",\"n_kv_heads\":" << m.cfg.n_kv_heads
                  << ",\"d_ff\":" << m.cfg.d_ff
                  << ",\"max_seq\":" << m.cfg.max_seq
                  << ",\"step\":" << m.step
                  << ",\"tokens_seen\":" << m.tokens_seen << "}\n";
        return 0;
    }
    if (mode != "--train") { print_usage(); return 1; }

    // Parse training args
    Config cfg;
    std::string data_path, val_path, out_path, resume_path;
    bool sft_mode = false;
    int steps = 400, batch = 8, seq = 128, warmup = 30, eval_every = 25, save_every = 100;
    float lr = 1.5e-3f, min_lr = 1.5e-4f, wd = 0.05f, clip = 1.0f;
    uint64_t seed = 202629;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--data") data_path = next();
        else if (a == "--val") val_path = next();
        else if (a == "--out") out_path = next();
        else if (a == "--resume") resume_path = next();
        else if (a == "--sft") sft_mode = true;
        else if (a == "--steps") steps = std::stoi(next());
        else if (a == "--batch") batch = std::stoi(next());
        else if (a == "--seq") seq = std::stoi(next());
        else if (a == "--lr") lr = std::stof(next());
        else if (a == "--min-lr") min_lr = std::stof(next());
        else if (a == "--warmup") warmup = std::stoi(next());
        else if (a == "--wd") wd = std::stof(next());
        else if (a == "--clip") clip = std::stof(next());
        else if (a == "--eval-every") eval_every = std::stoi(next());
        else if (a == "--save-every") save_every = std::stoi(next());
        else if (a == "--vocab") cfg.vocab_size = std::stoi(next());
        else if (a == "--d-model") cfg.d_model = std::stoi(next());
        else if (a == "--layers") cfg.n_layers = std::stoi(next());
        else if (a == "--heads") cfg.n_heads = std::stoi(next());
        else if (a == "--kv-heads") cfg.n_kv_heads = std::stoi(next());
        else if (a == "--d-ff") cfg.d_ff = std::stoi(next());
        else if (a == "--max-seq") cfg.max_seq = std::stoi(next());
        else if (a == "--seed") seed = std::stoull(next());
    }

    if (data_path.empty() || out_path.empty()) { print_usage(); return 1; }

    Model model;
    if (!resume_path.empty()) {
        if (!model.load(resume_path)) {
            std::cerr << "Failed to resume from " << resume_path << "\n";
            return 1;
        }
        cfg = model.cfg;
    } else {
        model.allocate(cfg);
        model.init_random(seed);
    }
    seq = std::min(seq, model.cfg.max_seq);

    std::vector<int32_t> flat_train, flat_val;
    SFTDataset sft_train, sft_val;
    if (sft_mode) {
        sft_train = load_sft_bin(data_path);
        if (!val_path.empty()) sft_val = load_sft_bin(val_path);
        if (sft_train.x.empty()) { std::cerr << "Empty SFT dataset\n"; return 1; }
    } else {
        flat_train = load_flat_tokens(data_path);
        if (!val_path.empty()) flat_val = load_flat_tokens(val_path);
        if ((int)flat_train.size() < seq + 2) { std::cerr << "Train tokens too small\n"; return 1; }
    }

    AdamW opt;
    opt.wd = wd;
    opt.allocate(model);

    int nthreads = std::max(1, omp_get_max_threads());
    std::vector<SampleActs> acts_pool(nthreads);
    std::vector<GradBuf> grad_pool(nthreads);
    for (int t = 0; t < nthreads; ++t) grad_pool[t].allocate(model);
    GradBuf total_g;
    total_g.allocate(model);

    std::mt19937_64 rng(seed ^ (uint64_t(model.step) * 2654435761ULL));

    auto eval_loss = [&]() -> float {
        int samples = 16;
        double ls = 0.0;
        int valid = 0;
        SampleActs ea;
        if (sft_mode && !sft_val.x.empty()) {
            int count = std::min(samples * 2, (int)sft_val.x.size());
            for (int i = 0; i < count; ++i) {
                int len = std::min((int)sft_val.x[i].size(), model.cfg.max_seq);
                auto [l, v] = forward_sample(model, sft_val.x[i].data(), sft_val.y[i].data(), len, ea, true);
                ls += l; valid += v;
            }
        } else if (!flat_val.empty() && (int)flat_val.size() > seq + 1) {
            size_t max_off = flat_val.size() - seq - 1;
            for (int i = 0; i < samples; ++i) {
                size_t off = (i * max_off) / std::max(1, samples - 1);
                auto [l, v] = forward_sample(model, flat_val.data() + off, flat_val.data() + off + 1, seq, ea, true);
                ls += l; valid += v;
            }
        } else {
            return -1.0f;
        }
        return valid > 0 ? float(ls / valid) : -1.0f;
    };

    std::cout << "{\"event\":\"start\",\"mode\":\"" << (sft_mode ? "sft" : "pretrain")
              << "\",\"params\":" << model.num_params()
              << ",\"threads\":" << nthreads
              << ",\"vocab_size\":" << model.cfg.vocab_size
              << ",\"d_model\":" << model.cfg.d_model
              << ",\"n_layers\":" << model.cfg.n_layers
              << ",\"steps\":" << steps
              << ",\"batch\":" << batch
              << ",\"seq\":" << seq
              << ",\"train_items\":" << (sft_mode ? sft_train.x.size() : flat_train.size())
              << "}" << std::endl;

    auto t_start = std::chrono::steady_clock::now();
    int64_t step_tokens_total = 0;

    for (int s = 1; s <= steps; ++s) {
        // Cosine LR with linear warmup
        float cur_lr = lr;
        if (s <= warmup && warmup > 0) {
            cur_lr = lr * (float(s) / float(warmup));
        } else {
            float prog = float(s - warmup) / float(std::max(1, steps - warmup));
            prog = std::max(0.0f, std::min(1.0f, prog));
            cur_lr = min_lr + 0.5f * (lr - min_lr) * (1.0f + std::cos(float(M_PI) * prog));
        }

        // Sample minibatch indices deterministically
        std::vector<std::vector<int32_t>> bx(batch), by(batch);
        int total_valid = 0;
        int total_toks = 0;
        for (int b = 0; b < batch; ++b) {
            if (sft_mode) {
                size_t idx = rng() % sft_train.x.size();
                int len = std::min((int)sft_train.x[idx].size(), model.cfg.max_seq);
                bx[b].assign(sft_train.x[idx].begin(), sft_train.x[idx].begin() + len);
                by[b].assign(sft_train.y[idx].begin(), sft_train.y[idx].begin() + len);
                for (int t = 0; t < len; ++t) if (by[b][t] >= 0 && by[b][t] < model.cfg.vocab_size) ++total_valid;
                total_toks += len;
            } else {
                size_t max_off = flat_train.size() - seq - 1;
                size_t off = rng() % max_off;
                bx[b].assign(flat_train.begin() + off, flat_train.begin() + off + seq);
                by[b].assign(flat_train.begin() + off + 1, flat_train.begin() + off + 1 + seq);
                total_valid += seq;
                total_toks += seq;
            }
        }
        if (total_valid == 0) continue;
        float inv_norm = 1.0f / float(total_valid);

        for (int t = 0; t < nthreads; ++t) grad_pool[t].zero();
        double loss_sum = 0.0;

        #pragma omp parallel for schedule(dynamic, 1) reduction(+:loss_sum)
        for (int b = 0; b < batch; ++b) {
            int tid = omp_get_thread_num();
            int len = (int)bx[b].size();
            auto [ls, v] = forward_sample(model, bx[b].data(), by[b].data(), len, acts_pool[tid], true);
            loss_sum += ls;
            backward_sample(model, bx[b].data(), by[b].data(), len, acts_pool[tid], grad_pool[tid], inv_norm);
        }

        total_g.zero();
        for (int t = 0; t < nthreads; ++t) total_g.add_from(grad_pool[t]);

        double gnorm = std::sqrt(total_g.norm_sq());
        if (gnorm > clip && gnorm > 0.0) {
            total_g.scale(float(clip / gnorm));
        }
        opt.step(model, total_g, cur_lr);

        model.step += 1;
        model.tokens_seen += total_toks;
        step_tokens_total += total_toks;
        float tr_loss = float(loss_sum / double(total_valid));

        if (s == 1 || s % eval_every == 0 || s == steps) {
            float vl = eval_loss();
            double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            double tps = step_tokens_total / std::max(1e-4, elapsed);
            model.history.push_back({model.step, tr_loss, vl});
            std::cout << "{\"event\":\"step\",\"step\":" << s
                      << ",\"global_step\":" << model.step
                      << ",\"total_steps\":" << steps
                      << ",\"train_loss\":" << tr_loss
                      << ",\"val_loss\":" << vl
                      << ",\"ppl\":" << std::exp(std::min(20.0f, tr_loss))
                      << ",\"gnorm\":" << gnorm
                      << ",\"lr\":" << cur_lr
                      << ",\"tok_per_sec\":" << tps
                      << ",\"elapsed\":" << elapsed << "}" << std::endl;
        }
        if (save_every > 0 && (s % save_every == 0) && s != steps) {
            model.save(out_path);
        }
    }

    bool ok = model.save(out_path);
    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    std::cout << "{\"event\":\"done\",\"saved\":" << (ok ? "true" : "false")
              << ",\"out\":\"" << json_escape(out_path)
              << "\",\"global_step\":" << model.step
              << ",\"tokens_seen\":" << model.tokens_seen
              << ",\"elapsed\":" << elapsed << "}" << std::endl;
    return ok ? 0 : 1;
}
