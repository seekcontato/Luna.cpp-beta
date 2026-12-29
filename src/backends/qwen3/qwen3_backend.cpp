#include "luna/qwen3.h"
#include "luna/quant.h"
#include "luna/pool.h"
#include "luna/sdot.h"
#include "luna/fastmm.h"
#include "luna/gpu.h"
#include "luna/simd.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>

namespace luna {

// Tipos com kernel rápido de ativação int8 (dotprod em ARM, portátil nos demais).
static inline bool sdot_ok(GgmlType t, int n_in) {
    return fastmm_supported(t, n_in);
}

bool Qwen3Backend::load(GgufFile& g) {
    g_ = &g;
    const std::string arch = g.arch();
    if (arch_family(arch) != "qwen3") {
        std::fprintf(stderr, "[qwen3] familia esperada 'qwen3' (ex: qwen3, qwen3.1...), veio '%s'\n",
                     arch.c_str());
        return false;
    }

    auto gi = [&](const char* k, int d) {
        return (int)g.get_int(arch + "." + k, d);
    };
    auto gf = [&](const char* k, float d) {
        return g.get_float(arch + "." + k, d);
    };

    emb_ = g.tensor("token_embd.weight");
    if (!emb_) { std::fprintf(stderr, "[qwen3] sem token_embd.weight\n"); return false; }

    cfg_.n_layers          = gi("block_count", 28);
    cfg_.n_heads           = gi("attention.head_count", 16);
    cfg_.n_kv_heads        = gi("attention.head_count_kv", 8);
    cfg_.hidden_size       = (int)emb_->dims[0];
    cfg_.vocab_size        = (int)emb_->dims[1];
    cfg_.intermediate_size = gi("feed_forward_length", 3072);
    cfg_.rms_norm_eps      = gf("attention.layer_norm_rms_epsilon", 1e-6f);
    cfg_.rope_theta        = gf("rope.freq_base", 1000000.0f);
    cfg_.max_seq_len       = 2048;

    if (auto* qw = g.tensor("blk.0.attn_q.weight"))
        cfg_.head_dim = (int)(qw->dims[1] / cfg_.n_heads);
    else cfg_.head_dim = 128;

    model_name_ = g.get_str("general.name", "Qwen3");

    std::fprintf(stderr,
        "[qwen3] %s: %d camadas, %d dim, %d/%d heads, hd=%d, FF=%d, vocab=%d\n",
        model_name_.c_str(),
        cfg_.n_layers, cfg_.hidden_size, cfg_.n_heads, cfg_.n_kv_heads,
        cfg_.head_dim, cfg_.intermediate_size, cfg_.vocab_size);

    layers_.resize(cfg_.n_layers);
    char buf[128];
    for (int l = 0; l < cfg_.n_layers; ++l) {
        auto& L = layers_[l];
        auto get = [&](const char* suffix) -> const TensorInfo* {
            std::snprintf(buf, sizeof(buf), "blk.%d.%s", l, suffix);
            return g.tensor(buf);
        };
        L.attn_norm = get("attn_norm.weight");
        L.wq = get("attn_q.weight");
        L.wk = get("attn_k.weight");
        L.wv = get("attn_v.weight");
        L.wo = get("attn_output.weight");
        L.q_norm = get("attn_q_norm.weight");
        L.k_norm = get("attn_k_norm.weight");
        L.ffn_norm = get("ffn_norm.weight");
        L.w_gate = get("ffn_gate.weight");
        L.w_up   = get("ffn_up.weight");
        L.w_down = get("ffn_down.weight");
    }

    out_norm_ = g.tensor("output_norm.weight");
    out_w_    = g.tensor("output.weight");

    // Tokenizer
    std::vector<std::string> tokens, merges;
    auto it = g.metadata().find("tokenizer.ggml.tokens");
    if (it != g.metadata().end())
        if (auto* arr = std::get_if<std::shared_ptr<GgufArray>>(&it->second))
            for (auto& v : (*arr)->items)
                if (auto* s = std::get_if<GgufString>(&v)) tokens.push_back(s->value);
    it = g.metadata().find("tokenizer.ggml.merges");
    if (it != g.metadata().end())
        if (auto* arr = std::get_if<std::shared_ptr<GgufArray>>(&it->second))
            for (auto& v : (*arr)->items)
                if (auto* s = std::get_if<GgufString>(&v)) merges.push_back(s->value);

    int32_t bos = (int32_t)g.get_int("tokenizer.ggml.bos_token_id", 151643);
    int32_t eos = (int32_t)g.get_int("tokenizer.ggml.eos_token_id", 151645);
    if (!tok_.load(tokens, merges, bos, eos)) return false;

    think_open_  = tok_.id_of("<think>");
    think_close_ = tok_.id_of("</think>");

    const int H = cfg_.hidden_size;
    const int Q = cfg_.n_heads * cfg_.head_dim;
    const int KV = cfg_.n_kv_heads * cfg_.head_dim;
    const int FF = cfg_.intermediate_size;
    const int max_n = std::max(H, std::max(Q, FF));

    // ---- Buffers: layout row-major [batch][n], batch_cap_ linhas ----
    batch_cap_ = prefill_batch_cap();
    const int BC = batch_cap_;
    x_.assign((size_t)BC * H, 0.f);
    xb_.assign((size_t)BC * H, 0.f);
    q_.assign((size_t)BC * Q, 0.f);
    k_.assign((size_t)BC * KV, 0.f);
    v_.assign((size_t)BC * KV, 0.f);
    attn_out_.assign((size_t)BC * Q, 0.f);
    gate_.assign((size_t)BC * FF, 0.f);
    up_.assign((size_t)BC * FF, 0.f);
    ff_.assign((size_t)BC * FF, 0.f);
    down_.assign((size_t)BC * H, 0.f);
    logits_.resize(cfg_.vocab_size);
    norm_w_.resize(H);
    pr_buf_.assign((size_t)BC * H, 0.f);
    row_buf_.resize(max_n);
    qnw_buf_.resize(cfg_.head_dim);
    knw_buf_.resize(cfg_.head_dim);

    // ---- Ativações int8 ----
    qx_buf_.assign((size_t)BC * max_n, 0);
    d_act_buf_.assign((size_t)BC * (max_n / 32), 0.f);
    sum_qx_buf_.assign((size_t)BC * (max_n / 32), 0);

    // ---- KV cache: nada alocado aqui. Cresce em blocos de 128 posições,
    //      sob demanda, conforme a conversa avança. ----
    if (!kv_.init(cfg_.n_layers, KV, cfg_.max_seq_len,
                  KvCache::f16_from_env(std::getenv("LUNA_KV_F16"))))
        return false;

    std::fprintf(stderr, "[qwen3] kv cache: sob demanda (%s, blocos de %d pos) | threads: %d | sdot: %s\n",
        kv_.f16() ? "f16" : "f32", KV_CHUNK, global_pool().size(),
        has_dotprod() ? "SIM" : "NAO");
    return true;
}

// ===========================================================================
// KV cache
// ===========================================================================
void Qwen3Backend::kv_ensure(int pos) { kv_.ensure(pos); }

void Qwen3Backend::kv_store(int layer, int pos, int which, const float* src, int KV) {
    (void)KV;  // kv_dim já está no componente (init)
    kv_.store(layer, pos, which, src);
}

void Qwen3Backend::kv_load(int layer, int pos, int which, int off, float* dst, int len) {
    kv_.load_head(layer, pos, which, off, dst, len);
}

void Qwen3Backend::reset() {
    // Rollback da marca d'água: nada para zerar nem liberar — as
    // posições serão sobrescritas na próxima janela (atenção causal).
    // (O código antigo zerava os 448 MB inteiros a cada reset.)
    kv_.rollback_to(0);
}

// ===========================================================================
// RoPE
// ===========================================================================
void Qwen3Backend::rope_ensure(int pos) {
    const int half = cfg_.head_dim / 2;
    const int have = (int)(rope_cos_.size() / (half ? half : 1));
    if (have > pos) return;
    rope_cos_.resize((size_t)(pos + 1) * half);
    rope_sin_.resize((size_t)(pos + 1) * half);
    for (int i = 0; i < half; ++i) {
        const float f = 1.0f / std::pow(cfg_.rope_theta, (float)(2 * i) / cfg_.head_dim);
        for (int p = have; p <= pos; ++p) {
            const float a = p * f;
            rope_cos_[(size_t)p * half + i] = std::cos(a);
            rope_sin_[(size_t)p * half + i] = std::sin(a);
        }
    }
}

void Qwen3Backend::rope_batch(float* q, float* k, int B, int start_pos) {
    const int hd = cfg_.head_dim, half = hd / 2;
    const int QH = cfg_.n_heads * hd;
    const int KH = cfg_.n_kv_heads * hd;
    rope_ensure(start_pos + B - 1);
    for (int b = 0; b < B; ++b) {
        const int pos = start_pos + b;
        const float* c = rope_cos_.data() + (size_t)pos * half;
        const float* s = rope_sin_.data() + (size_t)pos * half;
        for (int h = 0; h < cfg_.n_heads; ++h) {
            float* qh = q + (size_t)b * QH + h * hd;
            for (int i = 0; i < half; ++i) {
                const float cc = c[i], ss = s[i];
                const float q0 = qh[i], q1 = qh[i + half];
                qh[i]       = q0 * cc - q1 * ss;
                qh[i + half] = q0 * ss + q1 * cc;
            }
        }
        for (int h = 0; h < cfg_.n_kv_heads; ++h) {
            float* kh = k + (size_t)b * KH + h * hd;
            for (int i = 0; i < half; ++i) {
                const float cc = c[i], ss = s[i];
                const float k0 = kh[i], k1 = kh[i + half];
                kh[i]       = k0 * cc - k1 * ss;
                kh[i + half] = k0 * ss + k1 * cc;
            }
        }
    }
}

// ===========================================================================
// Matmul em lote
// ===========================================================================
void Qwen3Backend::quantize_act(const float* x, int B, int n_in) {
    const int nb32 = n_in / 32;
    for (int b = 0; b < B; ++b)
        quantize_q8(x + (size_t)b * n_in,
                    qx_buf_.data() + (size_t)b * n_in,
                    d_act_buf_.data() + (size_t)b * nb32,
                    sum_qx_buf_.data() + (size_t)b * nb32,
                    n_in);
}

// o[b*n_out + i] = linha_i(W) · x[b]
//
// O ponto central: a LINHA DO PESO é lida UMA vez e reaproveitada pelos B
// tokens do lote. Antes (um token por vez) o modelo inteiro era lido da RAM
// uma vez por token — 91 tokens de prompt = 91 leituras de 216 MB.
void Qwen3Backend::matmul_batch(float* o, const float* x, const TensorInfo& t,
                                int n_in, int n_out, int B, bool prequantized) {
    // GPU (1.6.0): tenta o offload; false = cai para a CPU abaixo.
    if (gpu_matmul(o, x, t, n_in, n_out, B)) return;
    const uint8_t* base = (const uint8_t*)t.data;
    const size_t bpr = ggml_row_bytes(t.type, n_in);
    const bool use_sdot = sdot_ok(t.type, n_in);

    if (use_sdot) {
        if (!prequantized) quantize_act(x, B, n_in);
        const int nb32 = n_in / 32;
        const GgmlType ty = t.type;
        const int8_t*  qx     = qx_buf_.data();
        const float*  d_act  = d_act_buf_.data();
        const int*    sum_qx = sum_qx_buf_.data();

        // B>=8: unpack do peso uma vez por linha, reusado pelos B
        // tokens (row_dot_q8_batch, bit a bit igual). Abaixo disso o
        // unpack extra não se paga (medido no Q5_0, B=4).
        auto body = [&](int i) {
            const void* rp = base + (size_t)i * bpr;
            if (B >= 8) {
                row_dot_q8_batch(ty, rp, qx, d_act, sum_qx, n_in, B,
                                 o + i, n_out);
                return;
            }
            for (int b = 0; b < B; ++b) {
                const int8_t* qb = qx + (size_t)b * n_in;
                const float* db = d_act + (size_t)b * nb32;
                const int*   sb = sum_qx + (size_t)b * nb32;
                float v = 0.f;
                v = row_dot_q8(ty, rp, qb, db, sb, n_in);
                o[(size_t)b * n_out + i] = v;
            }
        };
        if (n_out < 64) for (int i = 0; i < n_out; ++i) body(i);
        else global_pool().parallel_for(n_out, body);
        return;
    }

    auto dequant = get_dequant(t.type);
    if (!dequant) {
        for (int b = 0; b < B; ++b) std::memset(o + (size_t)b * n_out, 0, n_out * sizeof(float));
        return;
    }

    auto body = [&](int i) {
        static thread_local std::vector<float> row;
        if ((int)row.size() < n_in) row.resize(n_in);
        dequant(base + (size_t)i * bpr, row.data(), n_in);
        for (int b = 0; b < B; ++b) {
            const float* xb = x + (size_t)b * n_in;
            o[(size_t)b * n_out + i] = dot_f32_simd(row.data(), xb, n_in);
        }
    };
    if (n_out < 64) for (int i = 0; i < n_out; ++i) body(i);
    else global_pool().parallel_for(n_out, body);
}

// ===========================================================================
// Atenção
// ===========================================================================
void Qwen3Backend::attention(int layer, int start_pos, int B) {
    const int hd = cfg_.head_dim;
    const int QH = cfg_.n_heads * hd;
    const int kv_per = cfg_.n_heads / cfg_.n_kv_heads;
    const float scale = 1.0f / std::sqrt((float)hd);

    for (int b = 0; b < B; ++b)
        std::memset(attn_out_.data() + (size_t)b * QH, 0, QH * sizeof(float));

    // Tarefa = (cabeça de KV, posição do lote). No Qwen3 são 16 heads de query
    // pra 8 de KV (GQA 2:1): os 2 heads que compartilham uma cabeça de KV leem
    // a MESMA linha do cache. Antes cada um convertia a linha f16->f32 por
    // conta própria — agora a conversão (e a leitura da RAM) acontece uma vez
    // só por linha.
    auto task = [&](int idx) {
        const int kh = idx / B;
        const int b  = idx % B;
        const int p  = start_pos + b;
        const int qh0 = kh * kv_per;
        const int W = p + 1;

        static thread_local std::vector<float> sch;   // [kv_per][W]
        static thread_local std::vector<float> mx;    // [kv_per]
        static thread_local std::vector<float> kt;
        if ((int)sch.size() < kv_per * W) sch.resize((size_t)kv_per * W);
        if ((int)mx.size() < kv_per) mx.resize(kv_per);
        if ((int)kt.size() < hd) kt.resize(hd);

        for (int j = 0; j < kv_per; ++j) mx[j] = -1e30f;

        for (int t = 0; t <= p; ++t) {
            kv_load(layer, t, 0, kh * hd, kt.data(), hd);
            for (int j = 0; j < kv_per; ++j) {
                const float* qh = q_.data() + (size_t)b * QH + (size_t)(qh0 + j) * hd;
                const float s = dot_f32_simd(qh, kt.data(), hd) * scale;
                sch[(size_t)j * W + t] = s;
                if (s > mx[j]) mx[j] = s;
            }
        }
        for (int j = 0; j < kv_per; ++j) {
            float* row = sch.data() + (size_t)j * W;
            float sm = 0.f;
            for (int t = 0; t <= p; ++t) { row[t] = std::exp(row[t] - mx[j]); sm += row[t]; }
            const float inv = 1.f / sm;
            for (int t = 0; t <= p; ++t) row[t] *= inv;
        }
        for (int t = 0; t <= p; ++t) {
            kv_load(layer, t, 1, kh * hd, kt.data(), hd);
            for (int j = 0; j < kv_per; ++j) {
                float* oh = attn_out_.data() + (size_t)b * QH + (size_t)(qh0 + j) * hd;
                axpy_simd(oh, kt.data(), sch[(size_t)j * W + t], hd);
            }
        }
    };

    const int tasks = cfg_.n_kv_heads * B;
    if (tasks >= 4) global_pool().parallel_for(tasks, task);
    else for (int i = 0; i < tasks; ++i) task(i);
}

// ===========================================================================
// Forward
// ===========================================================================
void Qwen3Backend::forward(int32_t token, int pos) {
    forward_core(&token, 1, pos);
}

void Qwen3Backend::forward_batch(const int32_t* tokens, int n, int start_pos, bool want_logits) {
    if (!tokens || n <= 0) return;
    // Os buffers de trabalho têm batch_cap_ linhas (o cap do load):
    // lotes maiores são divididos aqui, senão forward_core escreve
    // fora deles (estouro de heap com lote > cap).
    for (int i = 0; i < n; i += batch_cap_) {
        const int B = std::min(batch_cap_, n - i);
        forward_core(tokens + i, B, start_pos + i, want_logits && i + B == n);
    }
}

void Qwen3Backend::forward_core(const int32_t* toks, int B, int start_pos, bool want_logits, const float* emb) {
    const int H = cfg_.hidden_size;
    const int Q = cfg_.n_heads * cfg_.head_dim;
    const int KV = cfg_.n_kv_heads * cfg_.head_dim;
    const int hd = cfg_.head_dim;
    const int FF = cfg_.intermediate_size;
    const int QH = cfg_.n_heads * hd;

    // 1) Embedding
    if (B <= 0 || start_pos < 0 || start_pos + B > cfg_.max_seq_len) return;
    if (emb) {
        if (B != 1) return;
        std::memcpy(x_.data(), emb, H * sizeof(float));
    } else {
        if (!toks) return;
        auto deq_emb = get_dequant(emb_->type);
        if (!deq_emb) return;
        const size_t epr = ggml_row_bytes(emb_->type, H);
        for (int b = 0; b < B; ++b) {
            if (toks[b] < 0 || toks[b] >= cfg_.vocab_size) return;
            deq_emb((const uint8_t*)emb_->data + (size_t)toks[b] * epr,
                    x_.data() + (size_t)b * H, H);
        }
    }

    float* w = norm_w_.data();

    for (int l = 0; l < cfg_.n_layers; ++l) {
        auto& L = layers_[l];

        // attn_norm (mesmo peso para todos os tokens do lote)
        if (L.attn_norm) {
            auto dq = get_dequant(L.attn_norm->type);
            dq(L.attn_norm->data, w, H);
            for (int b = 0; b < B; ++b)
                rmsnorm_simd(xb_.data() + (size_t)b * H, x_.data() + (size_t)b * H, w, H, cfg_.rms_norm_eps);
        } else {
            for (int b = 0; b < B; ++b)
                std::memcpy(xb_.data() + (size_t)b * H, x_.data() + (size_t)b * H, H * sizeof(float));
        }

        // QKV: as três matrizes compartilham a MESMA entrada -> quantiza int8
        // uma vez só (antes eram 3 quantizações por camada).
        const bool sdot_qkv = L.wq && L.wk && L.wv &&
                              sdot_ok(L.wq->type, H) && sdot_ok(L.wk->type, H) && sdot_ok(L.wv->type, H);
        // Decode (B==1): fusão quantiza ela mesma; não quantizar aqui.
        if (sdot_qkv && B > 1) quantize_act(xb_.data(), B, H);
        // GPU (1.6.2): Q/K/V compartilham a entrada — um único submit.
        {
            GpuMatmulItem it[3] = {{q_.data(), L.wq, Q}, {k_.data(), L.wk, KV}, {v_.data(), L.wv, KV}};
            bool feito = L.wq && L.wk && L.wv && gpu_matmul_multi(xb_.data(), H, B, it, 3);
            if (!feito && B == 1 && L.wq && L.wk && L.wv) {
                // 1 parallel_for p/ QKV (antes 3); bit a bit igual.
                MatvecItem mv[3] = {{q_.data(), L.wq, Q}, {k_.data(), L.wk, KV}, {v_.data(), L.wv, KV}};
                feito = matvec_fused_q8(mv, 3, xb_.data(), H);
            }
            if (!feito) {
                const bool pre = sdot_qkv && B > 1;
                if (L.wq) matmul_batch(q_.data(), xb_.data(), *L.wq, H, Q, B, pre);
                if (L.wk) matmul_batch(k_.data(), xb_.data(), *L.wk, H, KV, B, pre);
                if (L.wv) matmul_batch(v_.data(), xb_.data(), *L.wv, H, KV, B, pre);
            }
        }

        // QK-norm por head (Qwen3-specific)
        if (L.q_norm) {
            auto dq = get_dequant(L.q_norm->type);
            dq(L.q_norm->data, qnw_buf_.data(), hd);
            for (int b = 0; b < B; ++b)
                for (int h = 0; h < cfg_.n_heads; ++h)
                    rmsnorm_simd(q_.data() + (size_t)b * QH + h * hd,
                                 q_.data() + (size_t)b * QH + h * hd,
                                 qnw_buf_.data(), hd, cfg_.rms_norm_eps);
        }
        if (L.k_norm) {
            auto dq = get_dequant(L.k_norm->type);
            dq(L.k_norm->data, knw_buf_.data(), hd);
            for (int b = 0; b < B; ++b)
                for (int h = 0; h < cfg_.n_kv_heads; ++h)
                    rmsnorm_simd(k_.data() + (size_t)b * KV + h * hd,
                                 k_.data() + (size_t)b * KV + h * hd,
                                 knw_buf_.data(), hd, cfg_.rms_norm_eps);
        }

        // RoPE
        rope_batch(q_.data(), k_.data(), B, start_pos);

        // KV cache
        kv_ensure(start_pos + B - 1);
        for (int b = 0; b < B; ++b) {
            kv_store(l, start_pos + b, 0, k_.data() + (size_t)b * KV, KV);
            kv_store(l, start_pos + b, 1, v_.data() + (size_t)b * KV, KV);
        }

        // Atenção
        attention(l, start_pos, B);

        // Projeção de saída + residual
        if (L.wo) {
            matmul_batch(pr_buf_.data(), attn_out_.data(), *L.wo, Q, H, B, false);
            for (int b = 0; b < B; ++b)
                for (int i = 0; i < H; ++i) x_[(size_t)b * H + i] += pr_buf_[(size_t)b * H + i];
        }

        // FFN norm
        if (L.ffn_norm) {
            auto dq = get_dequant(L.ffn_norm->type);
            dq(L.ffn_norm->data, w, H);
            for (int b = 0; b < B; ++b)
                rmsnorm_simd(xb_.data() + (size_t)b * H, x_.data() + (size_t)b * H, w, H, cfg_.rms_norm_eps);
        }

        // SwiGLU (gate e up compartilham a entrada -> uma quantização só)
        if (L.w_gate && L.w_up && L.w_down) {
            const bool sdot_ff = sdot_ok(L.w_gate->type, H) && sdot_ok(L.w_up->type, H);
            if (sdot_ff && B > 1) quantize_act(xb_.data(), B, H);
            // GPU (1.6.2): gate/up compartilham a entrada — um submit só.
            {
                GpuMatmulItem it[2] = {{gate_.data(), L.w_gate, FF}, {up_.data(), L.w_up, FF}};
                bool feito = gpu_matmul_multi(xb_.data(), H, B, it, 2);
                if (!feito && B == 1) {
                    MatvecItem mv[2] = {{gate_.data(), L.w_gate, FF}, {up_.data(), L.w_up, FF}};
                    feito = matvec_fused_q8(mv, 2, xb_.data(), H);
                }
                if (!feito) {
                    const bool pre = sdot_ff && B > 1;
                    matmul_batch(gate_.data(), xb_.data(), *L.w_gate, H, FF, B, pre);
                    matmul_batch(up_.data(),   xb_.data(), *L.w_up,   H, FF, B, pre);
                }
            }
            for (int b = 0; b < B; ++b) {
                const float* g = gate_.data() + (size_t)b * FF;
                const float* u = up_.data()   + (size_t)b * FF;
                float* f = ff_.data() + (size_t)b * FF;
                for (int i = 0; i < FF; ++i) {
                    const float gv = g[i];
                    f[i] = (gv / (1.0f + std::exp(-gv))) * u[i];
                }
            }
            matmul_batch(down_.data(), ff_.data(), *L.w_down, FF, H, B, false);
            for (int b = 0; b < B; ++b)
                for (int i = 0; i < H; ++i) x_[(size_t)b * H + i] += down_[(size_t)b * H + i];
        }
    }

    // Norm final
    if (out_norm_) {
        auto dq = get_dequant(out_norm_->type);
        dq(out_norm_->data, w, H);
        for (int b = 0; b < B; ++b)
            rmsnorm_simd(x_.data() + (size_t)b * H, x_.data() + (size_t)b * H, w, H, cfg_.rms_norm_eps);
    }

    // Cabeça de projeção: só o ÚLTIMO token do lote precisa de logits.
    // Com want_logits=false (embeddings, 1.7.0) ela é pulada: o hidden
    // final já está normalizado em x_ e é o que interessa.
    if (!want_logits) return;
    const TensorInfo* lmh = out_w_ ? out_w_ : emb_;
    // São 151936 x 1024 = 155 milhões de MACs por token (40% do custo do
    // modelo). Calcular isso 91 vezes durante o prefill era desperdício puro.
    matmul_batch(logits_.data(), x_.data() + (size_t)(B - 1) * H, *lmh, H, cfg_.vocab_size, 1, false);
}

}
