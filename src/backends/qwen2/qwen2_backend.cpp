#include "luna/qwen2.h"
#include "luna/quant.h"
#include "luna/pool.h"
#include "luna/sdot.h"
#include "luna/fastmm.h"
#include "luna/gpu.h"
#include "luna/simd.h"
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cstdio>

namespace luna {

bool Qwen2Backend::load(GgufFile& g) {
    g_ = &g;
    const std::string arch = g.arch();
    if (arch_family(arch) != "qwen2") {
        std::fprintf(stderr, "[qwen2] familia esperada 'qwen2' (ex: qwen2, qwen2.5...), veio '%s'\n",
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
    if (!emb_) { std::fprintf(stderr, "[qwen2] sem token_embd.weight\n"); return false; }

    cfg_.n_layers          = gi("block_count", 24);
    cfg_.n_heads           = gi("attention.head_count", 14);
    cfg_.n_kv_heads        = gi("attention.head_count_kv", 2);
    cfg_.hidden_size       = (int)emb_->dims[0];
    cfg_.vocab_size        = (int)emb_->dims[1];
    cfg_.intermediate_size = gi("feed_forward_length", 4864);
    cfg_.rms_norm_eps      = gf("attention.layer_norm_rms_epsilon", 1e-6f);
    cfg_.rope_theta        = gf("rope.freq_base", 1000000.0f);
    cfg_.max_seq_len       = 2048;

    // head_dim inferido
    if (auto* qw = g.tensor("blk.0.attn_q.weight"))
        cfg_.head_dim = (int)(qw->dims[1] / cfg_.n_heads);
    else cfg_.head_dim = 64;

    model_name_ = g.get_str("general.name", "Qwen2.5");

    std::fprintf(stderr,
        "[qwen2] %s: %d camadas, %d dim, %d/%d heads, hd=%d, FF=%d, vocab=%d\n",
        model_name_.c_str(),
        cfg_.n_layers, cfg_.hidden_size, cfg_.n_heads, cfg_.n_kv_heads,
        cfg_.head_dim, cfg_.intermediate_size, cfg_.vocab_size);

    // ---- Carrega tensores por camada ----
    layers_.resize(cfg_.n_layers);
    char buf[128];
    for (int l = 0; l < cfg_.n_layers; ++l) {
        auto& L = layers_[l];
        auto get = [&](const char* suffix) -> const TensorInfo* {
            std::snprintf(buf, sizeof(buf), "blk.%d.%s", l, suffix);
            return g.tensor(buf);
        };
        L.attn_norm = get("attn_norm.weight");
        L.wq = get("attn_q.weight"); L.bq = get("attn_q.bias");
        L.wk = get("attn_k.weight"); L.bk = get("attn_k.bias");
        L.wv = get("attn_v.weight"); L.bv = get("attn_v.bias");
        L.wo = get("attn_output.weight");
        L.ffn_norm = get("ffn_norm.weight");
        L.w_gate = get("ffn_gate.weight");
        L.w_up   = get("ffn_up.weight");
        L.w_down = get("ffn_down.weight");
    }

    out_norm_ = g.tensor("output_norm.weight");
    out_w_    = g.tensor("output.weight");  // opcional (tied embeddings)

    // ---- Tokenizer ----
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
    if (!tok_.load(tokens, merges, bos, eos)) {
        std::fprintf(stderr, "[qwen2] falha ao carregar tokenizer\n");
        return false;
    }

    // ---- Alocação dos buffers ----
    int H = cfg_.hidden_size;
    int Q = cfg_.n_heads * cfg_.head_dim;
    int KV = cfg_.n_kv_heads * cfg_.head_dim;
    int FF = cfg_.intermediate_size;

    x_.resize(H);
    xb_.resize(H);
    q_.resize(Q);
    k_.resize(KV);
    v_.resize(KV);
    attn_out_.resize(Q);
    gate_.resize(FF);
    up_.resize(FF);
    ff_.resize(FF);
    down_.resize(H);
    logits_.resize(cfg_.vocab_size);
    norm_w_.resize(H);
    pr_buf_.resize(H);
    attn_scores_.resize((size_t)cfg_.n_heads * cfg_.max_seq_len);
    row_buf_.resize(std::max(H, std::max(Q, FF)));

    kv_cache_.assign((size_t)cfg_.n_layers * cfg_.max_seq_len * KV * 2, 0.f);

    std::fprintf(stderr, "[qwen2] kv cache: %.1f MB\n",
        kv_cache_.size() * sizeof(float) / (1024.0 * 1024.0));
    std::fprintf(stderr, "[qwen2] threads: %d\n", global_pool().size());
    std::fprintf(stderr, "[qwen2] sdot: %s\n", has_dotprod() ? "SIM" : "NAO");

    // Buffers SDOT
    int max_n = std::max(H, std::max(Q, FF));
    qx_buf_.assign((size_t)MAX_BATCH * max_n, 0);
    d_act_buf_.assign((size_t)MAX_BATCH * (max_n / 32), 0.f);
    sum_qx_buf_.assign((size_t)MAX_BATCH * (max_n / 32), 0);

    bx_.assign((size_t)MAX_BATCH * H, 0.f);
    bxb_.assign((size_t)MAX_BATCH * H, 0.f);
    bpr_.assign((size_t)MAX_BATCH * H, 0.f);
    bdown_.assign((size_t)MAX_BATCH * H, 0.f);
    bq_.assign((size_t)MAX_BATCH * Q, 0.f);
    battn_.assign((size_t)MAX_BATCH * Q, 0.f);
    bk_.assign((size_t)MAX_BATCH * KV, 0.f);
    bv_.assign((size_t)MAX_BATCH * KV, 0.f);
    bgate_.assign((size_t)MAX_BATCH * FF, 0.f);
    bup_.assign((size_t)MAX_BATCH * FF, 0.f);
    bff_.assign((size_t)MAX_BATCH * FF, 0.f);
    return true;
}

void Qwen2Backend::reset() {
    // Nao precisa zerar o KV cache: a atencao e causal e so le posicoes
    // t <= pos, sempre ja reescritas nesta sessao. (Antes, cada /reset
    // varria dezenas de MB.)
    rope_pos_ = -1;
}

void Qwen2Backend::rmsnorm(float* o, const float* x, const float* w, int n) {
    rmsnorm_simd(o, x, w, n, cfg_.rms_norm_eps);
}

void Qwen2Backend::add_bias(float* o, const TensorInfo* bias, int n) {
    if (!bias) return;
    if (bias->type == GgmlType::F32) {
        const float* b = (const float*)bias->data;
        for (int i = 0; i < n; ++i) o[i] += b[i];
    } else if (bias->type == GgmlType::F16) {
        const uint16_t* b = (const uint16_t*)bias->data;
        for (int i = 0; i < n; ++i) o[i] += fp16_to_fp32(b[i]);
    }
}

void Qwen2Backend::matmul(float* o, const float* x, const TensorInfo& t,
                          int n_in, int n_out) {
    // GPU (1.6.0): tenta o offload; false = cai para a CPU abaixo.
    if (gpu_matmul(o, x, t, n_in, n_out, 1)) return;
    const uint8_t* base = (const uint8_t*)t.data;
    size_t bpr = ggml_row_bytes(t.type, n_in);

    // ---- Caminho rápido: ativação int8 x peso quantizado (Q4_K/Q5_0/Q6_K/Q8_0) ----
    bool use_sdot = fastmm_supported(t.type, n_in);

    if (use_sdot) {
        if ((int)qx_buf_.size() < n_in) qx_buf_.resize(n_in);
        int nb32 = n_in / 32;
        if ((int)d_act_buf_.size() < nb32) {
            d_act_buf_.resize(nb32);
            sum_qx_buf_.resize(nb32);
        }
        quantize_q8(x, qx_buf_.data(), d_act_buf_.data(),
                    sum_qx_buf_.data(), n_in);

        const int8_t* qx = qx_buf_.data();
        const float* d_act = d_act_buf_.data();
        const int* sum_qx = sum_qx_buf_.data();
        GgmlType ty = t.type;

        auto body = [&](int i) {
            const void* rp = base + (size_t)i * bpr;
            o[i] = row_dot_q8(ty, rp, qx, d_act, sum_qx, n_in);
        };

        if (n_out < 64) for (int i = 0; i < n_out; ++i) body(i);
        else global_pool().parallel_for(n_out, body);
        return;
    }

    // ---- Caminho genérico: dequant + dot escalar ----
    auto dequant = get_dequant(t.type);
    if (!dequant) { std::memset(o, 0, n_out * sizeof(float)); return; }

    if (n_out < 64) {
        for (int i = 0; i < n_out; ++i) {
            dequant(base + (size_t)i * bpr, row_buf_.data(), n_in);
            float acc = dot_f32_simd(row_buf_.data(), x, n_in);
            o[i] = acc;
        }
        return;
    }

    auto body = [&](int i) {
        static thread_local std::vector<float> row;
        if ((int)row.size() < n_in) row.resize(n_in);
        dequant(base + (size_t)i * bpr, row.data(), n_in);
        float acc = dot_f32_simd(row.data(), x, n_in);
        o[i] = acc;
    };

    global_pool().parallel_for(n_out, body);
}

void Qwen2Backend::rope(float* q, float* k, int pos) {
    const int hd = cfg_.head_dim, half = hd / 2;
    if (rope_inv_freq_.size() != (size_t)half) {
        rope_inv_freq_.resize(half);
        rope_cos_.resize(half);
        rope_sin_.resize(half);
        for (int i = 0; i < half; ++i)
            rope_inv_freq_[i] = 1.0f / std::pow(cfg_.rope_theta, (float)(2 * i) / hd);
        rope_pos_ = -1;
    }
    // cos/sin dependem so da posicao: calcula 1x por token, nao por camada
    // nem por cabeca (antes: pow+cos+sin por elemento, por cabeca, por camada).
    if (rope_pos_ != pos) {
        for (int i = 0; i < half; ++i) {
            const float a = pos * rope_inv_freq_[i];
            rope_cos_[i] = std::cos(a);
            rope_sin_[i] = std::sin(a);
        }
        rope_pos_ = pos;
    }
    const float* c = rope_cos_.data();
    const float* s = rope_sin_.data();
    // Qwen usa RoPE estilo Neox (split-half)
    for (int h = 0; h < cfg_.n_heads; ++h) {
        float* qh = q + h * hd;
        for (int i = 0; i < half; ++i) {
            const float q0 = qh[i], q1 = qh[i + half];
            qh[i]        = q0 * c[i] - q1 * s[i];
            qh[i + half] = q0 * s[i] + q1 * c[i];
        }
    }
    for (int h = 0; h < cfg_.n_kv_heads; ++h) {
        float* kh = k + h * hd;
        for (int i = 0; i < half; ++i) {
            const float k0 = kh[i], k1 = kh[i + half];
            kh[i]        = k0 * c[i] - k1 * s[i];
            kh[i + half] = k0 * s[i] + k1 * c[i];
        }
    }
}

void Qwen2Backend::forward(int32_t tid, int pos) { forward_impl(tid, pos, true); }

void Qwen2Backend::forward_batch(const int32_t* tokens, int n, int start_pos, bool want_logits) {
    if (!tokens || n <= 0) return;
    // LUNA_BATCH=1 volta ao modo antigo (1 token por vez), igual ao Qwen3.
    static const int cap = [] {
        const char* e = std::getenv("LUNA_BATCH");
        int v = e ? std::atoi(e) : MAX_BATCH;
        return v < 1 ? 1 : (v > MAX_BATCH ? MAX_BATCH : v);
    }();
    for (int i = 0; i < n; i += cap) {
        const int B = std::min(cap, n - i);
        const bool last = want_logits && (i + B == n);
        if (B == 1) forward_impl(tokens[i], start_pos + i, last);
        else        forward_chunk(tokens + i, B, start_pos + i, last);
    }
}

void Qwen2Backend::quantize_act(const float* x, int B, int n_in) {
    const int nb32 = n_in / 32;
    for (int b = 0; b < B; ++b)
        quantize_q8(x + (size_t)b * n_in,
                    qx_buf_.data() + (size_t)b * n_in,
                    d_act_buf_.data() + (size_t)b * nb32,
                    sum_qx_buf_.data() + (size_t)b * nb32, n_in);
}

// o[b*n_out + i] = linha_i(W) . x[b] : a linha do peso e lida 1x para os B tokens.
void Qwen2Backend::matmul_batch(float* o, const float* x, const TensorInfo& t,
                                int n_in, int n_out, int B, bool prequantized) {
    // GPU (1.6.0): tenta o offload; false = cai para a CPU abaixo.
    if (gpu_matmul(o, x, t, n_in, n_out, B)) return;
    const uint8_t* base = (const uint8_t*)t.data;
    const size_t bpr = ggml_row_bytes(t.type, n_in);

    if (fastmm_supported(t.type, n_in)) {
        if (!prequantized) quantize_act(x, B, n_in);
        const int nb32 = n_in / 32;
        const GgmlType ty = t.type;
        const int8_t* qx = qx_buf_.data();
        const float* d_act = d_act_buf_.data();
        const int* sum_qx = sum_qx_buf_.data();
        auto body = [&](int i) {
            const void* rp = base + (size_t)i * bpr;
            for (int b = 0; b < B; ++b)
                o[(size_t)b * n_out + i] = row_dot_q8(ty, rp,
                    qx + (size_t)b * n_in, d_act + (size_t)b * nb32,
                    sum_qx + (size_t)b * nb32, n_in);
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
        for (int b = 0; b < B; ++b)
            o[(size_t)b * n_out + i] = dot_f32_simd(row.data(), x + (size_t)b * n_in, n_in);
    };
    if (n_out < 64) for (int i = 0; i < n_out; ++i) body(i);
    else global_pool().parallel_for(n_out, body);
}

void Qwen2Backend::forward_chunk(const int32_t* tokens, int B, int start, bool want_logits) {
    const int H = cfg_.hidden_size;
    const int Q = cfg_.n_heads * cfg_.head_dim;
    const int KV = cfg_.n_kv_heads * cfg_.head_dim;
    const int hd = cfg_.head_dim;
    const int FF = cfg_.intermediate_size;
    const int kv_per = cfg_.n_heads / cfg_.n_kv_heads;
    const float scale = 1.0f / std::sqrt((float)hd);

    auto deq_emb = get_dequant(emb_->type);
    if (!deq_emb) return;
    const size_t epr = ggml_row_bytes(emb_->type, H);
    for (int b = 0; b < B; ++b) {
        if (tokens[b] < 0 || tokens[b] >= cfg_.vocab_size || start + b >= cfg_.max_seq_len) return;
        deq_emb((const uint8_t*)emb_->data + (size_t)tokens[b] * epr, bx_.data() + (size_t)b * H, H);
    }

    float* w = norm_w_.data();
    auto fast = [&](const TensorInfo* t, int n_in) { return t && fastmm_supported(t->type, n_in); };

    for (int l = 0; l < cfg_.n_layers; ++l) {
        auto& L = layers_[l];

        if (L.attn_norm) {
            get_dequant(L.attn_norm->type)(L.attn_norm->data, w, H);
            for (int b = 0; b < B; ++b) rmsnorm(bxb_.data() + (size_t)b * H, bx_.data() + (size_t)b * H, w, H);
        } else {
            std::memcpy(bxb_.data(), bx_.data(), (size_t)B * H * sizeof(float));
        }

        const bool fq = fast(L.wq, H) && fast(L.wk, H) && fast(L.wv, H);
        if (fq) quantize_act(bxb_.data(), B, H);
        // GPU (1.6.2): Q/K/V compartilham a entrada — vão num único
        // submit (gpu_matmul_multi); false = refaz as três na CPU.
        {
            GpuMatmulItem it[3] = {{bq_.data(), L.wq, Q}, {bk_.data(), L.wk, KV}, {bv_.data(), L.wv, KV}};
            const bool feito = L.wq && L.wk && L.wv && gpu_matmul_multi(bxb_.data(), H, B, it, 3);
            if (!feito) {
                if (L.wq) matmul_batch(bq_.data(), bxb_.data(), *L.wq, H, Q,  B, fq);
                if (L.wk) matmul_batch(bk_.data(), bxb_.data(), *L.wk, H, KV, B, fq);
                if (L.wv) matmul_batch(bv_.data(), bxb_.data(), *L.wv, H, KV, B, fq);
            }
        }

        float* kc = kv_cache_.data() + (size_t)l * cfg_.max_seq_len * KV * 2;
        float* vc = kc + (size_t)cfg_.max_seq_len * KV;
        for (int b = 0; b < B; ++b) {
            float* qb = bq_.data() + (size_t)b * Q;
            float* kb = bk_.data() + (size_t)b * KV;
            float* vb = bv_.data() + (size_t)b * KV;
            add_bias(qb, L.bq, Q);
            add_bias(kb, L.bk, KV);
            add_bias(vb, L.bv, KV);
            rope(qb, kb, start + b);
            std::memcpy(kc + (size_t)(start + b) * KV, kb, KV * sizeof(float));
            std::memcpy(vc + (size_t)(start + b) * KV, vb, KV * sizeof(float));
        }

        // Atencao causal: o token b enxerga t <= start+b. Todo o K/V do lote
        // ja foi gravado acima. Cada tarefa (token, cabeca) usa um buffer
        // de scores proprio por thread.
        std::fill(battn_.begin(), battn_.begin() + (size_t)B * Q, 0.f);
        auto attn_task = [&](int idx) {
            const int b = idx / cfg_.n_heads, h = idx % cfg_.n_heads;
            const int pos = start + b, kh = h / kv_per;
            const float* qh = bq_.data() + (size_t)b * Q + h * hd;
            float* oh = battn_.data() + (size_t)b * Q + h * hd;
            static thread_local std::vector<float> sc;
            if ((int)sc.size() < pos + 1) sc.resize(cfg_.max_seq_len);
            for (int t = 0; t <= pos; ++t)
                sc[t] = dot_f32_simd(qh, kc + (size_t)t * KV + kh * hd, hd) * scale;
            softmax_simd(sc.data(), pos + 1);
            for (int t = 0; t <= pos; ++t)
                axpy_simd(oh, vc + (size_t)t * KV + kh * hd, sc[t], hd);
        };
        global_pool().parallel_for(B * cfg_.n_heads, attn_task);

        if (L.wo) {
            matmul_batch(bpr_.data(), battn_.data(), *L.wo, Q, H, B, false);
            for (size_t i = 0; i < (size_t)B * H; ++i) bx_[i] += bpr_[i];
        }

        if (L.ffn_norm) {
            get_dequant(L.ffn_norm->type)(L.ffn_norm->data, w, H);
            for (int b = 0; b < B; ++b) rmsnorm(bxb_.data() + (size_t)b * H, bx_.data() + (size_t)b * H, w, H);
        }

        if (L.w_gate && L.w_up && L.w_down) {
            const bool ff = fast(L.w_gate, H) && fast(L.w_up, H);
            if (ff) quantize_act(bxb_.data(), B, H);
            // GPU (1.6.2): gate/up compartilham a entrada — um submit só.
            {
                GpuMatmulItem it[2] = {{bgate_.data(), L.w_gate, FF}, {bup_.data(), L.w_up, FF}};
                const bool feito = gpu_matmul_multi(bxb_.data(), H, B, it, 2);
                if (!feito) {
                    matmul_batch(bgate_.data(), bxb_.data(), *L.w_gate, H, FF, B, ff);
                    matmul_batch(bup_.data(),   bxb_.data(), *L.w_up,   H, FF, B, ff);
                }
            }
            for (size_t i = 0; i < (size_t)B * FF; ++i) {
                const float g = bgate_[i];
                bff_[i] = (g / (1.0f + std::exp(-g))) * bup_[i];
            }
            matmul_batch(bdown_.data(), bff_.data(), *L.w_down, FF, H, B, false);
            for (size_t i = 0; i < (size_t)B * H; ++i) bx_[i] += bdown_[i];
        }
    }

    if (!want_logits) return;
    // So o ultimo token do lote precisa de norm final + LM head.
    std::memcpy(x_.data(), bx_.data() + (size_t)(B - 1) * H, H * sizeof(float));
    if (out_norm_) {
        get_dequant(out_norm_->type)(out_norm_->data, w, H);
        rmsnorm(x_.data(), x_.data(), w, H);
    }
    const TensorInfo* lmh = out_w_ ? out_w_ : emb_;
    matmul(logits_.data(), x_.data(), *lmh, H, cfg_.vocab_size);
}

void Qwen2Backend::forward_impl(int32_t tid, int pos, bool want_logits) {
    int H = cfg_.hidden_size;
    int Q = cfg_.n_heads * cfg_.head_dim;
    int KV = cfg_.n_kv_heads * cfg_.head_dim;
    int hd = cfg_.head_dim;
    int FF = cfg_.intermediate_size;

    // 1) Embedding lookup
    if (tid < 0 || tid >= cfg_.vocab_size || pos < 0 || pos >= cfg_.max_seq_len) return;
    auto deq_emb = get_dequant(emb_->type);
    if (!deq_emb) return;
    size_t epr = ggml_row_bytes(emb_->type, H);
    deq_emb((const uint8_t*)emb_->data + (size_t)tid * epr, x_.data(), H);

    float* w = norm_w_.data();

    for (int l = 0; l < cfg_.n_layers; ++l) {
        auto& L = layers_[l];

        // 2) Attn norm
        if (L.attn_norm) {
            auto dq = get_dequant(L.attn_norm->type);
            dq(L.attn_norm->data, w, H);
            rmsnorm(xb_.data(), x_.data(), w, H);
        } else {
            std::memcpy(xb_.data(), x_.data(), H * sizeof(float));
        }

        // 3) QKV projections + bias (GPU 1.6.2: um submit só p/ QKV;
        // false = refaz as três na CPU; o GEMV segue na CPU por
        // padrão — o grupo só anda com LUNA_GPU_GEMV=1).
        {
            GpuMatmulItem it[3] = {{q_.data(), L.wq, Q}, {k_.data(), L.wk, KV}, {v_.data(), L.wv, KV}};
            const bool feito = L.wq && L.wk && L.wv && gpu_matmul_multi(xb_.data(), H, 1, it, 3);
            if (!feito) {
                if (L.wq) matmul(q_.data(), xb_.data(), *L.wq, H, Q);
                if (L.wk) matmul(k_.data(), xb_.data(), *L.wk, H, KV);
                if (L.wv) matmul(v_.data(), xb_.data(), *L.wv, H, KV);
            }
        }
        add_bias(q_.data(), L.bq, Q);
        add_bias(k_.data(), L.bk, KV);
        add_bias(v_.data(), L.bv, KV);

        // 4) RoPE
        rope(q_.data(), k_.data(), pos);

        // 5) Escreve no KV cache
        float* kc = kv_cache_.data() + (size_t)l * cfg_.max_seq_len * KV * 2;
        float* vc = kc + (size_t)cfg_.max_seq_len * KV;
        std::memcpy(kc + (size_t)pos * KV, k_.data(), KV * sizeof(float));
        std::memcpy(vc + (size_t)pos * KV, v_.data(), KV * sizeof(float));

        // 6) Attention causal com GQA
        int kv_per = cfg_.n_heads / cfg_.n_kv_heads;
        std::fill(attn_out_.begin(), attn_out_.end(), 0.f);
        float scale = 1.0f / std::sqrt((float)hd);

        auto attn_head = [&](int h) {
            const int kh = h / kv_per;
            const float* qh = q_.data() + h * hd;
            float* oh = attn_out_.data() + h * hd;
            // fatia propria de attn_scores_ por cabeca (sem alocar vector a
            // cada cabeca/camada/token, e seguro pra rodar cabecas em paralelo)
            float* sc = attn_scores_.data() + (size_t)h * cfg_.max_seq_len;

            for (int t = 0; t <= pos; ++t)
                sc[t] = dot_f32_simd(qh, kc + (size_t)t * KV + kh * hd, hd) * scale;

            softmax_simd(sc, pos + 1);

            for (int t = 0; t <= pos; ++t)
                axpy_simd(oh, vc + (size_t)t * KV + kh * hd, sc[t], hd);
        };
        // com contexto curto o custo de acordar as threads supera o ganho
        if (pos >= 96) global_pool().parallel_for(cfg_.n_heads, attn_head);
        else for (int h = 0; h < cfg_.n_heads; ++h) attn_head(h);

        // 7) Output proj + residual
        if (L.wo) {
            matmul(pr_buf_.data(), attn_out_.data(), *L.wo, Q, H);
            for (int i = 0; i < H; ++i) x_[i] += pr_buf_[i];
        }

        // 8) FFN norm
        if (L.ffn_norm) {
            auto dq = get_dequant(L.ffn_norm->type);
            dq(L.ffn_norm->data, w, H);
            rmsnorm(xb_.data(), x_.data(), w, H);
        }

        // 9) SwiGLU (GPU 1.6.2: gate/up num único submit).
        if (L.w_gate && L.w_up && L.w_down) {
            GpuMatmulItem it[2] = {{gate_.data(), L.w_gate, FF}, {up_.data(), L.w_up, FF}};
            const bool feito = gpu_matmul_multi(xb_.data(), H, 1, it, 2);
            if (!feito) {
                matmul(gate_.data(), xb_.data(), *L.w_gate, H, FF);
                matmul(up_.data(),   xb_.data(), *L.w_up,   H, FF);
            }
            for (int i = 0; i < FF; ++i) {
                float g = gate_[i];
                ff_[i] = (g / (1.0f + std::exp(-g))) * up_[i];
            }
            matmul(down_.data(), ff_.data(), *L.w_down, FF, H);
            for (int i = 0; i < H; ++i) x_[i] += down_[i];
        }
    }

    // 10) Final norm
    if (out_norm_) {
        auto dq = get_dequant(out_norm_->type);
        dq(out_norm_->data, w, H);
        rmsnorm(x_.data(), x_.data(), w, H);
    }

    // 11) LM head (pulado nos tokens intermediarios do prefill)
    if (!want_logits) return;
    const TensorInfo* lmh = out_w_ ? out_w_ : emb_;
    matmul(logits_.data(), x_.data(), *lmh, H, cfg_.vocab_size);
}

}
