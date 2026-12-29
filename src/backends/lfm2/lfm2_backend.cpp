#include "luna/lfm2.h"
#include "luna/quant.h"
#include "luna/pool.h"
#include "luna/sdot.h"
#include "luna/fastmm.h"
#include "luna/gpu.h"
#include "luna/simd.h"
#include "luna/sysinfo.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cstdio>

namespace luna {

int lfm2_janela_por_ram(int ctx_train, uint64_t ram_disponivel_mb,
                        uint64_t kv_bytes_por_token) {
    if (kv_bytes_por_token == 0) return 512;
    uint64_t teto_kv = 64ull << 20;  // RAM desconhecida: conservador
    if (ram_disponivel_mb > 0)
        teto_kv = std::min<uint64_t>(256ull << 20,
                                     (ram_disponivel_mb << 20) / 4);
    for (int janela : {4096, 2048, 1024, 512}) {
        if (ctx_train > 0 && janela > ctx_train) continue;
        if ((uint64_t)janela * kv_bytes_por_token <= teto_kv)
            return janela;
    }
    // Nem 512 cabe no teto (modelo grande/RAM apertada): 512 mesmo
    // assim — e o minimo p/ visao (imagem ~234) ter chance; o aviso
    // de RAM do load_model_smart ja cobre o aperto geral.
    return ctx_train > 0 ? std::min(512, ctx_train) : 512;
}

bool Lfm2Backend::load(GgufFile& g) {
    g_ = &g;
    const std::string arch = g.arch();
    if (arch_family(arch) != "lfm2") {
        std::fprintf(stderr, "[lfm2] esperado familia 'lfm2' (ex: lfm2, lfm2.1, lfm2.2...), veio '%s'\n",
                     arch.c_str());
        return false;
    }

    // Prefixo das chaves de metadata usa a arch EXATA do arquivo (não a
    // família) — é assim que o conversor nomeia as chaves pra cada
    // sub-versão (ex: "lfm2.1.attention.head_count" num LFM2.1, não
    // "lfm2.attention.head_count").
    auto gi = [&](const char* k, int d) {
        return (int)g.get_int(arch + "." + k, d);
    };
    auto gf = [&](const char* k, float d) {
        return g.get_float(arch + "." + k, d);
    };

    emb_ = g.tensor("token_embd.weight");
    if (!emb_) { std::fprintf(stderr, "[lfm2] sem token_embd\n"); return false; }

    cfg_.n_layers          = gi("block_count", 16);
    cfg_.hidden_size       = (int)emb_->dims[0];
    cfg_.vocab_size        = (int)emb_->dims[1];
    cfg_.intermediate_size = gi("feed_forward_length", 4608);
    cfg_.rms_norm_eps      = gf("attention.layer_norm_rms_epsilon", 1e-5f);
    if (cfg_.rms_norm_eps < 1e-8f) cfg_.rms_norm_eps = 1e-5f;   // metadata pode ter 0
    cfg_.rope_theta        = gf("rope.freq_base", 1000000.0f);
    cfg_.max_seq_len       = 512;  // provisório: dimensionado pela
                                   // RAM depois de contar as camadas
                                   // de atenção (lfm2_janela_por_ram)
    cfg_.conv_l_cache      = gi("shortconv.l_cache", 3);

    // n_heads e head_dim
    cfg_.n_heads = gi("attention.head_count", 32);
    if (auto* qw = g.tensor("blk.0.attn_q.weight"))
        cfg_.head_dim = (int)(qw->dims[1] / cfg_.n_heads);
    else cfg_.head_dim = 64;

    // n_kv_heads NÃO está no metadata. Infere do shape de attn_k.weight
    cfg_.n_kv_heads = cfg_.n_heads;
    char buf[128];
    for (int l = 0; l < cfg_.n_layers; ++l) {
        std::snprintf(buf, sizeof(buf), "blk.%d.attn_k.weight", l);
        if (auto* kw = g.tensor(buf)) {
            int kv_dim = (int)kw->dims[1];
            cfg_.n_kv_heads = kv_dim / cfg_.head_dim;
            break;
        }
    }

    // Partial RoPE: LFM2 usa 25% do head_dim (rotary_dim = head_dim/4)
    // Detecta do metadata se existir, senão usa 25%
    cfg_.rope_dim = (int)gf("rope.dimension_count", (float)(cfg_.head_dim / 4));

    // Detecta camadas conv e attn
    int n_conv = 0;
    n_attn_ = 0;
    layers_.resize(cfg_.n_layers);
    for (int l = 0; l < cfg_.n_layers; ++l) {
        auto& L = layers_[l];
        auto get = [&](const char* suffix) -> const TensorInfo* {
            std::snprintf(buf, sizeof(buf), "blk.%d.%s", l, suffix);
            return g.tensor(buf);
        };
        L.attn_norm = get("attn_norm.weight");
        L.ffn_norm = get("ffn_norm.weight");
        L.w_gate = get("ffn_gate.weight");
        L.w_up   = get("ffn_up.weight");
        L.w_down = get("ffn_down.weight");

        L.sc_in   = get("shortconv.in_proj.weight");
        L.sc_conv = get("shortconv.conv.weight");
        L.sc_out  = get("shortconv.out_proj.weight");

        if (L.sc_in) {
            L.is_conv = true;
            L.conv_idx = n_conv++;
        } else {
            L.is_conv = false;
            L.attn_idx = n_attn_++;
            L.wq = get("attn_q.weight");
            L.wk = get("attn_k.weight");
            L.wv = get("attn_v.weight");
            L.wo = get("attn_output.weight");
            L.q_norm = get("attn_q_norm.weight");
            L.k_norm = get("attn_k_norm.weight");
        }
    }
    n_conv_ = n_conv;

    // Janela pela RAM (antes fixa em 512: imagem de 234 tokens +
    // sistema + conversa + reserva nao cabia e a visao era
    // descartada). KV so das camadas de atencao; LUNA_LFM2_CTX
    // forca um valor (preso em [128, 8192] e no ctx treinado).
    {
        const int ctx_train = gi("context_length", 0);
        const uint64_t kv_por_token =
            (uint64_t)std::max(1, n_attn_) *
            (uint64_t)(cfg_.n_kv_heads * cfg_.head_dim) * 2 * sizeof(float);
        MemInfo mem = get_mem_info();
        cfg_.max_seq_len = lfm2_janela_por_ram(
            ctx_train, mem.ok ? mem.available_mb : 0, kv_por_token);
        if (const char* e = std::getenv("LUNA_LFM2_CTX"); e && *e) {
            int v = std::atoi(e);
            if (v > 0) {
                v = std::max(128, std::min(8192, v));
                if (ctx_train > 0) v = std::min(v, ctx_train);
                cfg_.max_seq_len = v;
            }
        }
        std::fprintf(stderr,
            "[lfm2] janela de contexto: %d tokens (RAM disponivel %s, "
            "KV %.1f MiB; --ctx/LUNA_LFM2_CTX ajustam o uso)\n",
            cfg_.max_seq_len,
            mem.ok ? (std::to_string(mem.available_mb) + " MiB").c_str()
                   : "desconhecida",
            (double)cfg_.max_seq_len * (double)kv_por_token /
                (1024.0 * 1024.0));
    }

    out_norm_ = g.tensor("token_embd_norm.weight");  // LFM2 usa este!
    if (!out_norm_) out_norm_ = g.tensor("output_norm.weight");
    out_w_ = g.tensor("output.weight");

    model_name_ = g.get_str("general.name", "LFM2");

    std::fprintf(stderr,
        "[lfm2] %s: %d camadas (%d conv, %d attn), %d dim, %d/%d heads, hd=%d, "
        "rope_dim=%d, FF=%d, vocab=%d\n",
        model_name_.c_str(),
        cfg_.n_layers, n_conv_, cfg_.n_layers - n_conv_,
        cfg_.hidden_size, cfg_.n_heads, cfg_.n_kv_heads, cfg_.head_dim,
        cfg_.rope_dim, cfg_.intermediate_size, cfg_.vocab_size);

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

    int32_t bos = (int32_t)g.get_int("tokenizer.ggml.bos_token_id", 1);
    int32_t eos = (int32_t)g.get_int("tokenizer.ggml.eos_token_id", 7);
    if (!tok_.load(tokens, merges, bos, eos)) return false;

    think_open_  = tok_.id_of("<think>");
    think_close_ = tok_.id_of("</think>");
    if (think_open_ < 0) think_open_ = -1;
    if (think_close_ < 0) think_close_ = -1;

    int H = cfg_.hidden_size;
    int Q = cfg_.n_heads * cfg_.head_dim;
    int KV = cfg_.n_kv_heads * cfg_.head_dim;
    int FF = cfg_.intermediate_size;
    int L = cfg_.conv_l_cache;

    x_.resize(H); xb_.resize(H);
    q_.resize(Q); k_.resize(KV); v_.resize(KV);
    attn_out_.resize(Q);
    gate_.resize(FF); up_.resize(FF); ff_.resize(FF); down_.resize(H);
    logits_.resize(cfg_.vocab_size);
    norm_w_.resize(H); pr_buf_.resize(H);
    attn_scores_.resize((size_t)cfg_.n_heads * cfg_.max_seq_len);
    row_buf_.resize(std::max(H, std::max(Q, FF)));
    qnw_buf_.resize(cfg_.head_dim);
    knw_buf_.resize(cfg_.head_dim);

    // Buffers ShortConv
    sc_proj_.resize(3 * H);
    sc_Bx_.resize(H);
    sc_conv_.resize(H);
    sc_gated_.resize(H);
    sc_w_.resize((size_t)H * L);

    // Estado do conv
    conv_state_.assign((size_t)n_conv_ * H * (L - 1), 0.f);

    // KV cache: SO camadas de atencao (antes alocava p/ todas as
    // camadas, conv incluidas — RAM jogada fora que agora vira
    // janela maior). Indice = Layer::attn_idx.
    kv_cache_.assign((size_t)std::max(1, n_attn_) * cfg_.max_seq_len * KV * 2, 0.f);

    // SDOT
    int max_n = std::max(H, std::max(Q, FF));
    qx_buf_.resize(max_n);
    d_act_buf_.resize(max_n / 32);
    sum_qx_buf_.resize(max_n / 32);

    std::fprintf(stderr, "[lfm2] kv cache: %.1f MB, conv state: %.2f MB\n",
        kv_cache_.size() * sizeof(float) / (1024.0 * 1024.0),
        conv_state_.size() * sizeof(float) / (1024.0 * 1024.0));
    return true;
}

void Lfm2Backend::reset() {
    std::fill(kv_cache_.begin(), kv_cache_.end(), 0.f);
    std::fill(conv_state_.begin(), conv_state_.end(), 0.f);
}

void Lfm2Backend::rmsnorm(float* o, const float* x, const float* w, int n) {
    rmsnorm_simd(o, x, w, n, cfg_.rms_norm_eps);
}

void Lfm2Backend::matmul(float* o, const float* x, const TensorInfo& t,
                          int n_in, int n_out) {
    // GPU (1.6.0): tenta o offload; false = cai para a CPU abaixo.
    if (gpu_matmul(o, x, t, n_in, n_out, 1)) return;
    const uint8_t* base = (const uint8_t*)t.data;
    size_t bpr = ggml_row_bytes(t.type, n_in);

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

    auto dequant = get_dequant(t.type);
    if (!dequant) { std::memset(o, 0, n_out * sizeof(float)); return; }

    auto body = [&](int i) {
        static thread_local std::vector<float> row;
        if ((int)row.size() < n_in) row.resize(n_in);
        dequant(base + (size_t)i * bpr, row.data(), n_in);
        float acc = dot_f32_simd(row.data(), x, n_in);
        o[i] = acc;
    };
    if (n_out < 64) for (int i = 0; i < n_out; ++i) body(i);
    else global_pool().parallel_for(n_out, body);
}

void Lfm2Backend::rope_partial(float* q, float* k, int pos) {
    int hd = cfg_.head_dim;
    int rd = cfg_.rope_dim;     // dims que recebem RoPE
    int half = rd / 2;

    for (int h = 0; h < cfg_.n_heads; ++h) {
        float* qh = q + h * hd;
        for (int i = 0; i < half; ++i) {
            float freq = 1.0f / std::pow(cfg_.rope_theta, (float)(2*i) / rd);
            float a = pos * freq;
            float c = std::cos(a), s = std::sin(a);
            float q0 = qh[i], q1 = qh[i + half];
            qh[i]        = q0*c - q1*s;
            qh[i + half] = q0*s + q1*c;
        }
    }
    for (int h = 0; h < cfg_.n_kv_heads; ++h) {
        float* kh = k + h * hd;
        for (int i = 0; i < half; ++i) {
            float freq = 1.0f / std::pow(cfg_.rope_theta, (float)(2*i) / rd);
            float a = pos * freq;
            float c = std::cos(a), s = std::sin(a);
            float k0 = kh[i], k1 = kh[i + half];
            kh[i]        = k0*c - k1*s;
            kh[i + half] = k0*s + k1*c;
        }
    }
}

void Lfm2Backend::forward_attn(Layer& L, int l, int pos) {
    int H = cfg_.hidden_size;
    int Q = cfg_.n_heads * cfg_.head_dim;
    int KV = cfg_.n_kv_heads * cfg_.head_dim;
    int hd = cfg_.head_dim;
    float* w = norm_w_.data();

    // attn_norm
    if (L.attn_norm) {
        auto dq = get_dequant(L.attn_norm->type);
        dq(L.attn_norm->data, w, H);
        rmsnorm(xb_.data(), x_.data(), w, H);
    } else std::memcpy(xb_.data(), x_.data(), H * sizeof(float));

    // QKV (GPU 1.6.2: um submit só; o GEMV segue na CPU por padrão).
    {
        GpuMatmulItem it[3] = {{q_.data(), L.wq, Q}, {k_.data(), L.wk, KV}, {v_.data(), L.wv, KV}};
        bool feito = L.wq && L.wk && L.wv && gpu_matmul_multi(xb_.data(), H, 1, it, 3);
        if (!feito && L.wq && L.wk && L.wv) {
            // Decode fundido: 1 quantização + 1 parallel_for p/ QKV
            // (antes 3+3); bit a bit igual (ver fastmm.h).
            MatvecItem mv[3] = {{q_.data(), L.wq, Q}, {k_.data(), L.wk, KV}, {v_.data(), L.wv, KV}};
            feito = matvec_fused_q8(mv, 3, xb_.data(), H);
        }
        if (!feito) {
            if (L.wq) matmul(q_.data(), xb_.data(), *L.wq, H, Q);
            if (L.wk) matmul(k_.data(), xb_.data(), *L.wk, H, KV);
            if (L.wv) matmul(v_.data(), xb_.data(), *L.wv, H, KV);
        }
    }

    // QK-norm (antes do RoPE)
    if (L.q_norm) {
        auto dq = get_dequant(L.q_norm->type);
        dq(L.q_norm->data, qnw_buf_.data(), hd);
        for (int h = 0; h < cfg_.n_heads; ++h)
            rmsnorm(q_.data() + h*hd, q_.data() + h*hd, qnw_buf_.data(), hd);
    }
    if (L.k_norm) {
        auto dq = get_dequant(L.k_norm->type);
        dq(L.k_norm->data, knw_buf_.data(), hd);
        for (int h = 0; h < cfg_.n_kv_heads; ++h)
            rmsnorm(k_.data() + h*hd, k_.data() + h*hd, knw_buf_.data(), hd);
    }

    // RoPE parcial
    rope_partial(q_.data(), k_.data(), pos);

    // KV cache
    (void)l;
    float* kc = kv_cache_.data() +
                (size_t)std::max(0, L.attn_idx) * cfg_.max_seq_len * KV * 2;
    float* vc = kc + (size_t)cfg_.max_seq_len * KV;
    std::memcpy(kc + (size_t)pos * KV, k_.data(), KV * sizeof(float));
    std::memcpy(vc + (size_t)pos * KV, v_.data(), KV * sizeof(float));

    // Attention
    int kv_per = cfg_.n_heads / cfg_.n_kv_heads;
    std::fill(attn_out_.begin(), attn_out_.end(), 0.f);
    float scale = 1.0f / std::sqrt((float)hd);
    float* sc = attn_scores_.data();

    for (int h = 0; h < cfg_.n_heads; ++h) {
        int kh = h / kv_per;
        const float* qh = q_.data() + h * hd;
        float* oh = attn_out_.data() + h * hd;

        for (int t = 0; t <= pos; ++t) {
            const float* kt = kc + (size_t)t * KV + kh * hd;
            float s = 0.f;
            for (int d = 0; d < hd; ++d) s += qh[d] * kt[d];
            sc[t] = s * scale;
        }
        float mx = sc[0];
        for (int t = 1; t <= pos; ++t) if (sc[t] > mx) mx = sc[t];
        float sm = 0.f;
        for (int t = 0; t <= pos; ++t) { sc[t] = std::exp(sc[t]-mx); sm += sc[t]; }
        float inv = 1.f/sm;
        for (int t = 0; t <= pos; ++t) sc[t] *= inv;
        for (int t = 0; t <= pos; ++t) {
            const float* vt = vc + (size_t)t * KV + kh * hd;
            float wv = sc[t];
            for (int d = 0; d < hd; ++d) oh[d] += wv * vt[d];
        }
    }

    // Output proj
    if (L.wo) {
        matmul(pr_buf_.data(), attn_out_.data(), *L.wo, Q, H);
        for (int i = 0; i < H; ++i) x_[i] += pr_buf_[i];
    }
}

void Lfm2Backend::forward_conv(Layer& L, int l, int pos) {
    (void)l; (void)pos;
    int H = cfg_.hidden_size;
    int L_cache = cfg_.conv_l_cache;
    int n_hist = L_cache - 1;
    float* w = norm_w_.data();

    // attn_norm (em LFM2 o nome continua "attn_norm" pra ambos os tipos)
    if (L.attn_norm) {
        auto dq = get_dequant(L.attn_norm->type);
        dq(L.attn_norm->data, w, H);
        rmsnorm(xb_.data(), x_.data(), w, H);
    } else std::memcpy(xb_.data(), x_.data(), H * sizeof(float));

    // in_proj: H -> 3H (B, C, x)
    if (L.sc_in) matmul(sc_proj_.data(), xb_.data(), *L.sc_in, H, 3*H);

    float* B = sc_proj_.data();
    float* C = sc_proj_.data() + H;
    float* X = sc_proj_.data() + 2*H;

    // Bx = B * X
    for (int i = 0; i < H; ++i) sc_Bx_[i] = B[i] * X[i];

    // Carrega peso do conv (channel-major: w[c][k])
    if (L.sc_conv) {
        auto dq = get_dequant(L.sc_conv->type);
        size_t n_w = (size_t)H * L_cache;
        dq(L.sc_conv->data, sc_w_.data(), n_w);
    }

    // Conv causal
    int ci = L.conv_idx;
    float* state = conv_state_.data() + (size_t)ci * H * n_hist;

    for (int c = 0; c < H; ++c) {
        float acc = 0.f;
        for (int k = 0; k < n_hist; ++k)
            acc += sc_w_[c * L_cache + k] * state[(size_t)c * n_hist + k];
        acc += sc_w_[c * L_cache + n_hist] * sc_Bx_[c];
        sc_conv_[c] = acc;
    }

    // Atualiza estado (channel-major: por canal, shift e insere)
    for (int c = 0; c < H; ++c) {
        for (int k = 0; k < n_hist - 1; ++k)
            state[(size_t)c * n_hist + k] = state[(size_t)c * n_hist + k + 1];
        state[(size_t)c * n_hist + (n_hist - 1)] = sc_Bx_[c];
    }

    // gated = C * conv_out
    for (int i = 0; i < H; ++i) sc_gated_[i] = C[i] * sc_conv_[i];

    // out_proj
    if (L.sc_out) {
        matmul(pr_buf_.data(), sc_gated_.data(), *L.sc_out, H, H);
        for (int i = 0; i < H; ++i) x_[i] += pr_buf_[i];
    }
}

void Lfm2Backend::forward_no_logits(int32_t token, int pos) {
    int H = cfg_.hidden_size;
    if (token < 0 || token >= cfg_.vocab_size || pos < 0 || pos >= cfg_.max_seq_len) return;
    auto deq_emb = get_dequant(emb_->type);
    if (!deq_emb) return;
    size_t epr = ggml_row_bytes(emb_->type, H);
    deq_emb((const uint8_t*)emb_->data + (size_t)token * epr, x_.data(), H);
    forward_hidden(pos, false);
}

void Lfm2Backend::forward(int32_t tid, int pos) {
    int H = cfg_.hidden_size;

    if (tid < 0 || tid >= cfg_.vocab_size || pos < 0 || pos >= cfg_.max_seq_len) return;
    auto deq_emb = get_dequant(emb_->type);
    if (!deq_emb) return;
    size_t epr = ggml_row_bytes(emb_->type, H);
    deq_emb((const uint8_t*)emb_->data + (size_t)tid * epr, x_.data(), H);
    forward_hidden(pos);
}

void Lfm2Backend::forward_embd(const float* emb, int pos) {
    int H = cfg_.hidden_size;
    if (!emb || pos < 0 || pos >= cfg_.max_seq_len) return;
    std::memcpy(x_.data(), emb, (size_t)H * sizeof(float));
    forward_hidden(pos);
}

void Lfm2Backend::forward_hidden(int pos, bool want_logits) {
    int H = cfg_.hidden_size;
    int FF = cfg_.intermediate_size;

    float* w = norm_w_.data();

    for (int l = 0; l < cfg_.n_layers; ++l) {
        auto& L = layers_[l];

        if (L.is_conv) forward_conv(L, l, pos);
        else           forward_attn(L, l, pos);

        // FFN (igual em ambos os tipos)
        if (L.ffn_norm) {
            auto dq = get_dequant(L.ffn_norm->type);
            dq(L.ffn_norm->data, w, H);
            rmsnorm(xb_.data(), x_.data(), w, H);
        }
        if (L.w_gate && L.w_up && L.w_down) {
            // GPU (1.6.2): gate/up num único submit.
            {
                GpuMatmulItem it[2] = {{gate_.data(), L.w_gate, FF}, {up_.data(), L.w_up, FF}};
                bool feito = gpu_matmul_multi(xb_.data(), H, 1, it, 2);
                if (!feito) {
                    MatvecItem mv[2] = {{gate_.data(), L.w_gate, FF}, {up_.data(), L.w_up, FF}};
                    feito = matvec_fused_q8(mv, 2, xb_.data(), H);
                }
                if (!feito) {
                    matmul(gate_.data(), xb_.data(), *L.w_gate, H, FF);
                    matmul(up_.data(),   xb_.data(), *L.w_up,   H, FF);
                }
            }
            for (int i = 0; i < FF; ++i) {
                float g = gate_[i];
                ff_[i] = (g / (1.0f + std::exp(-g))) * up_[i];
            }
            matmul(down_.data(), ff_.data(), *L.w_down, FF, H);
            for (int i = 0; i < H; ++i) x_[i] += down_[i];
        }
    }

    // Norm final (token_embd_norm no LFM2)
    if (out_norm_) {
        auto dq = get_dequant(out_norm_->type);
        dq(out_norm_->data, w, H);
        rmsnorm(x_.data(), x_.data(), w, H);
    }

    // Sem logits (embeddings, 1.7.0): o hidden final ja esta
    // normalizado em x_; o LM head e o matmul mais caro e nao faz falta.
    if (!want_logits) return;
    const TensorInfo* lmh = out_w_ ? out_w_ : emb_;
    matmul(logits_.data(), x_.data(), *lmh, H, cfg_.vocab_size);
}

}
