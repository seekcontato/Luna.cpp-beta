#include "luna/lfm3.h"
#include "luna/quant.h"
#include "luna/pool.h"
#include "luna/sdot.h"
#include "luna/fastmm.h"
#include "luna/gpu.h"
#include "luna/simd.h"
#include <cmath>
#include <cstring>
#include <cstdio>
#include <algorithm>

namespace luna {

// -----------------------------------------------------------------------------
// ATENÇÃO — suposições que precisam ser confirmadas contra o GGUF real do
// LFM3-1.7B (não tenho o arquivo convertido em mãos, então alinhei os nomes
// de tensor e chaves de metadata pelo padrão do LFM2 + pela documentação
// pública da arquitetura; rode `luna inspect` no LFM3-1.7B-Q4_K_M.gguf que
// você já baixou e compare com os pontos marcados "// CONFERIR"):
//
//   1. Nome do tensor do gate head-wise: chutei "attn_head_gate.weight",
//      shape [n_heads]. Se não existir com esse nome, ver no dump quais
//      tensores sobram por camada de atenção além de wq/wk/wv/wo.
//   2. Separação SWA vs GLOBAL por camada: o GGUF pode trazer um array de
//      metadata (ex. "lfm3.attention.sliding_window" ou
//      "lfm3.attention.layer_types") marcando isso explicitamente — se
//      existir, é MUITO mais confiável que a heurística de alternância
//      que uso como fallback abaixo.
//   3. Nomes exatos das chaves lfm3.* (rope_theta da SWA vs global,
//      sliding_window, etc.) — ajustei por analogia com lfm2.*, mas o
//      conversor real (convert_hf_to_gguf.py do llama.cpp, arch "lfm3")
//      é a fonte da verdade.
// -----------------------------------------------------------------------------

bool Lfm3Backend::load(GgufFile& g) {
    g_ = &g;
    const std::string arch = g.arch();
    if (arch_family(arch) != "lfm3") {
        std::fprintf(stderr, "[lfm3] esperado familia 'lfm3' (ex: lfm3, lfm3.1, lfm3.2...), veio '%s'\n",
                     arch.c_str());
        return false;
    }

    // Prefixo das chaves de metadata usa a arch EXATA do arquivo, não a
    // família — cada sub-versão nomeia suas próprias chaves com seu
    // próprio arch string (ver nota equivalente no lfm2_backend.cpp).
    auto gi = [&](const char* k, int d) {
        return (int)g.get_int(arch + "." + k, d);
    };
    auto gf = [&](const char* k, float d) {
        return g.get_float(arch + "." + k, d);
    };

    emb_ = g.tensor("token_embd.weight");
    if (!emb_) { std::fprintf(stderr, "[lfm3] sem token_embd\n"); return false; }

    cfg_.n_layers          = gi("block_count", 24);
    cfg_.hidden_size       = (int)emb_->dims[0];
    cfg_.vocab_size        = (int)emb_->dims[1];
    cfg_.intermediate_size = gi("feed_forward_length", 7680);
    cfg_.rms_norm_eps      = gf("attention.layer_norm_rms_epsilon", 1e-5f);
    if (cfg_.rms_norm_eps < 1e-8f) cfg_.rms_norm_eps = 1e-5f;
    cfg_.max_seq_len       = 4096;  // ajuste conforme a RAM disponível; o
                                     // modelo suporta 256K, mas isso exige
                                     // um cache KV circular pra caber no
                                     // Helio G80 — ver nota no cabeçalho
                                     // do kv_cache_ mais abaixo
    cfg_.conv_l_cache      = gi("shortconv.l_cache", 7);

    cfg_.n_heads = gi("attention.head_count", 16);
    if (auto* qw = g.tensor("blk.0.attn_q.weight"))
        cfg_.head_dim = (int)(qw->dims[1] / cfg_.n_heads);
    else cfg_.head_dim = 128;

    cfg_.n_kv_heads = cfg_.n_heads;
    char buf[160];
    for (int l = 0; l < cfg_.n_layers; ++l) {
        std::snprintf(buf, sizeof(buf), "blk.%d.attn_k.weight", l);
        if (auto* kw = g.tensor(buf)) {
            int kv_dim = (int)kw->dims[1];
            cfg_.n_kv_heads = kv_dim / cfg_.head_dim;
            break;
        }
    }

    // SWA: janela de 256 tokens, RoPE completo com theta=10000
    cfg_.swa_window     = gi("attention.sliding_window", 256);
    cfg_.swa_rope_theta = gf("rope.freq_base_swa", 10000.0f); // CONFERIR chave

    // Global: contexto completo, RoPE "zero-tail" com theta=1000000.
    // global_rope_dims = metade de head_dim (só a metade de maior
    // frequência é rotacionada; a outra metade fica com ângulo zero,
    // mas continua usando head_dim inteiro como denominador da frequência
    // — ver rope_zero_tail() mais abaixo).
    cfg_.global_rope_theta = gf("rope.freq_base", 1000000.0f);
    cfg_.global_rope_dims  = gi("rope.dimension_count", cfg_.head_dim / 2);

    // -------------------------------------------------------------------
    // Detecta tipo de cada camada: CONV (tem shortconv.in_proj) ou
    // atenção (SWA/GLOBAL). Entre as de atenção, tenta ler um array de
    // metadata explícito; se não existir, cai na heurística de
    // alternância: a primeira camada de atenção é GLOBAL, depois alterna
    // GLOBAL/SWA/GLOBAL/SWA/... (bate com o padrão documentado:
    // [conv,conv] -> 5x[global,conv,SWA,conv] -> [global,conv] = 6 global
    // + 5 SWA, sempre começando e terminando em GLOBAL).
    // -------------------------------------------------------------------
    std::vector<int> explicit_swa_flags; // 1 = SWA, 0 = GLOBAL, por camada de atenção, se disponível
    {
        auto it = g.metadata().find(arch + ".attention.sliding_window_pattern");
        if (it != g.metadata().end())
            if (auto* arr = std::get_if<std::shared_ptr<GgufArray>>(&it->second))
                for (auto& v : (*arr)->items) {
                    if (auto* b = std::get_if<bool>(&v)) explicit_swa_flags.push_back(*b ? 1 : 0);
                    else if (auto* i32 = std::get_if<int32_t>(&v)) explicit_swa_flags.push_back(*i32);
                }
    }

    int n_conv = 0, n_attn_seen = 0;
    layers_.resize(cfg_.n_layers);
    for (int l = 0; l < cfg_.n_layers; ++l) {
        auto& L = layers_[l];
        auto get = [&](const char* suffix) -> const TensorInfo* {
            std::snprintf(buf, sizeof(buf), "blk.%d.%s", l, suffix);
            return g.tensor(buf);
        };
        L.attn_norm = get("attn_norm.weight");
        L.ffn_norm  = get("ffn_norm.weight");
        L.w_gate = get("ffn_gate.weight");
        L.w_up   = get("ffn_up.weight");
        L.w_down = get("ffn_down.weight");

        L.sc_in   = get("shortconv.in_proj.weight");
        L.sc_conv = get("shortconv.conv.weight");
        L.sc_out  = get("shortconv.out_proj.weight");

        if (L.sc_in) {
            L.type = LayerType::CONV;
            L.conv_idx = n_conv++;
            continue;
        }

        L.wq = get("attn_q.weight");
        L.wk = get("attn_k.weight");
        L.wv = get("attn_v.weight");
        L.wo = get("attn_output.weight");
        L.q_norm = get("attn_q_norm.weight");
        L.k_norm = get("attn_k_norm.weight");
        L.head_gate = get("attn_head_gate.weight"); // CONFERIR nome

        bool is_swa;
        if (n_attn_seen < (int)explicit_swa_flags.size()) {
            is_swa = explicit_swa_flags[n_attn_seen] != 0;
        } else {
            // fallback: alterna começando em GLOBAL (índice par = global)
            is_swa = (n_attn_seen % 2) == 1;
        }
        L.type = is_swa ? LayerType::SWA : LayerType::GLOBAL;
        n_attn_seen++;
    }
    n_conv_ = n_conv;

    // Reindexação das camadas de atenção para o KV cache (economiza
    // memória: só precisamos de espaço pras camadas que de fato têm K/V,
    // em vez de alocar para as 24 camadas como o LFM2 faz por simplicidade)
    int n_attn = 0;
    for (auto& L : layers_)
        if (L.type != LayerType::CONV) L.conv_idx = -1; // não usa conv_idx
    {
        int idx = 0;
        for (auto& L : layers_)
            if (L.type != LayerType::CONV) idx++;
        n_attn = idx;
    }

    out_norm_ = g.tensor("output_norm.weight");
    if (!out_norm_) out_norm_ = g.tensor("token_embd_norm.weight");
    out_w_ = g.tensor("output.weight");

    model_name_ = g.get_str("general.name", "LFM3");

    std::fprintf(stderr,
        "[lfm3] %s: %d camadas (%d conv, %d swa+global), %d dim, %d/%d heads, hd=%d, "
        "swa_win=%d, global_rope_dims=%d, FF=%d, vocab=%d\n",
        model_name_.c_str(),
        cfg_.n_layers, n_conv_, n_attn,
        cfg_.hidden_size, cfg_.n_heads, cfg_.n_kv_heads, cfg_.head_dim,
        cfg_.swa_window, cfg_.global_rope_dims, cfg_.intermediate_size, cfg_.vocab_size);

    // Tokenizer (igual ao LFM2)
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
    int Lc = cfg_.conv_l_cache;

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
    head_gate_buf_.resize(cfg_.n_heads);

    sc_proj_.resize(3 * H);
    sc_Bx_.resize(H);
    sc_conv_.resize(H);
    sc_gated_.resize(H);
    sc_w_.resize((size_t)H * Lc);

    conv_state_.assign((size_t)n_conv_ * H * (Lc - 1), 0.f);

    // KV cache dimensionado só pelas camadas de atenção (n_attn), não
    // pelas 24 camadas totais — em hardware com 4GB de RAM isso é a
    // diferença entre caber ou não.
    kv_cache_.assign((size_t)n_attn * cfg_.max_seq_len * KV * 2, 0.f);

    // Reatribui conv_idx para as camadas de atenção usarem como índice no
    // kv_cache_ (reaproveitando o mesmo campo, já que é mutuamente
    // exclusivo com seu uso nas camadas CONV)
    {
        int idx = 0;
        for (auto& L : layers_)
            if (L.type != LayerType::CONV) L.conv_idx = idx++;
    }

    int max_n = std::max(H, std::max(Q, FF));
    qx_buf_.resize(max_n);
    d_act_buf_.resize(max_n / 32);
    sum_qx_buf_.resize(max_n / 32);

    std::fprintf(stderr, "[lfm3] kv cache: %.1f MB, conv state: %.2f MB\n",
        kv_cache_.size() * sizeof(float) / (1024.0 * 1024.0),
        conv_state_.size() * sizeof(float) / (1024.0 * 1024.0));
    return true;
}

void Lfm3Backend::reset() {
    std::fill(kv_cache_.begin(), kv_cache_.end(), 0.f);
    std::fill(conv_state_.begin(), conv_state_.end(), 0.f);
}

void Lfm3Backend::rmsnorm(float* o, const float* x, const float* w, int n) {
    rmsnorm_simd(o, x, w, n, cfg_.rms_norm_eps);
}

void Lfm3Backend::matmul(float* o, const float* x, const TensorInfo& t,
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

// RoPE completo (camadas SWA): rotaciona TODOS os pares (i, i+half) do
// head, freq_i = theta^(-2i/head_dim), i em [0, half).
void Lfm3Backend::rope_full(float* q, float* k, int pos, float theta) {
    int hd = cfg_.head_dim;
    int half = hd / 2;

    for (int h = 0; h < cfg_.n_heads; ++h) {
        float* qh = q + h * hd;
        for (int i = 0; i < half; ++i) {
            float freq = 1.0f / std::pow(theta, (float)(2 * i) / hd);
            float a = pos * freq;
            float c = std::cos(a), s = std::sin(a);
            float q0 = qh[i], q1 = qh[i + half];
            qh[i]        = q0 * c - q1 * s;
            qh[i + half] = q0 * s + q1 * c;
        }
    }
    for (int h = 0; h < cfg_.n_kv_heads; ++h) {
        float* kh = k + h * hd;
        for (int i = 0; i < half; ++i) {
            float freq = 1.0f / std::pow(theta, (float)(2 * i) / hd);
            float a = pos * freq;
            float c = std::cos(a), s = std::sin(a);
            float k0 = kh[i], k1 = kh[i + half];
            kh[i]        = k0 * c - k1 * s;
            kh[i + half] = k0 * s + k1 * c;
        }
    }
}

// RoPE "zero-tail" (camadas globais): só a metade de maior frequência de
// cada head é rotacionada; a outra metade (menor frequência) fica com
// ângulo zero — ou seja, simplesmente não tocamos nela. A frequência
// continua calculada com denominador = head_dim INTEIRO (não re-baseada
// no subconjunto rotacionado), diferente do RoPE parcial "clássico" do
// LFM2 (que re-base a frequência em cima de rope_dim).
//
//   half    = head_dim / 2       (nº total de pares de frequência)
//   quarter = global_rope_dims/2 (nº de pares efetivamente rotacionados —
//                                  só os de MAIOR frequência, i.e. i menor)
void Lfm3Backend::rope_zero_tail(float* q, float* k, int pos, float theta) {
    int hd = cfg_.head_dim;
    int half = hd / 2;
    int quarter = cfg_.global_rope_dims / 2;
    if (quarter > half) quarter = half;

    for (int h = 0; h < cfg_.n_heads; ++h) {
        float* qh = q + h * hd;
        for (int i = 0; i < quarter; ++i) {
            float freq = 1.0f / std::pow(theta, (float)(2 * i) / hd); // denom = hd inteiro
            float a = pos * freq;
            float c = std::cos(a), s = std::sin(a);
            float q0 = qh[i], q1 = qh[i + half];
            qh[i]        = q0 * c - q1 * s;
            qh[i + half] = q0 * s + q1 * c;
        }
        // i em [quarter, half) permanece intocado — ângulo zero, é
        // exatamente isso que "zero-tail" quer dizer.
    }
    for (int h = 0; h < cfg_.n_kv_heads; ++h) {
        float* kh = k + h * hd;
        for (int i = 0; i < quarter; ++i) {
            float freq = 1.0f / std::pow(theta, (float)(2 * i) / hd);
            float a = pos * freq;
            float c = std::cos(a), s = std::sin(a);
            float k0 = kh[i], k1 = kh[i + half];
            kh[i]        = k0 * c - k1 * s;
            kh[i + half] = k0 * s + k1 * c;
        }
    }
}

void Lfm3Backend::forward_attn(Layer& L, int l, int pos, bool is_swa) {
    (void)l;
    int H = cfg_.hidden_size;
    int Q = cfg_.n_heads * cfg_.head_dim;
    int KV = cfg_.n_kv_heads * cfg_.head_dim;
    int hd = cfg_.head_dim;
    float* w = norm_w_.data();

    if (L.attn_norm) {
        auto dq = get_dequant(L.attn_norm->type);
        dq(L.attn_norm->data, w, H);
        rmsnorm(xb_.data(), x_.data(), w, H);
    } else std::memcpy(xb_.data(), x_.data(), H * sizeof(float));

    // GPU (1.6.2): Q/K/V num único submit; o GEMV segue na CPU por padrão.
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

    if (is_swa) rope_full(q_.data(), k_.data(), pos, cfg_.swa_rope_theta);
    else        rope_zero_tail(q_.data(), k_.data(), pos, cfg_.global_rope_theta);

    // kv cache indexado pelo índice de camada de atenção (L.conv_idx
    // reaproveitado — ver comentário em load())
    float* kc = kv_cache_.data() + (size_t)L.conv_idx * cfg_.max_seq_len * KV * 2;
    float* vc = kc + (size_t)cfg_.max_seq_len * KV;
    std::memcpy(kc + (size_t)pos * KV, k_.data(), KV * sizeof(float));
    std::memcpy(vc + (size_t)pos * KV, v_.data(), KV * sizeof(float));

    int kv_per = cfg_.n_heads / cfg_.n_kv_heads;
    std::fill(attn_out_.begin(), attn_out_.end(), 0.f);
    float scale = 1.0f / std::sqrt((float)hd);
    float* sc = attn_scores_.data();

    // Janela: SWA só enxerga os últimos swa_window tokens; GLOBAL enxerga
    // tudo desde o início (causal padrão).
    int t_start = is_swa ? std::max(0, pos - cfg_.swa_window + 1) : 0;

    for (int h = 0; h < cfg_.n_heads; ++h) {
        int kh = h / kv_per;
        const float* qh = q_.data() + h * hd;
        float* oh = attn_out_.data() + h * hd;

        for (int t = t_start; t <= pos; ++t) {
            const float* kt = kc + (size_t)t * KV + kh * hd;
            float s = 0.f;
            for (int d = 0; d < hd; ++d) s += qh[d] * kt[d];
            sc[t] = s * scale;
        }
        float mx = sc[t_start];
        for (int t = t_start + 1; t <= pos; ++t) if (sc[t] > mx) mx = sc[t];
        float sm = 0.f;
        for (int t = t_start; t <= pos; ++t) { sc[t] = std::exp(sc[t]-mx); sm += sc[t]; }
        float inv = 1.f/sm;
        for (int t = t_start; t <= pos; ++t) sc[t] *= inv;
        for (int t = t_start; t <= pos; ++t) {
            const float* vt = vc + (size_t)t * KV + kh * hd;
            float wv = sc[t];
            for (int d = 0; d < hd; ++d) oh[d] += wv * vt[d];
        }
    }

    // Gate head-wise: sigmoid(head_gate[h]) escala a saída daquele head
    // inteiro antes da projeção de saída.
    if (L.head_gate) {
        auto dq = get_dequant(L.head_gate->type);
        dq(L.head_gate->data, head_gate_buf_.data(), cfg_.n_heads);
        for (int h = 0; h < cfg_.n_heads; ++h) {
            float gate = 1.0f / (1.0f + std::exp(-head_gate_buf_[h]));
            float* oh = attn_out_.data() + h * hd;
            for (int d = 0; d < hd; ++d) oh[d] *= gate;
        }
    }

    if (L.wo) {
        matmul(pr_buf_.data(), attn_out_.data(), *L.wo, Q, H);
        for (int i = 0; i < H; ++i) x_[i] += pr_buf_[i];
    }
}

// Convolução curta com gate — mesma lógica do LFM2, só com conv_l_cache=7
// em vez de 3 (lido de metadata, já é genérico via cfg_.conv_l_cache).
void Lfm3Backend::forward_conv(Layer& L, int l, int pos) {
    (void)L; (void)l; (void)pos;
    int H = cfg_.hidden_size;
    int Lc = cfg_.conv_l_cache;
    int n_hist = Lc - 1;
    float* w = norm_w_.data();

    if (L.attn_norm) {
        auto dq = get_dequant(L.attn_norm->type);
        dq(L.attn_norm->data, w, H);
        rmsnorm(xb_.data(), x_.data(), w, H);
    } else std::memcpy(xb_.data(), x_.data(), H * sizeof(float));

    if (L.sc_in) matmul(sc_proj_.data(), xb_.data(), *L.sc_in, H, 3*H);

    float* B = sc_proj_.data();
    float* C = sc_proj_.data() + H;
    float* X = sc_proj_.data() + 2*H;

    for (int i = 0; i < H; ++i) sc_Bx_[i] = B[i] * X[i];

    if (L.sc_conv) {
        auto dq = get_dequant(L.sc_conv->type);
        size_t n_w = (size_t)H * Lc;
        dq(L.sc_conv->data, sc_w_.data(), n_w);
    }

    int ci = L.conv_idx;
    float* state = conv_state_.data() + (size_t)ci * H * n_hist;

    for (int c = 0; c < H; ++c) {
        float acc = 0.f;
        for (int k = 0; k < n_hist; ++k)
            acc += sc_w_[c * Lc + k] * state[(size_t)c * n_hist + k];
        acc += sc_w_[c * Lc + n_hist] * sc_Bx_[c];
        sc_conv_[c] = acc;
    }

    for (int c = 0; c < H; ++c) {
        for (int k = 0; k < n_hist - 1; ++k)
            state[(size_t)c * n_hist + k] = state[(size_t)c * n_hist + k + 1];
        state[(size_t)c * n_hist + (n_hist - 1)] = sc_Bx_[c];
    }

    for (int i = 0; i < H; ++i) sc_gated_[i] = C[i] * sc_conv_[i];

    if (L.sc_out) {
        matmul(pr_buf_.data(), sc_gated_.data(), *L.sc_out, H, H);
        for (int i = 0; i < H; ++i) x_[i] += pr_buf_[i];
    }
}

void Lfm3Backend::forward_no_logits(int32_t token, int pos) {
    int H = cfg_.hidden_size;
    if (token < 0 || token >= cfg_.vocab_size || pos < 0 || pos >= cfg_.max_seq_len) return;
    auto deq_emb = get_dequant(emb_->type);
    if (!deq_emb) return;
    size_t epr = ggml_row_bytes(emb_->type, H);
    deq_emb((const uint8_t*)emb_->data + (size_t)token * epr, x_.data(), H);
    forward_hidden(pos, false);
}

void Lfm3Backend::forward(int32_t tid, int pos) {
    int H = cfg_.hidden_size;

    if (tid < 0 || tid >= cfg_.vocab_size || pos < 0 || pos >= cfg_.max_seq_len) return;
    auto deq_emb = get_dequant(emb_->type);
    if (!deq_emb) return;
    size_t epr = ggml_row_bytes(emb_->type, H);
    deq_emb((const uint8_t*)emb_->data + (size_t)tid * epr, x_.data(), H);
    forward_hidden(pos);
}

void Lfm3Backend::forward_embd(const float* emb, int pos) {
    int H = cfg_.hidden_size;
    if (!emb || pos < 0 || pos >= cfg_.max_seq_len) return;
    std::memcpy(x_.data(), emb, (size_t)H * sizeof(float));
    forward_hidden(pos);
}

void Lfm3Backend::forward_hidden(int pos, bool want_logits) {
    int H = cfg_.hidden_size;
    int FF = cfg_.intermediate_size;

    float* w = norm_w_.data();

    for (int l = 0; l < cfg_.n_layers; ++l) {
        auto& L = layers_[l];

        if (L.type == LayerType::CONV) {
            forward_conv(L, l, pos);
        } else {
            forward_attn(L, l, pos, L.type == LayerType::SWA);
        }

        // FFN SwiGLU — igual nos 3 tipos de camada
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
