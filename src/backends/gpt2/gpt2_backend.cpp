#include "luna/gpt2.h"
#include "luna/quant.h"
#include "luna/pool.h"
#include "luna/sdot.h"
#include "luna/fastmm.h"
#include "luna/gpu.h"
#include "luna/simd.h"
#include <cmath>
#include <cstring>
#include <cstdio>

namespace luna {

static inline float gelu_scalar(float x) {
    const float k = 0.7978845608f;   // sqrt(2/pi)
    float inner = k * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + std::tanh(inner));
}

bool Gpt2Backend::load(GgufFile& g) {
    g_ = &g;
    const std::string arch = g.arch();
    if (arch_family(arch) != "gpt2") {
        std::fprintf(stderr, "[gpt2] familia esperada 'gpt2', veio '%s'\n", arch.c_str());
        return false;
    }

    auto gi = [&](const char* k, int d) { return (int)g.get_int(arch+"."+k, d); };
    auto gf = [&](const char* k, float d) { return g.get_float(arch+"."+k, d); };

    wte_ = g.tensor("token_embd.weight");
    wpe_ = g.tensor("position_embd.weight");
    if (!wte_) { std::fprintf(stderr, "[gpt2] sem token_embd.weight\n"); return false; }
    if (!get_dequant(wte_->type)) {
        std::fprintf(stderr, "[gpt2] token_embd em formato sem suporte (%s)", ggml_type_name(wte_->type));
        const char* motivo = ggml_type_unsupported_reason(wte_->type);
        if (motivo) std::fprintf(stderr, ": %s", motivo);
        std::fprintf(stderr, "\n");
        return false;
    }

    cfg_.n_layers          = gi("block_count", 12);
    cfg_.n_heads           = gi("attention.head_count", 12);
    cfg_.hidden_size       = (int)wte_->dims[0];
    cfg_.vocab_size        = (int)wte_->dims[1];
    cfg_.intermediate_size = gi("feed_forward_length", 3072);
    cfg_.layer_norm_eps    = gf("attention.layer_norm_epsilon", 1e-5f);
    if (cfg_.layer_norm_eps < 1e-8f) cfg_.layer_norm_eps = 1e-5f;
    // Contexto: posição vem do position embedding; sem ele, usa o
    // declarado no metadata (gpt2.context_length) ou 1024.
    cfg_.max_seq_len       = (wpe_ ? (int)wpe_->dims[0] : gi("context_length", 1024));

    // ---- Validação de configuração (antes não existia: heads=0 dividia
    // por zero em head_dim, hidden<=0 alocava buffers vazios e o modelo
    // "rodava" gerando lixo) ----
    if (cfg_.n_layers < 1 || cfg_.n_layers > 128) { std::fprintf(stderr, "[gpt2] block_count invalido: %d\n", cfg_.n_layers); return false; }
    if (cfg_.n_heads < 1 || cfg_.n_heads > 128) { std::fprintf(stderr, "[gpt2] attention.head_count invalido: %d\n", cfg_.n_heads); return false; }
    if (cfg_.hidden_size < 1 || cfg_.hidden_size > 16384) { std::fprintf(stderr, "[gpt2] embedding_length invalido: %d\n", cfg_.hidden_size); return false; }
    if (cfg_.hidden_size % cfg_.n_heads != 0) { std::fprintf(stderr, "[gpt2] embedding_length %d nao e multiplo de %d heads\n", cfg_.hidden_size, cfg_.n_heads); return false; }
    if (cfg_.vocab_size < 2 || cfg_.vocab_size > 1000000) { std::fprintf(stderr, "[gpt2] vocab invalido: %d\n", cfg_.vocab_size); return false; }
    if (cfg_.intermediate_size < 1 || cfg_.intermediate_size > 65536) { std::fprintf(stderr, "[gpt2] feed_forward_length invalido: %d\n", cfg_.intermediate_size); return false; }
    if (cfg_.max_seq_len < 1 || cfg_.max_seq_len > 32768) { std::fprintf(stderr, "[gpt2] contexto invalido: %d (limite 32768)\n", cfg_.max_seq_len); return false; }
    if (wpe_ && (wpe_->dims[1] != (uint64_t)cfg_.hidden_size)) { std::fprintf(stderr, "[gpt2] position_embd com hidden %llu, esperado %d\n", (unsigned long long)wpe_->dims[1], cfg_.hidden_size); return false; }
    cfg_.head_dim          = cfg_.hidden_size / cfg_.n_heads;

    model_name_ = g.get_str("general.name", "GPT-2");

    std::fprintf(stderr,
        "[gpt2] %s: %d camadas, %d dim, %d heads, hd=%d, FF=%d, vocab=%d, ctx=%d\n",
        model_name_.c_str(), cfg_.n_layers, cfg_.hidden_size, cfg_.n_heads,
        cfg_.head_dim, cfg_.intermediate_size, cfg_.vocab_size, cfg_.max_seq_len);

    // Carrega camadas — tensores essenciais são obrigatórios. Antes,
    // camada sem qkv/ffn passava batido e o forward somava zeros,
    // gerando texto aleatório sem nenhum erro.
    layers_.resize(cfg_.n_layers);
    char buf[128];
    std::string faltando;
    for (int l = 0; l < cfg_.n_layers; ++l) {
        auto& L = layers_[l];
        auto get = [&](const char* suffix) -> const TensorInfo* {
            std::snprintf(buf, sizeof(buf), "blk.%d.%s", l, suffix);
            return g.tensor(buf);
        };
        L.ln1_w = get("attn_norm.weight");       L.ln1_b = get("attn_norm.bias");
        L.qkv_w = get("attn_qkv.weight");        L.qkv_b = get("attn_qkv.bias");
        L.attn_proj_w = get("attn_output.weight"); L.attn_proj_b = get("attn_output.bias");
        L.ln2_w = get("ffn_norm.weight");        L.ln2_b = get("ffn_norm.bias");
        L.ffn_up_w = get("ffn_up.weight");       L.ffn_up_b = get("ffn_up.bias");
        L.ffn_down_w = get("ffn_down.weight");   L.ffn_down_b = get("ffn_down.bias");
        const char* req[] = {"attn_norm.weight", "attn_qkv.weight", "attn_output.weight",
                             "ffn_norm.weight", "ffn_up.weight", "ffn_down.weight"};
        const TensorInfo* got[] = {L.ln1_w, L.qkv_w, L.attn_proj_w, L.ln2_w, L.ffn_up_w, L.ffn_down_w};
        for (int i = 0; i < 6; ++i)
            if (!got[i]) { if (!faltando.empty()) faltando += ", "; faltando += "blk." + std::to_string(l) + "." + req[i]; }
    }
    if (!faltando.empty()) {
        std::fprintf(stderr, "[gpt2] tensores obrigatorios ausentes: %s\n", faltando.c_str());
        std::fprintf(stderr, "[gpt2] dica: exporte o MiniGPT com attn_qkv fundido (Q+K+V) e ffn_up/ffn_down, como o convert_hf_to_gguf.py faz para GPT-2\n");
        return false;
    }

    out_norm_w_ = g.tensor("output_norm.weight");
    out_norm_b_ = g.tensor("output_norm.bias");
    lm_head_ = g.tensor("output.weight");   // pode ser tied (usa wte)

    // Tokenizer (BPE estilo GPT-2, idêntico ao Qwen)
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

    int32_t bos = (int32_t)g.get_int("tokenizer.ggml.bos_token_id", 50256);
    int32_t eos = (int32_t)g.get_int("tokenizer.ggml.eos_token_id", 50256);
    if (!tok_.load(tokens, merges, bos, eos)) { std::fprintf(stderr, "[gpt2] tokenizer vazio (sem tokens no GGUF)\n"); return false; }
    if ((int)tokens.size() != cfg_.vocab_size)
        std::fprintf(stderr, "[gpt2] aviso: vocab do tokenizer (%zu) difere do vocab dos pesos (%d) — o menor dos dois vale na pratica\n",
                     tokens.size(), cfg_.vocab_size);
    if (tok_.char_mode())
        std::fprintf(stderr, "[gpt2] tokenizer por caractere (sem merges) — modelo pequeno/customizado, ex: MiniGPT em portugues\n");

    int H = cfg_.hidden_size;
    int QKV = 3 * H;
    int FF = cfg_.intermediate_size;

    x_.resize(H); xb_.resize(H); qkv_.resize(QKV); attn_out_.resize(H);
    ffn_mid_.resize(FF); ffn_out_.resize(H);
    logits_.resize(cfg_.vocab_size);
    norm_out_.resize(H); pr_buf_.resize(H);
    attn_scores_.resize((size_t)cfg_.n_heads * cfg_.max_seq_len);
    row_buf_.resize(std::max(H, std::max(QKV, FF)));
    pos_emb_.resize(H);
    ln1_w_.resize(H); ln1_b_.resize(H); ln2_w_.resize(H); ln2_b_.resize(H);
    on_w_.resize(H); on_b_.resize(H);

    // KV cache com checagem de overflow: metadata mentiroso (ctx 1e9)
    // antes alocava até bad_alloc derrubar o programa sem mensagem.
    size_t kv_elems = (size_t)cfg_.n_layers * (size_t)cfg_.max_seq_len * (size_t)H * 2;
    if (kv_elems > (size_t)512 * 1024 * 1024) { std::fprintf(stderr, "[gpt2] KV cache pediria %.0f MB — recusei (config suspeita)\n", kv_elems * sizeof(float) / (1024.0*1024.0)); return false; }
    kv_cache_.assign(kv_elems, 0.f);

    int max_n = std::max(H, std::max(QKV, FF));
    qx_buf_.resize(max_n);
    d_act_buf_.resize(max_n / 32);
    sum_qx_buf_.resize(max_n / 32);

    std::fprintf(stderr, "[gpt2] kv cache: %.1f MB, threads: %d, sdot: %s\n",
        kv_cache_.size() * sizeof(float) / (1024.0 * 1024.0),
        global_pool().size(), has_dotprod() ? "SIM" : "NAO");
    return true;
}

void Gpt2Backend::reset() {
    // Não precisa zerar o KV cache: a atenção é causal e só lê posições
    // t <= pos, sempre já reescritas nesta sessão. (Antes, cada reset
    // varria o cache inteiro — no MiniGPT é pouco, num GPT-2 grande é
    // dezenas de MB por /clear.)
}

void Gpt2Backend::layernorm(float* o, const float* x,
                             const float* w, const float* b, int n) {
    layernorm_simd(o, x, w, b, n, cfg_.layer_norm_eps);
}

void Gpt2Backend::add_bias(float* o, const TensorInfo* bias, int n) {
    if (!bias) return;
    if (bias->type == GgmlType::F32) {
        const float* b = (const float*)bias->data;
        for (int i = 0; i < n; ++i) o[i] += b[i];
    } else if (bias->type == GgmlType::F16) {
        const uint16_t* b = (const uint16_t*)bias->data;
        for (int i = 0; i < n; ++i) o[i] += fp16_to_fp32(b[i]);
    }
}

void Gpt2Backend::gelu(float* out, const float* x, int n) {
    for (int i = 0; i < n; ++i) out[i] = gelu_scalar(x[i]);
}

void Gpt2Backend::matmul(float* o, const float* x, const TensorInfo& t,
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

void Gpt2Backend::forward(int32_t tid, int pos) {
    forward_impl(tid, pos, true);
}

void Gpt2Backend::forward_batch(const int32_t* tokens, int n, int start_pos, bool want_logits) {
    if (!tokens || n <= 0) return;
    // Só o último token do lote precisa de logits: a cabeça de projeção
    // (vocab x hidden) é o matmul mais caro do forward. Nos tokens
    // intermediários ela era calculada à toa.
    for (int i = 0; i < n; ++i)
        forward_impl(tokens[i], start_pos + i, want_logits && i + 1 == n);
}

void Gpt2Backend::forward_impl(int32_t tid, int pos, bool want_logits) {
    // Guarda de posição/token: sem ela, pos >= ctx ou tid >= vocab
    // escrevia fora do KV cache / lia fora do embedding (estouro de heap).
    if (tid < 0 || tid >= cfg_.vocab_size || pos < 0 || pos >= cfg_.max_seq_len) {
        if (!guard_warned_) {
            guard_warned_ = true;
            std::fprintf(stderr, "[gpt2] aviso: forward fora do limite ignorado (token=%d pos=%d, vocab=%d ctx=%d) — o motor deveria ter cortado o prompt antes\n",
                         tid, pos, cfg_.vocab_size, cfg_.max_seq_len);
        }
        return;
    }
    int H = cfg_.hidden_size;
    int hd = cfg_.head_dim;
    int QKV = 3 * H;
    int FF = cfg_.intermediate_size;

    // 1) Embedding: wte[token] + wpe[pos]
    auto deq_wte = get_dequant(wte_->type);
    if (!deq_wte) return;
    size_t epr = ggml_row_bytes(wte_->type, H);
    deq_wte((const uint8_t*)wte_->data + (size_t)tid * epr, x_.data(), H);

    if (wpe_) {
        auto deq_wpe = get_dequant(wpe_->type);
        if (!deq_wpe) return;
        size_t ppr = ggml_row_bytes(wpe_->type, H);
        deq_wpe((const uint8_t*)wpe_->data + (size_t)pos * ppr, pos_emb_.data(), H);
        for (int i = 0; i < H; ++i) x_[i] += pos_emb_[i];
    }

    for (int l = 0; l < cfg_.n_layers; ++l) {
        auto& L = layers_[l];

        // 2) LayerNorm 1
        std::fill(ln1_w_.begin(), ln1_w_.end(), 0.f);
        std::fill(ln1_b_.begin(), ln1_b_.end(), 0.f);
        if (L.ln1_w) {
            auto dq = get_dequant(L.ln1_w->type);
            if (dq) dq(L.ln1_w->data, ln1_w_.data(), H);
        }
        if (L.ln1_b) {
            auto dq = get_dequant(L.ln1_b->type);
            if (dq) dq(L.ln1_b->data, ln1_b_.data(), H);
        }
        layernorm(xb_.data(), x_.data(), ln1_w_.data(), ln1_b_.data(), H);

        // 3) QKV fundido
        if (L.qkv_w) matmul(qkv_.data(), xb_.data(), *L.qkv_w, H, QKV);
        add_bias(qkv_.data(), L.qkv_b, QKV);

        // Separa Q, K, V
        float* q = qkv_.data();
        float* k = qkv_.data() + H;
        float* v = qkv_.data() + 2 * H;

        // 4) KV cache
        float* kc = kv_cache_.data() + (size_t)l * cfg_.max_seq_len * H * 2;
        float* vc = kc + (size_t)cfg_.max_seq_len * H;
        std::memcpy(kc + (size_t)pos * H, k, H * sizeof(float));
        std::memcpy(vc + (size_t)pos * H, v, H * sizeof(float));

        // 5) Atenção MHA (n_kv_heads = n_heads)
        std::fill(attn_out_.begin(), attn_out_.end(), 0.f);
        float scale = 1.0f / std::sqrt((float)hd);

        auto attn_head = [&](int h) {
            const float* qh = q + h * hd;
            float* oh = attn_out_.data() + h * hd;
            float* sch = attn_scores_.data() + (size_t)h * cfg_.max_seq_len;

            for (int t = 0; t <= pos; ++t) {
                const float* kt = kc + (size_t)t * H + h * hd;
                sch[t] = dot_f32_simd(qh, kt, hd) * scale;
            }
            float mx = sch[0];
            for (int t = 1; t <= pos; ++t) if (sch[t] > mx) mx = sch[t];
            float sm = 0.f;
            for (int t = 0; t <= pos; ++t) { sch[t] = std::exp(sch[t]-mx); sm += sch[t]; }
            float inv = 1.f/sm;
            for (int t = 0; t <= pos; ++t) sch[t] *= inv;
            for (int t = 0; t <= pos; ++t) {
                const float* vt = vc + (size_t)t * H + h * hd;
                axpy_simd(oh, vt, sch[t], hd);
            }
        };

        if (cfg_.n_heads >= 4)
            global_pool().parallel_for(cfg_.n_heads, attn_head);
        else
            for (int h = 0; h < cfg_.n_heads; ++h) attn_head(h);

        // 6) Projeção de saída + residual
        if (L.attn_proj_w) {
            matmul(pr_buf_.data(), attn_out_.data(), *L.attn_proj_w, H, H);
            add_bias(pr_buf_.data(), L.attn_proj_b, H);
            for (int i = 0; i < H; ++i) x_[i] += pr_buf_[i];
        }

        // 7) LayerNorm 2
        std::fill(ln2_w_.begin(), ln2_w_.end(), 0.f);
        std::fill(ln2_b_.begin(), ln2_b_.end(), 0.f);
        if (L.ln2_w) {
            auto dq = get_dequant(L.ln2_w->type);
            if (dq) dq(L.ln2_w->data, ln2_w_.data(), H);
        }
        if (L.ln2_b) {
            auto dq = get_dequant(L.ln2_b->type);
            if (dq) dq(L.ln2_b->data, ln2_b_.data(), H);
        }
        layernorm(xb_.data(), x_.data(), ln2_w_.data(), ln2_b_.data(), H);

        // 8) FFN: GeLU simples (não SwiGLU)
        if (L.ffn_up_w && L.ffn_down_w) {
            matmul(ffn_mid_.data(), xb_.data(), *L.ffn_up_w, H, FF);
            add_bias(ffn_mid_.data(), L.ffn_up_b, FF);
            gelu(ffn_mid_.data(), ffn_mid_.data(), FF);

            matmul(ffn_out_.data(), ffn_mid_.data(), *L.ffn_down_w, FF, H);
            add_bias(ffn_out_.data(), L.ffn_down_b, H);
            for (int i = 0; i < H; ++i) x_[i] += ffn_out_[i];
        }
    }

    // 9) Final LayerNorm
    std::fill(on_w_.begin(), on_w_.end(), 0.f);
    std::fill(on_b_.begin(), on_b_.end(), 0.f);
    if (out_norm_w_) {
        auto dq = get_dequant(out_norm_w_->type);
        if (dq) dq(out_norm_w_->data, on_w_.data(), H);
    }
    if (out_norm_b_) {
        auto dq = get_dequant(out_norm_b_->type);
        if (dq) dq(out_norm_b_->data, on_b_.data(), H);
    }
    layernorm(x_.data(), x_.data(), on_w_.data(), on_b_.data(), H);

    // 10) LM head (tied: usa wte se output.weight não existir) — só
    // quando os logits são necessários (último token do lote).
    if (!want_logits) return;
    const TensorInfo* lmh = lm_head_ ? lm_head_ : wte_;
    matmul(logits_.data(), x_.data(), *lmh, H, cfg_.vocab_size);
}

}
