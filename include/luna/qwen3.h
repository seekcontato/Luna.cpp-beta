#pragma once
#include "luna/backend.h"
#include "luna/kv_cache.h"
#include <vector>

namespace luna {

class Qwen3Backend : public IArchBackend {
public:
    bool load(GgufFile& g) override;
    void forward(int32_t token, int pos) override;
    void forward_embd(const float* emb, int pos) override { forward_core(nullptr, 1, pos, true, emb); }
    bool supports_forward_embd() const override { return true; }
    void forward_batch(const int32_t* tokens, int n, int start_pos, bool want_logits = true) override;
    void reset() override;

    const float* logits() const override { return logits_.data(); }
    int vocab_size() const override { return cfg_.vocab_size; }
    int max_seq_len() const override { return cfg_.max_seq_len; }
    const Tokenizer& tokenizer() const override { return tok_; }

    std::string chat_template() const override { return "chatml"; }
    std::string model_name() const override { return model_name_; }

    bool supports_thinking() const override { return think_open_ >= 0 && think_close_ >= 0; }
    int32_t think_open_id()  const override { return think_open_; }
    int32_t think_close_id() const override { return think_close_; }

    // Embeddings (1.7.0): hidden final na linha 0 de x_, sem LM head.
    int hidden_size() const override { return cfg_.hidden_size; }
    const float* hidden_state() const override { return x_.data(); }
    void forward_no_logits(int32_t token, int pos) override { forward_core(&token, 1, pos, false); }

private:
    struct Config {
        int n_layers=0, n_heads=0, n_kv_heads=0, head_dim=0;
        int hidden_size=0, intermediate_size=0, vocab_size=0;
        int max_seq_len = 2048;
        float rms_norm_eps = 1e-6f;
        float rope_theta = 1000000.0f;
    } cfg_;

    GgufFile*   g_ = nullptr;
    Tokenizer   tok_;
    std::string model_name_;
    int32_t     think_open_ = -1, think_close_ = -1;

    const TensorInfo* emb_ = nullptr;
    const TensorInfo* out_norm_ = nullptr;
    const TensorInfo* out_w_ = nullptr;

    struct Layer {
        const TensorInfo* attn_norm = nullptr;
        const TensorInfo* wq = nullptr;
        const TensorInfo* wk = nullptr;
        const TensorInfo* wv = nullptr;
        const TensorInfo* wo = nullptr;
        const TensorInfo* q_norm = nullptr;   // Qwen3-specific
        const TensorInfo* k_norm = nullptr;   // Qwen3-specific
        const TensorInfo* ffn_norm = nullptr;
        const TensorInfo* w_gate = nullptr;
        const TensorInfo* w_up   = nullptr;
        const TensorInfo* w_down = nullptr;
    };
    std::vector<Layer> layers_;

    // ---- KV cache: blocos de KV_CHUNK posições, sob demanda ----
    // Antes: um std::vector<float> de n_layers * max_seq_len * KV * 2 — ou
    // seja, 448 MB alocados e zerados no start, e outros 448 MB zerados a
    // cada reset() da janela. Num celular com 1 GB livre isso sozinho já
    // derrubava o modelo pro swap.
    // Agora: nada é alocado até existir posição para guardar, e o reset()
    // só mexe num contador.
    static constexpr int KV_CHUNK = KvCache::CHUNK;  // posições por bloco
    // Frente KV fase 1: o cache virou o componente compartilhado
    // (include/luna/kv_cache.h), mesmo layout/conversão de antes.
    KvCache kv_;

    void kv_ensure(int pos);
    void kv_store(int layer, int pos, int which, const float* src, int KV);
    void kv_load (int layer, int pos, int which, int off, float* dst, int len);

    // ---- Buffers (row-major: [batch][n]) ----
    // Dimensionados no load por batch_cap_ (prefill_batch_cap():
    // padrao 32, LUNA_BATCH ate 128) — o teto novo nao custa RAM
    // pra quem nao pede lote maior.
    static constexpr int MAX_BATCH = 128;
    int batch_cap_ = 32;
    std::vector<float> x_, xb_, q_, k_, v_, attn_out_;
    std::vector<float> gate_, up_, ff_, down_;
    std::vector<float> logits_;
    std::vector<float> norm_w_, pr_buf_, row_buf_;
    std::vector<float> qnw_buf_, knw_buf_;

    // Ativações quantizadas pra int8 (compartilhadas por Q/K/V e gate/up)
    std::vector<int8_t> qx_buf_;
    std::vector<float>  d_act_buf_;
    std::vector<int>    sum_qx_buf_;

    // Tabela de RoPE (cos/sin por posição) — evita refazer pow/sin/cos
    // 43 mil vezes por token.
    std::vector<float> rope_cos_, rope_sin_;
    void rope_ensure(int pos);

    void rmsnorm(float* o, const float* x, const float* w, int n);
    void matmul(float* o, const float* x, const TensorInfo& t,
                int n_in, int n_out);
    void matmul_batch(float* o, const float* x, const TensorInfo& t,
                      int n_in, int n_out, int B, bool prequantized);
    void quantize_act(const float* x, int B, int n_in);
    void rope_batch(float* q, float* k, int B, int start_pos);
    void attention(int layer, int start_pos, int B);
    void forward_core(const int32_t* toks, int B, int start_pos, bool want_logits = true, const float* emb = nullptr);
};

}
