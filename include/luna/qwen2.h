#pragma once
#include "luna/backend.h"
#include <vector>

namespace luna {

class Qwen2Backend : public IArchBackend {
public:
    bool load(GgufFile& g) override;
    void forward(int32_t token, int pos) override;
    // Prefill: so o ULTIMO token do lote calcula o LM head (151936 linhas).
    void forward_batch(const int32_t* tokens, int n, int start_pos) override;
    void reset() override;

    // Embeddings (1.7.0): hidden final em x_, sem LM head.
    int hidden_size() const override { return cfg_.hidden_size; }
    const float* hidden_state() const override { return x_.data(); }
    void forward_no_logits(int32_t token, int pos) override { forward_impl(token, pos, false); }

    const float* logits() const override { return logits_.data(); }
    int vocab_size() const override { return cfg_.vocab_size; }
    int max_seq_len() const override { return cfg_.max_seq_len; }
    const Tokenizer& tokenizer() const override { return tok_; }

    std::string chat_template() const override { return "chatml"; }
    std::string model_name() const override { return model_name_; }

private:
    struct Config {
        int n_layers = 0, n_heads = 0, n_kv_heads = 0, head_dim = 0;
        int hidden_size = 0, intermediate_size = 0, vocab_size = 0;
        int max_seq_len = 2048;
        float rms_norm_eps = 1e-6f;
        float rope_theta = 1000000.0f;
    } cfg_;

    GgufFile*   g_ = nullptr;
    Tokenizer   tok_;
    std::string model_name_;

    // Tensores globais
    const TensorInfo* emb_ = nullptr;
    const TensorInfo* out_norm_ = nullptr;
    const TensorInfo* out_w_ = nullptr;

    // Tensores por camada
    struct Layer {
        const TensorInfo* attn_norm = nullptr;
        const TensorInfo* wq = nullptr; const TensorInfo* bq = nullptr;
        const TensorInfo* wk = nullptr; const TensorInfo* bk = nullptr;
        const TensorInfo* wv = nullptr; const TensorInfo* bv = nullptr;
        const TensorInfo* wo = nullptr;
        const TensorInfo* ffn_norm = nullptr;
        const TensorInfo* w_gate = nullptr;
        const TensorInfo* w_up   = nullptr;
        const TensorInfo* w_down = nullptr;
    };
    std::vector<Layer> layers_;

    // KV cache fp32: [n_layers][max_seq][n_kv_heads * head_dim * 2]
    std::vector<float> kv_cache_;

    // Buffers pré-alocados (zero alloc no hot path)
    std::vector<float> x_, xb_, q_, k_, v_, attn_out_;
    std::vector<float> gate_, up_, ff_, down_;
    std::vector<float> logits_;
    std::vector<float> norm_w_;
    std::vector<float> pr_buf_;
    std::vector<float> attn_scores_;
    std::vector<float> row_buf_;

    // Buffers para SDOT (compartilhados entre threads)
    std::vector<int8_t> qx_buf_;
    std::vector<float>  d_act_buf_;
    std::vector<int>    sum_qx_buf_;

    void rmsnorm(float* o, const float* x, const float* w, int n);
    void matmul(float* o, const float* x, const TensorInfo& t, int n_in, int n_out);
    void rope(float* q, float* k, int pos);
    void forward_impl(int32_t token, int pos, bool want_logits);

    // ---- Prefill em lote: cada linha de peso e lida UMA vez para ate
    // MAX_BATCH tokens (antes: modelo inteiro relido a cada token do prompt).
    static constexpr int MAX_BATCH = 64;  // buffers de lote dimensionados por ele
    void forward_chunk(const int32_t* tokens, int B, int start_pos, bool want_logits);
    void quantize_act(const float* x, int B, int n_in);
    void matmul_batch(float* o, const float* x, const TensorInfo& t,
                      int n_in, int n_out, int B, bool prequantized);
    std::vector<float> bx_, bxb_, bq_, bk_, bv_, battn_, bpr_, bgate_, bup_, bff_, bdown_;

    // Tabelas de RoPE: inv_freq fixo por modelo; cos/sin so mudam com a posicao.
    std::vector<float> rope_inv_freq_, rope_cos_, rope_sin_;
    int rope_pos_ = -1;
    void add_bias(float* o, const TensorInfo* bias, int n);
};

}
