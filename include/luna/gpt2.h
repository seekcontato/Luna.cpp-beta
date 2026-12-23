#pragma once
#include "luna/backend.h"
#include <vector>

namespace luna {

class Gpt2Backend : public IArchBackend {
public:
    bool load(GgufFile& g) override;
    void forward(int32_t token, int pos) override;
    void forward_batch(const int32_t* tokens, int n, int start_pos, bool want_logits = true) override;
    void reset() override;

    // Embeddings (1.7.0): hidden final em x_, sem LM head.
    int hidden_size() const override { return cfg_.hidden_size; }
    const float* hidden_state() const override { return x_.data(); }
    void forward_no_logits(int32_t token, int pos) override { forward_impl(token, pos, false); }

    const float* logits() const override { return logits_.data(); }
    int vocab_size() const override { return cfg_.vocab_size; }
    int max_seq_len() const override { return cfg_.max_seq_len; }
    const Tokenizer& tokenizer() const override { return tok_; }

    std::string chat_template() const override { return "gpt2"; }  // sem template
    std::string model_name() const override { return model_name_; }

private:
    struct Config {
        int n_layers=0, n_heads=0, head_dim=0;
        int hidden_size=0, intermediate_size=0, vocab_size=0;
        int max_seq_len = 1024;
        float layer_norm_eps = 1e-5f;
    } cfg_;

    GgufFile*   g_ = nullptr;
    Tokenizer   tok_;
    std::string model_name_;

    // Embeddings
    const TensorInfo* wte_ = nullptr;   // token embedding
    const TensorInfo* wpe_ = nullptr;   // position embedding
    const TensorInfo* out_norm_w_ = nullptr;
    const TensorInfo* out_norm_b_ = nullptr;
    const TensorInfo* lm_head_ = nullptr;

    struct Layer {
        const TensorInfo* ln1_w = nullptr; const TensorInfo* ln1_b = nullptr;
        const TensorInfo* qkv_w = nullptr; const TensorInfo* qkv_b = nullptr;
        const TensorInfo* attn_proj_w = nullptr; const TensorInfo* attn_proj_b = nullptr;
        const TensorInfo* ln2_w = nullptr; const TensorInfo* ln2_b = nullptr;
        const TensorInfo* ffn_up_w = nullptr;   const TensorInfo* ffn_up_b = nullptr;
        const TensorInfo* ffn_down_w = nullptr; const TensorInfo* ffn_down_b = nullptr;
    };
    std::vector<Layer> layers_;

    // KV cache
    std::vector<float> kv_cache_;

    // Buffers
    std::vector<float> x_, xb_, qkv_, attn_out_;
    std::vector<float> ffn_mid_, ffn_out_;
    std::vector<float> logits_;
    std::vector<float> norm_out_, pr_buf_, attn_scores_, row_buf_;

    std::vector<int8_t> qx_buf_;
    std::vector<float>  d_act_buf_;
    std::vector<int>    sum_qx_buf_;
    // Buffers reutilizados (antes, forward() alocava vários std::vector
    // por camada e por token — lixo de alocação a cada token gerado).
    std::vector<float> pos_emb_, ln1_w_, ln1_b_, ln2_w_, ln2_b_, on_w_, on_b_;
    bool guard_warned_ = false;  // o aviso de forward fora do limite sai uma vez só

    void forward_impl(int32_t token, int pos, bool want_logits);
    void layernorm(float* o, const float* x,
                   const float* w, const float* b, int n);
    void matmul(float* o, const float* x, const TensorInfo& t, int n_in, int n_out);
    void add_bias(float* o, const TensorInfo* bias, int n);
    void gelu(float* out, const float* x, int n);
};

}
