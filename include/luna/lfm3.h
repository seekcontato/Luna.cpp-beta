#pragma once
#include "luna/backend.h"
#include <vector>

namespace luna {

// Backend do LFM3-1.7B (tri-hybrid: conv curta com gate + SWA + atenção
// global com RoPE parcial "zero-tail"). Estrutura e convenções espelham
// Lfm2Backend (mesmo motor, mesmo estilo de buffers e quantização).
class Lfm3Backend : public IArchBackend {
public:
    bool load(GgufFile& g) override;
    void forward(int32_t token, int pos) override;
    // Prefill: LM head só no último token do lote (estado sequencial
    // idêntico ao token a token; shortconv continua em ordem).
    void forward_batch(const int32_t* tokens, int n, int start_pos) override;
    void forward_embd(const float* emb, int pos) override;
    bool supports_forward_embd() const override { return true; }
    void reset() override;
    // Shortconv é sequencial: foto/restauração p/ rollback de posição.
    std::vector<float> snapshot_estado() const override { return conv_state_; }
    void restaurar_estado(const std::vector<float>& e) override {
        if (e.size() == conv_state_.size()) conv_state_ = e;
    }

    const float* logits() const override { return logits_.data(); }
    int vocab_size() const override { return cfg_.vocab_size; }
    int max_seq_len() const override { return cfg_.max_seq_len; }
    const Tokenizer& tokenizer() const override { return tok_; }

    std::string chat_template() const override { return "lfm3"; }
    std::string model_name() const override { return model_name_; }

    bool supports_thinking() const override { return think_open_ >= 0 && think_close_ >= 0; }
    int32_t think_open_id()  const override { return think_open_; }
    int32_t think_close_id() const override { return think_close_; }

private:
    enum class LayerType { CONV, SWA, GLOBAL };

    struct Config {
        int n_layers = 0, n_heads = 0, n_kv_heads = 0, head_dim = 0;
        int hidden_size = 0, intermediate_size = 0, vocab_size = 0;
        int max_seq_len = 2048;
        int conv_l_cache = 7;          // kernel da convolução (7 no LFM3, era 3 no LFM2)
        float rms_norm_eps = 1e-5f;

        // RoPE das camadas SWA (completo)
        float swa_rope_theta = 10000.0f;
        int   swa_window     = 256;

        // RoPE das camadas globais (zero-tail parcial)
        float global_rope_theta = 1000000.0f;
        // nº de dims POR HEAD que recebem rotação nas camadas globais
        // (metade de head_dim — a metade de maior frequência);
        // a frequência continua calculada com denominador = head_dim inteiro,
        // só a METADE de maior frequência (pares com índice menor) é
        // efetivamente rotacionada — a outra metade fica com ângulo zero.
        int global_rope_dims = 0;
    } cfg_;

    GgufFile*   g_ = nullptr;
    Tokenizer   tok_;
    std::string model_name_;
    int32_t     think_open_ = -1, think_close_ = -1;

    const TensorInfo* emb_ = nullptr;
    const TensorInfo* out_norm_ = nullptr;
    const TensorInfo* out_w_ = nullptr;

    struct Layer {
        LayerType type = LayerType::CONV;
        int conv_idx = -1;       // índice no conv_state_ (só p/ CONV)

        // Comum
        const TensorInfo* attn_norm = nullptr; // nome do tensor é compartilhado
                                                // entre os 3 tipos (igual LFM2)
        const TensorInfo* ffn_norm  = nullptr;
        const TensorInfo* w_gate = nullptr;
        const TensorInfo* w_up   = nullptr;
        const TensorInfo* w_down = nullptr;

        // Atenção (SWA ou GLOBAL)
        const TensorInfo* wq = nullptr;
        const TensorInfo* wk = nullptr;
        const TensorInfo* wv = nullptr;
        const TensorInfo* wo = nullptr;
        const TensorInfo* q_norm = nullptr;
        const TensorInfo* k_norm = nullptr;
        // Gate head-wise: um escalar por head (sigmoid), aplicado à saída
        // da atenção antes da projeção de saída.
        const TensorInfo* head_gate = nullptr;

        // Convolução curta com gate
        const TensorInfo* sc_in   = nullptr; // shortconv.in_proj
        const TensorInfo* sc_conv = nullptr; // shortconv.conv
        const TensorInfo* sc_out  = nullptr; // shortconv.out_proj
    };
    std::vector<Layer> layers_;
    int n_conv_ = 0;

    // Estado do ShortConv: [n_conv][H * (L-1)]
    std::vector<float> conv_state_;

    // KV cache — layout igual ao LFM2, mas agora com dois regimes de
    // atenção (SWA só precisa guardar swa_window posições, mas por
    // simplicidade mantemos o cache cheio até max_seq_len para os dois
    // tipos; otimizar o cache circular da SWA fica como próximo passo)
    std::vector<float> kv_cache_;

    // Buffers de trabalho
    std::vector<float> x_, xb_, q_, k_, v_, attn_out_;
    std::vector<float> gate_, up_, ff_, down_;
    std::vector<float> logits_;
    std::vector<float> norm_w_, pr_buf_, attn_scores_, row_buf_;
    std::vector<float> qnw_buf_, knw_buf_;
    std::vector<float> head_gate_buf_;

    // Buffers do ShortConv
    std::vector<float> sc_proj_;
    std::vector<float> sc_Bx_;
    std::vector<float> sc_conv_;
    std::vector<float> sc_gated_;
    std::vector<float> sc_w_;

    // SDOT
    std::vector<int8_t> qx_buf_;
    std::vector<float>  d_act_buf_;
    std::vector<int>    sum_qx_buf_;

    void rmsnorm(float* o, const float* x, const float* w, int n);
    void matmul(float* o, const float* x, const TensorInfo& t, int n_in, int n_out);

    void rope_full(float* q, float* k, int pos, float theta);      // camadas SWA
    void rope_zero_tail(float* q, float* k, int pos, float theta); // camadas globais

    void forward_attn(Layer& L, int l, int pos, bool is_swa);
    void forward_conv(Layer& L, int l, int pos);
    // Camadas + norm final + logits, com x_ já preenchido (pelo
    // embedding do token em forward() ou pelo vetor pronto em
    // forward_embd()). Mesmo caminho nos dois casos.
    void forward_hidden(int pos, bool want_logits = true);

    // Embeddings (1.7.0): hidden final em x_, sem LM head.
    int hidden_size() const override { return cfg_.hidden_size; }
    const float* hidden_state() const override { return x_.data(); }
    void forward_no_logits(int32_t token, int pos) override;
};

}
