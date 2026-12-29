#pragma once
#include "luna/backend.h"
#include <cstdint>
#include <vector>

namespace luna {

// Janela (max_seq_len) do LFM2 dimensionada pela RAM: era fixa em
// 512, e uma imagem de 234 tokens + sistema + conversa + reserva da
// resposta nao cabia — a visao era descartada. Agora escolhe a maior
// janela de {4096,2048,1024,512} cujo KV (so camadas de atencao)
// caiba em min(256 MiB, 1/4 da RAM disponivel), sem passar do
// contexto treinado declarado (ctx_train <= 0 = nao declarado).
// ram_disponivel_mb == 0 (nao deu p/ ler): teto conservador de
// 64 MiB de KV. Puro, p/ teste; LUNA_LFM2_CTX forca no load.
int lfm2_janela_por_ram(int ctx_train, uint64_t ram_disponivel_mb,
                        uint64_t kv_bytes_por_token);

class Lfm2Backend : public IArchBackend {
public:
    bool load(GgufFile& g) override;
    void forward(int32_t token, int pos) override;
    void forward_embd(const float* emb, int pos) override;
    bool supports_forward_embd() const override { return true; }
    void reset() override;

    const float* logits() const override { return logits_.data(); }
    int vocab_size() const override { return cfg_.vocab_size; }
    int max_seq_len() const override { return cfg_.max_seq_len; }
    const Tokenizer& tokenizer() const override { return tok_; }

    std::string chat_template() const override { return "lfm2"; }
    std::string model_name() const override { return model_name_; }

    bool supports_thinking() const override { return think_open_ >= 0 && think_close_ >= 0; }
    int32_t think_open_id()  const override { return think_open_; }
    int32_t think_close_id() const override { return think_close_; }

private:
    struct Config {
        int n_layers=0, n_heads=0, n_kv_heads=0, head_dim=0;
        int hidden_size=0, intermediate_size=0, vocab_size=0;
        int max_seq_len = 2048;
        int conv_l_cache = 3;
        float rms_norm_eps = 1e-5f;
        float rope_theta = 1000000.0f;
        // partial RoPE: só os primeiros N dims de cada head recebem rotação
        int rope_dim = 0;
    } cfg_;

    GgufFile*   g_ = nullptr;
    Tokenizer   tok_;
    std::string model_name_;
    int32_t     think_open_ = -1, think_close_ = -1;

    const TensorInfo* emb_ = nullptr;
    const TensorInfo* out_norm_ = nullptr;
    const TensorInfo* out_w_ = nullptr;

    struct Layer {
        bool is_conv = false;
        int  conv_idx = -1;   // índice no conv_state_
        int  attn_idx = -1;   // índice no kv_cache_ (só attn)
        // Comum
        const TensorInfo* attn_norm = nullptr;
        const TensorInfo* ffn_norm = nullptr;
        const TensorInfo* w_gate = nullptr;
        const TensorInfo* w_up = nullptr;
        const TensorInfo* w_down = nullptr;
        // Attention layers
        const TensorInfo* wq = nullptr;
        const TensorInfo* wk = nullptr;
        const TensorInfo* wv = nullptr;
        const TensorInfo* wo = nullptr;
        const TensorInfo* q_norm = nullptr;
        const TensorInfo* k_norm = nullptr;
        // Conv layers
        const TensorInfo* sc_in  = nullptr;   // shortconv.in_proj
        const TensorInfo* sc_conv = nullptr;  // shortconv.conv
        const TensorInfo* sc_out = nullptr;   // shortconv.out_proj
    };
    std::vector<Layer> layers_;
    int n_conv_ = 0;
    int n_attn_ = 0;

    // Estado do ShortConv: [n_conv][H * (L-1)]
    std::vector<float> conv_state_;

    // KV cache (só camadas attn)
    std::vector<float> kv_cache_;

    // Buffers de trabalho
    std::vector<float> x_, xb_, q_, k_, v_, attn_out_;
    std::vector<float> gate_, up_, ff_, down_;
    std::vector<float> logits_;
    std::vector<float> norm_w_, pr_buf_, attn_scores_, row_buf_;
    std::vector<float> qnw_buf_, knw_buf_;

    // Buffers do ShortConv
    std::vector<float> sc_proj_;   // 3*H
    std::vector<float> sc_Bx_;     // H
    std::vector<float> sc_conv_;   // H
    std::vector<float> sc_gated_;  // H
    std::vector<float> sc_w_;      // H * L

    // SDOT
    std::vector<int8_t> qx_buf_;
    std::vector<float>  d_act_buf_;
    std::vector<int>    sum_qx_buf_;

    void rmsnorm(float* o, const float* x, const float* w, int n);
    void matmul(float* o, const float* x, const TensorInfo& t, int n_in, int n_out);
    void rope_partial(float* q, float* k, int pos);
    void forward_attn(Layer& L, int l, int pos);
    void forward_conv(Layer& L, int l, int pos);
    // Camadas + norm final + logits, com x_ já preenchido (pelo
    // embedding do token em forward() ou pelo vetor pronto em
    // forward_embd()). É o mesmo caminho nos dois casos: os
    // embeddings de imagem passam pelas mesmas camadas do LLM.
    void forward_hidden(int pos, bool want_logits = true);

    // Embeddings (1.7.0): hidden final em x_, sem LM head.
    int hidden_size() const override { return cfg_.hidden_size; }
    const float* hidden_state() const override { return x_.data(); }
    void forward_no_logits(int32_t token, int pos) override;
};

}
