#pragma once
#include "luna/backend.h"
#include "luna/kv_cache.h"
#include <vector>

namespace luna {

// Backend transformer denso estilo Qwen2: RMSNorm pre-norm, GQA, RoPE,
// SwiGLU, bias opcional nas projecoes Q/K/V, LM head empatada ou nao.
//
// A arch "llama" (Llama 2/3, Mistral denso, SmolLM...) e o MESMO desenho
// com tres diferencas que importam, por isso ela herda daqui em vez de
// duplicar o forward (ver include/luna/llama.h):
//   1. RoPE INTERCALADO (pares adjacentes 2i/2i+1, estilo "NORM" do
//      llama.cpp): o conversor GGUF permuta as linhas de attn_q/attn_k
//      do llama para esse layout. O Qwen2 usa split-half ("NEOX",
//      pares i/i+half) sem permutacao. Trocar um pelo outro nao gera
//      lixo obvio: gera texto plausivel degradado — o provavel "bug de
//      degradacao" do backend Llama antigo citado em backend.h.
//   2. Sem bias em Q/K/V (o add_bias ja e no-op sem o tensor).
//   3. Defaults/metadata proprios (rope_theta 10000/500000, eps 1e-5,
//      prefixo "llama.*", template de headers do Llama 3, rope_freqs).
// As opcoes abaixo tem os valores do Qwen2 como padrao: o caminho do
// Qwen2 nao muda; a subclasse so troca as opcoes antes de load_impl().
class Qwen2Backend : public IArchBackend {
public:
    bool load(GgufFile& g) override;
    void forward(int32_t token, int pos) override;
    void forward_embd(const float* emb, int pos) override { forward_impl(-1, pos, true, emb); }
    bool supports_forward_embd() const override { return true; }
    // Prefill: so o ULTIMO token do lote calcula o LM head (151936 linhas).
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

    std::string chat_template() const override { return chat_template_; }
    std::string model_name() const override { return model_name_; }

protected:
    // ---- Opcoes por familia (padrao = Qwen2; ver comentario acima) ----
    std::string family_ = "qwen2";        // arch_family() esperada
    std::string tag_ = "qwen2";           // prefixo dos logs "[qwen2]"
    std::string chat_template_ = "chatml";
    std::string def_name_ = "Qwen2.5";
    int def_layers_ = 24, def_heads_ = 14, def_kv_heads_ = 2;
    int def_ff_ = 4864, def_head_dim_ = 64;
    float def_rope_theta_ = 1000000.0f;
    float def_rms_eps_ = 1e-6f;
    int32_t def_bos_ = 151643, def_eos_ = 151645;
    bool rope_interleaved_ = false;       // llama: true (NORM); qwen2: NEOX
    // Validacao estrita no load (llama): config, dimensoes de TODOS os
    // tensores, tokenizer BPE ou SentencePiece com scores, MoE/YaRN
    // recusados com motivo. O
    // Qwen2 mantem o comportamento historico (tolerante) para nao
    // quebrar modelo que hoje roda no aparelho do Sergio.
    bool strict_ = false;
    bool load_impl(GgufFile& g);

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

    // KV cache compartilhado (kv_cache.h): blocos de 128 posições sob
    // demanda, f16 por padrão (f32 com LUNA_KV_F16=0). Antes era um
    // vector<float> cheio [n_layers][max_seq][kv_dim*2] alocado e
    // zerado no load — 48 MiB no Qwen2.5-0.5B, ~470 MiB num Llama 3B,
    // mesmo pra conversa de 10 tokens. Agora: nada alocado até existir
    // posição, e metade dos bytes por posição em f16. Em f32 a atenção
    // agrupada abaixo faz a MESMA aritmética do caminho antigo
    // (bit a bit); em f16 os valores são arredondados pra f16 na
    // escrita, como já acontecia no qwen3.
    KvCache kv_;

    // Buffers pré-alocados (zero alloc no hot path)
    std::vector<float> x_, xb_, q_, k_, v_, attn_out_;
    std::vector<float> gate_, up_, ff_, down_;
    std::vector<float> logits_;
    std::vector<float> norm_w_;
    std::vector<float> pr_buf_;
    std::vector<float> row_buf_;

    // Buffers para SDOT (compartilhados entre threads)
    std::vector<int8_t> qx_buf_;
    std::vector<float>  d_act_buf_;
    std::vector<int>    sum_qx_buf_;

    void rmsnorm(float* o, const float* x, const float* w, int n);
    void matmul(float* o, const float* x, const TensorInfo& t, int n_in, int n_out);
    void rope(float* q, float* k, int pos);
    void forward_impl(int32_t token, int pos, bool want_logits, const float* emb = nullptr);

    // ---- Prefill em lote: cada linha de peso e lida UMA vez para ate
    // batch_cap_ tokens (antes: modelo inteiro relido a cada token do
    // prompt). batch_cap_ = prefill_batch_cap() no load (padrao 32,
    // LUNA_BATCH ate 128); os buffers de lote sao dimensionados por
    // ele, entao o padrao nao paga RAM pelo teto novo.
    static constexpr int MAX_BATCH = 128;
    int batch_cap_ = 32;
    void forward_chunk(const int32_t* tokens, int B, int start_pos, bool want_logits);
    // Atencao causal agrupada por cabeca de KV (decode B=1 e lote):
    // as kv_per cabecas de query que compartilham uma cabeca de KV leem
    // a MESMA linha do cache — a conversao f16->f32 acontece 1x por
    // linha, nao kv_per vezes (7x no Qwen2.5-0.5B). q/out no layout
    // [B][n_heads*head_dim]; posicoes start_pos..start_pos+B-1 ja
    // gravadas no kv_. Aritmetica por cabeca identica a antiga:
    // dot*scale, softmax_simd, axpy em t crescente.
    void attention(int layer, const float* q, float* out, int B, int start_pos);
    void quantize_act(const float* x, int B, int n_in);
    void matmul_batch(float* o, const float* x, const TensorInfo& t,
                      int n_in, int n_out, int B, bool prequantized);
    std::vector<float> bx_, bxb_, bq_, bk_, bv_, battn_, bpr_, bgate_, bup_, bff_, bdown_;

    // Tabelas de RoPE: inv_freq fixo por modelo; cos/sin so mudam com a posicao.
    std::vector<float> rope_inv_freq_, rope_cos_, rope_sin_;
    // Llama 3.1+: tensor rope_freqs.weight com um fator por par de
    // dimensoes (inv_freq /= fator). Vazio = sem fator (Qwen2 e demais).
    std::vector<float> rope_freq_factors_;
    float rope_freq_scale_ = 1.0f;  // rope.scaling.type=linear: 1/fator
    int rope_pos_ = -1;
    void add_bias(float* o, const TensorInfo* bias, int n);
};

}
