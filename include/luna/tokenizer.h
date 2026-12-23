#pragma once
#include <string>
#include <vector>
#include <unordered_map>
#include <cstdint>

namespace luna {

// Tokenizer dos modelos GGUF. Três modos, pelo tokenizer.ggml.model:
//   - "gpt2": BPE byte-level (Qwen, Llama 3, SmolLM2, LFM) — merges.
//   - sem merges: por caractere UTF-8 (MiniGPT).
//   - "llama": SentencePiece BPE (Llama 2, Mistral, TinyLlama) —
//     load_spm(): peças com "▁" (U+2581) no lugar do espaço, merges
//     guiados pelo score de cada peça (tokenizer.ggml.scores) e
//     byte fallback <0xXX> para o que não existe como peça.
// encode() NÃO adiciona BOS/EOS sozinho em nenhum modo: quem monta o
// prompt (engine, pelos templates) escreve os marcadores, e os
// especiais presentes no texto viram token único.
class Tokenizer {
public:
    bool load(const std::vector<std::string>& tokens,
              const std::vector<std::string>& merges,
              int32_t bos_id, int32_t eos_id);

    // SentencePiece (tokenizer.ggml.model = "llama"). `scores` é o
    // tokenizer.ggml.scores (um float por token; maior = merge antes)
    // e `token_types` o tokenizer.ggml.token_type (1 normal, 2 unk,
    // 3 control, 4 user_defined, 5 unused, 6 byte; vazio = inferir
    // pelos nomes conhecidos). Devolve false se os tamanhos não
    // baterem com o vocab — sem scores não há como ordenar os merges
    // e codificar "no chute" manglaria o texto em silêncio.
    bool load_spm(const std::vector<std::string>& tokens,
                  const std::vector<float>& scores,
                  const std::vector<int32_t>& token_types,
                  int32_t bos_id, int32_t eos_id, int32_t unk_id);

    std::vector<int32_t> encode(const std::string& text) const;
    // decode é concatenação de peças, token a token (o streaming do
    // engine decodifica 1 token por vez): no SPM, "▁mundo" vira
    // " mundo" COM o espaço, mesmo sendo o primeiro token. Quem
    // decodifica um texto inteiro codificado do zero vê um espaço a
    // mais no começo (o prefixo dummy do SentencePiece) — é o preço
    // de não perder os espaços entre palavras no streaming.
    std::string decode(const std::vector<int32_t>& ids,
                       bool skip_special = true) const;
    const std::string& token_str(int32_t id) const;

    int32_t vocab_size() const { return (int32_t)id_to_tok_.size(); }
    int32_t bos_id() const { return bos_id_; }
    int32_t eos_id() const { return eos_id_; }
    int32_t unk_id() const { return unk_id_; }
    int32_t id_of(const std::string& s) const;

    // Modo por caractere (MiniGPT): vocab sem merges — cada token é um
    // caractere UTF-8. Sem isto, o BPE convertia cada byte do UTF-8 para
    // o "byte unicode" do GPT-2 e os acentos sumiam da codificação.
    bool char_mode() const { return char_mode_; }
    bool spm_mode() const { return spm_mode_; }
    // Quantos pedaços foram descartados por não existirem no vocab
    // (antes era silencioso). 0 = texto codificado sem perda. No SPM,
    // byte fallback e <unk> contam como codificado (com perda só no
    // <unk>, que é o comportamento do SentencePiece).
    int dropped_tokens() const { return dropped_; }
    void reset_dropped() const { dropped_ = 0; }

private:
    std::vector<std::string> id_to_tok_;
    std::unordered_map<std::string, int32_t> tok_to_id_;
    std::unordered_map<std::string, int>     merges_rank_;
    std::vector<std::string> specials_;
    int32_t bos_id_ = -1, eos_id_ = -1, unk_id_ = -1;
    bool char_mode_ = false;
    bool spm_mode_ = false;
    mutable int dropped_ = 0;
    static const std::string kEmpty_;

    // Estado só do SentencePiece:
    std::vector<float>   spm_scores_;
    std::vector<int32_t> spm_types_;     // vazio = inferido pelo nome
    int32_t spm_byte_id_[256];           // <0xXX> -> id, -1 se não há
    bool spm_has_dummy_ = false;         // alguma peça começa com "▁"

    void build_vocab(const std::vector<std::string>& tokens);
    void build_specials();
    bool spm_is_normal(int32_t id) const;
    bool spm_is_special(int32_t id) const;

    std::vector<int32_t>     bpe(const std::string& word) const;
    std::vector<int32_t>     encode_chars(const std::string& text) const;
    std::vector<int32_t>     encode_spm(const std::string& text) const;
    void                     encode_spm_segment(const std::string& seg,
                                                bool dummy_prefix,
                                                std::vector<int32_t>& out) const;
    std::vector<std::string> pre_tokenize(const std::string& text) const;
};

}
