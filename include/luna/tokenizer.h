#pragma once
#include <string>
#include <vector>
#include <unordered_map>
#include <cstdint>

namespace luna {

class Tokenizer {
public:
    bool load(const std::vector<std::string>& tokens,
              const std::vector<std::string>& merges,
              int32_t bos_id, int32_t eos_id);

    std::vector<int32_t> encode(const std::string& text) const;
    std::string decode(const std::vector<int32_t>& ids,
                       bool skip_special = true) const;
    const std::string& token_str(int32_t id) const;

    int32_t vocab_size() const { return (int32_t)id_to_tok_.size(); }
    int32_t bos_id() const { return bos_id_; }
    int32_t eos_id() const { return eos_id_; }
    int32_t id_of(const std::string& s) const;

    // Modo por caractere (MiniGPT): vocab sem merges — cada token é um
    // caractere UTF-8. Sem isto, o BPE convertia cada byte do UTF-8 para
    // o "byte unicode" do GPT-2 e os acentos sumiam da codificação.
    bool char_mode() const { return char_mode_; }
    // Quantos pedaços foram descartados por não existirem no vocab
    // (antes era silencioso). 0 = texto codificado sem perda.
    int dropped_tokens() const { return dropped_; }
    void reset_dropped() const { dropped_ = 0; }

private:
    std::vector<std::string> id_to_tok_;
    std::unordered_map<std::string, int32_t> tok_to_id_;
    std::unordered_map<std::string, int>     merges_rank_;
    std::vector<std::string> specials_;
    int32_t bos_id_ = -1, eos_id_ = -1;
    bool char_mode_ = false;
    mutable int dropped_ = 0;
    static const std::string kEmpty_;

    std::vector<int32_t>     bpe(const std::string& word) const;
    std::vector<int32_t>     encode_chars(const std::string& text) const;
    std::vector<std::string> pre_tokenize(const std::string& text) const;
};

}
