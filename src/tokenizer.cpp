#include "luna/tokenizer.h"
#include <algorithm>
#include <array>
#include <climits>
#include <cstdio>
#include <mutex>

namespace luna {

const std::string Tokenizer::kEmpty_ = "";

// Mapa byte<->unicode do GPT-2 (usado pelo Qwen)
static std::array<int, 256> g_b2u;
static std::array<int, 512> g_u2b;
static std::once_flag g_init_once;

static void init_maps() {
    std::call_once(g_init_once, [] {
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) ||
                (b >= 174 && b <= 255)) g_b2u[b] = b;
            else { g_b2u[b] = 256 + n; ++n; }
        }
        g_u2b.fill(-1);
        for (int b = 0; b < 256; ++b) g_u2b[g_b2u[b]] = b;
    });
}

static std::string byte_to_uni(uint8_t b) {
    init_maps();
    int cp = g_b2u[b];
    std::string o;
    if (cp < 0x80) o += (char)cp;
    else if (cp < 0x800) {
        o += (char)(0xC0 | (cp >> 6));
        o += (char)(0x80 | (cp & 0x3F));
    } else {
        o += (char)(0xE0 | (cp >> 12));
        o += (char)(0x80 | ((cp >> 6) & 0x3F));
        o += (char)(0x80 | (cp & 0x3F));
    }
    return o;
}

bool Tokenizer::load(const std::vector<std::string>& tokens,
                     const std::vector<std::string>& merges,
                     int32_t bos_id, int32_t eos_id) {
    id_to_tok_ = tokens;
    tok_to_id_.clear();
    tok_to_id_.reserve(tokens.size() * 2);
    int dups = 0;
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (!tok_to_id_.emplace(tokens[i], (int32_t)i).second) ++dups;
    }
    if (dups > 0)
        std::fprintf(stderr, "[tokenizer] aviso: %d token(s) duplicado(s) no vocab (ficou o primeiro)\n", dups);

    merges_rank_.clear();
    merges_rank_.reserve(merges.size() * 2);
    for (size_t i = 0; i < merges.size(); ++i)
        merges_rank_[merges[i]] = (int)i;

    bos_id_ = bos_id;
    eos_id_ = eos_id;
    dropped_ = 0;

    // Sem merges, o vocab é por caractere (caso do MiniGPT, 113 chars):
    // encode/decode passam a trabalhar por codepoint UTF-8, não por BPE.
    char_mode_ = merges.empty();

    // Validação de merges — é exatamente o erro que travou a exportação
    // no Colab ("Token 'Â' out of vocabulary"): um merge que produz um
    // token fora do vocab. Aqui não derrubamos o programa, mas avisamos
    // com os exemplos, e o bpe() abaixo desfaz o merge problemático em
    // vez de descartar o texto em silêncio.
    if (!char_mode_) {
        int bad = 0;
        std::string exemplos;
        for (auto& m : merges) {
            size_t sp = m.find(' ');
            if (sp == std::string::npos) continue;
            std::string junto = m.substr(0, sp) + m.substr(sp + 1);
            if (!tok_to_id_.count(junto)) {
                ++bad;
                if (exemplos.size() < 200) {
                    if (!exemplos.empty()) exemplos += ", ";
                    exemplos += "'" + junto + "'";
                }
            }
        }
        if (bad > 0)
            std::fprintf(stderr, "[tokenizer] aviso: %d merge(s) produzem token fora do vocab (ex: %s) — esses merges serao desfeitos na codificacao\n",
                         bad, exemplos.c_str());
    }

    // Especiais do Qwen e Llama
    specials_ = {
        "<|im_start|>", "<|im_end|>", "<|endoftext|>",
        "<|eot_id|>", "<|start_header_id|>", "<|end_header_id|>",
        "<|begin_of_text|>", "<think>", "</think>",
        "<|startoftext|>", "<|tool_call_start|>", "<|tool_call_end|>",
        "<|tool_list_start|>", "<|tool_list_end|>",
        "<start_of_turn>", "<end_of_turn>", "<bos>", "<eos>", "<pad>", "<unk>",
        // Marcadores de imagem do LFM2.5-VL (1.5.1): <image> é o
        // placeholder substituído pelos embeddings; <|image_start|> e
        // <|image_end|> cercam a imagem; <|img_thumbnail|> marca o
        // thumbnail e <|img_row_R_col_C|> cada tile do tiling.
        "<image>", "<|image_start|>", "<|image_end|>", "<|img_thumbnail|>",
    };
    // <|img_row_R_col_C|> para R,C em 1..10 (grade máxima 10 tiles).
    for (int r = 1; r <= 10; ++r)
        for (int c = 1; c <= 10; ++c)
            specials_.push_back("<|img_row_" + std::to_string(r) + "_col_" + std::to_string(c) + "|>");
    std::vector<std::string> keep;
    for (auto& s : specials_) if (tok_to_id_.count(s)) keep.push_back(s);
    specials_ = std::move(keep);

    return !tokens.empty();
}

int32_t Tokenizer::id_of(const std::string& s) const {
    auto it = tok_to_id_.find(s);
    return it == tok_to_id_.end() ? -1 : it->second;
}

const std::string& Tokenizer::token_str(int32_t id) const {
    if (id < 0 || id >= (int32_t)id_to_tok_.size()) return kEmpty_;
    return id_to_tok_[id];
}

std::vector<std::string> Tokenizer::pre_tokenize(const std::string& text) const {
    std::vector<std::string> out;
    out.reserve(text.size() / 4 + 4);
    std::string cur;
    auto flush = [&]() { if (!cur.empty()) { out.push_back(cur); cur.clear(); } };

    for (size_t i = 0; i < text.size(); ++i) {
        // Especiais primeiro (todos começam com '<' — o teste rápido
        // evita varrer a lista a cada caractere; com os 100 marcadores
        // <|img_row_R_col_C|> do LFM2.5-VL a lista ficou longa).
        bool matched = false;
        if (text[i] == '<')
        for (auto& sp : specials_) {
            if (text.compare(i, sp.size(), sp) == 0) {
                flush();
                out.push_back(sp);
                i += sp.size() - 1;
                matched = true;
                break;
            }
        }
        if (matched) continue;

        char c = text[i];

        // SentencePiece ▁ (U+2581) age como espaço
        if (i + 2 < text.size() &&
            (unsigned char)text[i]     == 0xE2 &&
            (unsigned char)text[i + 1] == 0x96 &&
            (unsigned char)text[i + 2] == 0x81) {
            if (!cur.empty() && cur.back() != ' ') flush();
            cur += ' ';
            i += 2;
            continue;
        }

        // Bytes >= 0x80 são continuação/início de um caractere UTF-8
        // (acentos, emoji): nunca quebram a palavra aqui. Antes,
        // std::isalpha() sobre o byte cru (locale) separava "ção" em
        // pedaços e o BPE depois não remontava o caractere.
        if ((unsigned char)c >= 0x80) { cur += c; continue; }

        // Espaço: NÃO flush. Apenas garante que ele prefixa a próxima palavra.
        if (c == ' ') {
            if (!cur.empty() && cur.back() != ' ') flush();
            cur += ' ';
            continue;
        }

        // Se o cur está vazio ou é só espaço, o próximo char começa nova palavra
        if (cur.empty() || cur.back() == ' ') {
            cur += c;
            continue;
        }

        char prev = cur.back();
        // Só ASCII conta para a fronteira letra/dígito/outro: bytes de
        // UTF-8 já foram tratados acima e não chegam aqui.
        bool pd = (prev >= '0' && prev <= '9');
        bool cd = (c >= '0' && c <= '9');
        bool pa = (prev >= 'a' && prev <= 'z') || (prev >= 'A' && prev <= 'Z');
        bool ca = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
        if ((pd && !cd) || (!pd && cd) || (pa && !ca) || (!pa && ca)) flush();
        cur += c;
    }
    flush();
    return out;
}

std::vector<int32_t> Tokenizer::bpe(const std::string& word) const {
    // Converte cada byte para o char unicode correspondente
    std::vector<std::string> w;
    w.reserve(word.size());
    for (unsigned char b : word) w.push_back(byte_to_uni(b));

    // Merge iterativo
    while (w.size() > 1) {
        int best = INT_MAX;
        size_t bi = SIZE_MAX;
        for (size_t i = 0; i + 1 < w.size(); ++i) {
            auto it = merges_rank_.find(w[i] + " " + w[i+1]);
            if (it != merges_rank_.end() && it->second < best) {
                best = it->second;
                bi = i;
            }
        }
        if (bi == SIZE_MAX) break;
        w[bi] += w[bi+1];
        w.erase(w.begin() + bi + 1);
    }

    std::vector<int32_t> ids;
    ids.reserve(w.size());
    for (auto& t : w) {
        auto it = tok_to_id_.find(t);
        if (it != tok_to_id_.end()) { ids.push_back(it->second); continue; }
        // Merge produziu um token fora do vocab (o caso 'Â'): desfaz o
        // merge em bytes individuais em vez de descartar o texto.
        bool recovered = false;
        for (unsigned char b : t) {
            auto bit = tok_to_id_.find(byte_to_uni(b));
            if (bit != tok_to_id_.end()) { ids.push_back(bit->second); recovered = true; }
        }
        if (!recovered) ++dropped_;
    }
    return ids;
}

// Codificação por caractere: um id por codepoint UTF-8. Usada quando o
// vocab não tem merges (MiniGPT). Sem ela, "ação" virava bytes soltos
// ('Ã','§',...) que não existiam no vocab e sumiam da codificação.
std::vector<int32_t> Tokenizer::encode_chars(const std::string& text) const {
    std::vector<int32_t> ids;
    ids.reserve(text.size());
    for (size_t i = 0; i < text.size();) {
        unsigned char c = (unsigned char)text[i];
        size_t len = c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 1;
        if (i + len > text.size()) len = text.size() - i;
        std::string cp = text.substr(i, len);
        i += len;
        auto it = tok_to_id_.find(cp);
        if (it != tok_to_id_.end()) { ids.push_back(it->second); continue; }
        // Codepoint fora do vocab: tenta os bytes (caso do vocab em
        // ByteLevel); se nem isso existir, descarta e conta.
        bool recovered = false;
        for (unsigned char b : cp) {
            auto bit = tok_to_id_.find(byte_to_uni(b));
            if (bit != tok_to_id_.end()) { ids.push_back(bit->second); recovered = true; }
        }
        if (!recovered) ++dropped_;
    }
    return ids;
}

std::vector<int32_t> Tokenizer::encode(const std::string& text) const {
    if (char_mode_) return encode_chars(text);
    std::vector<int32_t> out;
    out.reserve(text.size() / 3 + 8);
    for (auto& piece : pre_tokenize(text)) {
        // Se for especial, pega direto
        auto it = tok_to_id_.find(piece);
        if (it != tok_to_id_.end() &&
            std::find(specials_.begin(), specials_.end(), piece) != specials_.end()) {
            out.push_back(it->second);
            continue;
        }
        auto ids = bpe(piece);
        out.insert(out.end(), ids.begin(), ids.end());
    }
    return out;
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids, bool skip_special) const {
    init_maps();
    std::string out;
    out.reserve(ids.size() * 3);
    for (int32_t id : ids) {
        if (id < 0 || id >= (int32_t)id_to_tok_.size()) continue;
        const std::string& tok = id_to_tok_[id];
        if (skip_special) {
            bool is_sp = false;
            for (auto& s : specials_) if (s == tok) { is_sp = true; break; }
            if (is_sp) continue;
        }
        // Modo por caractere: o token já é o caractere UTF-8 em si.
        if (char_mode_) {
            if (tok == "\xE2\x96\x81") { out += ' '; continue; }  // ▁ = espaço
            out += tok;
            continue;
        }
        // Converte chars unicode de volta para bytes
        for (size_t i = 0; i < tok.size(); ) {
            unsigned char c = tok[i];
            int cp = c, len = 1;
            if (c >= 0xF0)      { cp = c & 0x07; len = 4; }
            else if (c >= 0xE0) { cp = c & 0x0F; len = 3; }
            else if (c >= 0xC0) { cp = c & 0x1F; len = 2; }
            if (i + len > tok.size()) { out += tok.substr(i); break; }
            for (int k = 1; k < len; ++k) cp = (cp << 6) | (tok[i+k] & 0x3F);
            i += len;
            // SentencePiece: U+2581 (▁) = espaço
            if (cp == 0x2581) { out += ' '; continue; }
            int b = (cp < 512) ? g_u2b[cp] : -1;
            if (b >= 0) out += (char)b;
            else out += tok.substr(i - len, len);
        }
    }
    return out;
}

}
