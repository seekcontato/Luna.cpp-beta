#include "luna/tokenizer.h"
#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <queue>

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

// "▁" U+2581: o marcador de espaço do SentencePiece (3 bytes UTF-8).
static const char* kSpmSpace = "\xE2\x96\x81";

// Token de byte fallback do SentencePiece: "<0xXX>" (hex maiúsculo ou
// minúsculo). Devolve o byte, ou -1 se não for esse formato.
static int spm_byte_value(const std::string& tok) {
    if (tok.size() != 6 || tok[0] != '<' || tok[1] != '0' ||
        (tok[2] != 'x' && tok[2] != 'X') || tok[5] != '>') return -1;
    auto hex = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    int hi = hex(tok[3]), lo = hex(tok[4]);
    return (hi < 0 || lo < 0) ? -1 : hi * 16 + lo;
}

void Tokenizer::build_vocab(const std::vector<std::string>& tokens) {
    id_to_tok_ = tokens;
    tok_to_id_.clear();
    tok_to_id_.reserve(tokens.size() * 2);
    int dups = 0;
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (!tok_to_id_.emplace(tokens[i], (int32_t)i).second) ++dups;
    }
    if (dups > 0)
        std::fprintf(stderr, "[tokenizer] aviso: %d token(s) duplicado(s) no vocab (ficou o primeiro)\n", dups);
    dropped_ = 0;
}

bool Tokenizer::load(const std::vector<std::string>& tokens,
                     const std::vector<std::string>& merges,
                     int32_t bos_id, int32_t eos_id) {
    build_vocab(tokens);
    spm_mode_ = false;
    unk_id_ = -1;
    spm_scores_.clear();
    spm_types_.clear();

    merges_rank_.clear();
    merges_rank_.reserve(merges.size() * 2);
    for (size_t i = 0; i < merges.size(); ++i)
        merges_rank_[merges[i]] = (int)i;

    bos_id_ = bos_id;
    eos_id_ = eos_id;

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

    build_specials();
    return !tokens.empty();
}

void Tokenizer::build_specials() {
    // Especiais conhecidos (Qwen, Llama 3, LFM...). No SentencePiece,
    // quem manda é o token_type (control/user_defined/unk/unused);
    // esta lista é o reserva para GGUF sem token_type e cobre os
    // marcadores do Llama 2/Mistral (<s>, </s>, [INST], [/INST]).
    specials_ = {
        "<|im_start|>", "<|im_end|>", "<|endoftext|>",
        "<|eot_id|>", "<|start_header_id|>", "<|end_header_id|>",
        "<|begin_of_text|>", "<think>", "</think>",
        "<|startoftext|>", "<|tool_call_start|>", "<|tool_call_end|>",
        "<|tool_list_start|>", "<|tool_list_end|>",
        "<start_of_turn>", "<end_of_turn>", "<bos>", "<eos>", "<pad>", "<unk>",
        "<s>", "</s>", "[INST]", "[/INST]", "[TOOL_CALLS]",
        // Marcadores de imagem do LFM2.5-VL (1.5.1): <image> é o
        // placeholder substituído pelos embeddings; <|image_start|> e
        // <|image_end|> cercam a imagem; <|img_thumbnail|> marca o
        // thumbnail e <|img_row_R_col_C|> cada tile do tiling.
        "<image>", "<|image_start|>", "<|image_end|>", "<|img_thumbnail|>",
        // Marcadores de visao por familia (template_visual.h): Qwen-VL
        // cerca os embeddings com vision_start/end (image_pad e a
        // posicao textual deles); Llama 3.2 Vision usa <|image|>.
        "<|vision_start|>", "<|vision_end|>", "<|image_pad|>",
        "<|image|>",
    };
    // <|img_row_R_col_C|> para R,C em 1..10 (grade máxima 10 tiles).
    for (int r = 1; r <= 10; ++r)
        for (int c = 1; c <= 10; ++c)
            specials_.push_back("<|img_row_" + std::to_string(r) + "_col_" + std::to_string(c) + "|>");
    std::vector<std::string> keep;
    for (auto& s : specials_) if (tok_to_id_.count(s)) keep.push_back(s);
    if (spm_mode_) {
        // Pelo token_type: control (3), user_defined (4), unk (2) e
        // unused (5) são especiais mesmo que o nome não esteja na
        // lista acima (ex: <SPECIAL_32> do Mistral, <|im_start|> de
        // um finetune ChatML sobre base SPM). Byte (6) NÃO entra:
        // "<0x41>" no texto é texto, não marcador.
        for (size_t i = 0; i < id_to_tok_.size(); ++i) {
            if (spm_types_.empty()) break;
            int32_t t = spm_types_[i];
            if ((t == 2 || t == 3 || t == 4 || t == 5) &&
                !id_to_tok_[i].empty() &&
                std::find(keep.begin(), keep.end(), id_to_tok_[i]) == keep.end())
                keep.push_back(id_to_tok_[i]);
        }
        // Mais longo primeiro: "[/INST]" tem de ganhar de qualquer
        // prefixo dele que também seja especial.
        std::sort(keep.begin(), keep.end(),
                  [](const std::string& a, const std::string& b) {
                      return a.size() > b.size();
                  });
    }
    specials_ = std::move(keep);
}

// ---- SentencePiece -------------------------------------------------
// tokenizer.ggml.token_type: 1 normal, 2 unk, 3 control,
// 4 user_defined, 5 unused, 6 byte. Sem token_type, infere: normal é
// o que não é especial conhecido nem <0xXX>.
bool Tokenizer::spm_is_normal(int32_t id) const {
    if (id < 0 || id >= (int32_t)id_to_tok_.size()) return false;
    if (!spm_types_.empty()) return spm_types_[id] == 1;
    if (spm_byte_value(id_to_tok_[id]) >= 0) return false;
    return std::find(specials_.begin(), specials_.end(),
                     id_to_tok_[id]) == specials_.end();
}

bool Tokenizer::spm_is_special(int32_t id) const {
    if (id < 0 || id >= (int32_t)id_to_tok_.size()) return false;
    if (!spm_types_.empty()) {
        int32_t t = spm_types_[id];
        return t == 2 || t == 3 || t == 4 || t == 5;
    }
    return std::find(specials_.begin(), specials_.end(),
                     id_to_tok_[id]) != specials_.end();
}

bool Tokenizer::load_spm(const std::vector<std::string>& tokens,
                         const std::vector<float>& scores,
                         const std::vector<int32_t>& token_types,
                         int32_t bos_id, int32_t eos_id, int32_t unk_id) {
    if (tokens.empty() || scores.size() != tokens.size() ||
        (!token_types.empty() && token_types.size() != tokens.size()))
        return false;
    build_vocab(tokens);
    spm_mode_ = true;
    char_mode_ = false;
    merges_rank_.clear();
    spm_scores_ = scores;
    spm_types_ = token_types;
    bos_id_ = bos_id;
    eos_id_ = eos_id;
    unk_id_ = unk_id;
    // unk pelo metadata; sem ele, o token de tipo unk ou "<unk>".
    if (unk_id_ < 0 && !spm_types_.empty())
        for (size_t i = 0; i < spm_types_.size(); ++i)
            if (spm_types_[i] == 2) { unk_id_ = (int32_t)i; break; }
    if (unk_id_ < 0) unk_id_ = id_of("<unk>");
    for (int b = 0; b < 256; ++b) spm_byte_id_[b] = -1;
    spm_has_dummy_ = false;
    for (size_t i = 0; i < id_to_tok_.size(); ++i) {
        int bv = spm_byte_value(id_to_tok_[i]);
        if (bv >= 0 && spm_byte_id_[bv] < 0) spm_byte_id_[bv] = (int32_t)i;
    }
    build_specials();
    for (size_t i = 0; i < id_to_tok_.size(); ++i)
        if (spm_is_normal((int32_t)i) &&
            id_to_tok_[i].compare(0, 3, kSpmSpace) == 0)
            spm_has_dummy_ = true;
    return true;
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


// ---- Encode SentencePiece ------------------------------------------
// O SentencePiece do Llama 2/Mistral é BPE guiado por score (não é o
// unigram/Viterbi de outros modelos SPM): começa com um símbolo por
// codepoint UTF-8 (espaço vira "▁", e um "▁" dummy entra no começo
// do texto) e junta repetidamente o par adjacente cuja peça
// concatenada existe no vocab com o MAIOR score. Empate: o par mais
// à esquerda. Símbolo que sobra sem peça vira byte fallback <0xXX>
// (um por byte UTF-8), ou <unk> se não houver byte fallback.
//
// Limite honesto: a normalização Unicode do SentencePiece original
// (charsmap: largura total -> ASCII, etc.) não vem no GGUF e não é
// feita aqui — igual ao caminho SPM do llama.cpp. Texto pt-BR em NFC
// (o normal) codifica igual; acento combinante (NFD) cai nas peças
// dos bytes e o decode devolve os mesmos bytes.
void Tokenizer::encode_spm_segment(const std::string& seg,
                                   bool dummy_prefix,
                                   std::vector<int32_t>& out) const {
    struct Sym {
        std::string text;
        int prev = -1, next = -1;
        bool alive = true;
        bool dummy = false;  // o "▁" do começo: se não juntar, some
    };
    std::vector<Sym> syms;
    syms.reserve(seg.size() + 1);
    if (dummy_prefix && spm_has_dummy_) {
        Sym d; d.text = kSpmSpace; d.dummy = true;
        syms.push_back(std::move(d));
    }
    for (size_t i = 0; i < seg.size();) {
        unsigned char c = (unsigned char)seg[i];
        if (c == ' ') {  // espaço -> ▁ (escape_whitespaces)
            Sym y; y.text = kSpmSpace;
            syms.push_back(std::move(y));
            ++i;
            continue;
        }
        // Um símbolo por codepoint UTF-8 válido; byte inválido vira
        // símbolo de 1 byte (cai no byte fallback no fim).
        size_t len = c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 :
                     (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 0;
        bool ok = len > 0 && i + len <= seg.size();
        if (ok)
            for (size_t k = 1; k < len; ++k)
                if (((unsigned char)seg[i + k] & 0xC0) != 0x80) ok = false;
        if (!ok) len = 1;
        Sym y; y.text = seg.substr(i, len);
        syms.push_back(std::move(y));
        i += len;
    }
    if (syms.empty()) return;
    for (size_t i = 0; i < syms.size(); ++i) {
        syms[i].prev = i == 0 ? -1 : (int)i - 1;
        syms[i].next = i + 1 == syms.size() ? -1 : (int)i + 1;
    }

    // Fila de prioridade dos pares: maior score primeiro, empate pelo
    // par mais à esquerda. Entrada velha (par que já juntou/mudou) é
    // descartada na hora de sair, conferindo vizinho e textos.
    struct Cand {
        float score;
        int left;
        std::string joined;
        bool operator<(const Cand& o) const {
            if (score != o.score) return score < o.score;  // max-heap
            return left > o.left;                          // esquerda antes
        }
    };
    std::priority_queue<Cand> fila;
    auto tenta_par = [&](int left) {
        if (left < 0) return;
        int right = syms[left].next;
        if (right < 0) return;
        std::string joined = syms[left].text + syms[right].text;
        auto it = tok_to_id_.find(joined);
        if (it == tok_to_id_.end() || !spm_is_normal(it->second)) return;
        float sc = spm_scores_[it->second];
        if (!std::isfinite(sc)) return;
        fila.push(Cand{sc, left, std::move(joined)});
    };
    for (size_t i = 0; i + 1 < syms.size(); ++i) tenta_par((int)i);
    while (!fila.empty()) {
        Cand c = fila.top();
        fila.pop();
        int left = c.left;
        if (!syms[left].alive) continue;
        int right = syms[left].next;
        if (right < 0 || !syms[right].alive) continue;
        if (syms[left].text + syms[right].text != c.joined) continue;
        // Junta right dentro de left.
        syms[left].text = c.joined;
        syms[left].dummy = syms[left].dummy && syms[right].dummy;
        int after = syms[right].next;
        syms[left].next = after;
        if (after >= 0) syms[after].prev = left;
        syms[right].alive = false;
        tenta_par(syms[left].prev);
        tenta_par(left);
    }

    for (int i = 0; i >= 0; i = syms[i].next) {
        const std::string& t = syms[i].text;
        auto it = tok_to_id_.find(t);
        if (it != tok_to_id_.end() && spm_is_normal(it->second)) {
            out.push_back(it->second);
            continue;
        }
        if (syms[i].dummy) continue;  // "▁" dummy sem peça: não polui
        // Byte fallback: um <0xXX> por byte, se todos existirem.
        bool bytes_ok = true;
        for (unsigned char b : t)
            if (spm_byte_id_[b] < 0) bytes_ok = false;
        if (bytes_ok) {
            for (unsigned char b : t) out.push_back(spm_byte_id_[b]);
        } else if (unk_id_ >= 0) {
            out.push_back(unk_id_);
        } else {
            ++dropped_;
        }
    }
}

std::vector<int32_t> Tokenizer::encode_spm(const std::string& text) const {
    std::vector<int32_t> out;
    out.reserve(text.size() / 3 + 8);
    // Especiais primeiro (parse_special): "<s>[INST] oi [/INST]" vira
    // <s>, [INST], peças de " oi ", [/INST]. O texto entre especiais
    // é um segmento SPM próprio; o prefixo dummy entra no primeiro
    // segmento e nos que seguem um especial sem começar com espaço
    // nem quebra de linha ("[INST]oi" -> [INST] ▁oi, como o
    // SentencePiece codificaria "oi" sozinho; "[INST] oi" já traz o
    // espaço, que vira o ▁ da peça).
    size_t i = 0;
    while (i < text.size()) {
        size_t sp_pos = std::string::npos;
        const std::string* sp_tok = nullptr;
        for (size_t j = i; j < text.size() && sp_pos == std::string::npos; ++j) {
            for (auto& sp : specials_) {
                if (!sp.empty() && text.compare(j, sp.size(), sp) == 0) {
                    sp_pos = j;
                    sp_tok = &sp;
                    break;
                }
            }
        }
        size_t seg_end = sp_pos == std::string::npos ? text.size() : sp_pos;
        if (seg_end > i) {
            std::string seg = text.substr(i, seg_end - i);
            // Todo segmento é o primeiro ou segue um especial (o
            // laço consome especial a especial), então o dummy vale
            // para qualquer um nas condições acima.
            bool dummy = seg[0] != ' ' && seg[0] != '\n' &&
                         seg[0] != '\t' &&
                         seg.compare(0, 3, kSpmSpace) != 0;
            encode_spm_segment(seg, dummy, out);
        }
        if (sp_pos == std::string::npos) break;
        out.push_back(tok_to_id_.at(*sp_tok));
        i = sp_pos + sp_tok->size();
    }
    return out;
}

std::vector<int32_t> Tokenizer::encode(const std::string& text) const {
    if (spm_mode_) return encode_spm(text);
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
            bool is_sp = spm_mode_ && spm_is_special(id);
            if (!is_sp)
                for (auto& s : specials_) if (s == tok) { is_sp = true; break; }
            if (is_sp) continue;
        }
        if (spm_mode_) {
            int bv = spm_byte_value(tok);
            if (bv >= 0) { out += (char)bv; continue; }  // byte fallback
            // Peça normal: "▁" volta a ser espaço. Especial sem
            // skip_special sai literal ("<s>", "[INST]").
            for (size_t i = 0; i < tok.size();) {
                if (tok.compare(i, 3, kSpmSpace) == 0) {
                    out += ' ';
                    i += 3;
                } else {
                    out += tok[i++];
                }
            }
            continue;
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
