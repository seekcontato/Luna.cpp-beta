// fonemas_piper.cpp — porte C++ do fonemizar.py validado (ver header).
#include "luna/fonemas_piper.h"

#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace luna::tts {
namespace {

const std::string kTil = "\xcc\x83";  // U+0303 til combinante

std::vector<uint32_t> decodificar(const std::string& s) {
    std::vector<uint32_t> out;
    for (size_t i = 0; i < s.size();) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        uint32_t cp; size_t n;
        if (c < 0x80) { cp = c; n = 1; }
        else if ((c & 0xE0) == 0xC0) { cp = c & 0x1F; n = 2; }
        else if ((c & 0xF0) == 0xE0) { cp = c & 0x0F; n = 3; }
        else if ((c & 0xF8) == 0xF0) { cp = c & 0x07; n = 4; }
        else { ++i; continue; }
        if (i + n > s.size()) break;
        bool ok = true;
        for (size_t k = 1; k < n; ++k) {
            unsigned char cc = static_cast<unsigned char>(s[i + k]);
            if ((cc & 0xC0) != 0x80) { ok = false; break; }
            cp = (cp << 6) | (cc & 0x3F);
        }
        if (ok) out.push_back(cp);
        i += n;
    }
    return out;
}

std::string codificar(uint32_t cp) {
    std::string s;
    if (cp < 0x80) s += static_cast<char>(cp);
    else if (cp < 0x800) {
        s += static_cast<char>(0xC0 | (cp >> 6));
        s += static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        s += static_cast<char>(0xE0 | (cp >> 12));
        s += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        s += static_cast<char>(0x80 | (cp & 0x3F));
    } else {
        s += static_cast<char>(0xF0 | (cp >> 18));
        s += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
        s += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        s += static_cast<char>(0x80 | (cp & 0x3F));
    }
    return s;
}

uint32_t minuscula(uint32_t cp) {
    if (cp >= 'A' && cp <= 'Z') return cp + 32;
    if (cp >= 0xC0 && cp <= 0xDE && cp != 0xD7) return cp + 32;  // À..Þ
    return cp;
}

// Letra base sem acento: 'a'..'z', 0xE7 (ç), ou 0 se nao for letra latina.
uint32_t base_de(uint32_t cp) {
    cp = minuscula(cp);
    if ((cp >= 'a' && cp <= 'z') || cp == 0xE7) return cp;
    if (cp >= 0xE0 && cp <= 0xE5) return 'a';
    if (cp >= 0xE8 && cp <= 0xEB) return 'e';
    if (cp >= 0xEC && cp <= 0xEF) return 'i';
    if (cp == 0xF1) return 'n';
    if (cp >= 0xF2 && cp <= 0xF6) return 'o';
    if (cp >= 0xF9 && cp <= 0xFC) return 'u';
    if (cp == 0xFD || cp == 0xFF) return 'y';
    return 0;
}

// 0 sem acento, 1 agudo/circunflexo/grave (tonica), 2 til (nasal).
int acento_de(uint32_t cp) {
    cp = minuscula(cp);
    if (cp == 0xE3 || cp == 0xF5) return 2;  // ã õ
    switch (cp) {
        case 0xE0: case 0xE1: case 0xE2: case 0xE8: case 0xE9: case 0xEA:
        case 0xEC: case 0xED: case 0xEE: case 0xF2: case 0xF3: case 0xF4:
        case 0xF9: case 0xFA: case 0xFB: case 0xFD:
            return 1;
        default: return 0;
    }
}

bool eh_vogal_base(uint32_t b) {
    return b == 'a' || b == 'e' || b == 'i' || b == 'o' || b == 'u';
}

bool eh_vogal_token(const std::string& tok) {
    std::string t = tok;
    while (t.size() >= kTil.size() &&
           t.compare(t.size() - kTil.size(), kTil.size(), kTil) == 0)
        t.erase(t.size() - kTil.size());
    static const std::set<std::string> kVogais = {
        "a", "ɐ", "e", "ɛ", "i", "o", "ɔ", "u", "ɪ", "ʊ"};
    return kVogais.count(t) > 0;
}

const std::map<std::string, std::string>& excecoes() {
    static const std::map<std::string, std::string> m = {
        {"táxi", "tˈaksi"}, {"fixo", "fˈiksʊ"}, {"sexo", "sˈɛksʊ"},
        {"máximo", "mˈasimʊ"}, {"próximo", "pɾˈɔsimʊ"},
        {"auxílio", "aʊsˈiljʊ"}, {"exceção", "esesˈɐ̃ʊ̃"},
        {"tóxico", "tˈɔksikʊ"},
        {"ela", "ˈɛlɐ"}, {"ele", "ˈɛli"}, {"janela", "ʒɐnˈɛlɐ"},
        {"terra", "tˈɛxɐ"}, {"hora", "ˈɔɾɐ"}, {"porta", "pˈɔɾtɐ"},
        {"forte", "fˈɔɾtʃɪ"}, {"norte", "nˈɔɾtʃi"}, {"sol", "sˈɔw"},
        {"bola", "bˈɔlɐ"}, {"escola", "eskˈɔlɐ"}, {"olho", "ˈoʎʊ"},
        {"hoje", "ˈoʒi"}, {"jogo", "ʒˈoɡʊ"}, {"fogo", "fˈoɡʊ"},
        {"novo", "nˈovʊ"}, {"povo", "pˈovʊ"}, {"ovo", "ˈovʊ"},
        {"o", "ʊ"}, {"os", "ʊs"}, {"a", "ɐ"}, {"as", "ɐs"}, {"e", "i"},
        {"de", "dʒɪ"}, {"que", "kɪ"}, {"se", "sɪ"}, {"em", "eɪŋ"},
        {"um", "ũn"}, {"com", "kõn"}, {"do", "dʊ"}, {"da", "dɐ"},
        {"no", "nʊ"}, {"na", "nɐ"}, {"ao", "aʊ"}, {"mas", "mas"},
        {"dois", "dˈoɪz"}, {"muito", "mˈũɪ̃tʊ"},
    };
    return m;
}

const std::set<std::string>& sem_tonica() {
    static const std::set<std::string> s = {
        "o", "os", "a", "as", "e", "de", "que", "se", "em", "um", "uma",
        "com", "do", "da", "dos", "das", "no", "na", "nos", "nas", "ao",
        "à", "mas", "por", "para", "pra", "me", "te", "lhe"};
    return s;
}

const std::map<std::string, std::string>& abreviaturas() {
    static const std::map<std::string, std::string> m = {
        {"sr", "senhor"}, {"sra", "senhora"}, {"dr", "doutor"},
        {"dra", "doutora"}, {"etc", "etcétera"}, {"vc", "você"},
        {"tb", "também"}, {"pq", "porque"}, {"hj", "hoje"},
        {"obs", "observação"}};
    return m;
}

std::string numero_extenso(long long n) {
    static const char* kUn[] = {"zero", "um", "dois", "três", "quatro",
                                "cinco", "seis", "sete", "oito", "nove"};
    static const char* kDez19[] = {"dez", "onze", "doze", "treze",
        "quatorze", "quinze", "dezesseis", "dezessete", "dezoito",
        "dezenove"};
    static const char* kDez[] = {"", "", "vinte", "trinta", "quarenta",
        "cinquenta", "sessenta", "setenta", "oitenta", "noventa"};
    static const char* kCen[] = {"", "cento", "duzentos", "trezentos",
        "quatrocentos", "quinhentos", "seiscentos", "setecentos",
        "oitocentos", "novecentos"};
    if (n < 0) return "menos " + numero_extenso(-n);
    if (n < 10) return kUn[n];
    if (n < 20) return kDez19[n - 10];
    if (n < 100) {
        std::string s = kDez[n / 10];
        if (n % 10) s += std::string(" e ") + kUn[n % 10];
        return s;
    }
    if (n < 1000) {
        if (n == 100) return "cem";
        std::string s = kCen[n / 100];
        if (n % 100) s += " e " + numero_extenso(n % 100);
        return s;
    }
    if (n < 1000000) {
        long long mil = n / 1000, resto = n % 1000;
        std::string s = mil == 1 ? "mil" : numero_extenso(mil) + " mil";
        if (resto) s += (resto < 100 ? " e " : " ") + numero_extenso(resto);
        return s;
    }
    long long mi = n / 1000000, resto = n % 1000000;
    std::string s = numero_extenso(mi) + (mi == 1 ? " milhão" : " milhões");
    if (resto) s += " " + numero_extenso(resto);
    return s;
}

// Digitos/simbolos -> palavras; pontuacao fica p/ virar fonema de pausa.
std::string expandir(const std::string& texto) {
    std::string out;
    for (size_t i = 0; i < texto.size();) {
        unsigned char c = static_cast<unsigned char>(texto[i]);
        if (c >= '0' && c <= '9') {
            size_t j = i;
            std::string inteiro;
            while (j < texto.size()) {
                unsigned char d = static_cast<unsigned char>(texto[j]);
                if (d >= '0' && d <= '9') { inteiro += texto[j]; ++j; }
                else if (d == '.' && j + 3 < texto.size() + 1 &&
                         j + 3 <= texto.size() &&
                         texto[j + 1] >= '0' && texto[j + 1] <= '9' &&
                         texto[j + 2] >= '0' && texto[j + 2] <= '9' &&
                         texto[j + 3] >= '0' && texto[j + 3] <= '9' &&
                         (j + 4 >= texto.size() ||
                          !(texto[j + 4] >= '0' && texto[j + 4] <= '9'))) {
                    j += 1;  // separador de milhar: pula o ponto
                } else break;
            }
            std::string decimal;
            if (j + 1 < texto.size() && texto[j] == ',' &&
                texto[j + 1] >= '0' && texto[j + 1] <= '9') {
                ++j;
                while (j < texto.size() && texto[j] >= '0' &&
                       texto[j] <= '9')
                    decimal += texto[j++];
            }
            long long valor = 0;
            for (char d : inteiro) valor = valor * 10 + (d - '0');
            out += numero_extenso(valor);
            if (!decimal.empty()) {
                static const char* kUn[] = {"zero", "um", "dois", "três",
                    "quatro", "cinco", "seis", "sete", "oito", "nove"};
                out += " vírgula";
                for (char d : decimal) out += std::string(" ") + kUn[d - '0'];
            }
            i = j;
        } else {
            out += texto[i++];
        }
    }
    auto troca = [&out](const std::string& de, const std::string& para) {
        std::string r;
        for (size_t i = 0; i < out.size();) {
            if (out.compare(i, de.size(), de) == 0) { r += para; i += de.size(); }
            else r += out[i++];
        }
        out = r;
    };
    troca("%", " por cento ");
    troca("+", " mais ");
    troca("=", " igual ");
    troca("@", " arroba ");
    troca("&", " e ");
    troca("R$", " reais ");
    troca("$", " reais ");
    return out;
}

std::vector<std::string> quebrar_excecao(const std::string& ipa) {
    std::vector<std::string> toks;
    auto cps = decodificar(ipa);
    for (size_t i = 0; i < cps.size();) {
        if (i + 1 < cps.size() &&
            ((cps[i] == 't' && cps[i + 1] == 0x283) ||   // tʃ
             (cps[i] == 'd' && cps[i + 1] == 0x292))) {  // dʒ
            toks.push_back(codificar(cps[i]) + codificar(cps[i + 1]));
            i += 2;
        } else if (i + 1 < cps.size() && cps[i + 1] == 0x303) {
            toks.push_back(codificar(cps[i]) + kTil);
            i += 2;
        } else {
            toks.push_back(codificar(cps[i]));
            i += 1;
        }
    }
    return toks;
}

void marcar_tonica(std::vector<std::string>& toks,
                   const std::vector<int>& letra_de,
                   const std::vector<uint32_t>& letras,
                   const std::vector<uint32_t>& bases,
                   const std::string& palavra) {
    std::vector<int> vogais;
    for (int k = 0; k < static_cast<int>(toks.size()); ++k) {
        if (!eh_vogal_token(toks[k])) continue;
        std::string sem_til = toks[k];
        while (sem_til.size() >= kTil.size() &&
               sem_til.compare(sem_til.size() - kTil.size(), kTil.size(),
                               kTil) == 0)
            sem_til.erase(sem_til.size() - kTil.size());
        bool glide = (sem_til == "ɪ" || sem_til == "ʊ") && k > 0 &&
                     eh_vogal_token(toks[k - 1]);
        if (!glide) vogais.push_back(k);
    }
    if (vogais.empty() || sem_tonica().count(palavra)) return;
    int n = static_cast<int>(letras.size());
    int alvo = -1;
    for (int k : vogais) {
        int lt = letra_de[k];
        if (lt >= 0 && lt < n && acento_de(letras[lt]) == 1) { alvo = k; break; }
    }
    if (alvo < 0) {
        uint32_t ult = bases.back();
        uint32_t pen = n >= 2 ? bases[n - 2] : 0;
        bool nasal_final = false;
        for (int i = n > 3 ? n - 3 : 0; i < n; ++i)
            if (acento_de(letras[i]) == 2) nasal_final = true;
        bool paroxitona = !nasal_final &&
            (ult == 'a' || ult == 'e' || ult == 'o' ||
             (ult == 's' && (pen == 'a' || pen == 'e' || pen == 'o')) ||
             (ult == 'm' && (pen == 'a' || pen == 'e')));
        alvo = (paroxitona && vogais.size() >= 2) ? vogais[vogais.size() - 2]
                                                  : vogais.back();
    }
    for (int k = 0; k < static_cast<int>(toks.size()); ++k)
        if (k != alvo && toks[k] == "a") toks[k] = "ɐ";
    static const std::map<std::string, std::string> kNasal = {
        {"a", "ɐ"}, {"e", "e"}, {"o", "o"}};
    if (kNasal.count(toks[alvo]) && alvo + 1 < static_cast<int>(toks.size()) &&
        toks[alvo + 1] == "m")
        toks[alvo] = kNasal.at(toks[alvo]) + kTil;
    // ˈ imediatamente antes da vogal tonica (convencao espeak, medida).
    toks.insert(toks.begin() + alvo, "ˈ");
}

std::vector<std::string> palavra_para_tokens(const std::string& palavra_utf8) {
    std::vector<uint32_t> letras;
    std::string w;
    for (uint32_t cp : decodificar(palavra_utf8)) {
        letras.push_back(minuscula(cp));
        w += codificar(minuscula(cp));
    }
    auto it = excecoes().find(w);
    if (it != excecoes().end()) return quebrar_excecao(it->second);
    int n = static_cast<int>(letras.size());
    std::vector<uint32_t> bases(n);
    for (int i = 0; i < n; ++i) bases[i] = base_de(letras[i]);
    auto base = [&](int i) -> uint32_t {
        return (i >= 0 && i < n) ? bases[i] : 0;
    };
    std::vector<std::string> toks;
    std::vector<int> letra_de;
    auto add = [&](const std::string& tok, int i) {
        toks.push_back(tok);
        letra_de.push_back(i);
    };
    static const std::map<std::string, std::string> kNasal = {
        {"a", "ɐ"}, {"ɐ", "ɐ"}, {"e", "e"}, {"ɛ", "e"},
        {"i", "i"}, {"o", "o"}, {"ɔ", "o"}, {"u", "u"}};
    auto nasalizar_anterior = [&]() {
        for (int k = static_cast<int>(toks.size()) - 1; k >= 0; --k) {
            auto itr = kNasal.find(toks[k]);
            if (itr != kNasal.end()) { toks[k] = itr->second + kTil; return; }
            if (eh_vogal_token(toks[k])) return;
        }
    };

    int i = 0;
    while (i < n) {
        uint32_t b = base(i), b1 = base(i + 1), b2 = base(i + 2);
        uint32_t ch = letras[i];
        if (b == 'c' && b1 == 'h') { add("ʃ", i); i += 2; continue; }
        if (b == 'l' && b1 == 'h') { add("ʎ", i); i += 2; continue; }
        if (b == 'n' && b1 == 'h') { add("ɲ", i); i += 2; continue; }
        if (b == 'r' && b1 == 'r') { add("x", i); i += 2; continue; }
        if (b == 's' && b1 == 's') { add("s", i); i += 2; continue; }
        if (b == 's' && b1 == 'c' && (b2 == 'e' || b2 == 'i')) {
            add("s", i); i += 2; continue;
        }
        if ((b == 'g' || b == 'q') && b1 == 'u') {
            add(b == 'g' ? "ɡ" : "k", i);
            if (b2 == 'a' || b2 == 'o') add("w", i + 1);
            i += 2; continue;
        }
        if (b == 'h') { ++i; continue; }
        if (ch == 0xE7) { add("s", i); ++i; continue; }  // ç
        if (b == 'c') {
            add((b1 == 'e' || b1 == 'i') ? "s" : "k", i); ++i; continue;
        }
        if (b == 'g') {
            add((b1 == 'e' || b1 == 'i') ? "ʒ" : "ɡ", i); ++i; continue;
        }
        if (b == 'j') { add("ʒ", i); ++i; continue; }
        if (b == 'x') {
            if (i == 1 && base(0) == 'e' && eh_vogal_base(b1)) add("z", i);
            else if (b1 && !eh_vogal_base(b1)) add("s", i);
            else add("ʃ", i);
            ++i; continue;
        }
        if (b == 's') {
            bool entre = eh_vogal_base(base(i - 1)) && eh_vogal_base(b1);
            bool sonora = b1 == 'b' || b1 == 'd' || b1 == 'g' || b1 == 'v' ||
                          b1 == 'm' || b1 == 'n' || b1 == 'l' || b1 == 'r' ||
                          b1 == 'j' || b1 == 'z';
            add((entre || sonora) ? "z" : "s", i);
            ++i; continue;
        }
        if (b == 'z') { add(i == n - 1 ? "s" : "z", i); ++i; continue; }
        if (b == 'r') {
            uint32_t ant = base(i - 1);
            add((i == 0 || ant == 'n' || ant == 'l' || ant == 's') ? "x"
                                                                    : "ɾ", i);
            ++i; continue;
        }
        if (b == 'l') {
            if (i == n - 1) add(base(i - 1) == 'a' ? "ʊ" : "w", i);
            else add("l", i);
            ++i; continue;
        }
        if (b == 'm' || b == 'n') {
            if (eh_vogal_base(b1)) {
                add(b == 'm' ? "m" : "n", i);
            } else {
                nasalizar_anterior();
                if (i == n - 1 && b == 'm' && base(i - 1) == 'a' && n > 2) {
                    toks.back() = "ɐ" + kTil;
                    add("ʊ" + kTil, i);
                } else if (i == n - 1 && b == 'm' && base(i - 1) == 'e' &&
                           n > 2) {
                    toks.back() = "e" + kTil;
                    add("ɪ" + kTil, i);
                } else if (b1 == 'p' || b1 == 'b' || b1 == 'm' || b1 == 'f' ||
                           b1 == 'v') {
                    add("m", i);
                } else if (b1 == 'k' || b1 == 'g' ||
                           (b1 == 'c' && b2 != 'e' && b2 != 'i')) {
                    add("ŋ", i);
                } else {
                    add("n", i);
                }
            }
            ++i; continue;
        }
        if (eh_vogal_base(b)) {
            int ac = acento_de(ch);
            bool ultima = i == n - 1 || (i == n - 2 && b1 == 's');
            std::string v;
            if (ac == 2) v = (b == 'a' ? "ɐ" : "o") + kTil;
            else if (ch == 0xE1 || ch == 0xE0) v = "a";        // á à
            else if (ch == 0xE2) v = "ɐ";                      // â
            else if (ch == 0xE9) v = "ɛ";                      // é
            else if (ch == 0xEA) v = "e";                      // ê
            else if (ch == 0xED) v = "i";                      // í
            else if (ch == 0xF3) v = "ɔ";                      // ó
            else if (ch == 0xF4) v = "o";                      // ô
            else if (ch == 0xFA) v = "u";                      // ú
            else if (b == 'a') v = (ultima && n > 1) ? "ɐ" : "a";
            else if (b == 'e') v = ultima ? "i" : "e";
            else if (b == 'i') v = "i";
            else if (b == 'o') v = (ultima && n > 1) ? "ʊ" : "o";
            else v = "u";
            add(v, i);
            if (b1 == 'i' || b1 == 'u' ||
                (ac == 2 && (b1 == 'o' || b1 == 'e'))) {
                bool glide_ok = acento_de(letras[i + 1]) == 0 &&
                                !eh_vogal_base(base(i + 2));
                if (glide_ok) {
                    bool nasal = ac == 2;
                    std::string g = (b1 == 'i' || (nasal && b1 == 'e'))
                                        ? "ɪ" : "ʊ";
                    add(g + (nasal ? kTil : ""), i + 1);
                    i += 2;
                    if (nasal && base(i) == 'm' && i == n - 1) {
                        add("m", i);
                        ++i;
                    }
                    continue;
                }
            }
            ++i; continue;
        }
        if (b == 't' || b == 'd') {
            bool palatal = b1 == 'i' || (b1 == 'e' && i + 1 == n - 1);
            add(palatal ? (b == 't' ? "tʃ" : "dʒ")
                        : (b == 't' ? "t" : "d"), i);
            ++i; continue;
        }
        static const std::map<uint32_t, std::string> kSimples = {
            {'b', "b"}, {'f', "f"}, {'k', "k"}, {'p', "p"},
            {'v', "v"}, {'w', "w"}, {'y', "i"}};
        auto its = kSimples.find(b);
        if (its != kSimples.end()) add(its->second, i);
        ++i;
    }
    marcar_tonica(toks, letra_de, letras, bases, w);
    return toks;
}

}  // namespace

std::string texto_para_ipa_piper(const std::string& texto) {
    auto cps = decodificar(expandir(texto));
    std::vector<std::string> toks;
    auto espaco = [&]() {
        if (!toks.empty() && toks.back() != " ") toks.push_back(" ");
    };
    for (size_t i = 0; i < cps.size();) {
        uint32_t cp = cps[i];
        if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r') {
            espaco();
            ++i;
        } else if (cp == '.' || cp == ',' || cp == '?' || cp == '!' ||
                   cp == ';' || cp == ':') {
            if (!toks.empty() && toks.back() == " ") toks.pop_back();
            toks.push_back(codificar(cp));
            toks.push_back(" ");
            ++i;
        } else if (base_de(cp) != 0) {
            std::string palavra;
            while (i < cps.size() && base_de(cps[i]) != 0)
                palavra += codificar(cps[i++]);
            std::string baixa;
            for (uint32_t c : decodificar(palavra))
                baixa += codificar(minuscula(c));
            auto it = abreviaturas().find(baixa);
            std::string expandida = it != abreviaturas().end() ? it->second
                                                               : palavra;
            // abreviatura pode virar 2 palavras (nenhuma hoje, mas seguro)
            size_t pos = 0;
            while (pos < expandida.size()) {
                size_t sp = expandida.find(' ', pos);
                std::string parte = expandida.substr(
                    pos, sp == std::string::npos ? sp : sp - pos);
                if (!parte.empty()) {
                    espaco();
                    auto pt = palavra_para_tokens(parte);
                    toks.insert(toks.end(), pt.begin(), pt.end());
                }
                if (sp == std::string::npos) break;
                pos = sp + 1;
            }
        } else {
            ++i;  // aspas, hifen etc.: ignorados (palavra seguinte ganha espaco)
        }
    }
    while (!toks.empty() && toks.back() == " ") toks.pop_back();
    while (!toks.empty() && toks.front() == " ") toks.erase(toks.begin());
    std::string out;
    for (auto& t : toks) out += t;
    return out;
}

}  // namespace luna::tts
