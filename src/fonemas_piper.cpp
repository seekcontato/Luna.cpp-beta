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
        // Nomes proprios (medido: "Sergio" saia sˈeɾʒiʊ e o Whisper
        // ouviu "Sejo"; a forma falada e proparoxitona com glide).
        {"sergio", "sˈɛɾʒiʊ"}, {"sérgio", "sˈɛɾʒiʊ"},
        {"luna", "lˈunɐ"}, {"belo", "bˈɛlʊ"}, {"mateus", "mɐtˈews"},
        {"rafaely", "xɐfɐˈɛli"}, {"murilo", "muɾˈilʊ"},
        {"breg", "bɾˈɛɡ"}, {"joão", "ʒwˈɐ̃ʊ̃"}, {"ana", "ˈɐnɐ"},
        {"pedro", "pˈɛdɾʊ"}, {"maria", "mɐɾˈiɐ"}, {"josé", "ʒozˈɛ"},
        {"gabriel", "ɡɐbɾiˈɛw"}, {"rafael", "xɐfɐˈɛw"},
        {"beatriz", "biɐtɾˈis"}, {"lucas", "lˈukɐs"},
        {"thiago", "tʃiˈaɡʊ"}, {"felipe", "felˈipi"},
        {"rodrigo", "xodɾˈiɡʊ"}, {"fernanda", "feɾnˈɐ̃ndɐ"},
        {"camila", "kɐmˈilɐ"}, {"juliana", "ʒuliˈɐnɐ"},
        {"termux", "tˈɛɾmuks"}, {"pix", "pˈiks"}, {"shopee", "ʃopˈi"},
        // Hiato tonico em -io/-ia: NAO viram glide (regra nova abaixo).
        {"desafio", "dezɐfˈiʊ"}, {"vazio", "vɐzˈiʊ"},
        {"navio", "nɐvˈiʊ"}, {"arrepio", "ɐxepˈiʊ"},
        {"elogio", "eloʒˈiʊ"}, {"alegria", "ɐleɡɾˈiɐ"},
        {"poesia", "poezˈiɐ"}, {"melancia", "melɐ̃nsˈiɐ"},
        // Dificeis frequentes.
        {"exame", "ezˈɐmi"}, {"parabéns", "pɐɾɐbˈẽɪ̃s"},
        {"próxima", "pɾˈɔsimɐ"}, {"internet", "ĩnteɾnˈɛtʃi"},
        {"wifi", "wɐjfˈaj"}, {"vídeo", "vˈidʒjʊ"}, {"video", "vˈidʒjʊ"},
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
        {"obs", "observação"}, {"av", "avenida"},
        {"prof", "professor"}, {"pág", "página"}, {"cap", "capítulo"},
        {"msg", "mensagem"}, {"obg", "obrigado"}, {"pfv", "por favor"},
        {"blz", "beleza"}, {"vlw", "valeu"}, {"tmj", "tamo junto"},
        {"qto", "quanto"}, {"qdo", "quando"}, {"tbm", "também"},
        {"vcê", "você"}, {"tô", "estou"}, {"tá", "está"},
        {"né", "não é"}};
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
// Ordem importa: dinheiro/hora/data/ordinal/telefone ANTES do numero
// generico (antes, "R$ 11,12" virava "reais onze virgula um dois").
std::string expandir(const std::string& texto) {
    static const char* kDigito[] = {"zero", "um", "dois", "três",
        "quatro", "cinco", "seis", "sete", "oito", "nove"};
    static const char* kMes[] = {"janeiro", "fevereiro", "março",
        "abril", "maio", "junho", "julho", "agosto", "setembro",
        "outubro", "novembro", "dezembro"};
    auto digito = [&](size_t i) {
        return i < texto.size() && texto[i] >= '0' && texto[i] <= '9';
    };
    // Le inteiro (com separador de milhar) a partir de i; devolve fim.
    auto ler_inteiro = [&](size_t i, std::string& digitos, size_t& fim) {
        digitos.clear();
        size_t j = i;
        while (j < texto.size()) {
            if (digito(j)) { digitos += texto[j]; ++j; }
            else if (texto[j] == '.' && digito(j + 1) && digito(j + 2) &&
                     digito(j + 3) && !digito(j + 4)) ++j;
            else break;
        }
        fim = j;
    };
    auto valor_de = [](const std::string& d) {
        long long v = 0;
        for (char c : d) v = v * 10 + (c - '0');
        return v;
    };
    auto soletrar_digitos = [&](const std::string& d) {
        std::string r;
        for (char c : d) {
            if (!r.empty()) r += ' ';
            r += kDigito[c - '0'];
        }
        return r;
    };

    std::string out;
    for (size_t i = 0; i < texto.size();) {
        // Dinheiro: R$ 11,12 -> onze reais e doze centavos
        if (texto.compare(i, 2, "R$") == 0) {
            size_t j = i + 2;
            while (j < texto.size() && texto[j] == ' ') ++j;
            if (digito(j)) {
                std::string inteiro; size_t fim;
                ler_inteiro(j, inteiro, fim);
                long long reais = valor_de(inteiro);
                long long centavos = -1;
                if (fim + 1 < texto.size() && texto[fim] == ',' &&
                    digito(fim + 1)) {
                    size_t k = fim + 1;
                    std::string dec;
                    while (digito(k) && dec.size() < 2) dec += texto[k++];
                    centavos = valor_de(dec) * (dec.size() == 1 ? 10 : 1);
                    fim = k;
                }
                if (reais > 0 || centavos <= 0)
                    out += numero_extenso(reais) +
                           (reais == 1 ? " real" : " reais");
                if (centavos > 0) {
                    if (reais > 0) out += " e ";
                    out += numero_extenso(centavos) +
                           (centavos == 1 ? " centavo" : " centavos");
                }
                i = fim;
                continue;
            }
        }
        if (digito(i)) {
            std::string inteiro; size_t fim;
            ler_inteiro(i, inteiro, fim);
            long long valor = valor_de(inteiro);
            // Telefone/codigo: 7+ digitos seguidos, ou grupos com hifen
            // somando 8+ (99999-8888) -> digito a digito.
            if (inteiro.size() >= 7) {
                out += soletrar_digitos(inteiro);
                i = fim;
                continue;
            }
            if (fim < texto.size() && texto[fim] == '-' && digito(fim + 1)) {
                std::string todos = inteiro;
                size_t j = fim;
                while (j < texto.size() && texto[j] == '-' && digito(j + 1)) {
                    ++j;
                    while (digito(j)) todos += texto[j++];
                }
                if (todos.size() >= 8) {
                    out += soletrar_digitos(todos);
                    i = j;
                    continue;
                }
            }
            // Hora: 14:30 / 14h30 / 14h
            if (fim < texto.size() &&
                (texto[fim] == ':' || texto[fim] == 'h') &&
                valor <= 23 &&
                (texto[fim] == 'h' || digito(fim + 1)) &&
                !(texto[fim] == 'h' && fim + 1 < texto.size() &&
                  ((texto[fim + 1] >= 'a' && texto[fim + 1] <= 'z') ||
                   (texto[fim + 1] >= 'A' && texto[fim + 1] <= 'Z')))) {
                long long minutos = 0;
                size_t j = fim + 1;
                if (digito(j)) {
                    std::string m; size_t mfim;
                    ler_inteiro(j, m, mfim);
                    if (m.size() <= 2 && valor_de(m) <= 59) {
                        minutos = valor_de(m);
                        j = mfim;
                    } else j = fim;  // nao era hora
                }
                if (j != fim) {
                    out += numero_extenso(valor) +
                           (valor == 1 ? " hora" : " horas");
                    if (minutos > 0)
                        out += " e " + numero_extenso(minutos) +
                               (minutos == 1 ? " minuto" : " minutos");
                    i = j;
                    continue;
                }
            }
            // Data d/m[/ano] (dia>12 ou com ano) ou fracao n/d.
            if (fim < texto.size() && texto[fim] == '/' && digito(fim + 1)) {
                std::string d2; size_t fim2;
                ler_inteiro(fim + 1, d2, fim2);
                long long v2 = valor_de(d2);
                long long ano = -1;
                size_t j = fim2;
                if (fim2 < texto.size() && texto[fim2] == '/' &&
                    digito(fim2 + 1)) {
                    std::string a; size_t afim;
                    ler_inteiro(fim2 + 1, a, afim);
                    ano = valor_de(a);
                    j = afim;
                }
                if (v2 >= 1 && v2 <= 12 && valor >= 1 && valor <= 31 &&
                    (valor > 12 || ano >= 0)) {
                    out += (valor == 1 ? "primeiro" : numero_extenso(valor));
                    out += " de ";
                    out += kMes[v2 - 1];
                    if (ano >= 0) out += " de " + numero_extenso(ano);
                    i = j;
                    continue;
                }
                static const char* kFrac[] = {"", "", "meio", "terço",
                    "quarto", "quinto", "sexto", "sétimo", "oitavo",
                    "nono", "décimo"};
                if (ano < 0 && v2 >= 2 && v2 <= 10 && valor >= 1 &&
                    valor < v2) {
                    out += numero_extenso(valor) + " " + kFrac[v2] +
                           (valor > 1 ? "s" : "");
                    i = fim2;
                    continue;
                }
            }
            // Ordinal: 1º / 1ª (UTF-8 C2 BA / C2 AA)
            if (fim + 1 < texto.size() &&
                static_cast<unsigned char>(texto[fim]) == 0xC2 &&
                (static_cast<unsigned char>(texto[fim + 1]) == 0xBA ||
                 static_cast<unsigned char>(texto[fim + 1]) == 0xAA)) {
                bool masc =
                    static_cast<unsigned char>(texto[fim + 1]) == 0xBA;
                static const char* kOrdM[] = {"", "primeiro", "segundo",
                    "terceiro", "quarto", "quinto", "sexto", "sétimo",
                    "oitavo", "nono", "décimo"};
                static const char* kOrdF[] = {"", "primeira", "segunda",
                    "terceira", "quarta", "quinta", "sexta", "sétima",
                    "oitava", "nona", "décima"};
                if (valor >= 1 && valor <= 10)
                    out += masc ? kOrdM[valor] : kOrdF[valor];
                else
                    out += numero_extenso(valor) + (masc ? "º" : "ª");
                i = fim + 2;
                continue;
            }
            // Numero generico com decimal por virgula.
            std::string decimal;
            size_t j = fim;
            if (j + 1 < texto.size() && texto[j] == ',' && digito(j + 1)) {
                ++j;
                while (digito(j)) decimal += texto[j++];
            }
            out += numero_extenso(valor);
            if (!decimal.empty()) {
                out += " vírgula";
                for (char d : decimal)
                    out += std::string(" ") + kDigito[d - '0'];
            }
            i = j;
        } else if (texto[i] == '-' && digito(i + 1) &&
                   (out.empty() || out.back() == ' ' ||
                    out.back() == '(' || out.back() == ',')) {
            out += "menos ";
            ++i;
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
        if (b == 's' && b1 == 'h') { add("ʃ", i); i += 2; continue; }  // show/shopee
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
            // Glide: i/u atono entre consoante e vogal final vira j/w
            // (historia, serie, farmacia, sergio, radio, video) em vez
            // de vogal cheia, que embolava a silaba. Condicoes p/ nao
            // quebrar hiato tonico (dia, tio, rua, maria, alegria):
            // exige vogal anterior na palavra e, em -ia/-ua, acento
            // anterior; hiatos frequentes estao nas excecoes.
            if ((b == 'i' || b == 'u') && ac == 0 && i > 0 &&
                !eh_vogal_base(base(i - 1)) &&
                (b1 == 'a' || b1 == 'e' || b1 == 'o') &&
                (i + 1 == n - 1 ||
                 (i + 2 == n - 1 && base(i + 2) == 's'))) {
                bool vogal_antes = false, acento_antes = false;
                for (int k = 0; k < i; ++k) {
                    if (eh_vogal_base(bases[k])) vogal_antes = true;
                    if (acento_de(letras[k]) == 1) acento_antes = true;
                }
                if (vogal_antes && (b1 != 'a' || acento_antes)) {
                    add(b == 'i' ? "j" : "w", i);
                    ++i;
                    continue;
                }
            }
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

// Siglas soletradas letra a letra (antes: "CPF" virava kpf sem vogal,
// "IA" virava iɐ). Nome da letra em IPA estilo espeak.
const std::map<uint32_t, std::string>& nome_letra() {
    static const std::map<uint32_t, std::string> m = {
        {'a', "ˈa"}, {'b', "bˈe"}, {'c', "sˈe"}, {'d', "dˈe"},
        {'e', "ˈe"}, {'f', "ˈɛfi"}, {'g', "ʒˈe"}, {'h', "ɐɡˈa"},
        {'i', "ˈi"}, {'j', "ʒˈɔtɐ"}, {'k', "kˈa"}, {'l', "ˈɛli"},
        {'m', "ˈɛmi"}, {'n', "ˈɛni"}, {'o', "ˈo"}, {'p', "pˈe"},
        {'q', "kˈe"}, {'r', "ˈɛxi"}, {'s', "ˈɛsi"}, {'t', "tˈe"},
        {'u', "ˈu"}, {'v', "vˈe"}, {'w', "dˈabliʊ"}, {'x', "ʃˈis"},
        {'y', "ˈipsilõ"}, {'z', "zˈe"}};
    return m;
}

// Siglas conhecidas soletradas em qualquer caixa (tecnicas/documento).
const std::set<std::string>& siglas_soletradas() {
    static const std::set<std::string> s = {
        "ia", "cpf", "rg", "tv", "pc", "usb", "gguf", "cpp", "api",
        "onnx", "html", "css", "gps", "wav", "cnpj", "cep", "ddd",
        "led", "hd", "ssd", "ram", "cpu", "gpu"};
    return s;
}

// Extensoes apos ponto: "luna.cpp" -> "luna ponto ce-pe-pe".
const std::set<std::string>& extensoes() {
    static const std::set<std::string> s = {
        "cpp", "h", "py", "gguf", "onnx", "wav", "mp3", "txt", "md",
        "json", "zip", "bin", "exe", "apk", "html", "css", "js"};
    return s;
}

bool eh_maiuscula(uint32_t cp) {
    return (cp >= 'A' && cp <= 'Z') || (cp >= 0xC0 && cp <= 0xDE && cp != 0xD7);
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
            // "luna.cpp": ponto vira palavra, extensao soletra abaixo.
            if (cp == '.') {
                std::string prox;
                for (size_t k = i + 1; k < cps.size() && base_de(cps[k]);
                     ++k)
                    prox += codificar(minuscula(cps[k]));
                if (extensoes().count(prox) && !toks.empty()) {
                    espaco();
                    auto pt = palavra_para_tokens("ponto");
                    toks.insert(toks.end(), pt.begin(), pt.end());
                    ++i;
                    continue;
                }
            }
            if (!toks.empty() && toks.back() == " ") toks.pop_back();
            // Colapsa "...", "!!", "?!" numa pausa so (a 1a manda).
            if (toks.empty() ||
                (toks.back() != "." && toks.back() != "," &&
                 toks.back() != "?" && toks.back() != "!" &&
                 toks.back() != ";" && toks.back() != ":"))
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
            // Sigla: conhecida, ou toda em maiusculas sem vogal
            // (CPF, TV, GGUF). Maiuscula com vogal fora da lista e
            // palavra gritada (NAO, LUNA): fonemiza normal.
            {
                auto cps_palavra = decodificar(palavra);
                bool todas_maiusc = cps_palavra.size() >= 2;
                bool tem_vogal = false;
                for (uint32_t c : cps_palavra) {
                    if (!eh_maiuscula(c)) todas_maiusc = false;
                    uint32_t b = base_de(c);
                    if (b == 'a' || b == 'e' || b == 'i' || b == 'o' ||
                        b == 'u')
                        tem_vogal = true;
                }
                if (siglas_soletradas().count(baixa) ||
                    (todas_maiusc && !tem_vogal)) {
                    for (uint32_t c : decodificar(baixa)) {
                        auto itl = nome_letra().find(base_de(c));
                        if (itl == nome_letra().end()) continue;
                        espaco();
                        auto pt = quebrar_excecao(itl->second);
                        toks.insert(toks.end(), pt.begin(), pt.end());
                    }
                    continue;
                }
            }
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
