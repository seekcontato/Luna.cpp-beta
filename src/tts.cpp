// tts.cpp — TTS formante pt-BR próprio (ver include/luna/tts.h).
// Pipeline: texto -> (expansão de números/símbolos) -> grafema->fonema
// (regras do português brasileiro) -> segmentos com duração/tônica ->
// fonte glotal (trem de pulsos) + ruído -> 3 ressonadores de formantes
// em cascata (estilo Klatt) -> PCM 16 bits. Sem modelo, sem dados externos,
// determinístico (mesmo texto = mesmo áudio), O(n) e leve p/ o A32.
#include "luna/tts.h"
#include "luna/tts_pos.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace luna::tts {
namespace {

constexpr double kPi = 3.14159265358979323846;

// ---------------------------------------------------------------- fonemas
enum class Tipo {
    Vogal, VogalNasal, FricSurda, FricSonora, PlosSurda, PlosSonora,
    NasalCons, Liquida, Glide, Flap, Pausa
};

struct InfoFonema {
    Tipo tipo;
    float f1, f2, f3;      // formantes (Hz) — valores clássicos p/ vogais pt
    float bw;              // largura de banda base dos ressonadores
    float amp;             // amplitude relativa
    int   dur_ms;          // duração base
    float ruido_hz;        // centro do ruído (fricativas/explosão)
    float ruido_amp;
    float ruido_q;
};

// clang-format off
const std::map<std::string, InfoFonema>& tabela() {
    static const std::map<std::string, InfoFonema> t = {
        // vogais orais
        {"a",  {Tipo::Vogal, 730,1090,2440, 90, 1.00f, 85,    0,0,0}},
        {"ɐ",  {Tipo::Vogal, 600,1100,2400, 90, 0.85f, 65,    0,0,0}},
        {"e",  {Tipo::Vogal, 530,1840,2480, 90, 0.95f, 80,    0,0,0}},
        {"ɛ",  {Tipo::Vogal, 610,1700,2500, 90, 0.95f, 85,    0,0,0}},
        {"i",  {Tipo::Vogal, 270,2290,3010, 70, 0.85f, 75,    0,0,0}},
        {"o",  {Tipo::Vogal, 570, 840,2410, 90, 0.95f, 80,    0,0,0}},
        {"ɔ",  {Tipo::Vogal, 590, 900,2450, 90, 0.95f, 85,    0,0,0}},
        {"u",  {Tipo::Vogal, 300, 870,2240, 80, 0.85f, 75,    0,0,0}},
        // vogais nasais (banda mais larga = abafamento nasal)
        {"ã",  {Tipo::VogalNasal, 650,1050,2400, 160, 0.90f, 95, 0,0,0}},
        {"ẽ",  {Tipo::VogalNasal, 500,1750,2450, 160, 0.90f, 90, 0,0,0}},
        {"ĩ",  {Tipo::VogalNasal, 300,2100,2900, 140, 0.85f, 85, 0,0,0}},
        {"õ",  {Tipo::VogalNasal, 520, 850,2400, 160, 0.90f, 95, 0,0,0}},
        {"ũ",  {Tipo::VogalNasal, 320, 800,2250, 150, 0.85f, 85, 0,0,0}},
        // plosivas (fechamento + explosão; formantes = locus de transição)
        {"p",  {Tipo::PlosSurda,  400,1100,2400, 120, 0.0f, 85, 1200,0.55f,0.8f}},
        {"b",  {Tipo::PlosSonora, 400,1100,2400, 120, 0.35f,80, 1200,0.35f,0.8f}},
        {"t",  {Tipo::PlosSurda,  400,1700,2600, 120, 0.0f, 85, 3500,0.60f,0.9f}},
        {"d",  {Tipo::PlosSonora, 400,1700,2600, 120, 0.35f,80, 3500,0.35f,0.9f}},
        {"k",  {Tipo::PlosSurda,  400,2300,3000, 120, 0.0f, 90, 2300,0.60f,0.9f}},
        {"g",  {Tipo::PlosSonora, 400,2300,3000, 120, 0.35f,85, 2300,0.35f,0.9f}},
        // africadas da palatalização pt-BR: t/d antes de i (gente, dia)
        {"tʃ", {Tipo::PlosSurda,  400,2000,2800, 140, 0.0f,130, 3500,0.75f,0.7f}},
        {"dʒ", {Tipo::PlosSonora, 400,2000,2800, 140, 0.35f,120,3000,0.55f,0.7f}},
        // fricativas
        {"f",  {Tipo::FricSurda,  500,1500,2500, 200, 0.0f, 95, 5500,0.34f,0.6f}},
        {"v",  {Tipo::FricSonora, 500,1300,2400, 200, 0.45f,85, 4500,0.26f,0.6f}},
        {"s",  {Tipo::FricSurda,  500,1500,2500, 200, 0.0f,105, 6500,0.85f,0.9f}},
        {"z",  {Tipo::FricSonora, 500,1500,2500, 200, 0.50f,95, 5500,0.55f,0.9f}},
        {"ʃ",  {Tipo::FricSurda,  500,1800,2600, 200, 0.0f,110, 3500,0.85f,0.7f}},
        {"ʒ",  {Tipo::FricSonora, 500,1800,2600, 200, 0.50f,100,3000,0.55f,0.7f}},
        {"ʁ",  {Tipo::FricSonora, 500,1200,2400, 220, 0.40f,95, 1400,0.45f,0.6f}},
        // nasais consonantais / líquidas / glides / flap
        {"m",  {Tipo::NasalCons, 250,1000,2400, 140, 0.55f, 75, 0,0,0}},
        {"n",  {Tipo::NasalCons, 250,1400,2500, 140, 0.55f, 70, 0,0,0}},
        {"ɲ",  {Tipo::NasalCons, 300,2200,2900, 140, 0.55f, 80, 0,0,0}},
        {"l",  {Tipo::Liquida,   350,1200,2600, 110, 0.80f, 65, 0,0,0}},
        {"ʎ",  {Tipo::Liquida,   300,2300,3000, 110, 0.80f, 80, 0,0,0}},
        {"ɾ",  {Tipo::Flap,      400,1300,2500, 130, 0.70f, 38, 0,0,0}},
        {"w",  {Tipo::Glide,     300, 700,2200, 110, 0.85f, 55, 0,0,0}},
        {"j",  {Tipo::Glide,     280,2300,3000, 110, 0.85f, 55, 0,0,0}},
    };
    return t;
}
// clang-format on

struct Fonema {
    std::string ipa;       // "" = pausa
    bool tonica = false;
    float escala_dur = 1.0f;
    int pausa_ms = 0;      // >0 quando ipa vazio
    int letra = -1;        // índice da letra de origem (p/ tônica)
};

bool eh_vogal_ipa(const std::string& s) {
    auto it = tabela().find(s);
    return it != tabela().end() &&
           (it->second.tipo == Tipo::Vogal || it->second.tipo == Tipo::VogalNasal);
}

// ---------------------------------------------------------------- UTF-8
std::vector<uint32_t> decodificar_utf8(const std::string& s) {
    std::vector<uint32_t> out;
    for (size_t i = 0; i < s.size();) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        uint32_t cp = c;
        int n = 1;
        if (c >= 0xF0) { cp = c & 0x07; n = 4; }
        else if (c >= 0xE0) { cp = c & 0x0F; n = 3; }
        else if (c >= 0xC0) { cp = c & 0x1F; n = 2; }
        bool ok = n == 1 || i + n <= s.size();
        for (int k = 1; ok && k < n; ++k) {
            unsigned char cc = static_cast<unsigned char>(s[i + k]);
            if ((cc & 0xC0) != 0x80) ok = false;
            else cp = (cp << 6) | (cc & 0x3F);
        }
        if (!ok) { cp = c; n = 1; }
        out.push_back(cp);
        i += static_cast<size_t>(n);
    }
    return out;
}

uint32_t minuscula(uint32_t cp) {
    if (cp >= 'A' && cp <= 'Z') return cp + 32;
    if (cp >= 0xC0 && cp <= 0xDE && cp != 0xD7) return cp + 32;  // À..Þ -> à..þ
    return cp;
}

// letra base sem acento: 'a'..'z', ou 0xE7 (ç), ou 0 se não for letra latina
uint32_t base_letra(uint32_t cp) {
    cp = minuscula(cp);
    if (cp >= 'a' && cp <= 'z') return cp;
    if (cp == 0xE7) return cp;                                   // ç
    if (cp >= 0xE0 && cp <= 0xE5) return 'a';                    // àáâãäå
    if (cp >= 0xE8 && cp <= 0xEB) return 'e';                    // èéêë
    if (cp >= 0xEC && cp <= 0xEF) return 'i';                    // ìíîï
    if (cp >= 0xF2 && cp <= 0xF6) return 'o';                    // òóôõö
    if (cp >= 0xF9 && cp <= 0xFC) return 'u';                    // ùúûü
    if (cp == 0xFD || cp == 0xFF) return 'i';                    // ýÿ
    if (cp == 0xF1) return 'n';                                  // ñ
    return 0;
}

// 0 = sem acento, 1 = agudo/circunflexo/grave (marca tônica), 2 = til (nasal)
int acento(uint32_t cp) {
    cp = minuscula(cp);
    if (cp == 0xE3 || cp == 0xF5) return 2;                      // ã õ
    if ((cp >= 0xE0 && cp <= 0xE2) || (cp >= 0xE8 && cp <= 0xEA) ||
        (cp >= 0xEC && cp <= 0xEE) || (cp >= 0xF2 && cp <= 0xF4) ||
        (cp >= 0xF9 && cp <= 0xFB) || cp == 0xFD) return 1;
    return 0;
}

bool eh_vogal_letra(uint32_t base) {
    return base == 'a' || base == 'e' || base == 'i' || base == 'o' || base == 'u';
}

// ------------------------------------------------------- números por extenso
std::string numero_extenso(long long n) {
    static const char* un[] = {"zero","um","dois","três","quatro","cinco","seis","sete","oito","nove"};
    static const char* dez19[] = {"dez","onze","doze","treze","quatorze","quinze",
                                  "dezesseis","dezessete","dezoito","dezenove"};
    static const char* dez[] = {"","","vinte","trinta","quarenta","cinquenta",
                                "sessenta","setenta","oitenta","noventa"};
    static const char* cen[] = {"","cento","duzentos","trezentos","quatrocentos","quinhentos",
                                "seiscentos","setecentos","oitocentos","novecentos"};
    if (n < 0) return "menos " + numero_extenso(-n);
    if (n < 10) return un[n];
    if (n < 20) return dez19[n - 10];
    if (n < 100) {
        std::string s = dez[n / 10];
        if (n % 10) s += " e " + std::string(un[n % 10]);
        return s;
    }
    if (n < 1000) {
        if (n == 100) return "cem";
        std::string s = cen[n / 100];
        if (n % 100) s += " e " + numero_extenso(n % 100);
        return s;
    }
    if (n < 1000000) {
        long long mil = n / 1000, resto = n % 1000;
        std::string s = (mil == 1) ? "mil" : numero_extenso(mil) + " mil";
        if (resto) s += (resto < 100 ? " e " : " ") + numero_extenso(resto);
        return s;
    }
    long long mi = n / 1000000, resto = n % 1000000;
    std::string s = numero_extenso(mi) + (mi == 1 ? " milhão" : " milhões");
    if (resto) s += " " + numero_extenso(resto);
    return s;
}

// Expande dígitos e símbolos p/ palavras; mantém pontuação p/ pausas.
std::string expandir(const std::string& texto) {
    auto cps = decodificar_utf8(texto);
    std::string out;
    auto anexar = [&](const std::string& s) { out += s; };
    for (size_t i = 0; i < cps.size();) {
        uint32_t cp = cps[i];
        if (cp >= '0' && cp <= '9') {
            long long n = 0;
            int digitos = 0;
            while (i < cps.size() && cps[i] >= '0' && cps[i] <= '9' && digitos < 12) {
                n = n * 10 + (cps[i] - '0');
                ++i; ++digitos;
            }
            // decimal simples: "3,5" / "3.5" -> "três vírgula cinco"
            if (i + 1 < cps.size() && (cps[i] == ',' || cps[i] == '.') &&
                cps[i + 1] >= '0' && cps[i + 1] <= '9') {
                anexar(" " + numero_extenso(n) + " vírgula");
                ++i;
                while (i < cps.size() && cps[i] >= '0' && cps[i] <= '9') {
                    anexar(" " + numero_extenso(cps[i] - '0'));
                    ++i;
                }
            } else {
                anexar(" " + numero_extenso(n) + " ");
            }
            continue;
        }
        ++i;
        switch (cp) {
            case '%': anexar(" por cento "); break;
            case '+': anexar(" mais "); break;
            case '=': anexar(" igual "); break;
            case '@': anexar(" arroba "); break;
            case '&': anexar(" e "); break;
            case '$': anexar(" reais "); break;
            default: {  // re-codifica o codepoint em UTF-8
                char buf[4]; int n = 0;
                if (cp < 0x80) buf[n++] = static_cast<char>(cp);
                else if (cp < 0x800) {
                    buf[n++] = static_cast<char>(0xC0 | (cp >> 6));
                    buf[n++] = static_cast<char>(0x80 | (cp & 0x3F));
                } else if (cp < 0x10000) {
                    buf[n++] = static_cast<char>(0xE0 | (cp >> 12));
                    buf[n++] = static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
                    buf[n++] = static_cast<char>(0x80 | (cp & 0x3F));
                } else {
                    buf[n++] = static_cast<char>(0xF0 | (cp >> 18));
                    buf[n++] = static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
                    buf[n++] = static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
                    buf[n++] = static_cast<char>(0x80 | (cp & 0x3F));
                }
                out.append(buf, buf + n);
            }
        }
    }
    return out;
}

// ------------------------------------------------- grafema -> fonema (pt-BR)
// Regras (aproximação honesta, sem dicionário de exceções):
//  ch->ʃ  lh->ʎ  nh->ɲ  rr->ʁ  ss->s  sc+e/i->s  ç->s  c+e/i->s senão k
//  g+e/i->ʒ senão g;  gu/qu+e/i: u mudo; gu/qu+a/o: g/k+w
//  x->ʃ (ex+vogal->z);  s entre vogais->z;  h mudo;  j->ʒ
//  r inicial/pos n,l,s ->ʁ; r entre vogais/final ->ɾ
//  l final/antes de consoante ->w;  m/n final/antes de consoante nasaliza a vogal
//  ditongos ai ei oi au eu ou -> vogal+glide; ão ãe õe -> vogal nasal+glide
//  e/o átonos finais -> i/u; a átono final -> ɐ; é->ɛ ó->ɔ ê->e ô->o â->ɐ
//  tônica: acento gráfico; senão penúltima vogal se termina em a/e/o(+s)/am/em,
//          última nos demais casos (regra geral do pt).
std::vector<Fonema> palavra_para_fonemas(const std::vector<uint32_t>& letras) {
    const int n = static_cast<int>(letras.size());
    std::vector<Fonema> f;
    auto base = [&](int i) -> uint32_t {
        return (i >= 0 && i < n) ? base_letra(letras[static_cast<size_t>(i)]) : 0;
    };
    auto add = [&](const char* ipa, int letra, float escala = 1.0f) {
        Fonema x; x.ipa = ipa; x.letra = letra; x.escala_dur = escala;
        f.push_back(std::move(x));
    };
    auto nasalizar_anterior = [&]() {
        for (int k = static_cast<int>(f.size()) - 1; k >= 0; --k) {
            const std::string& s = f[static_cast<size_t>(k)].ipa;
            if (s == "a" || s == "ɐ") { f[static_cast<size_t>(k)].ipa = "ã"; return; }
            if (s == "e" || s == "ɛ") { f[static_cast<size_t>(k)].ipa = "ẽ"; return; }
            if (s == "i") { f[static_cast<size_t>(k)].ipa = "ĩ"; return; }
            if (s == "o" || s == "ɔ") { f[static_cast<size_t>(k)].ipa = "õ"; return; }
            if (s == "u") { f[static_cast<size_t>(k)].ipa = "ũ"; return; }
            if (eh_vogal_ipa(s)) return;  // já nasal
        }
    };

    for (int i = 0; i < n;) {
        uint32_t b = base(i), b1 = base(i + 1);
        uint32_t cp = minuscula(letras[static_cast<size_t>(i)]);
        // dígrafos
        if (b == 'c' && b1 == 'h') { add("ʃ", i); i += 2; continue; }
        if (b == 'l' && b1 == 'h') { add("ʎ", i); i += 2; continue; }
        if (b == 'n' && b1 == 'h') { add("ɲ", i); i += 2; continue; }
        if (b == 'r' && b1 == 'r') { add("ʁ", i); i += 2; continue; }
        if (b == 's' && b1 == 's') { add("s", i); i += 2; continue; }
        if (b == 's' && b1 == 'c' && (base(i + 2) == 'e' || base(i + 2) == 'i')) {
            add("s", i); i += 2; continue;
        }
        if ((b == 'g' || b == 'q') && b1 == 'u') {
            uint32_t b2 = base(i + 2);
            add(b == 'g' ? "g" : "k", i);
            if (b2 == 'a' || b2 == 'o') add("w", i + 1, 0.8f);  // quase, água
            i += 2; continue;  // u mudo antes de e/i (guerra, queijo)
        }
        if (b == 'h') { ++i; continue; }                        // h mudo
        if (cp == 0xE7) { add("s", i); ++i; continue; }         // ç
        if (b == 'c') { add((b1 == 'e' || b1 == 'i') ? "s" : "k", i); ++i; continue; }
        if (b == 'g') { add((b1 == 'e' || b1 == 'i') ? "ʒ" : "g", i); ++i; continue; }
        if (b == 'j') { add("ʒ", i); ++i; continue; }
        if (b == 'x') {
            bool ex_vogal = i >= 1 && base(i - 1) == 'e' && eh_vogal_letra(b1) && i == 1;
            add(ex_vogal ? "z" : "ʃ", i); ++i; continue;        // exame / caixa
        }
        if (b == 's') {
            bool entre_vogais = eh_vogal_letra(base(i - 1)) && eh_vogal_letra(b1);
            bool antes_sonora = b1=='b'||b1=='d'||b1=='g'||b1=='v'||b1=='m'||
                                b1=='n'||b1=='l'||b1=='r'||b1=='j'||b1=='z';
            add((entre_vogais || antes_sonora) ? "z" : "s", i); ++i; continue;
        }
        if (b == 'z') { add(i == n - 1 ? "s" : "z", i); ++i; continue; }
        if (b == 'r') {
            uint32_t ant = base(i - 1);
            if (i == 0 || ant == 'n' || ant == 'l' || ant == 's') add("ʁ", i);
            else add("ɾ", i, i == n - 1 ? 0.7f : 1.0f);
            ++i; continue;
        }
        if (b == 'l') {
            if (i == n - 1 || !eh_vogal_letra(b1)) add("w", i, 0.9f);  // sol, alto
            else add("l", i);
            ++i; continue;
        }
        if (b == 'm' || b == 'n') {
            if (eh_vogal_letra(b1)) add(b == 'm' ? "m" : "n", i);
            else nasalizar_anterior();  // campo, canto, fim, também
            ++i; continue;
        }
        if (eh_vogal_letra(b)) {
            int ac = acento(letras[static_cast<size_t>(i)]);
            bool ultima = (i == n - 1) || (i == n - 2 && base(i + 1) == 's');
            const char* v = nullptr;
            if (ac == 2) v = (b == 'a') ? "ã" : "õ";                       // ã õ
            else if (cp == 0xE1 || cp == 0xE0) v = "a";                    // á à
            else if (cp == 0xE2) v = "ɐ";                                  // â
            else if (cp == 0xE9) v = "ɛ";                                  // é
            else if (cp == 0xEA) v = "e";                                  // ê
            else if (cp == 0xED) v = "i";                                  // í
            else if (cp == 0xF3) v = "ɔ";                                  // ó
            else if (cp == 0xF4) v = "o";                                  // ô
            else if (cp == 0xFA) v = "u";                                  // ú
            else if (b == 'a') v = ultima && n > 1 ? "ɐ" : "a";
            else if (b == 'e') v = (ultima || n == 1) ? "i" : "e";         // "e" -> i
            else if (b == 'i') v = "i";
            else if (b == 'o') v = ultima && n > 1 ? "u" : "o";
            else v = "u";
            add(v, i);
            // ditongo: vogal + i/u átono (ou ão/ãe/õe) vira glide
            if (b1 == 'i' || b1 == 'u' || (ac == 2 && (b1 == 'o' || b1 == 'e'))) {
                bool glide_ok = acento(letras[static_cast<size_t>(i + 1)]) == 0 &&
                                !eh_vogal_letra(base(i + 2));
                // hiato comum: "ainda", "saúde" já têm acento; "ruim" fica ditongo (ok)
                if (glide_ok && !(b == 'i' && b1 == 'u' && i + 2 < n)) {
                    add((b1 == 'i' || b1 == 'e') ? "j" : "w", i + 1, 0.85f);
                    i += 2; continue;
                }
            }
            ++i; continue;
        }
        if (b == 't' || b == 'd') {
            // palatalização: ti/di e te/de finais viram tʃi/dʒi (gente, dia)
            bool palatal = b1 == 'i' || (b1 == 'e' && i + 1 == n - 1);
            if (palatal) add(b == 't' ? "tʃ" : "dʒ", i);
            else add(b == 't' ? "t" : "d", i);
            ++i; continue;
        }
        // demais consoantes simples
        switch (b) {
            case 'b': add("b", i); break;
            case 'f': add("f", i); break;
            case 'k': add("k", i); break;
            case 'p': add("p", i); break;
            case 't': add("t", i); break;
            case 'v': add("v", i); break;
            case 'w': add("w", i); break;
            case 'y': add("i", i); break;
            default: break;  // letra desconhecida: ignora
        }
        ++i;
    }

    // ---- tônica
    std::vector<int> vogais;
    for (int k = 0; k < static_cast<int>(f.size()); ++k)
        if (eh_vogal_ipa(f[static_cast<size_t>(k)].ipa)) vogais.push_back(k);
    if (!vogais.empty()) {
        int alvo = -1;
        for (int k : vogais) {
            int lt = f[static_cast<size_t>(k)].letra;
            if (lt >= 0 && acento(letras[static_cast<size_t>(lt)]) == 1) { alvo = k; break; }
        }
        if (alvo < 0) {
            uint32_t ult = base(n - 1), pen = base(n - 2);
            // ã/õ/ão/ãe/õe no fim = oxítona (manhã, coração, irmão)
            bool nasal_final = acento(letras[static_cast<size_t>(n - 1)]) == 2 ||
                               (n >= 2 && acento(letras[static_cast<size_t>(n - 2)]) == 2);
            bool paroxitona = !nasal_final &&
                              (ult == 'a' || ult == 'e' || ult == 'o' ||
                              (ult == 's' && (pen == 'a' || pen == 'e' || pen == 'o')) ||
                              (ult == 'm' && (pen == 'a' || pen == 'e')));
            alvo = (paroxitona && vogais.size() >= 2) ? vogais[vogais.size() - 2]
                                                      : vogais.back();
        }
        f[static_cast<size_t>(alvo)].tonica = true;
        // redução vocálica: a átono vira ɐ (manhã, computador, banana)
        for (auto& x : f)
            if (!x.tonica && x.ipa == "a") x.ipa = "ɐ";
        // vogal final átona encurta
        int ult_v = vogais.back();
        if (ult_v != alvo) f[static_cast<size_t>(ult_v)].escala_dur *= 0.7f;
    }
    return f;
}

struct TextoFonemas {
    std::vector<Fonema> fonemas;
    bool pergunta = false;
    bool exclamacao = false;
};

TextoFonemas texto_para_lista(const std::string& texto) {
    TextoFonemas r;
    auto cps = decodificar_utf8(expandir(texto));
    std::vector<uint32_t> palavra;
    auto despejar_palavra = [&]() {
        if (palavra.empty()) return;
        // abreviaturas frequentes
        std::string w;
        for (uint32_t cp : palavra) {
            uint32_t b = base_letra(cp);
            if (b && b < 128) w += static_cast<char>(b);
        }
        static const std::map<std::string, std::string> abrev = {
            {"sr", "senhor"}, {"sra", "senhora"}, {"dr", "doutor"},
            {"dra", "doutora"}, {"etc", "etcétera"}, {"vc", "você"},
            {"tb", "também"}, {"pq", "porque"}, {"hj", "hoje"},
        };
        auto it = abrev.find(w);
        std::vector<Fonema> f = (it != abrev.end())
            ? palavra_para_fonemas(decodificar_utf8(it->second))
            : palavra_para_fonemas(palavra);
        r.fonemas.insert(r.fonemas.end(), f.begin(), f.end());
        palavra.clear();
    };
    auto pausa = [&](int ms) {
        if (r.fonemas.empty()) return;
        if (!r.fonemas.back().ipa.empty()) {
            Fonema p; p.pausa_ms = ms; r.fonemas.push_back(p);
        } else if (r.fonemas.back().pausa_ms < ms) {
            r.fonemas.back().pausa_ms = ms;
        }
    };
    for (uint32_t cp : cps) {
        if (base_letra(cp) != 0) { palavra.push_back(cp); continue; }
        despejar_palavra();
        switch (cp) {
            case ',': case ';': case ':': pausa(190); break;
            case '.': pausa(340); break;
            case '!': pausa(340); r.exclamacao = true; break;
            case '?': pausa(340); r.pergunta = true; break;
            case '\n': pausa(260); break;
            case ' ': case '\t': pausa(35); break;
            default: break;  // aspas, parênteses, hífen: sem pausa extra
        }
    }
    despejar_palavra();
    // tira pausa final longa -> mantém só um respiro curto
    if (!r.fonemas.empty() && r.fonemas.back().ipa.empty())
        r.fonemas.back().pausa_ms = std::min(r.fonemas.back().pausa_ms, 120);
    return r;
}

}  // namespace

std::string texto_para_fonemas(const std::string& texto) {
    auto tf = texto_para_lista(texto);
    std::string out;
    const auto& f = tf.fonemas;
    // ˈ antes do ataque da sílaba tônica: recua sobre as consoantes que
    // precedem a vogal tônica até a vogal/glide/pausa anterior.
    std::vector<bool> marca(f.size(), false);
    for (size_t k = 0; k < f.size(); ++k) {
        if (!f[k].tonica) continue;
        size_t j = k;
        while (j > 0 && !f[j - 1].ipa.empty() && !eh_vogal_ipa(f[j - 1].ipa) &&
               f[j - 1].ipa != "w" && f[j - 1].ipa != "j")
            --j;
        marca[j] = true;
    }
    for (size_t k = 0; k < f.size(); ++k) {
        if (f[k].ipa.empty()) {
            if (f[k].pausa_ms >= 150) out += " | ";
            else if (!out.empty() && out.back() != ' ') out += ' ';
            continue;
        }
        if (marca[k]) out += "ˈ";
        out += f[k].ipa;
    }
    // limpa espaços duplicados nas pontas
    while (!out.empty() && out.front() == ' ') out.erase(out.begin());
    while (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}

namespace {

// ------------------------------------------------------------- síntese
struct Segmento {
    const InfoFonema* info = nullptr;  // nullptr = pausa
    double dur_s = 0.0;
    bool tonica = false;
    int fase = 0;  // plosiva: 1 = fechamento, 2 = explosão/aspiração
};

struct Ressonador {
    double y1 = 0, y2 = 0;
    double passo(double x, double freq, double bw, double sr) {
        double R = std::exp(-kPi * bw / sr);
        double B = 2.0 * R * std::cos(2.0 * kPi * freq / sr);
        double C = -R * R;
        double A = 1.0 - R;  // ganho de entrada ~normaliza o pico
        double y = A * x + B * y1 + C * y2;
        y2 = y1; y1 = y;
        return y;
    }
};

struct PassaBanda {  // biquad RBJ p/ ruído de fricativa
    double x1 = 0, x2 = 0, y1 = 0, y2 = 0;
    double b0 = 0, b2 = 0, a1 = 0, a2 = 0;
    void ajustar(double fc, double q, double sr) {
        fc = std::min(fc, sr * 0.45);
        double w = 2.0 * kPi * fc / sr;
        double alpha = std::sin(w) / (2.0 * std::max(0.3, q));
        double a0 = 1.0 + alpha;
        b0 = alpha / a0; b2 = -alpha / a0;
        a1 = -2.0 * std::cos(w) / a0;
        a2 = (1.0 - alpha) / a0;
    }
    double passo(double x) {
        double y = b0 * x + b2 * x2 - a1 * y1 - a2 * y2;
        x2 = x1; x1 = x; y2 = y1; y1 = y;
        return y;
    }
};

struct Ruido {  // LCG determinístico: mesmo texto -> mesmo áudio
    uint32_t estado = 0x1234567u;
    double passo() {
        estado = estado * 1664525u + 1013904223u;
        return static_cast<double>((estado >> 9) & 0x7FFFFF) / 4194304.0 - 1.0;
    }
};

double suavizar(double atual, double alvo, double alpha) {
    return atual + alpha * (alvo - atual);
}

}  // namespace

AudioFala SintetizadorFormante::sintetizar(const std::string& texto,
                                           const OpcoesFala& op) {
    AudioFala audio;
    audio.taxa_amostragem = std::clamp(op.taxa_amostragem, 8000, 48000);
    const double sr = audio.taxa_amostragem;
    const double velocidade = std::clamp(static_cast<double>(op.velocidade), 0.4, 3.0);
    const double f0_base = std::clamp(static_cast<double>(op.tom_hz), 60.0, 400.0);

    auto tf = texto_para_lista(texto);

    // fonemas -> segmentos (plosiva vira fechamento + explosão)
    std::vector<Segmento> segs;
    double dur_total = 0.0;
    for (const auto& f : tf.fonemas) {
        if (f.ipa.empty()) {
            Segmento s; s.dur_s = f.pausa_ms / 1000.0 / velocidade;
            segs.push_back(s); dur_total += s.dur_s;
            continue;
        }
        auto it = tabela().find(f.ipa);
        if (it == tabela().end()) continue;
        double dur = it->second.dur_ms / 1000.0 * f.escala_dur / velocidade;
        if (f.tonica) dur *= 1.35;
        if (it->second.tipo == Tipo::PlosSurda || it->second.tipo == Tipo::PlosSonora) {
            Segmento fecha; fecha.info = &it->second; fecha.dur_s = dur * 0.62;
            fecha.fase = 1; fecha.tonica = f.tonica;
            Segmento explode; explode.info = &it->second; explode.dur_s = dur * 0.38;
            explode.fase = 2; explode.tonica = f.tonica;
            segs.push_back(fecha); segs.push_back(explode);
        } else {
            Segmento s; s.info = &it->second; s.dur_s = dur; s.tonica = f.tonica;
            segs.push_back(s);
        }
        dur_total += dur;
    }
    if (segs.empty() || dur_total <= 0.0) return audio;  // texto sem fala

    const size_t total = static_cast<size_t>(dur_total * sr) + 1;
    std::vector<double> bruto(total, 0.0);

    Ressonador r1, r2, r3;
    PassaBanda banda;
    Ruido ruido;
    // estado suavizado (coarticulação: formantes deslizam entre fonemas)
    double f1 = 500, f2 = 1500, f3 = 2500, bw = 100;
    double amp_voz = 0, amp_ruido = 0, ruido_hz = 4000, ruido_q = 0.8;
    double f0 = f0_base, fase = 0.0;
    const double a_form = 1.0 - std::exp(-1.0 / (0.014 * sr));  // ~14 ms
    const double a_amp  = 1.0 - std::exp(-1.0 / (0.007 * sr));  // ~7 ms
    const double a_f0   = 1.0 - std::exp(-1.0 / (0.030 * sr));  // ~30 ms

    size_t idx = 0;
    double t_seg = 0.0;
    for (size_t si = 0; si < segs.size() && idx < total; ++si) {
        const Segmento& s = segs[si];
        const size_t n_amostras =
            std::min(total - idx, static_cast<size_t>(s.dur_s * sr) + 1);
        // alvos do segmento
        double t_f1 = f1, t_f2 = f2, t_f3 = f3, t_bw = bw;
        double t_voz = 0, t_ruido = 0;
        if (s.info) {
            t_f1 = s.info->f1; t_f2 = s.info->f2; t_f3 = s.info->f3;
            t_bw = s.info->bw;
            if (s.fase == 1) {           // fechamento da plosiva
                t_voz = s.info->amp;     // surda: 0 (silêncio); sonora: murmúrio
                t_ruido = 0;
            } else if (s.fase == 2) {    // explosão + aspiração
                t_voz = 0;
                t_ruido = s.info->ruido_amp;
                ruido_hz = s.info->ruido_hz; ruido_q = s.info->ruido_q;
            } else {
                t_voz = s.info->amp;
                t_ruido = s.info->ruido_amp;
                if (s.info->ruido_hz > 0) {
                    ruido_hz = s.info->ruido_hz; ruido_q = s.info->ruido_q;
                }
            }
        }
        banda.ajustar(ruido_hz, ruido_q, sr);
        for (size_t k = 0; k < n_amostras; ++k, ++idx) {
            double progresso = dur_total > 0 ? t_seg / dur_total : 0.0;
            // contorno de entonação: declinação geral; pergunta sobe no fim
            double contorno = 1.07 - 0.19 * progresso;
            if (tf.pergunta && progresso > 0.72)
                contorno += 0.38 * (progresso - 0.72) / 0.28;
            if (tf.exclamacao) contorno *= 1.08;
            double f0_alvo = f0_base * contorno * (s.tonica ? 1.13 : 1.0);
            f0 = suavizar(f0, f0_alvo, a_f0);

            f1 = suavizar(f1, t_f1, a_form);
            f2 = suavizar(f2, t_f2, a_form);
            f3 = suavizar(f3, t_f3, a_form);
            bw = suavizar(bw, t_bw, a_form);
            amp_voz = suavizar(amp_voz, t_voz, a_amp);
            amp_ruido = suavizar(amp_ruido, t_ruido, a_amp);

            // fonte glotal: trem de pulsos (o "robô" mora aqui, assumido)
            fase += f0 / sr;
            double excitacao = 0.0;
            if (fase >= 1.0) { fase -= 1.0; excitacao = 1.0; }
            double voz = r1.passo(excitacao, f1, bw, sr);
            voz = r2.passo(voz, f2, bw * 1.4, sr);
            voz = r3.passo(voz, f3, bw * 1.9, sr);
            double n = ruido.passo();
            double fric = banda.passo(n);
            bruto[idx] = amp_voz * voz * 6.0 + amp_ruido * fric * 1.6 +
                         amp_voz * 0.015 * n;  // sopro leve junto da voz
            t_seg += 1.0 / sr;
        }
    }

    // fade in/out de 5 ms (sem clique) + normaliza pico p/ 0.85 (sem clipar)
    const size_t fade = std::min<size_t>(total / 2, static_cast<size_t>(0.005 * sr));
    for (size_t i = 0; i < fade; ++i) {
        double g = static_cast<double>(i) / static_cast<double>(fade);
        bruto[i] *= g;
        bruto[total - 1 - i] *= g;
    }
    double pico = 0.0;
    for (double v : bruto) pico = std::max(pico, std::abs(v));
    double ganho = pico > 1e-9 ? 0.85 / pico : 0.0;
    audio.amostras.resize(total);
    for (size_t i = 0; i < total; ++i) {
        // compressão suave (tanh): levanta o volume médio sem clipar
        double v = std::tanh(1.6 * bruto[i] * ganho) / std::tanh(1.6 * 0.85) * 0.85;
        v = std::clamp(v, -1.0, 1.0);
        audio.amostras[i] = static_cast<int16_t>(std::lround(v * 32767.0));
    }
    // DC-block + loudness consistente entre frases (ver luna/tts_pos.h):
    // a normalização por pico acima deixava "oi" 3,3x mais alto que uma
    // frase normal e vogal sustentada com offset DC.
    pos_processar_fala(audio);
    return audio;
}

AudioFala sintetizar_fala(const std::string& texto, const OpcoesFala& opcoes) {
    SintetizadorFormante motor;
    return motor.sintetizar(texto, opcoes);
}

// ------------------------------------------------------------------- WAV
bool escrever_wav(const std::string& caminho, const AudioFala& audio,
                  std::string* erro) {
    std::FILE* fp = std::fopen(caminho.c_str(), "wb");
    if (!fp) {
        if (erro) *erro = "não consegui abrir '" + caminho + "' para escrever";
        return false;
    }
    const uint32_t taxa = static_cast<uint32_t>(audio.taxa_amostragem);
    const uint32_t dados = static_cast<uint32_t>(audio.amostras.size() * 2);
    auto u32 = [&](uint32_t v) {
        unsigned char b[4] = {static_cast<unsigned char>(v),
                              static_cast<unsigned char>(v >> 8),
                              static_cast<unsigned char>(v >> 16),
                              static_cast<unsigned char>(v >> 24)};
        std::fwrite(b, 1, 4, fp);
    };
    auto u16 = [&](uint16_t v) {
        unsigned char b[2] = {static_cast<unsigned char>(v),
                              static_cast<unsigned char>(v >> 8)};
        std::fwrite(b, 1, 2, fp);
    };
    std::fwrite("RIFF", 1, 4, fp); u32(36 + dados);
    std::fwrite("WAVE", 1, 4, fp);
    std::fwrite("fmt ", 1, 4, fp); u32(16);
    u16(1);            // PCM
    u16(1);            // mono
    u32(taxa);
    u32(taxa * 2);     // bytes/s
    u16(2);            // block align
    u16(16);           // bits
    std::fwrite("data", 1, 4, fp); u32(dados);
    // amostras em little-endian explícito (x86/ARM são LE, mas não assumo)
    std::vector<unsigned char> buf;
    buf.reserve(audio.amostras.size() * 2);
    for (int16_t s : audio.amostras) {
        uint16_t u = static_cast<uint16_t>(s);
        buf.push_back(static_cast<unsigned char>(u));
        buf.push_back(static_cast<unsigned char>(u >> 8));
    }
    bool ok = buf.empty() ||
              std::fwrite(buf.data(), 1, buf.size(), fp) == buf.size();
    ok = (std::fclose(fp) == 0) && ok;
    if (!ok && erro) *erro = "falha escrevendo '" + caminho + "'";
    return ok;
}

}  // namespace luna::tts
