// trechos_fala.cpp — ver header. C++ puro, sem dependencia do motor.
#include "luna/trechos_fala.h"

#include <cctype>
#include <set>
#include <string>
#include <vector>

namespace luna::tts {
namespace {

bool espaco(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }
bool digito(char c) { return c >= '0' && c <= '9'; }

std::string aparar(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && espaco(s[a])) ++a;
    while (b > a && espaco(s[b - 1])) --b;
    return s.substr(a, b - a);
}

// Palavra (minusculas, sem acento nao importa) imediatamente antes de pos.
std::string palavra_antes(const std::string& s, size_t pos) {
    size_t b = pos;
    while (b > 0 && (std::isalpha(static_cast<unsigned char>(s[b - 1])) ||
                     static_cast<unsigned char>(s[b - 1]) >= 0x80))
        --b;
    std::string w = s.substr(b, pos - b);
    for (auto& c : w) c = static_cast<char>(std::tolower(
                             static_cast<unsigned char>(c)));
    return w;
}

bool abreviatura(const std::string& w) {
    static const std::set<std::string> kAbrev = {
        "sr", "sra", "dr", "dra", "etc", "av", "prof", "obs", "ex",
        "pág", "pag", "cap", "min", "seg", "hs", "nº", "art"};
    return kAbrev.count(w) > 0;
}

int pausa_de(char pontuacao) {
    switch (pontuacao) {
        case '?': case '!': return 350;
        case '.': return 300;
        case ';': case ':': return 200;
        case ',': return 120;
        default: return 0;
    }
}

// Frases brutas: corta apos . ! ? quando seguido de espaco/fim (ou
// aspas/fechamento), sem cortar abreviatura nem numero com ponto.
std::vector<TrechoFala> frases_brutas(const std::string& texto) {
    std::vector<TrechoFala> out;
    size_t inicio = 0;
    for (size_t i = 0; i < texto.size(); ++i) {
        char c = texto[i];
        if (c != '.' && c != '!' && c != '?') continue;
        // Reticencias: so o ultimo ponto conta.
        if (c == '.' && i + 1 < texto.size() && texto[i + 1] == '.') continue;
        // Numero: 1.000 / 3.14 nao corta.
        if (c == '.' && i > 0 && digito(texto[i - 1]) &&
            i + 1 < texto.size() && digito(texto[i + 1]))
            continue;
        // Abreviatura: Sr. Dr. etc.
        if (c == '.' && abreviatura(palavra_antes(texto, i))) continue;
        // Inicial de nome: "J. Silva" nao corta.
        if (c == '.' && palavra_antes(texto, i).size() == 1) continue;
        size_t fim = i + 1;
        // Fecha aspas/parentese colados na pontuacao.
        while (fim < texto.size() &&
               (texto[fim] == '"' || texto[fim] == '\'' || texto[fim] == ')'))
            ++fim;
        if (fim < texto.size() && !espaco(texto[fim])) continue;
        std::string frase = aparar(texto.substr(inicio, fim - inicio));
        if (!frase.empty()) out.push_back({frase, pausa_de(c)});
        inicio = fim;
    }
    std::string resto = aparar(texto.substr(inicio));
    if (!resto.empty()) out.push_back({resto, 0});
    return out;
}

// Frase longa demais: corta em ; : , (nessa ordem de preferencia),
// no corte mais perto do teto sem passar dele.
std::vector<TrechoFala> cortar_longa(const TrechoFala& frase, size_t teto) {
    if (frase.texto.size() <= teto) return {frase};
    std::vector<TrechoFala> out;
    std::string resto = frase.texto;
    while (resto.size() > teto) {
        size_t corte = std::string::npos;
        char pont = ',';
        for (char alvo : {';', ':', ','}) {
            size_t p = resto.rfind(alvo, teto);
            if (p != std::string::npos && p > teto / 3) {
                corte = p;
                pont = alvo;
                break;
            }
        }
        if (corte == std::string::npos) {
            // Sem pontuacao: corta no ultimo espaco antes do teto.
            corte = resto.rfind(' ', teto);
            if (corte == std::string::npos) corte = teto;
            std::string parte = aparar(resto.substr(0, corte));
            if (!parte.empty()) out.push_back({parte, 120});
            resto = aparar(resto.substr(corte));
            continue;
        }
        std::string parte = aparar(resto.substr(0, corte + 1));
        if (!parte.empty()) out.push_back({parte, pausa_de(pont)});
        resto = aparar(resto.substr(corte + 1));
    }
    if (!resto.empty()) out.push_back({resto, frase.pausa_ms_depois});
    return out;
}

}  // namespace

std::vector<TrechoFala> dividir_em_trechos(const std::string& texto,
                                           size_t max_caracteres) {
    if (max_caracteres < 40) max_caracteres = 40;
    std::vector<TrechoFala> pedacos;
    for (auto& f : frases_brutas(texto))
        for (auto& p : cortar_longa(f, max_caracteres)) pedacos.push_back(p);

    // Junta vizinhas curtas ate metade do teto (nao picota conversa),
    // mas nunca junta depois de ? ou ! (entonacao propria) nem passa
    // do teto. A pausa do trecho juntado e a da ultima frase dele.
    std::vector<TrechoFala> out;
    for (auto& p : pedacos) {
        if (!out.empty() && out.back().pausa_ms_depois <= 300 &&
            out.back().texto.size() + 1 + p.texto.size() <=
                max_caracteres / 2) {
            out.back().texto += " " + p.texto;
            out.back().pausa_ms_depois = p.pausa_ms_depois;
        } else {
            out.push_back(p);
        }
    }
    if (!out.empty()) out.back().pausa_ms_depois = 0;
    return out;
}

}  // namespace luna::tts
