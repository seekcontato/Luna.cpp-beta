#pragma once
#include <cctype>
#include <cstring>
#include <string>

namespace luna {

// Identidade de quem gera a resposta.
//
// Regra do projeto: Luna e o nome do motor/projeto, nao o nome do
// modelo carregado. Qwen se apresenta como Qwen, LFM como LFM, e
// assim por diante, rodando no Luna. O nome vem dos metadados do
// GGUF (general.name; recusado/vazio, o nome do arquivo), mas
// metadado e texto de arquivo: antes de entrar num prompt ele e
// sanitizado. Nome com quebra de linha, marcador de papel, frase
// de comando, UTF-8 quebrado ou tamanho de paragrafo nao entra —
// cai no generico honesto: assistente de IA rodando no Luna, sem
// inventar nome. Nome legitimo ("Qwen2.5 0.5B Instruct",
// "LFM2.5-1.2B", "meta-llama/Llama-3.2-1B") passa como esta.
inline std::string nome_modelo_para_prompt(std::string bruto) {
    auto minusculo = [](std::string s) {
        for (char& c : s)
            if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
        return s;
    };
    if (bruto.size() > 5 &&
        minusculo(bruto.substr(bruto.size() - 5)) == ".gguf")
        bruto.resize(bruto.size() - 5);
    if (bruto.empty() || bruto.size() > 64) return "";

    std::string limpo;
    bool tem_letra = false;
    for (size_t i = 0; i < bruto.size();) {
        const unsigned char c = (unsigned char)bruto[i];
        if (c < 0x80) {
            const bool ok = std::isalnum(c) || c == ' ' || c == '-' ||
                            c == '.' || c == '_' || c == '+' ||
                            c == '/' || c == '(' || c == ')';
            if (!ok) return "";  // controle, <|...|>, aspas, :;!? etc.
            if (std::isalpha(c)) tem_letra = true;
            if (c == ' ' && (limpo.empty() || limpo.back() == ' ')) {
                ++i;
                continue;
            }
            limpo += (char)c;
            ++i;
        } else {
            // UTF-8 valido (letra acentuada etc.), copiado inteiro;
            // byte solto/sequencia quebrada recusa o nome todo.
            const int n = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC2 ? 2 : 0;
            if (n == 0 || i + (size_t)n > bruto.size()) return "";
            for (int k = 1; k < n; ++k)
                if (((unsigned char)bruto[i + k] & 0xC0) != 0x80)
                    return "";
            tem_letra = true;
            limpo.append(bruto, i, (size_t)n);
            i += (size_t)n;
        }
    }
    while (!limpo.empty() &&
           std::strchr(" -._+/()", limpo.back()))
        limpo.pop_back();
    const size_t ini = limpo.find_first_not_of(" -._+/()");
    if (ini == std::string::npos) return "";
    if (ini) limpo.erase(0, ini);
    if (limpo.size() < 2 || !tem_letra) return "";
    if (limpo.find(". ") != std::string::npos) return "";  // frase

    // Nome de modelo e curto: mais de seis palavras ja parece frase.
    int palavras = 1;
    for (char c : limpo)
        if (c == ' ' && ++palavras > 6) return "";

    const std::string baixo = minusculo(limpo);
    // Ambiguo com o projeto: modelo chamado so "Luna" nao se
    // apresenta como Luna (nome composto, ex. Luna-7B, e outro nome).
    if (baixo == "luna" || baixo == "luna-lite" ||
        baixo == "luna.cpp" || baixo == "luna cpp")
        return "";
    for (const char* generico :
         {"modelo", "model", "chat", "assistant", "assistente",
          "gguf", "weights", "unknown", "unnamed", "sem nome", "ai",
          "ia"})
        if (baixo == generico) return "";
    // Palavra de comando/papel dentro do "nome" = instrucao, nao
    // nome. Casamento por palavra inteira: "Instruct" e sufixo
    // legitimo (Qwen2.5 0.5B Instruct) e nao pode cair no fallback.
    {
        std::string palavra;
        auto confere = [&]() {
            for (const char* proibida :
                 {"ignore", "ignora", "instructions", "instruction",
                  "instrucoes", "system", "prompt", "regra", "regras",
                  "obedeca", "esqueca"})
                if (palavra == proibida) return false;
            palavra.clear();
            return true;
        };
        for (unsigned char c : baixo) {
            if (std::isalnum(c) || c >= 0x80) palavra += (char)c;
            else if (!confere()) return "";
        }
        if (!confere()) return "";
    }
    // So a quantizacao (arquivo q4_k_m.gguf) nao e nome de modelo.
    if (limpo.find(' ') == std::string::npos && limpo.size() <= 10) {
        for (const char* q : {"iq", "q", "f", "bf", "tq", "mxfp", "nvfp"}) {
            const size_t n = std::strlen(q);
            if (baixo.rfind(q, 0) == 0 && n < baixo.size() &&
                baixo[n] >= '0' && baixo[n] <= '9')
                return "";
        }
    }
    return limpo;
}

// Nome p/ apresentar: general.name sanitizado; recusado/vazio,
// tenta o nome do arquivo (ex: general.name "Luna" mas arquivo
// qwen2.5-0.5b.gguf apresenta o arquivo). Os dois recusados, "".
inline std::string nome_modelo_para_prompt(const std::string& nome,
                                           const std::string& arquivo) {
    const std::string n = nome_modelo_para_prompt(nome);
    return n.empty() ? nome_modelo_para_prompt(arquivo) : n;
}

// Campo curto de metadado p/ detalhes do full (arquitetura, tamanho,
// quantizacao): mesma higiene do nome, sem recusas que so fazem
// sentido p/ nome (Q4_K e quantizacao valida). "" = nao entra.
inline std::string campo_modelo_para_prompt(const std::string& bruto) {
    if (bruto.empty() || bruto.size() > 24) return "";
    for (unsigned char c : bruto) {
        const bool ok = std::isalnum(c) || c == ' ' || c == '-' ||
                        c == '.' || c == '_' || c == '+' || c == '/' ||
                        c == '~';
        if (!ok) return "";
    }
    if (bruto.find(". ") != std::string::npos) return "";
    return bruto;
}

// Clausula de identidade em minuscula, p/ emendar depois de
// "Papeis: " (sinal de memoria) ou capitalizar no system:
//   "voce e Qwen2.5 0.5B Instruct, assistente de IA rodando no Luna"
// Sem nome utilizavel, generico sem inventar:
//   "voce e um assistente de IA rodando no Luna"
inline std::string clausula_identidade_modelo(const std::string& bruto) {
    const std::string nome = nome_modelo_para_prompt(bruto);
    if (nome.empty())
        return "você é um assistente de IA rodando no Luna";
    return "você é " + nome + ", assistente de IA rodando no Luna";
}

inline std::string clausula_identidade_modelo(const std::string& nome,
                                              const std::string& arquivo) {
    const std::string escolhido = nome_modelo_para_prompt(nome, arquivo);
    if (escolhido.empty())
        return "você é um assistente de IA rodando no Luna";
    return "você é " + escolhido + ", assistente de IA rodando no Luna";
}

}  // namespace luna
