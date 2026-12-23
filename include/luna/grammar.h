#pragma once
// Gramática restritiva para sampling (fatia GBNF simples + modo JSON).
//
// Ideia: antes de o sampler escolher, os logits dos tokens cujo texto a
// gramática NÃO aceita na posição atual viram -inf. O modelo continua
// gerando pelos próprios neurônios — a gramática só fecha as portas que
// quebrariam o formato (ex.: no modo JSON, depois de "{" não sai letra
// solta, e o EOS só é liberado quando o JSON já está completo).
//
// Subconjunto de GBNF suportado (compatível com o espírito do llama.cpp):
//   root ::= "sim" | "não"          regras nomeadas, root é a inicial
//   valor ::= "{" chave ":" numero "}"   referências a outras regras
//   [a-z]  [^"\\]  [0-9a-fA-F]       classes de caractere, com negação
//   ( ... )  grupo,  | alternância
//   *  +  ?  {m}  {m,}  {m,n}       repetições
//   escapes em literais/classes: \n \r \t \\ \" \] \[ \^ \- \/ \xHH \uHHHH
//   # comentário até o fim da linha
//   .  qualquer caractere (extensão nossa; GBNF clássico não tem)
//
// Fora do subconjunto (erro claro na compilação, nunca silêncio):
//   - recursão à esquerda (root ::= root "x") não é suportada: o fecho
//     bate no teto de profundidade e marca estourou_limite();
//   - \d \w \s e afins não existem aqui — escreva a classe ([0-9] etc.).
//
// O estado é um conjunto de pilhas de parser (configurações). Cada peça
// de token é simulada caractere a caractere (UTF-8); peça que não deixa
// nenhuma configuração viva é proibida. Byte solto de UTF-8 partido entre
// tokens vira um "pseudo-caractere": dentro de classe negada (ex.: texto
// de string JSON) ele passa e os bytes se remontam na saída; já um
// literal acentuado ("não") exige o caractere inteiro num token só —
// token que parte o "ã" em bytes é proibido nesse ponto.
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace luna {

// Índice do vocabulário por primeiro caractere da peça decodificada.
// Construído uma vez por modelo; a máscara usa para nem simular os
// grupos cujo primeiro caractere já é impossível na posição atual.
struct IndiceVocab {
    std::unordered_map<uint32_t, std::vector<int32_t>> por_primeiro;
    // Codepoints de cada peça já decodificados (flat): a máscara roda
    // por token gerado e não pode re-decodificar o vocab inteiro.
    std::vector<uint32_t> cps;
    std::vector<int32_t> cps_inicio;  // pecas.size()+1 entradas
    static IndiceVocab construir(const std::vector<std::string>& pecas);
};

class Grammar {
public:
    Grammar() = default;

    // Compila o texto GBNF. Em erro devolve false e explica em `erro`
    // (com linha aproximada). `out` só é tocado se compilar.
    static bool compilar(const std::string& texto, Grammar& out,
                         std::string& erro);

    // Modo JSON: gramática interna de JSON válido (objeto/array/string/
    // número/true/false/null, aninhamento livre). É o mesmo motor GBNF —
    // o texto abaixo é compilado pelo parser acima.
    static const char* texto_json();
    static Grammar json();

    bool valida() const { return !regras_.empty(); }
    size_t num_regras() const { return regras_.size(); }
    size_t num_configs() const { return configs_.size(); }

    // Volta ao início (antes de qualquer caractere).
    void reiniciar();
    // A raiz já pode terminar aqui? (EOS liberado)
    bool completo() const { return completo_; }
    // Nenhum caminho vivo e nem completo: beco sem saída.
    bool morta() const { return configs_.empty() && !completo_; }
    // O fecho bateu no teto de pilhas/profundidade (recursão à esquerda
    // ou gramática patológica). Nesse caso a restrição pode estar
    // incompleta — quem chama deve avisar, não fingir garantia.
    bool estourou_limite() const { return estourou_; }

    // A peça (texto decodificado de um token) pode entrar agora?
    // Peça vazia nunca pode (token vazio não avança o formato).
    bool pode_aceitar(const std::string& peca) const;
    // Consome a peça se puder; devolve se consumiu. Se não puder, o
    // estado fica como estava.
    bool avancar(const std::string& peca);

    // Máscara de logits: -inf em todo id que a gramática não aceita
    // agora. `pecas[id]` é o texto decodificado do token;
    // `especiais[id] != 0` marca token especial (EOS, <|im_end|>,
    // <think>...): especial nunca entra no texto e só é liberado se
    // estiver em `stop_ids` E a gramática estiver completa.
    // Devolve quantos ids ficaram liberados (0 = beco sem saída:
    // quem chama deve parar e avisar, não amostrar do -inf).
    int mascarar(std::vector<float>& logits,
                 const std::vector<std::string>& pecas,
                 const std::vector<char>& especiais,
                 const std::vector<int32_t>& stop_ids,
                 const IndiceVocab* indice = nullptr) const;

private:
    struct Classe {
        std::vector<std::pair<uint32_t, uint32_t>> faixas;
        bool negada = false;
        bool qualquer = false;
        bool casa(uint32_t cp) const;
    };
    struct Simbolo {
        bool eh_ref = false;
        int ref = -1;      // se eh_ref: regra referenciada
        Classe classe;     // senão: terminal
    };
    struct Regra {
        std::string nome;
        std::vector<std::vector<Simbolo>> alternativas;
    };
    struct Quadro {
        int regra, alt, pos;
    };
    using Pilha = std::vector<Quadro>;

    std::vector<Regra> regras_;
    int raiz_ = -1;
    std::vector<Pilha> configs_;  // só pilhas esperando terminal
    bool completo_ = false;
    bool estourou_ = false;

    // Fecho epsilon: expande referências/fins de regra até sobrarem só
    // pilhas esperando terminal (ou o estado completo).
    void fecho(std::vector<Pilha> sementes, std::vector<Pilha>& out,
               bool& completo, bool& estourou) const;
    // Simula a peça a partir de um estado; false = peça impossível.
    bool simular(const std::vector<Pilha>& configs, bool completo,
                 const std::string& peca, size_t ini,
                 std::vector<Pilha>& out, bool& out_completo,
                 bool& estourou) const;

    friend struct GrammarParser;
};

}  // namespace luna
