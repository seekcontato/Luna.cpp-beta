#pragma once
// Embeddings (1.7.0): rodar o modelo sem gerar texto e devolver o vetor
// do texto — o hidden state final, normalizado (norma L2 = 1).
//
// Por que um modelo generativo serve como embedding: o hidden do último
// token já "viu" o texto inteiro (atenção causal) e carrega o sentido
// dele. Não é um modelo de embedding dedicado (tipo E5/BGE): a qualidade
// semântica é limitada e depende do modelo — meça com `luna similaridade`
// antes de confiar. O pooling padrão é "last" (último token), que é o
// certo para modelos causais; "mean" (média dos tokens) também existe,
// por compatibilidade com quem vem do mundo BERT.
//
// O texto é tokenizado cru (sem BOS/EOS adicionados): o tokenizer do
// luna não adiciona especiais no encode() e o embedding usa os tokens
// como eles vêm. Textos com mais de `max_tokens` são cortados (com
// aviso em stderr) — o embedding de um texto cortado não é o do texto
// inteiro.
#include "luna/backend.h"
#include <string>
#include <vector>

namespace luna {

struct Embedding {
    std::vector<float> vec;   // sempre normalizado (norma L2 = 1)
    int dim = 0;
    std::string pooling;      // "last" ou "mean"
    std::string model;        // nome do modelo que gerou o vetor
};

// Similaridade de cosseno entre dois vetores (qualquer norma: a função
// normaliza internamente). 1 = idênticos, 0 = sem relação, -1 = opostos.
// Vetor nulo ou dimensão inválida devolve 0.
float cosine_similarity(const float* a, const float* b, int dim);
float cosine_similarity(const std::vector<float>& a, const std::vector<float>& b);

// Normaliza uma cópia do vetor para norma L2 = 1 (vetor nulo volta nulo).
std::vector<float> l2_normalize(std::vector<float> v);

// Calcula o embedding dos tokens já codificados. O backend é resetado
// antes (o KV cache é refeito do zero) e os tokens são processados um
// por um com forward_no_logits() — sem LM head, que é ~40% do custo
// no Qwen2.5 e não faz falta para o embedding. Em caso de erro, devolve
// false e preenche *err (em pt-BR) quando não for nulo.
bool embed_tokens(IArchBackend& b, const std::vector<int32_t>& tokens,
                  const std::string& pooling, Embedding& out,
                  std::string* err = nullptr);

// Tokeniza o texto e calcula o embedding. max_tokens <= 0 usa 128.
bool embed_text(IArchBackend& b, const std::string& text, int max_tokens,
                const std::string& pooling, Embedding& out,
                std::string* err = nullptr);

// Arquivo .emb: binário simples — 8 bytes "LUNAEMB1", int32 dim (LE),
// depois dim floats (LE). O pooling e o modelo NÃO vão no arquivo (vão
// no nome do arquivo ou no log de quem salvou); load_embedding devolve
// o vetor com pooling vazio.
bool save_embedding(const std::string& path, const Embedding& e);
bool load_embedding(const std::string& path, Embedding& e);

}
