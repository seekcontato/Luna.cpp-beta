#pragma once

#include <map>
#include <string>

namespace luna {

// Calculadora de custo por tokens.
//
// A luna roda local: o custo real de rodar um modelo nela é zero.
// Esta calculadora NÃO cobra nada nem mede gasto real; ela só
// compara o uso de tokens (entrada = prompt, saída = resposta) com
// o preço que uma API paga cobraria pelo mesmo uso, para o usuário
// enxergar quanto economiza rodando local.
//
// O preço é configurável (por mil tokens, entrada e saída
// separadas, como as APIs cobram) e pode ser persistido em
// <dir>/custo.txt (formato versionado, escrita atômica).
// O uso registrado fica só em memória, por modelo e no total.

// Preço de referência de uma API paga, por mil tokens.
struct PrecoTokens {
    double entrada_por_mil = 0;  // preço de 1000 tokens de entrada
    double saida_por_mil = 0;    // preço de 1000 tokens de saída
    std::string moeda = "R$";    // símbolo exibido no relatório
};

// Contagem de tokens usados.
struct UsoTokens {
    long long entrada = 0;
    long long saida = 0;
};

class CalculadoraCusto {
public:
    // Define o preço de referência. Valores negativos ou não
    // finitos (NaN/infinito) viram 0; moeda vazia volta para "R$".
    void definir_preco(const PrecoTokens& preco);
    PrecoTokens preco() const;

    // Registra um uso (ex.: uma conversa) no modelo dado.
    // Contagens negativas são tratadas como 0 (nunca subtraem);
    // modelo vazio é agrupado como "(sem nome)".
    void registrar(const std::string& modelo, long long entrada,
                   long long saida);

    UsoTokens uso_total() const;
    // Uso de um modelo; zeros se o modelo nunca foi registrado.
    UsoTokens uso_modelo(const std::string& modelo) const;

    // Custo equivalente do uso dado, pelo preço configurado:
    // (entrada/1000)*entrada_por_mil + (saida/1000)*saida_por_mil.
    double custo(const UsoTokens& uso) const;
    // Custo equivalente de todo o uso registrado.
    double custo_total() const;

    // Relatório em pt-BR: preço configurado, uso e custo
    // equivalente por modelo e no total. Declara sempre que o
    // uso local custa zero e que a conta é só comparação com
    // API paga. Valores em moeda formatados em pt-BR (milhar
    // com '.', decimal com ','), com 2 a 6 casas decimais
    // conforme a magnitude (valores pequenos mostram mais casas
    // para não sumirem no arredondamento).
    std::string relatorio() const;

    // Grava o preço configurado em <dir>/custo.txt, formato
    // versionado ("luna-custo-tokens v1"), escrita atômica
    // (temporário no mesmo diretório + rename; cria o diretório
    // se não existir). Se dir estiver vazio, usa $HOME/.luna.
    // Só a configuração é persistida; o uso registrado não.
    // false se não conseguir gravar.
    bool salvar_config(const std::string& dir) const;

    // Lê <dir>/custo.txt e aplica o preço gravado. false (sem
    // mudar o preço atual) se o arquivo não existir, estiver
    // corrompido ou for de uma versão desconhecida.
    bool carregar_config(const std::string& dir);

private:
    PrecoTokens preco_;
    std::map<std::string, UsoTokens> por_modelo_;
    UsoTokens total_;
};

}  // namespace luna
