#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "luna/cerebro_memoria.h"

namespace luna::cerebro {

// Peça "sono/consolidação" do cérebro da Luna.
//
// Como no sono: o que se repetiu ou foi confirmado nas conversas vira fato
// de longo prazo (com a origem registrada no próprio fato); o que apareceu
// uma vez só e envelheceu enfraquece até ser esquecido. consolidar() é
// chamável a qualquer momento (fim de sessão, comando manual, periodicamente)
// e devolve um resultado relatável — nada acontece escondido.
//
// Regras (transparentes, sem modelo externo):
//   - Repetido: a mesma fala do usuário (mesmas palavras de conteúdo,
//     ignorando acentos/caixa; paráfrases com Jaccard >= 0,6 também fundem)
//     em >= repeticoes_minimas episódios vira o
//     fato "fato repetido pelo usuário: <fala> (visto N vezes; origem: X)".
//   - Confirmado: uma fala de confirmação ("isso mesmo", "exatamente",
//     "é verdade"...) logo depois de um episódio promove o episódio
//     anterior a "fato confirmado pelo usuário: <fala> (origem: X)".
//   - Tema recorrente: palavras de conteúdo que aparecem em >= 3 episódios
//     distintos viram "tema recorrente: <palavras> (em N episódios)".
//   - Decaimento: cada episódio conhecido tem uma força (começa em 1.0,
//     sobe quando se repete). A cada consolidação, episódios não
//     consolidados perdem força conforme a idade (meia-vida configurável);
//     abaixo do limiar, são marcados esquecidos no livro do sono e saem
//     das consolidações futuras.
//
// LIMITE HONESTO: a Memoria atual não expõe remoção de episódios, então o
// esquecimento aqui é lógico (livro do sono + relatório), não apaga a linha
// de episodios.tsv. Para esquecimento físico, a Memoria precisa ganhar um
// método de remoção — decisão do coordenador, fora desta peça.
//
// Persistência versionada em <dir>/sono (dir padrão: ~/.luna/cerebro/sono).
// Formato v1, texto simples, campos por tabulação escapados, escrita
// atômica (temporário + rename):
//
//   # luna-cerebro-sono v1
//   # ultima_consolidacao: <segundos Unix>
//   assinatura \t forca \t vezes_visto \t ultimo_quando \t estado \t resumo
//
// estado ∈ {ativo, consolidado, esquecido}; assinatura é a chave normalizada
// do episódio (palavras de conteúdo ordenadas), resumo é a fala original
// aparada, para o relatório ser legível.

struct ParametrosSono {
    int repeticoes_minimas = 2;     // repetições p/ virar fato de longo prazo
    int episodios_tema_minimo = 3;  // episódios p/ um tema ser "recorrente"
    double meia_vida_dias = 30.0;   // decaimento da força de episódio fraco
    double limiar_esquecimento = 0.2; // força abaixo disto = esquecido
};

// O que uma consolidação fez — números e fatos, para relatar ao usuário.
struct ResultadoConsolidacao {
    int episodios_analisados = 0;
    int repetidos = 0;     // grupos repetidos promovidos (ou já promovidos)
    int confirmados = 0;   // episódios promovidos por confirmação
    int temas_recorrentes = 0;
    int fatos_novos = 0;   // fatos que ainda não estavam na memória longa
    int enfraquecidos = 0; // episódios que perderam força nesta passada
    int esquecidos = 0;    // episódios que cruzaram o limiar nesta passada
    std::vector<std::string> fatos_gerados; // todos os fatos desta passada
    std::string relatorio() const;          // resumo em pt-BR
};

class Sono {
public:
    explicit Sono(ParametrosSono parametros = {});

    // Abre (criando se preciso) o diretório do cérebro e carrega <dir>/sono.
    // Sem abrir(), funciona só em RAM. False se o diretório for inutilizável.
    bool abrir(const std::string& dir);

    // Grava o livro do sono de forma atômica.
    bool salvar() const;

    // Consolida os episódios da memória: promove repetidos/confirmados/
    // temas a fatos de longo prazo via memoria.aprender_fato() (que já
    // deduplica e persiste), aplica decaimento e persiste o livro do sono.
    // Idempotente: rodar de novo sem episódios novos não duplica fatos.
    // `agora` = segundos Unix; 0 usa o relógio atual (parâmetro existe para
    // teste determinístico do decaimento).
    ResultadoConsolidacao consolidar(Memoria& memoria, long long agora = 0);

    // Resumo em pt-BR do livro do sono (ativos/consolidados/esquecidos,
    // última consolidação).
    std::string relatorio() const;

    std::size_t total_registros() const;
    long long ultima_consolidacao() const;

private:
    struct Registro {
        std::string assinatura;
        double forca = 1.0;
        int vezes_visto = 1;
        long long ultimo_quando = 0;
        std::string estado = "ativo"; // ativo | consolidado | esquecido
        std::string resumo;
    };

    ParametrosSono parametros_;
    std::string dir_;
    std::vector<Registro> registros_;
    long long ultima_consolidacao_ = 0;
};

} // namespace luna::cerebro
