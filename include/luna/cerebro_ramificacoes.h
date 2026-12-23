#pragma once

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace luna::cerebro {

// Ramificações de contexto do cérebro (galhos): cada conversa/tema é um
// galho persistente, retomável entre execuções. Um galho guarda o resumo
// do que já saiu da janela + os últimos turnos inteiros (usuário/resposta
// honesta), para a conversa continuar com o contexto do que já foi dito
// e do que está sendo dito — sem misturar com os outros galhos.
//
// O que é do CÉREBRO (identidade, fatos, emoção, opinião, palavras) é
// compartilhado entre galhos; o que é do GALHO é o contexto da conversa:
// histórico, resumo e as lembranças episódicas injetadas no turno (os
// episódios são marcados com a origem "chat:galho:<id>").
//
// Persistência: ramificacoes.tsv no diretório do cérebro, cabeçalho de
// versão, escrita atômica (temporário + rename). Teto de turnos por galho:
// os mais antigos viram resumo extrativo curto, nunca crescem sem limite.
//
// Retomada barata (prova no telefone, 2026-12-15): retomar o galho com
// 9 turnos reprocessou 654 tokens / 73,7s só na abertura. Por isso a
// retomada compacta ANTES de montar a janela: só os últimos
// kTurnosRetomada turnos inteiros + resumo extrativo curto dos
// anteriores (o motor ainda aplica um teto de tokens sobre
// resumo+turnos na primeira janela — ver engine.cpp). Fatos e
// lembranças episódicas continuam no cérebro e voltam pelo sinal
// quando relevantes; o que sai da janela não some do cérebro.
struct Galho {
    std::string id;      // slug estável (ex.: "principal", "jogo-python")
    std::string nome;    // nome/tema como o usuário escreveu
    std::string resumo;  // resumo herdado (modelo ou extrativo)
    long long criada = 0;
    long long atualizada = 0;
    std::vector<std::pair<std::string, std::string>> turnos;  // (usuário, resposta)
};

class Ramificacoes {
public:
    // Abre (criando se preciso) o diretório e carrega os galhos salvos.
    // Arquivo ausente = nenhum galho ainda (não é erro). Devolve false só
    // se o diretório não puder ser criado.
    bool abrir(const std::string& dir);

    std::vector<Galho> lista() const { return galhos_; }
    std::string ativo_id() const { return ativo_; }
    const Galho* obter(const std::string& id_ou_nome) const;

    // Cria o galho se não existir; se existir (mesmo nome, ignorando
    // acentos/caixa), devolve o guardado para retomar. `novo` diz qual foi.
    Galho criar_ou_retomar(const std::string& nome, bool& novo);

    // Grava o galho (substituindo pelo id) e, se pedido, marca como ativo.
    // Aplica o teto de turnos/resumo antes de gravar. Escrita atômica.
    bool salvar_galho(Galho galho, bool tornar_ativo);

    bool definir_ativo(const std::string& id);

    std::string relatorio(const std::string& ativo_id) const;
    std::size_t total() const { return galhos_.size(); }

    // Slug estável a partir do nome ("Jogo em Python!" -> "jogo-em-python").
    static std::string slug(const std::string& nome);

    // Tetos da retomada: turnos inteiros que voltam pra janela e
    // tamanho (caracteres) do resumo extrativo dos anteriores.
    static constexpr std::size_t kTurnosRetomada = 4;
    static constexpr std::size_t kResumoRetomada = 600;

    // Resumo extrativo curto dos turnos dados, somado ao resumo atual
    // e cortado no teto de caracteres (fica a parte mais recente).
    // Só o que o usuário disse: fato/decisão mora na fala dele, e
    // nada é inventado.
    static std::string resumo_extrativo(
        const std::vector<std::pair<std::string, std::string>>& turnos,
        const std::string& resumo_atual, std::size_t teto_caracteres);

    // Compacta um galho para retomar: últimos kTurnosRetomada turnos
    // inteiros; os anteriores viram resumo extrativo curto. Galho já
    // pequeno volta igual (resumo só é cortado no teto).
    static Galho compactar_retomada(Galho galho);

private:
    bool gravar() const;
    std::string dir_;
    std::vector<Galho> galhos_;
    std::string ativo_;
};

} // namespace luna::cerebro
