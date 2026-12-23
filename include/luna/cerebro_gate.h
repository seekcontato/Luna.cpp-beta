#pragma once
#include <cstddef>
#include <map>
#include <string>
#include <vector>

namespace luna::cerebro {

// Gate pós-geração do cérebro: confere a resposta DEPOIS de gerada, sem
// tocar no streaming. Quem chama continua transmitindo os tokens como
// sempre e, com a resposta completa (ou por sentença), chama conferir()
// para decidir se mantém, substitui por uma resposta honesta ou anexa a
// nota. O gate não gera texto nem chama modelo nenhum: é regra pura,
// determinística e barata, no espírito do gate do ABR (ancoragem +
// honestidade, nunca invenção confiante).
//
// Regras, nesta ordem:
//   0. Vazamento de metalinguagem: frase que fala da própria engrenagem
//      ("cérebro local", "envia sinais", "[fato conhecido]"...) é
//      removida da resposta (resposta_corrigida), sem rejeitar o resto.
//      Se o usuário mesmo falou disso (projeto ABR etc.), não é
//      vazamento e nada é removido, fora as tags entre colchetes.
//      Se sobrar nada, vira rejeição com frase honesta natural.
//   1. Fato conhecido errado: nome do usuário ou do gato/gata/cachorro
//      afirmado diferente do contexto_conhecido ("chave: valor"), ou
//      "não sei" para fato que o contexto conhece: rejeita e a nota é
//      a frase certa, montada só do fato guardado (nunca inventa).
//   2. Invenção factual ancorada: a fala é pergunta factual (capital de,
//      quem é/foi, quando, onde fica/é, em que ano...) e a resposta traz
//      nome próprio/entidade (nome capitalizado, sigla ou ano) que NÃO
//      aparece na fala nem no contexto_conhecido. Sem âncora, não afirma.
//      Perguntas sobre a própria identidade ("quem é você?") ficam fora
//      desta regra; quem cuida delas é a regra 2.
//   3. Contradição de identidade: a resposta diz ser humano/pessoa ou
//      ser outro modelo (ChatGPT, GPT, Claude, Gemini...). Negações
//      ("não sou humano") são aceitas normalmente.
// Resposta que admite não saber ("não sei", "não tenho certeza") é
// sempre aceita: honestidade nunca é punida. Conversa normal (sem
// pergunta factual) é aceita mesmo trazendo nomes novos.
//
// palavras_novas vem sempre preenchido (aceita ou não): palavras de
// conteúdo da resposta ausentes da fala e do contexto, com 5+ letras,
// sem stopwords e sem nomes próprios — a palavra só entra quando
// aparece em minúsculas (forma comum confirmada; não se aprende
// invenção como vocabulário) —, deduplicadas por forma normalizada
// (minúsculas, sem acento), na ordem da primeira aparição, no máximo 64.
struct VereditoGate {
    bool aceita = true;
    // Vazia quando aceita; quando rejeita, é a frase natural a mostrar
    // no lugar (correção ou honestidade), sem metalinguagem.
    std::string nota;
    // Texto final a guardar quando difere do original (metalinguagem
    // removida, ou a própria nota quando rejeita); "" = manter original.
    std::string resposta_corrigida;
    std::vector<std::string> palavras_novas;
};

// fala: o que o usuário disse. resposta: o texto gerado.
// contexto_conhecido: tudo que o cérebro já sabe e pode ancorar a
// resposta (memórias, conceitos, histórico) em texto livre; pode ser "".
VereditoGate conferir(const std::string& fala, const std::string& resposta,
                      const std::string& contexto_conhecido);

// Vocabulário reconstruído: as palavras novas que o cérebro foi
// aprendendo das respostas (via VereditoGate::palavras_novas), com a
// origem mais recente e quantas vezes cada uma foi registrada.
// Persistido em <dir>/vocabulario.tsv, formato versionado (cabeçalho
// "# luna-cerebro vocabulario v1", depois palavra<TAB>origem<TAB>contagem,
// uma por linha, ordem alfabética) e gravado de forma atômica
// (arquivo temporário no mesmo diretório + rename).
// Não é thread-safe: um dono por vez, como o resto do cérebro.
class VocabularioReconstruido {
public:
    // Abre (criando o diretório se preciso) e carrega o TSV se existir.
    // false: dir vazio, diretório inacessível, arquivo ilegível ou
    // versão de formato não suportada. Linhas malformadas são ignoradas.
    bool abrir(const std::string& dir);

    // Registra palavras (deduplicadas por forma normalizada; a forma de
    // exibição é a primeira vista). Palavra repetida soma na contagem e
    // atualiza a origem para a mais recente. Tabs/quebras de linha são
    // removidos de palavra e origem para não quebrar o TSV.
    void registrar(const std::vector<std::string>& palavras,
                   const std::string& origem);

    // Grava o TSV atomicamente. false se não foi aberto ou se a escrita
    // ou o rename falhar (o arquivo anterior fica intacto).
    bool salvar() const;

    // Resumo em pt-BR: total, origens distintas e as 10 palavras mais
    // registradas (desempate alfabético).
    std::string relatorio() const;

    size_t total() const;

private:
    struct Entrada {
        std::string palavra; // forma de exibição (primeira vista)
        std::string origem;  // origem mais recente
        long long contagem = 0;
    };
    std::string dir_;
    std::map<std::string, Entrada> entradas_; // chave: forma normalizada
};

} // namespace luna::cerebro
