#pragma once

// Modo cérebro puro da Luna (1.9.0-beta): responder SEM modelo de
// linguagem (sem GGUF, sem API hospedada).
//
// A ideia é o módulo de linguagem ser plugável: com modelo, ele gera a
// resposta usando os sinais do cérebro; sem modelo, o cérebro responde
// sozinho o que ele realmente sabe — identidade, fatos guardados na
// memória, emoção nomeada atual — e admite honestamente o resto, em vez
// de inventar. Nada aqui gera texto livre: toda resposta é composta a
// partir das peças (Memoria, Emocao) ou é um "não sei" explícito.
//
// O que ele sabe responder:
//   - identidade: "quem é você?", "qual seu nome?", "quem te criou?";
//   - memória: "qual meu nome?", "qual o nome do meu gato?",
//     "onde eu moro?", "do que eu gosto?", "o que você sabe sobre mim?",
//     e qualquer pergunta que case com um fato guardado;
//   - emoção: "como você está?", "qual sua emoção?", "vc tem
//     sentimentos?", "eai como vc ta?" (estado funcional nomeado,
//     não sentimento humano);
//   - opinião/afeto: "você ama X?", "tem afeto por X?" respondem pela
//     preferência aprendida forte + episódios guardados (afeto
//     funcional honesto, anti-eco, nunca amor humano fingido); sem
//     experiência, "ainda não tenho" honesto;
//   - aprendizado: "meu nome é X", "meu gato se chama Y", "moro em Z",
//     "eu gosto de W" etc. gravam o fato na memória (via
//     Memoria::registrar, que extrai, substitui fato antigo da mesma
//     chave e persiste) e confirmam o que foi aprendido;
//   - saudação/despedida e "o que você sabe fazer?".
// Todo o resto devolve std::nullopt em responder() — é o sinal para o
// chamador plugar o módulo de linguagem, se houver um. Sem módulo,
// responder_ou_honesto() devolve o "não sei / preciso do módulo de
// linguagem pra isso" pronto para mostrar.
//
// Efeitos colaterais (importante para não registrar o turno duas vezes):
//   - quando responder() devolve uma resposta, o turno JÁ foi registrado
//     na memória (episódio + fatos extraídos da fala) e a emoção já foi
//     atualizada. O chamador NÃO deve chamar pos_turno()/registrar()
//     de novo para esse turno;
//   - quando responder() devolve nullopt, NADA foi registrado nem
//     atualizado: o chamador pode mandar a fala para o modelo e seguir
//     o fluxo normal (sinal_turno/pos_turno) sem duplicar nada;
//   - responder_ou_honesto() sempre responde e sempre registra o turno
//     (inclusive o "não sei"), porque no modo puro não há outro caminho.

#include "luna/cerebro_emocao.h"
#include "luna/cerebro_integracao.h"
#include "luna/cerebro_memoria.h"
#include "luna/cerebro_opiniao.h"

#include <optional>
#include <string>

namespace luna::cerebro {

// Estado que o respondedor puro enxerga: ponteiros para as peças vivas
// (não é dono delas). memoria é obrigatória; emocao pode ser nullptr
// (aí pergunta de emoção recebe "não sei" honesto e nada é atualizado).
struct EstadoPuro {
    Memoria* memoria = nullptr;
    Emocao* emocao = nullptr;
    std::string origem = "cerebro-puro";  // gravada no episódio
    OpiniaoAprendida* opiniao = nullptr;  // afeto/opinião, se ligada
};

// Tenta responder à fala só com o cérebro. Devolve a resposta pronta
// (turno já registrado) ou nullopt se o cérebro não sabe responder
// (nada registrado; plugue o módulo de linguagem ou use a variante
// honesta abaixo). Fala vazia ou memoria == nullptr -> nullopt.
std::optional<std::string> responder(EstadoPuro& estado,
                                     const std::string& fala);

// Como responder(), mas nunca devolve nullopt: o que o cérebro não sabe
// vira "não sei / preciso do módulo de linguagem pra isso", e esse turno
// também é registrado. É a função do chat sem modelo nenhum carregado.
std::string responder_ou_honesto(EstadoPuro& estado, const std::string& fala);

// Atalhos para quem já tem a Integracao aberta (o caminho normal do
// chat): usam ig.memoria/ig.emocao e origem "cerebro-puro".
std::optional<std::string> responder(Integracao& ig, const std::string& fala);
std::string responder_ou_honesto(Integracao& ig, const std::string& fala);

}  // namespace luna::cerebro
