#pragma once
#include "luna/cerebro_memoria.h"
#include "luna/cerebro_emocao.h"
#include "luna/cerebro_gate.h"
#include "luna/cerebro_opiniao.h"
#include "luna/cerebro_sono.h"
#include "luna/cerebro_ramificacoes.h"
#include <string>

namespace luna::cerebro {

// Adaptador do cérebro (1.9.0-beta): única fronteira entre engine/main
// e as peças (Memoria, Emocao, gate/vocabulário).
struct Integracao {
    Memoria memoria;
    Emocao emocao;
    VocabularioReconstruido vocabulario;
    OpiniaoAprendida opiniao;
    Sono sono;
    Ramificacoes ramificacoes;  // galhos de contexto persistentes
    std::string galho_id = "principal";  // galho atual (contexto da conversa)
    std::string tema_atual;
    std::string dir;
    bool vocab_ok = false;
    std::string ultimo_gate;
    std::string emocao_injetada;
    // Retrato completo (nome/intensidade/motivo) do estado consultado
    // no motor e injetado neste turno; o gate confere a resposta do
    // modelo contra ele. Válido só com estado_injetado_ok.
    EstadoEmocional estado_injetado;
    bool estado_injetado_ok = false;
    // Idem pro afeto perguntado neste turno: texto honesto do motor e
    // se há afeto formado, pro gate barrar invenção vinda do sinal.
    std::string afeto_texto_injetado;
    bool afeto_tem_injetado = false;
    bool afeto_injetado_ok = false;
};

// --cerebro-dir > $LUNA_CEREBRO_DIR > ~/.luna/cerebro
std::string dir_padrao(const std::string& opt_dir);
bool abrir(Integracao& ig, const std::string& dir, bool verbose);
// Bloco estável pro prompt de sistema: afirmações simples em linguagem
// natural ("O gato dele se chama Biscoito."), sem nomear a engrenagem
// (cérebro/sinal/módulo) -- modelo pequeno repete o que lê.
std::string sinal_sistema(const Integracao& ig);
// Bloco efêmero do turno: só fato/lembrança relevante à fala, em frase
// simples; humor só quando perguntado; saudação pura devolve "".
// Preenche contexto_conhecido (âncora do gate).
std::string sinal_turno(Integracao& ig, const std::string& fala,
                        std::string& contexto_conhecido);
// Pós-turno: gate + aprendizado. resposta_honesta recebe o texto final
// (metalinguagem removida ou frase corrigida). Devolve a frase natural
// a mostrar quando o gate rejeita ("" se aceita).
std::string pos_turno(Integracao& ig, const std::string& fala,
                      const std::string& resposta,
                      const std::string& contexto_conhecido,
                      const std::string& origem,
                      std::string& resposta_honesta,
                      bool& fatos_mudaram);
std::string relatorio(const Integracao& ig);
std::string palavras(const Integracao& ig);

} // namespace luna::cerebro
