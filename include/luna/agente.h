#pragma once
#include <string>
namespace luna {
// Ferramentas seguras do agente (beta): presas a uma pasta-base (sandbox),
// sem shell, sem rede. Leitura livre dentro da pasta; ESCRITA so existe na
// memoria de notas/fatos (arquivo luna-notas.txt dentro da pasta-base) e
// so acontece com aprovacao explicita do usuario ([s/N], padrao Nao).
//
// Ferramentas:
//   listar[:subpasta]  ler:arquivo  buscar:termo  hora        (leitura)
//   notas              le a memoria de notas/fatos            (leitura)
//   lembrar:fato       grava um fato na memoria   (ESCRITA: exige aprovacao)
//   esquecer:termo     apaga notas com o termo    (ESCRITA: exige aprovacao)
struct ChamadaFerramenta { bool achou=false; std::string nome, argumento; };
ChamadaFerramenta parse_ferramenta(const std::string& texto);

// True se a ferramenta escreve (lembrar/esquecer): nunca executar sem o
// usuario confirmar na tela.
bool ferramenta_precisa_aprovacao(const std::string& nome);

// Texto exato da proposta mostrada antes do [s/N]: o usuario aprova vendo
// o que vai ser gravado/apagado e em qual arquivo.
std::string descrever_proposta(const std::string& pasta_base,
                               const std::string& nome,
                               const std::string& argumento);

// So "s"/"sim" (e "y"/"yes") aprovam. Vazio, "n", "nao" ou qualquer outra
// coisa = Nao (padrao seguro do [s/N], inclusive EOF/sem terminal).
bool resposta_aprovacao(const std::string& linha);

// Leitura e ferramentas desconhecidas. Ferramenta de escrita aqui e
// RECUSADA (sem aprovacao nao escreve nada) — quem chama precisa passar
// pela confirmacao e usar executar_ferramenta_aprovada.
std::string executar_ferramenta(const std::string& pasta_base,
                                const std::string& nome,
                                const std::string& argumento);

// Igual, mas para escrita: so grava se aprovado==true. Com aprovado==false
// nao toca no disco e devolve o aviso de recusa (pra devolver ao modelo).
std::string executar_ferramenta_aprovada(const std::string& pasta_base,
                                         const std::string& nome,
                                         const std::string& argumento,
                                         bool aprovado);

// Notas guardadas, cortadas p/ caber no contexto do agente ("" se nao ha).
std::string memoria_para_contexto(const std::string& pasta_base);

std::string instrucoes_agente();

// ---- fatia serve: agente por rede, SO LEITURA ----
// Allowlist fechada listar/ler/buscar/hora/notas. lembrar/esquecer e
// qualquer outra coisa sao RECUSADAS aqui: escrita por rede nao entra
// (sem [s/N] na tela, quem pede nao pode se aprovar). Sandbox e tetos
// sao os mesmos de executar_ferramenta.
std::string executar_ferramenta_leitura(const std::string& pasta_base,
                                        const std::string& nome,
                                        const std::string& argumento);
std::string instrucoes_agente_leitura();

// Pasta-base do agente no serve tem que ser dedicada e explicita:
// "" (sem --pasta), ".", "~", "/", a home e pasta inexistente sao
// recusadas. Devolve "" se ok, senao a mensagem de erro (pt-BR).
std::string erro_pasta_agente(const std::string& pasta);
// Expande "~/..." p/ caminho absoluto (outros caminhos voltam como vieram).
std::string expandir_home(const std::string& pasta);
}
