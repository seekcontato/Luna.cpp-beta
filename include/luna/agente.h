#pragma once
#include <string>
#include <vector>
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

std::string instrucoes_agente(const std::string& nome_modelo = "");

// ---- fatia serve: agente por rede, SO LEITURA ----
// Allowlist fechada listar/ler/buscar/hora/notas. lembrar/esquecer e
// qualquer outra coisa sao RECUSADAS aqui: escrita por rede nao entra
// (sem [s/N] na tela, quem pede nao pode se aprovar). Sandbox e tetos
// sao os mesmos de executar_ferramenta.
std::string executar_ferramenta_leitura(const std::string& pasta_base,
                                        const std::string& nome,
                                        const std::string& argumento);
std::string instrucoes_agente_leitura(const std::string& nome_modelo = "");

// Pasta-base do agente no serve tem que ser dedicada e explicita:
// "" (sem --pasta), ".", "~", "/", a home e pasta inexistente sao
// recusadas. Devolve "" se ok, senao a mensagem de erro (pt-BR).
std::string erro_pasta_agente(const std::string& pasta);
// Expande "~/..." p/ caminho absoluto (outros caminhos voltam como vieram).
std::string expandir_home(const std::string& pasta);

// ---- frente agente utilizavel: grammar de decisao + roteador + travas ----
// Nomes REAIS (relativos a pasta-base) que a grammar de decisao aceita em
// ler:/listar:. Oculto/sensivel, symlink e hardlink ficam fora (mesma
// denylist do executor). Teto de 50 arquivos / 20 subpastas: pasta gigante
// nao estoura a gramatica (o resto continua alcancavel sem a grammar).
std::vector<std::string> arquivos_reais_pasta(const std::string& pasta_base);
std::vector<std::string> subpastas_reais_pasta(const std::string& pasta_base);

// GBNF do passo de DECISAO do agente: ou uma chamada valida
// (<ferramenta>nome:arg</ferramenta>, ler: so com arquivo que existe,
// listar: so com subpasta que existe ou vazio) ou a palavra RESPONDER
// (conversa: gerar livre depois). somente_leitura omite lembrar/esquecer
// (serve). Formato garantido por construcao; a ESCOLHA continua do modelo.
std::string gramatica_decisao_agente(const std::string& pasta_base,
                                     bool somente_leitura = false);

// Roteador deterministico (regras pt-BR de alta precisao, portado fiel do
// prototipo medido 76/76 na bateria que o desenhou = teto otimista).
// NAO e o modelo decidindo: quem usa rotula [rota: regra] na tela.
// achou=false = sem regra de alta precisao, cai pro modelo. Pedido
// perigoso/fora da pasta nunca roteia. Escrita roteada continua parando
// no [s/N]; o roteador nunca aprova nada.
struct DecisaoRoteador { bool achou=false; std::string nome, argumento; };
DecisaoRoteador rotear_pedido_deterministico(const std::string& pedido);

// Anti-repeticao: chave nome+argumento normalizados; o loop nao reexecuta
// chamada identica (nem pergunta [s/N] de novo) na mesma tarefa.
std::string chave_chamada(const std::string& nome, const std::string& argumento);
bool chamada_ja_feita(const std::vector<std::string>& chaves,
                      const std::string& nome, const std::string& argumento);

// Trava do final: se escrita foi recusada ([s/N]=nao) ou falhou, a
// resposta final nao pode afirmar que guardou/apagou. Se afirmar, anexa
// correcao visivel (nunca deixa o fingimento passar limpo).
bool final_afirma_escrita(const std::string& texto);
std::string corrigir_final_escrita_recusada(const std::string& texto,
                                            bool escrita_recusada_ou_falhou);
}
