#pragma once
#include <string>
namespace luna {
// Ferramentas seguras do agente (beta): só leitura dentro de uma pasta-base,
// sem shell, sem rede, sem escrita. O modelo pede, o runtime executa e
// devolve o resultado como texto curto (teto de bytes p/ não estourar ctx).
struct ChamadaFerramenta { bool achou=false; std::string nome, argumento; };
ChamadaFerramenta parse_ferramenta(const std::string& texto);
std::string executar_ferramenta(const std::string& pasta_base, const std::string& nome, const std::string& argumento);
std::string instrucoes_agente();
}
