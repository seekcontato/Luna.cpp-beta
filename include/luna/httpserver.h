#pragma once
#include <string>

namespace luna {

// Sobe um servidor HTTP minimalista (sockets puros, sem dependência
// externa) servindo uma página de chat em HTML/JS puro e uma API JSON.
// Bloqueia até Ctrl+C. models_dir é usado pra listar modelos disponíveis
// na página (botão de trocar de modelo) e pro endpoint /api/models.
// initial_model é o caminho do modelo já carregado ao subir o servidor.
int run_http_server(int port, const std::string& initial_model,
                     const std::string& models_dir, int ctx);

}
