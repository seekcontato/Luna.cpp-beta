#pragma once
#include <string>

namespace luna {

// Opcoes do serve (fatia serve/API + agente so leitura).
struct ServeOptions {
    int port = 8080;
    std::string initial_model;
    std::string models_dir;
    int ctx = 0;
    // Host de bind. Vazio = padrao: sem agente 0.0.0.0 (comportamento
    // historico da web); COM agente 127.0.0.1 (abrir p/ LAN e escolha
    // explicita --host 0.0.0.0, com aviso: HTTP puro trafega em claro).
    std::string host;
    // Agente por rede (POST /api/agente), DESLIGADO por padrao: sem
    // agente=true a rota nem existe (404). Ligado: exige pasta_agente
    // dedicada (erro_pasta_agente) e chave em LUNA_SERVE_API_KEY —
    // sem chave o serve recusa subir (fail-closed). Ferramentas SO
    // LEITURA (listar/ler/buscar/hora/notas), sandbox na pasta.
    bool agente = false;
    std::string pasta_agente;
};

// Sobe um servidor HTTP minimalista (sockets puros, sem dependencia
// externa): pagina de chat, API propria /api/*, API estilo OpenAI
// /v1/models + /v1/chat/completions (tools do cliente: quem executa e
// o cliente) e, se ligado, /api/agente so leitura. Bloqueia ate Ctrl+C.
// Devolve != 0 sem subir se a configuracao do agente for insegura.
int run_http_server(const ServeOptions& opts);

// Assinatura historica (testes/web): sem agente, host padrao.
int run_http_server(int port, const std::string& initial_model,
                     const std::string& models_dir, int ctx);

}
