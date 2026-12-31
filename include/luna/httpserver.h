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
    // Voz no navegador: Whisper ggml (.bin) p/ POST /api/voz/transcrever
    // (WAV PCM16 do microfone da pagina) e voz Piper (.onnx) p/
    // POST /api/voz/falar (devolve WAV). Vazios = procura nos lugares
    // padrao (~/Modelos/ggml-base-q5_1.bin e
    // ~/Modelos/pt_BR-faber-medium.onnx); sem Whisper a rota recusa
    // com o motivo, sem Piper cai no formante ROTULADO (header
    // X-Luna-Rota), nunca disfarcado de neural.
    std::string modelo_whisper;
    std::string modelo_tts;
    // Visao por plugin/camera: projetor mmproj do modelo VL carregado.
    // Vazio = procura mmproj compativel nas pastas de modelo na hora
    // do sinal; sem mmproj/modelo VL, /api/visao/sinal recusa com o
    // motivo (nunca finge que viu). Ver docs/VISAO-PLUGINS.md.
    std::string modelo_mmproj;
    // Rota do projetor visual (--projetor auto|mmproj|universal|
    // desligado): auto prefere mmproj nativo compativel, senao o
    // projetor universal da Luna (.lproj treinado) sobre encode_cru;
    // desligado recusa o sinal sempre. modelo_lproj = --lproj
    // explicito; modelo_encoder = --encoder-visao/--encoder
    // (luna-encoder proprio; sem suporte neste build, cai no mmproj
    // portador rotulado). Vazios = descoberta automatica
    // *mmproj*.gguf/*.lproj nas pastas de modelo (ambiguo nao chuta).
    std::string projetor = "auto";
    std::string modelo_lproj;
    std::string modelo_encoder;
    // Comandos de jogo: OPT-IN, desligado por padrao. Ligado, acoes
    // propostas ficam aguardando aprovacao do usuario e mesmo
    // aprovadas so sao REGISTRADAS (nada executa toque/tecla nesta
    // rodada). Demonstracoes (aprendizado por memoria, nao treino)
    // ficam atras do MESMO opt-in (registrar/ler sem a flag = 403) e
    // gravam em demonstracoes_path (vazio = ~/.luna/demonstracoes.jsonl).
    // Memoria/visao no turno: so loopback ou autenticado com chave;
    // turno da LAN sem chave nao injeta perfil, nao registra no
    // cofre e nao consome frame pendente.
    bool acoes_jogo = false;
    std::string demonstracoes_path;
    // Memoria tipo Obsidian no aplicativo (memoria_notas.h): notas
    // markdown locais, app guarda (modelo nao salva). Ligada por
    // padrao no serve; --sem-memoria desliga, --memoria <pasta>
    // escolhe o cofre (vazio = ~/.luna/memoria).
    bool memoria = true;
    std::string memoria_dir;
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
