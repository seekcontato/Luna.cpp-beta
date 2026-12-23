#pragma once
// API compatível estilo OpenAI (modelos hospedados) — só a camada de
// tradução JSON, sem servidor: funções puras que o httpserver pode
// chamar ao expor POST /v1/chat/completions e GET /v1/models.
// Nada aqui abre socket, lê arquivo ou chama modelo; quem chama decide
// id, relógio (created) e como gerar o texto.
#include <cstdint>
#include <string>
#include <vector>

namespace luna {
namespace api_openai {

struct ChatMessage {
    std::string role;     // "system" | "user" | "assistant" | "developer" | "tool"
    std::string content;  // texto puro (partes de conteúdo já achatadas)
};

struct ChatCompletionRequest {
    std::string model;  // pode vir vazio: o servidor usa o modelo carregado
    std::vector<ChatMessage> messages;
    bool has_temperature = false;
    double temperature = 0.0;   // válido só se has_temperature (0.0 a 2.0)
    bool has_top_p = false;
    double top_p = 0.0;         // válido só se has_top_p (0.0 a 1.0]
    int max_tokens = -1;        // -1 = não informado ("max_completion_tokens" também aceito)
    bool stream = false;
};

// Faz o parse do corpo de POST /v1/chat/completions.
// Retorna false e preenche `erro` (mensagem pronta para build_error_response)
// se o JSON for inválido ou o pedido não fizer sentido (sem mensagens,
// role desconhecida, temperature fora de 0..2, max_tokens <= 0 etc.).
// Campos desconhecidos são ignorados, como na API de referência.
// `content` aceita string ou lista de partes [{"type":"text","text":"..."}]
// (partes não-texto, ex. imagem, são ignoradas — ver limites no .cpp).
bool parse_chat_completion_request(const std::string& body,
                                   ChatCompletionRequest& out,
                                   std::string& erro);

// Monta o JSON de resposta (object "chat.completion") de uma resposta
// completa, sem streaming. `finish_reason`: "stop", "length", ...
// `prompt_tokens`/`completion_tokens` negativos = desconhecidos: o bloco
// "usage" é omitido em vez de inventar número.
std::string build_chat_completion_response(const std::string& id,
                                           int64_t created_unix,
                                           const std::string& model,
                                           const std::string& content,
                                           const std::string& finish_reason = "stop",
                                           int prompt_tokens = -1,
                                           int completion_tokens = -1);

// Monta um chunk de streaming (object "chat.completion.chunk") já no
// formato SSE pronto para escrever no socket: "data: {...}\n\n".
// - Primeiro chunk: passe first=true (inclui delta.role="assistant",
//   delta.content pode ir vazio) — é o que os clientes esperam.
// - Chunks do meio: delta_content com o pedaço novo, finish_reason vazio.
// - Último chunk: finish_reason preenchido ("stop"/"length"), content vazio.
// Depois do último chunk, envie build_stream_done().
std::string build_chat_completion_chunk_sse(const std::string& id,
                                            int64_t created_unix,
                                            const std::string& model,
                                            const std::string& delta_content,
                                            const std::string& finish_reason = "",
                                            bool first = false);

// Linha final do streaming SSE: "data: [DONE]\n\n".
std::string build_stream_done_sse();

struct ModelInfo {
    std::string id;
    int64_t created_unix = 0;
    std::string owned_by = "luna";
};

// Monta o JSON de GET /v1/models (object "list" de object "model").
std::string build_models_response(const std::vector<ModelInfo>& models);

// Atalho: só os ids, todos com o mesmo `created_unix` e owned_by "luna".
std::string build_models_response(const std::vector<std::string>& ids,
                                  int64_t created_unix);

// Monta o JSON de erro no formato da API: {"error":{message,type,code}}.
// `code` vazio vira null. Ex.: type "invalid_request_error".
std::string build_error_response(const std::string& message,
                                 const std::string& type = "invalid_request_error",
                                 const std::string& code = "");

// Id no formato esperado pelos clientes: "chatcmpl-" + hex de `n`.
// Quem chama fornece o contador/aleatório (função pura, sem relógio/RNG).
std::string format_completion_id(uint64_t n);

}  // namespace api_openai
}  // namespace luna
