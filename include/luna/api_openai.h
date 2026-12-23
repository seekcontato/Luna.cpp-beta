#pragma once
// API estilo OpenAI (fatia serve, Luna.cpp-beta): camada PURA de traducao
// JSON <-> estruturas, sem socket e sem modelo — testavel em luna_testes.
//
// Distincao que organiza tudo (desenho api-compat §3):
//  A) tools do CLIENTE: declaradas no pedido, o modelo pede a chamada
//     (tool_calls), QUEM EXECUTA E O CLIENTE. A Luna nunca executa tool
//     declarada pelo cliente e nunca mapeia nome igual p/ ferramenta
//     interna (mesmo nome, donos diferentes).
//  B) ferramentas internas do agente (listar/ler/buscar/hora/notas):
//     executadas pelo runtime, sandbox na pasta-base, SO LEITURA nesta
//     fatia — ver agente.h (executar_ferramenta_leitura) e a rota
//     POST /api/agente, desligada por padrao.
#include <string>
#include <vector>

namespace luna { namespace openai {

struct ToolDef {
    std::string name, description;
    // Subconjunto de JSON Schema conferido na chamada gerada:
    std::vector<std::string> required;
    struct Prop { std::string name, type; std::vector<std::string> enum_vals; };
    std::vector<Prop> props;
    bool additional_properties_false = false;
    std::string schema_json;  // serializado (teto conferido na entrada)
};

struct ToolCall {
    std::string id;         // call_... (unico no pedido)
    std::string name;
    std::string arguments;  // STRING contendo JSON objeto (nunca objeto)
};

struct Message {
    std::string role;       // system|developer|user|assistant|tool
    std::string content;    // "" se null (assistant com tool_calls)
    bool content_null = false;
    std::vector<ToolCall> tool_calls;  // so assistant
    std::string tool_call_id;          // so tool
};

struct ChatRequest {
    std::string model;                  // "" = usa o carregado
    std::vector<Message> messages;
    std::vector<ToolDef> tools;
    std::string tool_choice = "auto";   // auto|none|required|<nome>
    bool parallel_tool_calls = false;   // padrao false (modelo pequeno)
    double temperature = 0.7;
    bool has_temperature = false;
    double top_p = 1.0;
    bool has_top_p = false;
    int max_tokens = 256;
    bool stream = false;
    bool include_usage = false;         // stream_options.include_usage
    std::vector<std::string> stop;
};

struct Erro {
    int status = 400;
    std::string message, type = "invalid_request_error", param, code;
    bool ok() const { return message.empty(); }
};

// Parse + validacao de entrada (antes de gastar geracao no A32).
// Campo que mudaria o sentido e nao e suportado (response_format,
// logprobs, n>1...) e RECUSADO nomeando o campo — fingir, nao.
Erro parse_chat_request(const std::string& body, ChatRequest& out);

// Catalogo compacto das tools p/ entrar no prompt (nome, descricao curta,
// parametros nome/tipo/obrigatorio). "" se nao ha tools ou tool_choice=none.
std::string catalogo_tools(const ChatRequest& req);

// Extrai chamadas <tool_call>{"name":..,"arguments":{..}}</tool_call> do
// texto gerado e CONFERE contra as tools declaradas (nome, argumentos
// objeto JSON, obrigatorios, tipos do subconjunto, enum,
// additionalProperties:false, tool_choice, teto paralelo).
// - sucesso: calls preenchidas, content = preambulo (sem tags), erro vazio
// - chamada invalida: calls vazia, content = texto limpo das tags,
//   erro descreve o problema (quem chama decide: auto -> devolve texto;
//   required/forcado -> tenta 1 vez de novo e depois 502)
// - sem chamada: calls vazia, content = texto, erro vazio
struct Extracao { std::string content; std::vector<ToolCall> calls; Erro erro; };
Extracao extrair_tool_calls(const std::string& texto, const ChatRequest& req,
                            const std::string& id_prefixo);

std::string resposta_json(const std::string& id, long long created,
                          const std::string& model, const std::string& content,
                          const std::vector<ToolCall>& calls,
                          const std::string& finish_reason,
                          int prompt_tokens, int completion_tokens);

// Chunks SSE (bufferizados nesta fatia: geracao inteira, depois chunks —
// protocolo valido; com tools nunca sai argumento parcial nao conferido).
std::string sse_chunks(const std::string& id, long long created,
                       const std::string& model, const std::string& content,
                       const std::vector<ToolCall>& calls,
                       const std::string& finish_reason,
                       int prompt_tokens, int completion_tokens,
                       bool include_usage);

std::string erro_json(const Erro& e);
std::string models_json(const std::vector<std::string>& ids, long long created);

// ---- seguranca do serve (puro, testavel) ----
// Authorization: Bearer <chave>, comparacao em tempo constante.
// Chave vazia = sem auth configurada: devolve false (quem chama decide
// se isso e permitido; com agente ligado, nem sobe sem chave).
bool bearer_confere(const std::string& authorization_header, const std::string& chave);
// Host aceito: localhost, 127.0.0.1, [::1] ou o host ligado, com ou sem
// :porta do serve. Defesa contra DNS rebinding nas rotas do agente.
bool host_permitido(const std::string& host_header, const std::string& host_ligado, int port);

}}  // namespace luna::openai
