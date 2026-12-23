// API compatível estilo OpenAI — tradução JSON pura (ver api_openai.h).
//
// Por que um parser próprio aqui e não só jsonlite.h: jsonlite lê campos
// simples de objetos planos (primeira ocorrência da chave), o que quebra
// com "messages":[...] aninhado e com texto do usuário contendo, por
// exemplo, a palavra "temperature". Então este arquivo traz um parser
// JSON mínimo e completo (objeto/lista/string/número/bool/null) só para
// o pedido, e reaproveita luna::json::escape/append_utf8 do jsonlite.h
// para montar as respostas. Limites honestos:
// - content em partes: só partes "text" entram; imagem/áudio são
//   ignorados (a rota de visão da luna é outra).
// - Sem tools/function calling, response_format, logprobs, seed, stop:
//   campos desconhecidos são ignorados, não emulados.
// - Uma única choice (n>1 é ignorado), como o motor gera uma resposta.
#include "luna/api_openai.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <utility>

#include "luna/jsonlite.h"

namespace luna {
namespace api_openai {
namespace {

// ---------- Parser JSON mínimo (interno) ----------

struct Value {
    enum class Type { Null, Bool, Number, String, Array, Object };
    Type type = Type::Null;
    bool boolean = false;
    double number = 0.0;
    std::string str;
    std::vector<Value> array;
    std::map<std::string, Value> object;

    const Value* find(const std::string& key) const {
        if (type != Type::Object) return nullptr;
        auto it = object.find(key);
        return it == object.end() ? nullptr : &it->second;
    }
};

struct Parser {
    const std::string& s;
    size_t p = 0;
    int depth = 0;

    explicit Parser(const std::string& text) : s(text) {}

    void skip_ws() {
        while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) ++p;
    }
    bool consume(char c) {
        skip_ws();
        if (p < s.size() && s[p] == c) { ++p; return true; }
        return false;
    }
    bool literal(const char* word) {
        size_t n = std::char_traits<char>::length(word);
        if (s.compare(p, n, word) == 0) { p += n; return true; }
        return false;
    }

    bool parse_string(std::string& out) {
        if (p >= s.size() || s[p] != '"') return false;
        ++p;
        out.clear();
        while (p < s.size()) {
            char c = s[p];
            if (c == '"') { ++p; return true; }
            if ((unsigned char)c < 0x20) return false;  // controle cru: JSON inválido
            if (c != '\\') { out += c; ++p; continue; }
            if (p + 1 >= s.size()) return false;
            char e = s[p + 1];
            switch (e) {
                case '"': out += '"'; p += 2; break;
                case '\\': out += '\\'; p += 2; break;
                case '/': out += '/'; p += 2; break;
                case 'b': out += '\b'; p += 2; break;
                case 'f': out += '\f'; p += 2; break;
                case 'n': out += '\n'; p += 2; break;
                case 'r': out += '\r'; p += 2; break;
                case 't': out += '\t'; p += 2; break;
                case 'u': {
                    if (p + 5 >= s.size()) return false;
                    unsigned cp = (unsigned)std::strtoul(s.substr(p + 2, 4).c_str(), nullptr, 16);
                    p += 6;
                    // Par substituto (emoji etc.): junta os dois \uXXXX.
                    if (cp >= 0xD800 && cp < 0xDC00 && p + 5 < s.size() &&
                        s[p] == '\\' && s[p + 1] == 'u') {
                        unsigned lo = (unsigned)std::strtoul(s.substr(p + 2, 4).c_str(), nullptr, 16);
                        if (lo >= 0xDC00 && lo < 0xE000) {
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                            p += 6;
                        }
                    }
                    json::append_utf8(out, cp);
                    break;
                }
                default: return false;
            }
        }
        return false;  // string sem fechar
    }

    bool parse_value(Value& out) {
        if (++depth > 64) return false;  // aninhamento absurdo: recusa
        skip_ws();
        bool ok = false;
        if (p >= s.size()) {
            ok = false;
        } else if (s[p] == '{') {
            ++p;
            out.type = Value::Type::Object;
            ok = true;
            if (!consume('}')) {
                while (ok) {
                    skip_ws();
                    std::string key;
                    ok = parse_string(key) && consume(':');
                    if (ok) ok = parse_value(out.object[key]);
                    if (ok && consume(',')) continue;
                    if (ok) ok = consume('}');
                    break;
                }
            }
        } else if (s[p] == '[') {
            ++p;
            out.type = Value::Type::Array;
            ok = true;
            if (!consume(']')) {
                while (ok) {
                    out.array.emplace_back();
                    ok = parse_value(out.array.back());
                    if (ok && consume(',')) continue;
                    if (ok) ok = consume(']');
                    break;
                }
            }
        } else if (s[p] == '"') {
            out.type = Value::Type::String;
            ok = parse_string(out.str);
        } else if (literal("true")) {
            out.type = Value::Type::Bool; out.boolean = true; ok = true;
        } else if (literal("false")) {
            out.type = Value::Type::Bool; out.boolean = false; ok = true;
        } else if (literal("null")) {
            out.type = Value::Type::Null; ok = true;
        } else {
            char* end = nullptr;
            out.number = std::strtod(s.c_str() + p, &end);
            ok = end != s.c_str() + p && std::isfinite(out.number);
            if (ok) { out.type = Value::Type::Number; p = (size_t)(end - s.c_str()); }
        }
        --depth;
        return ok;
    }

    bool parse(Value& out) {
        if (!parse_value(out)) return false;
        skip_ws();
        return p == s.size();  // lixo depois do JSON: recusa
    }
};

bool role_valida(const std::string& role) {
    return role == "system" || role == "user" || role == "assistant" ||
           role == "developer" || role == "tool";
}

// Achata o content de uma mensagem: string direta ou lista de partes
// (só "text" entra). Retorna false se o formato não for nenhum dos dois.
bool achatar_content(const Value& v, std::string& out) {
    if (v.type == Value::Type::String) { out = v.str; return true; }
    if (v.type != Value::Type::Array) return false;
    out.clear();
    for (const Value& parte : v.array) {
        const Value* tipo = parte.find("type");
        const Value* texto = parte.find("text");
        if (tipo && tipo->type == Value::Type::String && tipo->str == "text" &&
            texto && texto->type == Value::Type::String) {
            out += texto->str;
        }
        // Parte não-texto (imagem etc.): ignorada de propósito.
    }
    return true;
}

std::string quoted(const std::string& s) { return "\"" + json::escape(s) + "\""; }

}  // namespace

bool parse_chat_completion_request(const std::string& body,
                                   ChatCompletionRequest& out,
                                   std::string& erro) {
    out = ChatCompletionRequest{};
    erro.clear();

    Value raiz;
    Parser parser(body);
    if (!parser.parse(raiz) || raiz.type != Value::Type::Object) {
        erro = "corpo do pedido não é um objeto JSON válido";
        return false;
    }

    if (const Value* v = raiz.find("model")) {
        if (v->type != Value::Type::String) { erro = "\"model\" deve ser texto"; return false; }
        out.model = v->str;
    }

    const Value* messages = raiz.find("messages");
    if (!messages || messages->type != Value::Type::Array || messages->array.empty()) {
        erro = "\"messages\" deve ser uma lista não vazia";
        return false;
    }
    for (const Value& m : messages->array) {
        const Value* role = m.find("role");
        const Value* content = m.find("content");
        if (!role || role->type != Value::Type::String || !role_valida(role->str)) {
            erro = "cada mensagem precisa de \"role\" válido (system/user/assistant/developer/tool)";
            return false;
        }
        ChatMessage msg;
        msg.role = role->str;
        if (content && !achatar_content(*content, msg.content)) {
            erro = "\"content\" deve ser texto ou lista de partes de texto";
            return false;
        }
        out.messages.push_back(std::move(msg));
    }

    if (const Value* v = raiz.find("temperature")) {
        if (v->type != Value::Type::Number || v->number < 0.0 || v->number > 2.0) {
            erro = "\"temperature\" deve ser número entre 0 e 2";
            return false;
        }
        out.has_temperature = true;
        out.temperature = v->number;
    }
    if (const Value* v = raiz.find("top_p")) {
        if (v->type != Value::Type::Number || v->number <= 0.0 || v->number > 1.0) {
            erro = "\"top_p\" deve ser número entre 0 (exclusivo) e 1";
            return false;
        }
        out.has_top_p = true;
        out.top_p = v->number;
    }
    // "max_tokens" é o nome clássico; clientes novos mandam
    // "max_completion_tokens". Aceita os dois (o novo tem prioridade).
    const Value* max_tokens = raiz.find("max_completion_tokens");
    if (!max_tokens) max_tokens = raiz.find("max_tokens");
    if (max_tokens && max_tokens->type != Value::Type::Null) {
        if (max_tokens->type != Value::Type::Number || max_tokens->number < 1.0 ||
            max_tokens->number > 1000000.0) {
            erro = "\"max_tokens\" deve ser inteiro positivo";
            return false;
        }
        out.max_tokens = (int)max_tokens->number;
    }
    if (const Value* v = raiz.find("stream")) {
        if (v->type != Value::Type::Bool) { erro = "\"stream\" deve ser true ou false"; return false; }
        out.stream = v->boolean;
    }
    return true;
}

std::string build_chat_completion_response(const std::string& id,
                                           int64_t created_unix,
                                           const std::string& model,
                                           const std::string& content,
                                           const std::string& finish_reason,
                                           int prompt_tokens,
                                           int completion_tokens) {
    std::string out = "{\"id\":" + quoted(id) +
                      ",\"object\":\"chat.completion\"" +
                      ",\"created\":" + std::to_string(created_unix) +
                      ",\"model\":" + quoted(model) +
                      ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":" +
                      quoted(content) + "},\"finish_reason\":" + quoted(finish_reason) + "}]";
    if (prompt_tokens >= 0 && completion_tokens >= 0) {
        out += ",\"usage\":{\"prompt_tokens\":" + std::to_string(prompt_tokens) +
               ",\"completion_tokens\":" + std::to_string(completion_tokens) +
               ",\"total_tokens\":" + std::to_string(prompt_tokens + completion_tokens) + "}";
    }
    out += "}";
    return out;
}

std::string build_chat_completion_chunk_sse(const std::string& id,
                                            int64_t created_unix,
                                            const std::string& model,
                                            const std::string& delta_content,
                                            const std::string& finish_reason,
                                            bool first) {
    std::string delta = "{";
    bool virgula = false;
    if (first) { delta += "\"role\":\"assistant\""; virgula = true; }
    if (!delta_content.empty() || first) {
        if (virgula) delta += ",";
        delta += "\"content\":" + quoted(delta_content);
    }
    delta += "}";

    std::string out = "data: {\"id\":" + quoted(id) +
                      ",\"object\":\"chat.completion.chunk\"" +
                      ",\"created\":" + std::to_string(created_unix) +
                      ",\"model\":" + quoted(model) +
                      ",\"choices\":[{\"index\":0,\"delta\":" + delta +
                      ",\"finish_reason\":" +
                      (finish_reason.empty() ? std::string("null") : quoted(finish_reason)) +
                      "}]}\n\n";
    return out;
}

std::string build_stream_done_sse() { return "data: [DONE]\n\n"; }

std::string build_models_response(const std::vector<ModelInfo>& models) {
    std::string out = "{\"object\":\"list\",\"data\":[";
    bool primeiro = true;
    for (const ModelInfo& m : models) {
        if (!primeiro) out += ",";
        primeiro = false;
        out += "{\"id\":" + quoted(m.id) +
               ",\"object\":\"model\",\"created\":" + std::to_string(m.created_unix) +
               ",\"owned_by\":" + quoted(m.owned_by) + "}";
    }
    out += "]}";
    return out;
}

std::string build_models_response(const std::vector<std::string>& ids,
                                  int64_t created_unix) {
    std::vector<ModelInfo> models;
    models.reserve(ids.size());
    for (const std::string& id : ids) models.push_back(ModelInfo{id, created_unix, "luna"});
    return build_models_response(models);
}

std::string build_error_response(const std::string& message,
                                 const std::string& type,
                                 const std::string& code) {
    return "{\"error\":{\"message\":" + quoted(message) +
           ",\"type\":" + quoted(type) +
           ",\"param\":null,\"code\":" +
           (code.empty() ? std::string("null") : quoted(code)) + "}}";
}

std::string format_completion_id(uint64_t n) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "chatcmpl-%016llx", (unsigned long long)n);
    return buf;
}

}  // namespace api_openai
}  // namespace luna
