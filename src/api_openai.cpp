#include "luna/api_openai.h"
#include "luna/jsonlite.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <map>
#include <set>
#include <utility>

namespace luna { namespace openai {
namespace {

// ---------- JSON minimo recursivo (objeto/array/string/numero/bool/null) ----------
// O jsonlite.h le campos planos; messages/tools sao aninhados, entao esta
// camada tem parser proprio com tetos (profundidade e tamanho) — entrada
// de rede nunca vira recursao infinita nem alocacao sem limite.
struct Json {
    enum Tipo { Nulo, Bool, Num, Str, Arr, Obj } tipo = Nulo;
    bool b = false;
    double num = 0;
    std::string str;
    std::vector<Json> arr;
    std::vector<std::pair<std::string, Json>> obj;
    const Json* get(const std::string& k) const {
        if (tipo != Obj) return nullptr;
        for (auto& kv : obj) if (kv.first == k) return &kv.second;
        return nullptr;
    }
    bool is_str() const { return tipo == Str; }
};

struct Parser {
    const std::string& s; size_t p = 0; bool falhou = false;
    size_t nos = 0;  // teto de nos: 300k chaves num corpo de 4 MB viravam
                     // amplificacao de CPU/memoria (medido: 4,6 s na VM)
    static constexpr size_t kMaxNos = 65536;
    explicit Parser(const std::string& in) : s(in) {}
    void espacos() { while (p < s.size() && (s[p]==' '||s[p]=='\t'||s[p]=='\n'||s[p]=='\r')) ++p; }
    bool espera(char c) { espacos(); if (p < s.size() && s[p] == c) { ++p; return true; } falhou = true; return false; }
    std::string texto() {
        std::string out;
        if (!espera('"')) return out;
        while (p < s.size() && s[p] != '"') {
            char c = s[p];
            if ((unsigned char)c < 0x20) { falhou = true; return out; }
            if (c == '\\' && p + 1 < s.size()) {
                char n = s[p + 1];
                if (n == 'n') { out += '\n'; p += 2; }
                else if (n == 't') { out += '\t'; p += 2; }
                else if (n == 'r') { out += '\r'; p += 2; }
                else if (n == 'b') { out += '\b'; p += 2; }
                else if (n == 'f') { out += '\f'; p += 2; }
                else if (n == 'u' && p + 5 < s.size()) {
                    unsigned cp = (unsigned)std::strtoul(s.substr(p + 2, 4).c_str(), nullptr, 16);
                    p += 6;
                    if (cp >= 0xD800 && cp < 0xDC00 && p + 5 < s.size() && s[p] == '\\' && s[p+1] == 'u') {
                        unsigned lo = (unsigned)std::strtoul(s.substr(p + 2, 4).c_str(), nullptr, 16);
                        if (lo >= 0xDC00 && lo < 0xE000) { cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00); p += 6; }
                    }
                    json::append_utf8(out, cp);
                } else { out += n; p += 2; }
            } else { out += c; ++p; }
        }
        if (p >= s.size()) { falhou = true; return out; }
        ++p;  // fecha aspas
        return out;
    }
    Json valor(int prof) {
        Json j;
        if (++nos > kMaxNos) { falhou = true; return j; }
        if (prof > 32) { falhou = true; return j; }
        espacos();
        if (p >= s.size()) { falhou = true; return j; }
        char c = s[p];
        if (c == '{') {
            j.tipo = Json::Obj; ++p; espacos();
            if (p < s.size() && s[p] == '}') { ++p; return j; }
            for (;;) {
                espacos();
                std::string k = texto(); if (falhou) return j;
                if (!espera(':')) return j;
                Json v = valor(prof + 1); if (falhou) return j;
                j.obj.emplace_back(k, std::move(v));
                if (j.obj.size() > 4096) { falhou = true; return j; }
                espacos();
                if (p < s.size() && s[p] == ',') { ++p; continue; }
                if (p < s.size() && s[p] == '}') { ++p; return j; }
                falhou = true; return j;
            }
        }
        if (c == '[') {
            j.tipo = Json::Arr; ++p; espacos();
            if (p < s.size() && s[p] == ']') { ++p; return j; }
            for (;;) {
                Json v = valor(prof + 1); if (falhou) return j;
                j.arr.push_back(std::move(v));
                if (j.arr.size() > 4096) { falhou = true; return j; }
                espacos();
                if (p < s.size() && s[p] == ',') { ++p; continue; }
                if (p < s.size() && s[p] == ']') { ++p; return j; }
                falhou = true; return j;
            }
        }
        if (c == '"') { j.tipo = Json::Str; j.str = texto(); return j; }
        if (s.compare(p, 4, "true") == 0) { j.tipo = Json::Bool; j.b = true; p += 4; return j; }
        if (s.compare(p, 5, "false") == 0) { j.tipo = Json::Bool; j.b = false; p += 5; return j; }
        if (s.compare(p, 4, "null") == 0) { j.tipo = Json::Nulo; p += 4; return j; }
        char* fim = nullptr;
        j.num = std::strtod(s.c_str() + p, &fim);
        if (fim == s.c_str() + p || !std::isfinite(j.num)) { falhou = true; return j; }
        j.tipo = Json::Num; p = (size_t)(fim - s.c_str()); return j;
    }
};

bool parse_json(const std::string& s, Json& out) {
    if (s.size() > (4u << 20)) return false;
    Parser ps(s);
    out = ps.valor(0);
    ps.espacos();
    return !ps.falhou && ps.p == s.size();
}

// Serializa de volta (p/ arguments canonico e teto de schema).
std::string serializa(const Json& j) {
    switch (j.tipo) {
        case Json::Nulo: return "null";
        case Json::Bool: return j.b ? "true" : "false";
        case Json::Num: {
            if (j.num == std::floor(j.num) && std::fabs(j.num) < 9e15)
                return std::to_string((long long)j.num);
            char buf[40]; std::snprintf(buf, sizeof(buf), "%.17g", j.num); return buf;
        }
        case Json::Str: return "\"" + json::escape(j.str) + "\"";
        case Json::Arr: {
            std::string o = "[";
            for (size_t i = 0; i < j.arr.size(); ++i) { if (i) o += ","; o += serializa(j.arr[i]); }
            return o + "]";
        }
        case Json::Obj: {
            std::string o = "{";
            for (size_t i = 0; i < j.obj.size(); ++i) {
                if (i) o += ",";
                o += "\"" + json::escape(j.obj[i].first) + "\":" + serializa(j.obj[i].second);
            }
            return o + "}";
        }
    }
    return "null";
}

Erro erro400(const std::string& msg, const std::string& param, const std::string& code = "") {
    Erro e; e.status = 400; e.message = msg; e.param = param; e.code = code; return e;
}
std::string trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace((unsigned char)s[a])) ++a;
    while (b > a && std::isspace((unsigned char)s[b-1])) --b;
    return s.substr(a, b - a);
}
bool nome_tool_valido(const std::string& n) {
    if (n.empty() || n.size() > 64) return false;
    for (char c : n)
        if (!std::isalnum((unsigned char)c) && c != '_' && c != '-') return false;
    return true;
}

}  // namespace

Erro parse_chat_request(const std::string& body, ChatRequest& out) {
    Json raiz;
    if (!parse_json(body, raiz) || raiz.tipo != Json::Obj)
        return erro400("corpo nao e um objeto JSON valido", "", "invalid_json");

    // Campos que mudam o sentido e esta fatia nao faz: recusar nomeando.
    for (const char* campo : {"response_format", "logprobs", "top_logprobs",
                              "modalities", "audio", "prediction", "functions",
                              "function_call"}) {
        if (raiz.get(campo))
            return erro400(std::string("parametro nao suportado nesta API: ") + campo,
                           campo, "unsupported_parameter");
    }
    if (const Json* n = raiz.get("n")) {
        if (n->tipo != Json::Num || n->num != 1)
            return erro400("so n=1 e suportado", "n", "unsupported_parameter");
    }
    if (const Json* m = raiz.get("model")) {
        if (!m->is_str()) return erro400("model deve ser string", "model");
        out.model = m->str;
    }
    const Json* msgs = raiz.get("messages");
    if (!msgs || msgs->tipo != Json::Arr || msgs->arr.empty())
        return erro400("messages e obrigatorio e nao pode ser vazio", "messages");
    if (msgs->arr.size() > 200)
        return erro400("messages acima do teto de 200", "messages");

    std::set<std::string> ids_chamada;  // tool_calls ja vistos no historico
    for (size_t i = 0; i < msgs->arr.size(); ++i) {
        const Json& mj = msgs->arr[i];
        std::string onde = "messages[" + std::to_string(i) + "]";
        if (mj.tipo != Json::Obj) return erro400("mensagem deve ser objeto", onde);
        const Json* role = mj.get("role");
        if (!role || !role->is_str()) return erro400("role obrigatorio", onde + ".role");
        Message msg; msg.role = role->str;
        if (msg.role != "system" && msg.role != "developer" && msg.role != "user" &&
            msg.role != "assistant" && msg.role != "tool")
            return erro400("role nao suportado: " + msg.role, onde + ".role");

        if (const Json* tc = mj.get("tool_calls")) {
            if (msg.role != "assistant")
                return erro400("tool_calls so em mensagem assistant", onde + ".tool_calls");
            if (tc->tipo != Json::Arr) return erro400("tool_calls deve ser lista", onde + ".tool_calls");
            for (auto& cj : tc->arr) {
                const Json* fn = cj.get("function");
                const Json* id = cj.get("id");
                if (!fn || fn->tipo != Json::Obj || !id || !id->is_str() || id->str.empty())
                    return erro400("tool_call sem id/function", onde + ".tool_calls");
                const Json* nm = fn->get("name");
                const Json* ar = fn->get("arguments");
                if (!nm || !nm->is_str() || !ar || !ar->is_str())
                    return erro400("tool_call precisa de function.name e function.arguments (string JSON)",
                                   onde + ".tool_calls");
                Json args;
                if (!parse_json(ar->str, args) || args.tipo != Json::Obj)
                    return erro400("function.arguments nao e um objeto JSON", onde + ".tool_calls");
                msg.tool_calls.push_back({id->str, nm->str, ar->str});
                ids_chamada.insert(id->str);
            }
        }
        if (msg.role == "tool") {
            const Json* id = mj.get("tool_call_id");
            if (!id || !id->is_str() || id->str.empty())
                return erro400("mensagem tool exige tool_call_id", onde + ".tool_call_id");
            if (!ids_chamada.count(id->str))
                return erro400("tool_call_id sem assistant correspondente no historico: " + id->str,
                               onde + ".tool_call_id");
            msg.tool_call_id = id->str;
        }
        const Json* content = mj.get("content");
        if (!content || content->tipo == Json::Nulo) {
            if (msg.tool_calls.empty() && msg.role != "assistant")
                return erro400("content obrigatorio", onde + ".content");
            msg.content_null = true;
        } else if (content->is_str()) {
            msg.content = content->str;
        } else if (content->tipo == Json::Arr) {
            for (auto& parte : content->arr) {
                const Json* tipo = parte.get("type");
                if (!tipo || !tipo->is_str())
                    return erro400("parte de content sem type", onde + ".content");
                if (tipo->str != "text")  // imagem/audio: nao fingir que viu
                    return erro400("parte de content nao suportada: " + tipo->str +
                                   " (so texto nesta API)", onde + ".content",
                                   "unsupported_parameter");
                const Json* txt = parte.get("text");
                if (!txt || !txt->is_str())
                    return erro400("parte text sem campo text", onde + ".content");
                msg.content += txt->str;
            }
        } else {
            return erro400("content deve ser string, lista de partes ou null", onde + ".content");
        }
        if (msg.content.size() > 200000)
            return erro400("content acima do teto de 200000 bytes", onde + ".content");
        out.messages.push_back(std::move(msg));
    }

    if (const Json* tools = raiz.get("tools")) {
        if (tools->tipo != Json::Arr) return erro400("tools deve ser lista", "tools");
        if (tools->arr.size() > 32) return erro400("tools acima do teto de 32", "tools");
        std::set<std::string> nomes;
        for (size_t i = 0; i < tools->arr.size(); ++i) {
            const Json& tj = tools->arr[i];
            std::string onde = "tools[" + std::to_string(i) + "]";
            const Json* tipo = tj.get("type");
            if (!tipo || !tipo->is_str() || tipo->str != "function")
                return erro400("so tools type=function sao suportadas", onde + ".type");
            const Json* fn = tj.get("function");
            if (!fn || fn->tipo != Json::Obj) return erro400("tool sem function", onde + ".function");
            ToolDef def;
            const Json* nm = fn->get("name");
            if (!nm || !nm->is_str() || !nome_tool_valido(nm->str))
                return erro400("nome de tool fora de [a-zA-Z0-9_-]{1,64}", onde + ".function.name");
            def.name = nm->str;
            if (!nomes.insert(def.name).second)
                return erro400("tool duplicada: " + def.name, onde + ".function.name");
            if (const Json* d = fn->get("description"); d && d->is_str()) def.description = d->str;
            if (const Json* params = fn->get("parameters")) {
                if (params->tipo != Json::Obj)
                    return erro400("parameters deve ser objeto JSON Schema", onde + ".function.parameters");
                def.schema_json = serializa(*params);
                if (def.schema_json.size() > 8192)
                    return erro400("schema da tool acima do teto de 8192 bytes", onde + ".function.parameters");
                if (const Json* t = params->get("type"); t && (!t->is_str() || t->str != "object"))
                    return erro400("parameters.type deve ser \"object\"", onde + ".function.parameters");
                if (const Json* req = params->get("required")) {
                    if (req->tipo != Json::Arr)
                        return erro400("required deve ser lista de strings", onde + ".function.parameters");
                    for (auto& r : req->arr) {
                        if (!r.is_str()) return erro400("required deve ser lista de strings",
                                                        onde + ".function.parameters");
                        def.required.push_back(r.str);
                    }
                }
                if (const Json* props = params->get("properties")) {
                    if (props->tipo != Json::Obj)
                        return erro400("properties deve ser objeto", onde + ".function.parameters");
                    for (auto& kv : props->obj) {
                        ToolDef::Prop prop; prop.name = kv.first;
                        if (const Json* t = kv.second.get("type"); t && t->is_str()) prop.type = t->str;
                        if (const Json* en = kv.second.get("enum"); en && en->tipo == Json::Arr)
                            for (auto& v : en->arr) prop.enum_vals.push_back(serializa(v));
                        def.props.push_back(std::move(prop));
                    }
                }
                if (const Json* ap = params->get("additionalProperties");
                    ap && ap->tipo == Json::Bool && !ap->b)
                    def.additional_properties_false = true;
            }
            out.tools.push_back(std::move(def));
        }
    }

    if (const Json* tc = raiz.get("tool_choice")) {
        if (tc->is_str()) {
            if (tc->str != "auto" && tc->str != "none" && tc->str != "required")
                return erro400("tool_choice invalido: " + tc->str, "tool_choice");
            out.tool_choice = tc->str;
        } else if (tc->tipo == Json::Obj) {
            const Json* fn = tc->get("function");
            const Json* nm = fn ? fn->get("name") : nullptr;
            if (!nm || !nm->is_str())
                return erro400("tool_choice objeto precisa de function.name", "tool_choice");
            out.tool_choice = nm->str;
        } else return erro400("tool_choice invalido", "tool_choice");
    }
    if (out.tool_choice != "auto" && out.tool_choice != "none") {
        bool existe = false;
        for (auto& t : out.tools) if (t.name == out.tool_choice) existe = true;
        if (out.tool_choice != "required" && !existe)
            return erro400("tool_choice nomeia tool nao declarada: " + out.tool_choice, "tool_choice");
        if (out.tools.empty())
            return erro400("tool_choice forcado sem tools declaradas", "tool_choice");
    }
    if (const Json* p = raiz.get("parallel_tool_calls")) {
        if (p->tipo != Json::Bool) return erro400("parallel_tool_calls deve ser bool", "parallel_tool_calls");
        out.parallel_tool_calls = p->b;
    }
    if (const Json* t = raiz.get("temperature")) {
        if (t->tipo != Json::Num || t->num < 0 || t->num > 2)
            return erro400("temperature fora da faixa 0..2", "temperature");
        out.temperature = t->num; out.has_temperature = true;
    }
    if (const Json* t = raiz.get("top_p")) {
        if (t->tipo != Json::Num || t->num <= 0 || t->num > 1)
            return erro400("top_p fora da faixa (0,1]", "top_p");
        out.top_p = t->num; out.has_top_p = true;
    }
    const Json* mt = raiz.get("max_completion_tokens");
    if (!mt) mt = raiz.get("max_tokens");
    if (mt) {
        if (mt->tipo != Json::Num || mt->num < 1 || mt->num != std::floor(mt->num))
            return erro400("max_tokens deve ser inteiro positivo", "max_tokens");
        out.max_tokens = (int)std::min(mt->num, 4096.0);  // teto do servidor
    }
    if (const Json* st = raiz.get("stream")) {
        if (st->tipo != Json::Bool) return erro400("stream deve ser bool", "stream");
        out.stream = st->b;
    }
    if (const Json* so = raiz.get("stream_options")) {
        if (const Json* iu = so->get("include_usage"); iu && iu->tipo == Json::Bool)
            out.include_usage = iu->b;
    }
    if (const Json* stop = raiz.get("stop")) {
        if (stop->is_str()) out.stop.push_back(stop->str);
        else if (stop->tipo == Json::Arr) {
            if (stop->arr.size() > 4) return erro400("stop aceita no maximo 4 sequencias", "stop");
            for (auto& v : stop->arr) {
                if (!v.is_str() || v.str.empty()) return erro400("stop deve ser string nao vazia", "stop");
                out.stop.push_back(v.str);
            }
        } else return erro400("stop deve ser string ou lista", "stop");
        for (auto& v : out.stop) if (v.empty()) return erro400("stop vazio nao vale", "stop");
    }
    return Erro{};
}

std::string catalogo_tools(const ChatRequest& req) {
    if (req.tools.empty() || req.tool_choice == "none") return "";
    std::string o =
        "Voce pode chamar ferramentas do cliente. Para chamar, responda SOMENTE com:\n"
        "<tool_call>{\"name\":\"nome_da_ferramenta\",\"arguments\":{...}}</tool_call>\n"
        "sem nenhum outro texto. Se nao precisar de ferramenta, responda em texto normal.\n"
        "Ferramentas disponiveis:\n";
    for (auto& t : req.tools) {
        o += "- " + t.name;
        if (!t.description.empty()) o += ": " + t.description.substr(0, 200);
        o += "\n  parametros:";
        if (t.props.empty()) o += " nenhum";
        for (auto& p : t.props) {
            bool obrig = std::find(t.required.begin(), t.required.end(), p.name) != t.required.end();
            o += " " + p.name + "(" + (p.type.empty() ? "qualquer" : p.type) +
                 (obrig ? ", obrigatorio" : ", opcional") + ")";
        }
        o += "\n";
    }
    if (req.tool_choice == "required")
        o += "Voce DEVE chamar uma ferramenta nesta resposta.\n";
    else if (req.tool_choice != "auto")
        o += "Voce DEVE chamar a ferramenta " + req.tool_choice + " nesta resposta.\n";
    return o;
}

namespace {
bool tipo_confere(const Json& v, const std::string& tipo) {
    if (tipo.empty() || tipo == "qualquer") return true;
    if (tipo == "string") return v.tipo == Json::Str;
    if (tipo == "number") return v.tipo == Json::Num;
    if (tipo == "integer") return v.tipo == Json::Num && v.num == std::floor(v.num);
    if (tipo == "boolean") return v.tipo == Json::Bool;
    if (tipo == "object") return v.tipo == Json::Obj;
    if (tipo == "array") return v.tipo == Json::Arr;
    if (tipo == "null") return v.tipo == Json::Nulo;
    return true;  // tipo fora do subconjunto: nao barrar por desconhecimento
}
std::string limpa_tags(const std::string& texto) {
    std::string o = texto;
    for (;;) {
        size_t a = o.find("<tool_call>");
        if (a == std::string::npos) break;
        size_t b = o.find("</tool_call>", a);
        if (b == std::string::npos) { o.erase(a); break; }
        o.erase(a, b + 12 - a);
    }
    return trim(o);
}
}  // namespace

Extracao extrair_tool_calls(const std::string& texto, const ChatRequest& req,
                            const std::string& id_prefixo) {
    Extracao ex;
    // Coleta blocos <tool_call>...</tool_call>
    std::vector<std::string> blocos;
    size_t pos = 0;
    size_t primeiro = std::string::npos;
    for (;;) {
        size_t a = texto.find("<tool_call>", pos);
        if (a == std::string::npos) break;
        if (primeiro == std::string::npos) primeiro = a;
        size_t b = texto.find("</tool_call>", a);
        if (b == std::string::npos) { blocos.push_back(""); break; }  // cortado
        blocos.push_back(texto.substr(a + 11, b - (a + 11)));
        pos = b + 12;
    }
    if (blocos.empty()) {
        // Forma curta de modelo pequeno: JSON solto nomeando tool declarada.
        std::string t = trim(texto);
        Json j;
        if (!req.tools.empty() && req.tool_choice != "none" && !t.empty() && t[0] == '{' &&
            parse_json(t, j) && j.tipo == Json::Obj && j.get("name") && j.get("name")->is_str()) {
            bool declarada = false;
            for (auto& td : req.tools) if (td.name == j.get("name")->str) declarada = true;
            if (declarada) blocos.push_back(t);
        }
        if (blocos.empty()) { ex.content = trim(texto); return ex; }
        primeiro = 0;
    }
    if (req.tool_choice == "none") {
        ex.content = limpa_tags(texto);
        ex.erro = erro400("modelo chamou ferramenta com tool_choice=none", "tool_choice",
                          "tool_call_invalid");
        return ex;
    }
    size_t teto = req.parallel_tool_calls ? 4 : 1;
    if (blocos.size() > teto) blocos.resize(teto);  // excedente descartado, nao executado

    std::vector<ToolCall> calls;
    for (size_t i = 0; i < blocos.size(); ++i) {
        Json j;
        if (!parse_json(trim(blocos[i]), j) || j.tipo != Json::Obj) {
            ex.content = limpa_tags(texto);
            ex.erro = erro400("chamada de ferramenta nao e JSON valido (cortada ou malformada)",
                              "tools", "tool_call_invalid");
            return ex;
        }
        const Json* nm = j.get("name");
        if (!nm || !nm->is_str()) {
            ex.content = limpa_tags(texto);
            ex.erro = erro400("chamada sem name", "tools", "tool_call_invalid");
            return ex;
        }
        const ToolDef* def = nullptr;
        for (auto& td : req.tools) if (td.name == nm->str) def = &td;
        if (!def) {
            ex.content = limpa_tags(texto);
            ex.erro = erro400("ferramenta nao declarada neste pedido: " + nm->str,
                              "tools", "tool_call_invalid");
            return ex;
        }
        if (req.tool_choice != "auto" && req.tool_choice != "required" &&
            req.tool_choice != nm->str) {
            ex.content = limpa_tags(texto);
            ex.erro = erro400("tool_choice forcava " + req.tool_choice + ", modelo chamou " + nm->str,
                              "tool_choice", "tool_call_invalid");
            return ex;
        }
        Json args;
        const Json* ar = j.get("arguments");
        if (!ar) args.tipo = Json::Obj;
        else if (ar->tipo == Json::Obj) args = *ar;
        else if (ar->is_str() && parse_json(ar->str, args) && args.tipo == Json::Obj) {}
        else {
            ex.content = limpa_tags(texto);
            ex.erro = erro400("arguments de " + nm->str + " nao e objeto JSON",
                              "tools", "tool_call_invalid");
            return ex;
        }
        for (auto& obrig : def->required) {
            if (!args.get(obrig)) {
                ex.content = limpa_tags(texto);
                ex.erro = erro400("falta argumento obrigatorio '" + obrig + "' em " + nm->str,
                                  "tools", "tool_call_invalid");
                return ex;
            }
        }
        for (auto& kv : args.obj) {
            const ToolDef::Prop* prop = nullptr;
            for (auto& p : def->props) if (p.name == kv.first) prop = &p;
            if (!prop) {
                if (def->additional_properties_false) {
                    ex.content = limpa_tags(texto);
                    ex.erro = erro400("argumento nao declarado '" + kv.first + "' em " + nm->str,
                                      "tools", "tool_call_invalid");
                    return ex;
                }
                continue;
            }
            if (!tipo_confere(kv.second, prop->type)) {
                ex.content = limpa_tags(texto);
                ex.erro = erro400("argumento '" + kv.first + "' de " + nm->str +
                                  " devia ser " + prop->type, "tools", "tool_call_invalid");
                return ex;
            }
            if (!prop->enum_vals.empty() &&
                std::find(prop->enum_vals.begin(), prop->enum_vals.end(), serializa(kv.second)) ==
                    prop->enum_vals.end()) {
                ex.content = limpa_tags(texto);
                ex.erro = erro400("argumento '" + kv.first + "' de " + nm->str +
                                  " fora do enum permitido", "tools", "tool_call_invalid");
                return ex;
            }
        }
        calls.push_back({id_prefixo + "_" + std::to_string(i), nm->str, serializa(args)});
    }
    ex.calls = std::move(calls);
    ex.content = primeiro == std::string::npos ? "" : trim(texto.substr(0, primeiro));
    return ex;
}

namespace {
std::string calls_json(const std::vector<ToolCall>& calls) {
    std::string o = "[";
    for (size_t i = 0; i < calls.size(); ++i) {
        if (i) o += ",";
        o += "{\"id\":\"" + json::escape(calls[i].id) + "\",\"type\":\"function\","
             "\"function\":{\"name\":\"" + json::escape(calls[i].name) +
             "\",\"arguments\":\"" + json::escape(calls[i].arguments) + "\"}}";
    }
    return o + "]";
}
std::string usage_json(int pt, int ct) {
    return "\"usage\":{\"prompt_tokens\":" + std::to_string(pt) +
           ",\"completion_tokens\":" + std::to_string(ct) +
           ",\"total_tokens\":" + std::to_string(pt + ct) + "}";
}
}  // namespace

std::string resposta_json(const std::string& id, long long created,
                          const std::string& model, const std::string& content,
                          const std::vector<ToolCall>& calls,
                          const std::string& finish_reason,
                          int prompt_tokens, int completion_tokens) {
    std::string o = "{\"id\":\"" + json::escape(id) +
        "\",\"object\":\"chat.completion\",\"created\":" + std::to_string(created) +
        ",\"model\":\"" + json::escape(model) + "\",\"choices\":[{\"index\":0,\"message\":"
        "{\"role\":\"assistant\",\"content\":";
    o += calls.empty() || !content.empty()
             ? "\"" + json::escape(content) + "\""
             : "null";
    if (!calls.empty()) o += ",\"tool_calls\":" + calls_json(calls);
    o += "},\"finish_reason\":\"" + finish_reason + "\"}]," +
         usage_json(prompt_tokens, completion_tokens) + "}";
    return o;
}

std::string sse_chunks(const std::string& id, long long created,
                       const std::string& model, const std::string& content,
                       const std::vector<ToolCall>& calls,
                       const std::string& finish_reason,
                       int prompt_tokens, int completion_tokens,
                       bool include_usage) {
    auto cab = [&](const std::string& delta, const std::string& finish) {
        return "data: {\"id\":\"" + json::escape(id) +
               "\",\"object\":\"chat.completion.chunk\",\"created\":" +
               std::to_string(created) + ",\"model\":\"" + json::escape(model) +
               "\",\"choices\":[{\"index\":0,\"delta\":" + delta +
               ",\"finish_reason\":" + finish + "}]}\n\n";
    };
    std::string o = cab("{\"role\":\"assistant\",\"content\":\"\"}", "null");
    if (!content.empty())
        o += cab("{\"content\":\"" + json::escape(content) + "\"}", "null");
    if (!calls.empty()) {
        std::string delta = "{\"tool_calls\":[";
        for (size_t i = 0; i < calls.size(); ++i) {
            if (i) delta += ",";
            delta += "{\"index\":" + std::to_string(i) + ",\"id\":\"" +
                     json::escape(calls[i].id) + "\",\"type\":\"function\","
                     "\"function\":{\"name\":\"" + json::escape(calls[i].name) +
                     "\",\"arguments\":\"" + json::escape(calls[i].arguments) + "\"}}";
        }
        delta += "]}";
        o += cab(delta, "null");
    }
    o += cab("{}", "\"" + finish_reason + "\"");
    if (include_usage) {
        o += "data: {\"id\":\"" + json::escape(id) +
             "\",\"object\":\"chat.completion.chunk\",\"created\":" +
             std::to_string(created) + ",\"model\":\"" + json::escape(model) +
             "\",\"choices\":[]," + usage_json(prompt_tokens, completion_tokens) + "}\n\n";
    }
    o += "data: [DONE]\n\n";
    return o;
}

std::string erro_json(const Erro& e) {
    return "{\"error\":{\"message\":\"" + json::escape(e.message) +
           "\",\"type\":\"" + json::escape(e.type) + "\",\"param\":" +
           (e.param.empty() ? std::string("null") : "\"" + json::escape(e.param) + "\"") +
           ",\"code\":" +
           (e.code.empty() ? std::string("null") : "\"" + json::escape(e.code) + "\"") + "}}";
}

std::string models_json(const std::vector<std::string>& ids, long long created) {
    std::string o = "{\"object\":\"list\",\"data\":[";
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i) o += ",";
        o += "{\"id\":\"" + json::escape(ids[i]) + "\",\"object\":\"model\",\"created\":" +
             std::to_string(created) + ",\"owned_by\":\"luna\"}";
    }
    return o + "]}";
}

bool bearer_confere(const std::string& authorization_header, const std::string& chave) {
    if (chave.empty()) return false;
    const std::string pre = "Bearer ";
    if (authorization_header.size() != pre.size() + chave.size() ||
        authorization_header.compare(0, pre.size(), pre) != 0)
        return false;
    unsigned dif = 0;  // tempo constante: nao vaza prefixo certo pelo relogio
    for (size_t i = 0; i < chave.size(); ++i)
        dif |= (unsigned)(authorization_header[pre.size() + i] ^ chave[i]);
    return dif == 0;
}

bool host_permitido(const std::string& host_header, const std::string& host_ligado, int port) {
    std::string h = trim(host_header);
    if (h.empty()) return false;
    // Tira :porta (mas nao quebra [::1]:porta)
    std::string sem_porta = h;
    if (!h.empty() && h[0] == '[') {
        size_t fecha = h.find(']');
        if (fecha == std::string::npos) return false;
        sem_porta = h.substr(1, fecha - 1);
        std::string resto = h.substr(fecha + 1);
        if (!resto.empty() && resto != ":" + std::to_string(port)) return false;
    } else {
        size_t dois = h.rfind(':');
        if (dois != std::string::npos) {
            if (h.substr(dois + 1) != std::to_string(port)) return false;
            sem_porta = h.substr(0, dois);
        }
    }
    std::string baixo = sem_porta;
    for (auto& c : baixo) c = (char)std::tolower((unsigned char)c);
    if (baixo == "localhost" || baixo == "127.0.0.1" || baixo == "::1") return true;
    std::string ligado = host_ligado;
    for (auto& c : ligado) c = (char)std::tolower((unsigned char)c);
    // 0.0.0.0 = todas as interfaces: nao identifica um Host, nao libera sozinho
    return !ligado.empty() && ligado != "0.0.0.0" && baixo == ligado;
}

}}  // namespace luna::openai
