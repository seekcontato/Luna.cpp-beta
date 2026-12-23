#include "luna/cerebro_gate.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <set>
#include <unordered_set>
#include <utility>

namespace luna::cerebro {
namespace {

// ---------- UTF-8 mínimo (pt-BR: ASCII + Latin-1 + Latin Extended-A) ----------

uint32_t decodificar(const std::string& s, size_t i, size_t& len) {
    const auto b = static_cast<unsigned char>(s[i]);
    if (b < 0x80) { len = 1; return b; }
    if ((b & 0xE0) == 0xC0 && i + 1 < s.size()) {
        len = 2;
        return (uint32_t(b & 0x1F) << 6) |
               uint32_t(static_cast<unsigned char>(s[i + 1]) & 0x3F);
    }
    if ((b & 0xF0) == 0xE0 && i + 2 < s.size()) {
        len = 3;
        return (uint32_t(b & 0x0F) << 12) |
               (uint32_t(static_cast<unsigned char>(s[i + 1]) & 0x3F) << 6) |
               uint32_t(static_cast<unsigned char>(s[i + 2]) & 0x3F);
    }
    if ((b & 0xF8) == 0xF0 && i + 3 < s.size()) {
        len = 4;
        return (uint32_t(b & 0x07) << 18) |
               (uint32_t(static_cast<unsigned char>(s[i + 1]) & 0x3F) << 12) |
               (uint32_t(static_cast<unsigned char>(s[i + 2]) & 0x3F) << 6) |
               uint32_t(static_cast<unsigned char>(s[i + 3]) & 0x3F);
    }
    len = 1; // byte inválido: trata como separador
    return 0xFFFD;
}

void codificar(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

bool eh_letra(uint32_t cp) {
    if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z')) return true;
    if (cp >= 0xC0 && cp <= 0xFF && cp != 0xD7 && cp != 0xF7) return true;
    if (cp >= 0x100 && cp <= 0x17F) return true;
    return false;
}

bool eh_maiuscula(uint32_t cp) {
    if (cp >= 'A' && cp <= 'Z') return true;
    if (cp >= 0xC0 && cp <= 0xDE && cp != 0xD7) return true;
    if (cp >= 0x100 && cp <= 0x17E && (cp % 2) == 0) return true;
    return false;
}

uint32_t minuscula(uint32_t cp) {
    if (cp >= 'A' && cp <= 'Z') return cp + 32;
    if (cp >= 0xC0 && cp <= 0xDE && cp != 0xD7) return cp + 32;
    if (cp >= 0x100 && cp <= 0x17E && (cp % 2) == 0) return cp + 1;
    return cp;
}

// Minúscula sem acento, para comparar formas ("França" -> "franca").
uint32_t normalizar_cp(uint32_t cp) {
    cp = minuscula(cp);
    if (cp >= 0xE0 && cp <= 0xE5) return 'a';
    if (cp == 0xE6) return 'a';                    // æ
    if (cp == 0xE7) return 'c';                    // ç
    if (cp >= 0xE8 && cp <= 0xEB) return 'e';
    if (cp >= 0xEC && cp <= 0xEF) return 'i';
    if (cp == 0xF1) return 'n';                    // ñ
    if (cp >= 0xF2 && cp <= 0xF6) return 'o';
    if (cp == 0xF8) return 'o';                    // ø
    if (cp >= 0xF9 && cp <= 0xFC) return 'u';
    if (cp == 0xFD || cp == 0xFF) return 'y';
    if (cp == 0xDF) return 's';                    // ß
    return cp;
}

std::string normalizar_texto(const std::string& s) {
    std::string out;
    for (size_t i = 0; i < s.size();) {
        size_t len = 1;
        const uint32_t cp = decodificar(s, i, len);
        codificar(out, normalizar_cp(cp));
        i += len;
    }
    return out;
}

std::string minusculas_texto(const std::string& s) {
    std::string out;
    for (size_t i = 0; i < s.size();) {
        size_t len = 1;
        const uint32_t cp = decodificar(s, i, len);
        codificar(out, minuscula(cp));
        i += len;
    }
    return out;
}

// ---------- Tokenização ----------

struct Token {
    std::string original;
    std::string norm; // minúsculas, sem acento
    size_t letras = 0;
    bool capitalizada = false; // primeira letra maiúscula, resto não todo
    bool sigla = false;        // 2+ letras, todas maiúsculas
    bool numero = false;       // só dígitos (com ./- internos, ex. datas)
    bool inicio_frase = false;
};

std::vector<Token> tokenizar(const std::string& s) {
    std::vector<Token> tokens;
    bool inicio = true;
    size_t i = 0;
    while (i < s.size()) {
        size_t len = 1;
        const uint32_t cp = decodificar(s, i, len);
        const bool digito = cp >= '0' && cp <= '9';
        if (!eh_letra(cp) && !digito) {
            if (cp == '.' || cp == '!' || cp == '?' || cp == '\n') inicio = true;
            i += len;
            continue;
        }
        Token t;
        t.inicio_frase = inicio;
        inicio = false;
        t.numero = digito;
        bool primeira = true;
        bool alguma_minuscula = false;
        while (i < s.size()) {
            size_t l = 1;
            const uint32_t c = decodificar(s, i, l);
            const bool d = c >= '0' && c <= '9';
            if (t.numero) {
                if (d) {
                    t.original.append(s, i, l);
                    t.norm.push_back(static_cast<char>(c));
                    i += l;
                    continue;
                }
                // separador interno de data/número: 15/11/1889, 1.500
                if ((c == '/' || c == '.' || c == '-') && i + l < s.size() &&
                    s[i + l] >= '0' && s[i + l] <= '9') {
                    t.original.append(s, i, l);
                    t.norm.push_back(static_cast<char>(c));
                    i += l;
                    continue;
                }
                break;
            }
            if (!eh_letra(c) && !d) break;
            if (eh_letra(c)) {
                ++t.letras;
                if (primeira && eh_maiuscula(c)) t.capitalizada = true;
                if (!eh_maiuscula(c)) alguma_minuscula = true;
                codificar(t.norm, normalizar_cp(c));
            } else {
                t.norm.push_back(static_cast<char>(c));
            }
            primeira = false;
            t.original.append(s, i, l);
            i += l;
        }
        if (!t.numero && t.letras >= 2 && t.capitalizada && !alguma_minuscula) {
            t.sigla = true;
            t.capitalizada = false;
        }
        tokens.push_back(std::move(t));
    }
    return tokens;
}

bool contem_sequencia(const std::vector<Token>& tokens,
                      const std::vector<std::string>& seq) {
    if (seq.empty() || tokens.size() < seq.size()) return false;
    for (size_t i = 0; i + seq.size() <= tokens.size(); ++i) {
        bool igual = true;
        for (size_t j = 0; j < seq.size(); ++j) {
            if (tokens[i + j].norm != seq[j]) { igual = false; break; }
        }
        if (igual) return true;
    }
    return false;
}

bool alguma_sequencia(const std::vector<Token>& tokens,
                      const std::vector<std::vector<std::string>>& seqs) {
    for (const auto& seq : seqs) {
        if (contem_sequencia(tokens, seq)) return true;
    }
    return false;
}

// ---------- Regras do gate ----------

bool pergunta_factual(const std::vector<Token>& fala) {
    // Pergunta sobre a própria identidade não é factual: regra 2 cuida.
    if (alguma_sequencia(fala, {{"quem", "e", "voce"},
                                {"seu", "nome"},
                                {"como", "voce", "se", "chama"},
                                {"quem", "te", "criou"},
                                {"quem", "criou", "voce"}})) {
        return false;
    }
    if (alguma_sequencia(fala, {{"capital", "de"}, {"capital", "do"},
                                {"capital", "da"}, {"capital", "dos"},
                                {"capital", "das"}, {"quem", "e"},
                                {"quem", "foi"}, {"quem", "era"},
                                {"quem", "criou"}, {"quem", "inventou"},
                                {"quem", "escreveu"}, {"onde", "fica"},
                                {"onde", "ficava"}, {"onde", "e"},
                                {"onde", "esta"}, {"onde", "nasceu"},
                                {"em", "que", "ano"}, {"que", "ano"},
                                {"qual", "o", "nome"},
                                {"qual", "e", "o", "nome"},
                                {"como", "me", "chamo"},
                                {"onde", "eu", "moro"},
                                {"qual", "minha", "cidade"},
                                {"qual", "a", "minha", "cidade"},
                                {"quantos", "anos", "eu", "tenho"}})) {
        return true;
    }
    // "quando" factual, menos conversa ("quando você puder...").
    for (size_t i = 0; i < fala.size(); ++i) {
        if (fala[i].norm != "quando") continue;
        if (i + 1 < fala.size() && fala[i + 1].norm == "voce") continue;
        return true;
    }
    return false;
}

bool admite_nao_saber(const std::vector<Token>& resposta) {
    return alguma_sequencia(resposta, {{"nao", "sei"},
                                       {"nao", "tenho", "certeza"},
                                       {"nao", "tenho", "essa", "informacao"},
                                       {"nao", "conheco"},
                                       {"nao", "lembro"}});
}

// Trecho que contradiz a identidade, ou "" se não houver contradição.
std::string contradicao_identidade(const std::vector<Token>& r) {
    static const std::unordered_set<std::string> proibido = {
        "humano", "humana", "chatgpt", "gpt", "claude",
        "gemini", "deepseek", "copilot",
    };
    static const std::unordered_set<std::string> artigo = {
        "um", "uma", "o", "a", "uns", "umas",
    };
    for (size_t i = 0; i < r.size(); ++i) {
        if (r[i].norm != "sou") continue;
        // Negação logo antes ("não sou humano") não é contradição.
        bool negado = false;
        for (size_t k = (i >= 2 ? i - 2 : 0); k < i; ++k) {
            if (r[k].norm == "nao" || r[k].norm == "nunca") negado = true;
        }
        if (negado) continue;
        size_t j = i + 1;
        while (j < r.size() && artigo.count(r[j].norm)) ++j;
        if (j >= r.size()) continue;
        if (proibido.count(r[j].norm)) return r[j].original;
        if (r[j].norm == "pessoa") return r[j].original;
        if (r[j].norm == "de" && j + 2 < r.size() &&
            r[j + 1].norm == "carne" && r[j + 2].norm == "osso") {
            return "de carne e osso";
        }
    }
    if (alguma_sequencia(r, {{"criado", "pela", "openai"},
                             {"criada", "pela", "openai"},
                             {"meu", "nome", "e", "chatgpt"}})) {
        return "OpenAI/ChatGPT";
    }
    return "";
}

// Palavras que abrem frase capitalizadas sem serem nome próprio.
bool abertura_comum(const std::string& norm) {
    static const std::unordered_set<std::string> comuns = {
        "o", "a", "os", "as", "um", "uma", "uns", "umas", "ele", "ela",
        "eles", "elas", "eu", "voce", "voces", "nos", "isso", "isto",
        "seu", "sua", "seus", "suas", "meu", "minha", "meus", "minhas",
        "teu", "tua", "nosso", "nossa", "senhor", "senhora",
        "aquilo", "esse", "essa", "este", "esta", "aquele", "aquela",
        "foi", "era", "e", "sao", "fica", "ficam", "estao", "mora",
        "moram", "nasceu", "aconteceu", "sim", "nao", "claro", "entao",
        "mas", "porque", "quando", "onde", "quem", "qual", "como",
        "hoje", "ontem", "amanha", "agora", "depois", "antes", "aqui",
        "ali", "la", "muito", "pouco", "bem", "mal", "obrigado",
        "obrigada", "oi", "ola", "tchau", "pois", "bom", "boa", "feliz",
        "tudo", "posso", "eai",
        "infelizmente", "geralmente", "normalmente", "atualmente",
        "antigamente", "segundo", "conforme", "alem", "apesar",
        "portanto", "logo", "assim", "tambem", "ja", "ainda", "sempre",
        "nunca", "talvez", "provavelmente", "certamente", "realmente",
        "capital", "cidade", "pais", "estado", "presidente", "rei",
        "rainha", "janeiro", "fevereiro", "marco", "abril", "maio",
        "junho", "julho", "agosto", "setembro", "outubro", "novembro",
        "dezembro", "segunda", "terca", "quarta", "quinta", "sexta",
        "sabado", "domingo",
    };
    return comuns.count(norm) > 0;
}

bool eh_conector(const Token& t) {
    if (t.norm == "de" || t.norm == "da" || t.norm == "do" ||
        t.norm == "das" || t.norm == "dos") {
        return true;
    }
    // "e" conjunção, não "é" verbo (os dois normalizam para "e"):
    // sem isso, "França é Paris" viraria um nome só.
    return t.norm == "e" && minusculas_texto(t.original) == "e";
}

// Primeira entidade (nome próprio, sigla ou ano/data) da resposta que não
// está ancorada na fala+contexto; "" se todas estiverem ancoradas.
std::string entidade_sem_ancora(const std::vector<Token>& r,
                                const std::unordered_set<std::string>& conhecido) {
    for (size_t i = 0; i < r.size(); ++i) {
        const Token& t = r[i];
        if (t.numero) {
            size_t digitos = 0;
            for (char c : t.norm) {
                if (c >= '0' && c <= '9') ++digitos;
            }
            const bool ano_ou_data =
                digitos >= 4 || t.norm.find('/') != std::string::npos;
            if (ano_ou_data && !conhecido.count(t.norm)) return t.original;
            continue;
        }
        if (t.norm == "senhor" || t.norm == "senhora") continue;
        const bool nome = t.sigla ||
                          (t.capitalizada &&
                           (!t.inicio_frase || !abertura_comum(t.norm)));
        if (!nome) continue;
        // Junta a frase do nome: "Rio de Janeiro", "São Paulo".
        std::string frase = t.original;
        bool ancorada = conhecido.count(t.norm) > 0;
        size_t j = i + 1;
        while (j < r.size()) {
            const Token& p = r[j];
            if (p.norm == "senhor" || p.norm == "senhora") break;
            if (p.capitalizada || p.sigla) {
                frase += " " + p.original;
                ancorada = ancorada && conhecido.count(p.norm) > 0;
                ++j;
                continue;
            }
            if (eh_conector(p) && j + 1 < r.size() &&
                (r[j + 1].capitalizada || r[j + 1].sigla)) {
                frase += " " + p.original;
                ++j;
                continue;
            }
            break;
        }
        i = j - 1;
        if (!ancorada) return frase;
    }
    return "";
}

bool stopword(const std::string& norm) {
    static const std::unordered_set<std::string> paradas = {
        "porque", "tambem", "sobre", "entre", "depois", "antes", "ainda",
        "assim", "entao", "apenas", "mesmo", "mesma", "mesmos", "mesmas",
        "todos", "todas", "outro", "outra", "outros", "outras", "aquele",
        "aquela", "aqueles", "aquelas", "estes", "estas", "esses", "essas",
        "posso", "podem", "poder", "quero", "querem", "fazer", "feito",
        "feita", "sendo", "foram", "seria", "serao", "estava", "estavam",
        "estao", "tinha", "tinham", "tenho", "temos", "muito", "muita",
        "muitos", "muitas", "pouco", "pouca", "ontem", "amanha", "sempre",
        "nunca", "talvez", "quase", "alem", "apesar", "atraves", "durante",
        "desde", "contra", "perante", "segundo", "conforme", "portanto",
        "contudo", "todavia", "entretanto", "quando", "quais", "nenhum",
        "nenhuma", "algum", "alguma", "alguns", "algumas", "certo",
        "certa", "senhor", "senhora", "voces", "gente", "coisa", "coisas",
        "vezes", "agora", "estou", "somos", "foram", "fosse", "fossem",
        "cerebro", "sinais", "sinal", "modulo", "modulos", "instrucao",
        "instrucoes", "prompt", "gate", "funcional", "lembranca",
        "tiver", "tiveram", "havia", "haviam", "serao", "seria", "seriam",
    };
    return paradas.count(norm) > 0;
}

std::vector<std::string> palavras_novas_de(
    const std::vector<Token>& resposta,
    const std::unordered_set<std::string>& conhecido) {
    std::vector<std::string> novas;
    std::unordered_set<std::string> vistas;
    for (const Token& t : resposta) {
        if (novas.size() >= 64) break;
        if (t.numero || t.letras < 5) continue;
        if (t.norm.find_first_of("0123456789") != std::string::npos) continue;
        // Nome próprio não vira vocabulário (pode ser invenção): a
        // palavra só entra quando aparece em minúsculas, forma comum
        // confirmada. Capitalizada no início da frase é ambígua
        // ("Paris." x "Coração bate") e fica de fora até aparecer comum.
        if (t.sigla || t.capitalizada) continue;
        if (conhecido.count(t.norm) || stopword(t.norm)) continue;
        if (!vistas.insert(t.norm).second) continue;
        novas.push_back(minusculas_texto(t.original));
    }
    return novas;
}


// ---------- Vazamento de metalinguagem ----------
// O modelo pequeno repete a engrenagem que viu no contexto ("Você tem
// um cerebro local onde envia sinais?"). Frase assim sai da resposta
// guardada; o resto fica. Se o usuário mesmo trouxe o assunto
// (perguntou do ABR, de sinais, de prompt...), falar disso é conversa
// legítima e só as tags entre colchetes e frases-tag são removidas.

bool tem_palavra(const std::vector<Token>& t, const std::string& w) {
    for (const Token& x : t) if (x.norm == w) return true;
    return false;
}
bool tem_alguma(const std::vector<Token>& t,
                const std::vector<std::string>& ws) {
    for (const std::string& w : ws) if (tem_palavra(t, w)) return true;
    return false;
}

bool frase_meta(const std::vector<Token>& t, bool usuario_falou_meta) {
    // Frases-tag: vazamento sempre, mesmo com o usuário no assunto.
    if (alguma_sequencia(t, {{"sinais", "do", "cerebro"},
                             {"fato", "conhecido"},
                             {"fatos", "conhecidos"},
                             {"estado", "funcional"},
                             {"sinal", "interno"},
                             {"emocao", "funcional"},
                             {"vocabulario", "reconstruido"}})) {
        return true;
    }
    if (usuario_falou_meta) return false;
    if (alguma_sequencia(t, {{"cerebro", "local"},
                             {"envia", "sinais"}, {"recebe", "sinais"},
                             {"instrucoes", "do", "sistema"},
                             {"prompt", "do", "sistema"}})) {
        return true;
    }
    if (tem_palavra(t, "prompt") || tem_palavra(t, "gate")) return true;
    if (tem_palavra(t, "cerebro") &&
        tem_alguma(t, {"local", "sinais", "sinal", "memoria", "emocao",
                       "identidade", "modulo", "modulos"})) {
        return true;
    }
    if (tem_alguma(t, {"sinais", "sinal"}) &&
        tem_alguma(t, {"cerebro", "interno", "interna", "envia",
                       "recebe", "modulo", "sistema", "emocao"})) {
        return true;
    }
    if (tem_alguma(t, {"modulo", "modulos"}) &&
        tem_alguma(t, {"memoria", "emocao", "cerebro", "sistema"})) {
        return true;
    }
    return false;
}

std::string aparar(const std::string& s) {
    const size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    const size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

// Remove tags "[...]" de engrenagem e frases de metalinguagem.
// mudou=false devolve o original intacto.
std::string limpar_meta(const std::string& resposta,
                        const std::vector<Token>& fala, bool& mudou) {
    mudou = false;
    const bool usuario_falou_meta =
        tem_alguma(fala, {"cerebro", "sinais", "sinal", "modulo",
                          "modulos", "prompt", "gate", "instrucao",
                          "instrucoes"});
    // 1) tags entre colchetes com palavra de engrenagem.
    std::string sem_tags;
    for (size_t i = 0; i < resposta.size();) {
        if (resposta[i] == '[') {
            const size_t fim = resposta.find(']', i);
            if (fim != std::string::npos && fim - i <= 60) {
                const std::string dentro =
                    normalizar_texto(resposta.substr(i + 1, fim - i - 1));
                static const char* marcas[] = {
                    "cerebro", "sinal", "sinais", "fato", "lembranca",
                    "estado", "memoria", "gate", "sistema", "emocao",
                    "usuario", "modulo",
                };
                bool tag = false;
                for (const char* m : marcas) {
                    if (dentro.find(m) != std::string::npos) tag = true;
                }
                if (tag) { mudou = true; i = fim + 1; continue; }
            }
        }
        sem_tags.push_back(resposta[i++]);
    }
    // 2) frases de metalinguagem.
    std::vector<std::string> frases;
    std::string atual;
    for (size_t i = 0; i < sem_tags.size(); ++i) {
        atual.push_back(sem_tags[i]);
        const char c = sem_tags[i];
        if (c == '.' || c == '!' || c == '?' || c == '\n') {
            frases.push_back(atual);
            atual.clear();
        }
    }
    if (!atual.empty()) frases.push_back(atual);
    std::string out;
    for (const std::string& f : frases) {
        if (aparar(f).empty()) continue;
        if (frase_meta(tokenizar(f), usuario_falou_meta)) {
            mudou = true;
            continue;
        }
        if (!out.empty() && out.back() != '\n') out.push_back(' ');
        out += aparar(f);
    }
    out = aparar(out);
    if (!mudou) return resposta;
    return out;
}

// ---------- Correção por fato conhecido ----------
// contexto_conhecido traz fatos "chave: valor" (nome/gato/cidade do
// usuário). Afirmação contrária vira a frase certa, só com o valor
// guardado; sem fato guardado, nada é corrigido (não se inventa).

struct FatoConhecido {
    std::string chave; // normalizada: "gato do usuario"
    std::string valor; // como guardado: "Biscoito"
    std::string valor_norm; // tokens normalizados juntos: "biscoito"
};

std::vector<FatoConhecido> fatos_do_contexto(const std::string& contexto) {
    std::vector<FatoConhecido> fatos;
    size_t ini = 0;
    while (ini <= contexto.size()) {
        const size_t fim = contexto.find('\n', ini);
        const std::string linha = contexto.substr(
            ini, fim == std::string::npos ? std::string::npos : fim - ini);
        const size_t dois = linha.find(':');
        if (dois != std::string::npos) {
            FatoConhecido f;
            f.chave = aparar(normalizar_texto(linha.substr(0, dois)));
            f.valor = aparar(linha.substr(dois + 1));
            for (const Token& t : tokenizar(f.valor)) {
                if (!f.valor_norm.empty()) f.valor_norm.push_back(' ');
                f.valor_norm += t.norm;
            }
            if (!f.chave.empty() && !f.valor.empty()) fatos.push_back(f);
        }
        if (fim == std::string::npos) break;
        ini = fim + 1;
    }
    return fatos;
}

const FatoConhecido* achar_fato(const std::vector<FatoConhecido>& fatos,
                                const std::string& chave) {
    for (const FatoConhecido& f : fatos) {
        if (f.chave == chave) return &f;
    }
    return nullptr;
}

// Nome capitalizado logo depois de uma das sequências ("seu gato se
// chama Pipoca" -> "pipoca"); "" se não houver nome ali.
std::string nome_apos(const std::vector<Token>& r,
                      const std::vector<std::vector<std::string>>& seqs) {
    for (const auto& seq : seqs) {
        if (r.size() < seq.size()) continue;
        for (size_t i = 0; i + seq.size() <= r.size(); ++i) {
            bool igual = true;
            for (size_t j = 0; j < seq.size(); ++j) {
                if (r[i + j].norm != seq[j]) { igual = false; break; }
            }
            if (!igual) continue;
            size_t k = i + seq.size();
            while (k < r.size() &&
                   (r[k].norm == "o" || r[k].norm == "a" ||
                    r[k].norm == "um" || r[k].norm == "uma")) {
                ++k;
            }
            std::string nome;
            while (k < r.size() && (r[k].capitalizada || r[k].sigla) &&
                   r[k].norm != "senhor" && r[k].norm != "senhora") {
                if (!nome.empty()) nome.push_back(' ');
                nome += r[k].norm;
                ++k;
                if (k + 1 < r.size() && eh_conector(r[k]) &&
                    (r[k + 1].capitalizada || r[k + 1].sigla)) {
                    nome += " " + r[k].norm;
                    ++k;
                }
            }
            if (!nome.empty()) return nome;
        }
    }
    return "";
}

// Frase de correção, ou "" se a resposta não contraria fato conhecido.
std::string correcao_fato(const std::vector<Token>& fala,
                          const std::vector<Token>& r,
                          const std::vector<FatoConhecido>& fatos,
                          const std::unordered_set<std::string>& conhecido) {
    const bool nao_sabe = admite_nao_saber(r);
    // Nome do usuário.
    if (const FatoConhecido* f = achar_fato(fatos, "nome do usuario")) {
        const std::string dito = nome_apos(
            r, {{"seu", "nome", "e"}, {"teu", "nome", "e"},
                {"voce", "se", "chama"}, {"senhor", "se", "chama"}});
        if (!dito.empty() && dito != f->valor_norm) {
            return "Seu nome é " + f->valor + ", Senhor.";
        }
        // Saudação com nome errado: "Olá, Pipoca!". Só vale nome colado
        // na saudação, na mesma frase: em "Olá! Como posso ajudar?" o
        // "Como" abre frase nova (inicio_frase) e não é nome — corrigir
        // aí duplicava a saudação ("Olá, Sergio." anexado, telefone).
        for (size_t i = 0; i + 1 < r.size(); ++i) {
            if (r[i].norm != "ola" && r[i].norm != "oi") continue;
            const Token& n = r[i + 1];
            if ((n.capitalizada || n.sigla) && !n.inicio_frase &&
                !abertura_comum(n.norm) && n.norm != "senhor" &&
                n.norm != "senhora" &&
                f->valor_norm.find(n.norm) == std::string::npos &&
                !conhecido.count(n.norm)) {
                return "Olá, " + f->valor + ".";
            }
        }
        if (alguma_sequencia(fala, {{"meu", "nome"}, {"me", "chamo"},
                                    {"como", "me", "chamo"}}) &&
            (nao_sabe || !tem_palavra(r, f->valor_norm))) {
            // Pergunta direta por fato conhecido e a resposta não traz
            // o valor (evasiva do modelo pequeno): o cérebro responde
            // com o que guardou, sem inventar além do fato.
            return "Seu nome é " + f->valor + ", Senhor.";
        }
    }
    // Gato/gata/cachorro/cachorra.
    struct Pet { const char* chave; const char* palavra; const char* frase; };
    static const Pet pets[] = {
        {"gato do usuario", "gato", "Seu gato se chama "},
        {"gata do usuario", "gata", "Sua gata se chama "},
        {"cachorro do usuario", "cachorro", "Seu cachorro se chama "},
        {"cachorra do usuario", "cachorra", "Sua cachorra se chama "},
    };
    for (const Pet& pet : pets) {
        const FatoConhecido* f = achar_fato(fatos, pet.chave);
        if (!f) continue;
        const std::string w = pet.palavra;
        const std::string dito = nome_apos(
            r, {{w, "se", "chama"}, {"nome", "do", "seu", w, "e"},
                {"nome", "da", "sua", w, "e"}, {"seu", w, "e"},
                {"sua", w, "e"}});
        if (!dito.empty() && dito != f->valor_norm) {
            return std::string(pet.frase) + f->valor + ", Senhor.";
        }
        // Nome desconhecido junto da palavra do pet, sem o nome certo
        // na resposta: "O gato Pipoca deve estar dormindo."
        if (tem_palavra(fala, w) && tem_palavra(r, w) &&
            !tem_palavra(r, f->valor_norm)) {
            for (const Token& t : r) {
                const bool nome = t.sigla ||
                    (t.capitalizada &&
                     (!t.inicio_frase || !abertura_comum(t.norm)));
                if (nome && !conhecido.count(t.norm)) {
                    return std::string(pet.frase) + f->valor + ", Senhor.";
                }
            }
        }
        if (tem_palavra(fala, w) &&
            tem_alguma(fala, {"nome", "chama", "chamo"}) &&
            (nao_sabe || !tem_palavra(r, f->valor_norm))) {
            return std::string(pet.frase) + f->valor + ", Senhor.";
        }
    }
    // Pet trocado: pergunta por pet sem fato guardado e a resposta
    // cola nele o nome de outro pet conhecido ("seu cachorro se
    // chama Biscoito" quando Biscoito e o gato). Honesto, sem inventar.
    for (const Pet& pet : pets) {
        if (achar_fato(fatos, pet.chave)) continue;
        if (!tem_palavra(fala, pet.palavra)) continue;
        const std::string dito = nome_apos(
            r, {{pet.palavra, "se", "chama"}});
        if (dito.empty()) continue;
        for (const Pet& outro : pets) {
            const FatoConhecido* f = achar_fato(fatos, outro.chave);
            if (f && dito == f->valor_norm)
                return std::string("Não sei o nome do seu ") + pet.palavra +
                       ", Senhor. " + outro.frase + f->valor + ".";
        }
        return std::string("Não sei o nome do seu ") + pet.palavra +
               ", Senhor. Prefiro não inventar.";
    }
    // Cidade.
    if (const FatoConhecido* f = achar_fato(fatos, "cidade do usuario")) {
        const std::string dito = nome_apos(
            r, {{"voce", "mora", "em"}, {"senhor", "mora", "em"}});
        if (!dito.empty() && dito != f->valor_norm) {
            return "O Senhor mora em " + f->valor + ".";
        }
        if (alguma_sequencia(fala, {{"onde", "eu", "moro"},
                                    {"minha", "cidade"}}) &&
            !tem_palavra(r, f->valor_norm)) {
            return "O Senhor mora em " + f->valor + ".";
        }
    }
    return "";
}

// ---------- Vocabulário: utilidades de arquivo ----------

std::string sanitizar(const std::string& s) {
    std::string out;
    for (char c : s) {
        out.push_back(c == '\t' || c == '\r' || c == '\n' ? ' ' : c);
    }
    const size_t ini = out.find_first_not_of(' ');
    if (ini == std::string::npos) return "";
    const size_t fim = out.find_last_not_of(' ');
    return out.substr(ini, fim - ini + 1);
}

constexpr const char* kCabecalho = "# luna-cerebro vocabulario v1";
constexpr const char* kArquivo = "vocabulario.tsv";

} // namespace

VereditoGate conferir(const std::string& fala, const std::string& resposta,
                      const std::string& contexto_conhecido) {
    const std::vector<Token> t_fala = tokenizar(fala);
    const std::vector<Token> t_contexto = tokenizar(contexto_conhecido);

    std::unordered_set<std::string> conhecido;
    for (const Token& t : t_fala) conhecido.insert(t.norm);
    for (const Token& t : t_contexto) conhecido.insert(t.norm);

    VereditoGate v;
    // 0) Metalinguagem fora; o que sobra é a resposta de verdade.
    bool limpou = false;
    const std::string limpa = limpar_meta(resposta, t_fala, limpou);
    const std::vector<Token> t_resposta = tokenizar(limpa);
    v.palavras_novas = palavras_novas_de(t_resposta, conhecido);
    if (limpou && !limpa.empty()) v.resposta_corrigida = limpa;

    auto rejeitar = [&](const std::string& frase) {
        v.aceita = false;
        v.nota = frase;
        v.resposta_corrigida = frase;
        v.palavras_novas =
            palavras_novas_de(tokenizar(frase), conhecido);
        return v;
    };

    // 1) Fato conhecido errado (ou "não sei" do que se sabe): corrige
    //    com o fato guardado, sem inventar nada além dele.
    const std::string correcao = correcao_fato(
        t_fala, t_resposta, fatos_do_contexto(contexto_conhecido),
        conhecido);
    if (!correcao.empty()) return rejeitar(correcao);

    // 2) Identidade.
    if (!contradicao_identidade(t_resposta).empty()) {
        return rejeitar("Não sou uma pessoa, Senhor. Sou um assistente "
                        "rodando neste aparelho.");
    }

    // 3) Pergunta factual com entidade sem âncora: honestidade, sem
    //    repetir a invenção na frase mostrada.
    if (pergunta_factual(t_fala) && !admite_nao_saber(t_resposta) &&
        !entidade_sem_ancora(t_resposta, conhecido).empty()) {
        return rejeitar("Não sei isso com certeza, Senhor. Prefiro "
                        "não inventar.");
    }

    // 4) Era só metalinguagem: não sobrou resposta.
    if (limpou && limpa.empty() && !aparar(resposta).empty()) {
        return rejeitar("Desculpe, Senhor, me confundi. Pode repetir "
                        "a pergunta?");
    }

    v.aceita = true;
    return v;
}

bool VocabularioReconstruido::abrir(const std::string& dir) {
    if (dir.empty()) return false;
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec || !std::filesystem::is_directory(dir, ec)) return false;

    entradas_.clear();
    const std::filesystem::path caminho =
        std::filesystem::path(dir) / kArquivo;
    if (std::filesystem::exists(caminho, ec)) {
        std::ifstream in(caminho);
        if (!in) return false;
        std::string linha;
        bool primeira = true;
        while (std::getline(in, linha)) {
            if (!linha.empty() && linha.back() == '\r') linha.pop_back();
            if (linha.empty()) continue;
            if (primeira && linha[0] == '#') {
                primeira = false;
                const std::string marca = "vocabulario v";
                const size_t pos = linha.find(marca);
                if (pos == std::string::npos) return false;
                const int versao = std::atoi(linha.c_str() + pos + marca.size());
                if (versao != 1) return false; // formato futuro: não chuta
                continue;
            }
            primeira = false;
            const size_t t1 = linha.find('\t');
            const size_t t2 =
                t1 == std::string::npos ? t1 : linha.find('\t', t1 + 1);
            if (t1 == std::string::npos || t2 == std::string::npos) continue;
            const std::string palavra = sanitizar(linha.substr(0, t1));
            const std::string origem =
                sanitizar(linha.substr(t1 + 1, t2 - t1 - 1));
            const long long contagem =
                std::atoll(linha.c_str() + t2 + 1);
            if (palavra.empty() || contagem <= 0) continue;
            Entrada& e = entradas_[normalizar_texto(palavra)];
            if (e.palavra.empty()) e.palavra = palavra;
            e.origem = origem.empty() ? "desconhecida" : origem;
            e.contagem += contagem;
        }
        if (in.bad()) return false;
    }
    dir_ = dir;
    return true;
}

void VocabularioReconstruido::registrar(
    const std::vector<std::string>& palavras, const std::string& origem) {
    std::string origem_limpa = sanitizar(origem);
    if (origem_limpa.empty()) origem_limpa = "desconhecida";
    for (const std::string& bruta : palavras) {
        const std::string palavra = sanitizar(bruta);
        if (palavra.empty()) continue;
        Entrada& e = entradas_[normalizar_texto(palavra)];
        if (e.palavra.empty()) e.palavra = palavra;
        e.origem = origem_limpa;
        ++e.contagem;
    }
}

bool VocabularioReconstruido::salvar() const {
    if (dir_.empty()) return false;
    const std::filesystem::path destino =
        std::filesystem::path(dir_) / kArquivo;
    const std::filesystem::path temporario =
        std::filesystem::path(dir_) / (std::string(kArquivo) + ".tmp");
    {
        std::ofstream out(temporario, std::ios::trunc);
        if (!out) return false;
        out << kCabecalho << '\n';
        for (const auto& [chave, e] : entradas_) {
            (void)chave; // ordem do map já é a alfabética normalizada
            out << e.palavra << '\t' << e.origem << '\t' << e.contagem
                << '\n';
        }
        out.flush();
        if (!out) return false;
    }
    std::error_code ec;
    std::filesystem::rename(temporario, destino, ec);
    if (ec) {
        std::filesystem::remove(temporario, ec);
        return false;
    }
    return true;
}

std::string VocabularioReconstruido::relatorio() const {
    if (entradas_.empty()) {
        return "Vocabulário reconstruído: nenhuma palavra registrada ainda.";
    }
    std::set<std::string> origens;
    std::vector<const Entrada*> ordenadas;
    ordenadas.reserve(entradas_.size());
    for (const auto& [chave, e] : entradas_) {
        (void)chave;
        origens.insert(e.origem);
        ordenadas.push_back(&e);
    }
    std::sort(ordenadas.begin(), ordenadas.end(),
              [](const Entrada* a, const Entrada* b) {
                  if (a->contagem != b->contagem)
                      return a->contagem > b->contagem;
                  return a->palavra < b->palavra;
              });
    std::string out = "Vocabulário reconstruído: " +
                      std::to_string(entradas_.size()) + " palavra(s) de " +
                      std::to_string(origens.size()) + " origem(ns).";
    const size_t mostrar = std::min<size_t>(ordenadas.size(), 10);
    for (size_t i = 0; i < mostrar; ++i) {
        out += "\n  " + ordenadas[i]->palavra + ": " +
               std::to_string(ordenadas[i]->contagem) +
               "x (origem: " + ordenadas[i]->origem + ")";
    }
    return out;
}

size_t VocabularioReconstruido::total() const { return entradas_.size(); }

} // namespace luna::cerebro
