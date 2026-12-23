#include "luna/grammar.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <unordered_set>

namespace luna {

// ---------------------------------------------------------------------------
// UTF-8: decodifica um codepoint válido; byte inválido/truncado vira
// pseudo-caractere 0x110000+byte (ver grammar.h).
// ---------------------------------------------------------------------------
static bool tenta_utf8(const std::string& s, size_t i, uint32_t& cp,
                       size_t& len) {
    unsigned char c = (unsigned char)s[i];
    if (c < 0x80) { cp = c; len = 1; return true; }
    int n = (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3
          : (c & 0xF8) == 0xF0 ? 4 : 0;
    if (!n || i + (size_t)n > s.size()) return false;
    uint32_t v = c & (0x7F >> n);
    for (int k = 1; k < n; ++k) {
        unsigned char cc = (unsigned char)s[i + k];
        if ((cc & 0xC0) != 0x80) return false;
        v = (v << 6) | (cc & 0x3F);
    }
    uint32_t minimo = n == 2 ? 0x80 : n == 3 ? 0x800 : 0x10000;
    if (v < minimo || v > 0x10FFFF || (v >= 0xD800 && v < 0xE000))
        return false;  // overlong, fora de faixa ou surrogate
    cp = v; len = (size_t)n;
    return true;
}

static uint32_t decodifica_peca(const std::string& s, size_t i, size_t& len) {
    uint32_t cp;
    if (tenta_utf8(s, i, cp, len)) return cp;
    len = 1;
    return 0x110000u + (unsigned char)s[i];
}

bool Grammar::Classe::casa(uint32_t cp) const {
    if (qualquer) return true;
    bool dentro = false;
    for (auto& f : faixas)
        if (cp >= f.first && cp <= f.second) { dentro = true; break; }
    return negada ? !dentro : dentro;
}

IndiceVocab IndiceVocab::construir(const std::vector<std::string>& pecas) {
    IndiceVocab idx;
    idx.por_primeiro.reserve(4096);
    idx.cps_inicio.reserve(pecas.size() + 1);
    for (size_t i = 0; i < pecas.size(); ++i) {
        idx.cps_inicio.push_back((int32_t)idx.cps.size());
        size_t pos = 0;
        while (pos < pecas[i].size()) {
            size_t len;
            uint32_t cp = decodifica_peca(pecas[i], pos, len);
            if (pos == 0) idx.por_primeiro[cp].push_back((int32_t)i);
            idx.cps.push_back(cp);
            pos += len;
        }
    }
    idx.cps_inicio.push_back((int32_t)idx.cps.size());
    return idx;
}

// ---------------------------------------------------------------------------
// Parser GBNF (subconjunto descrito no header)
// ---------------------------------------------------------------------------
struct GrammarParser {
    using Classe = Grammar::Classe;
    using Simbolo = Grammar::Simbolo;
    using Regra = Grammar::Regra;

    const std::string& t;
    size_t pos = 0;
    std::vector<Regra> regras;
    std::vector<char> definida;
    std::unordered_map<std::string, int> nomes;
    size_t total_simbolos = 0;

    explicit GrammarParser(const std::string& texto) : t(texto) {}

    [[noreturn]] void falha(const std::string& msg) const {
        size_t linha = 1;
        for (size_t i = 0; i < pos && i < t.size(); ++i)
            if (t[i] == '\n') ++linha;
        throw std::string("linha ") + std::to_string(linha) + ": " + msg;
    }

    char espiar() const { return pos < t.size() ? t[pos] : '\0'; }

    // Espaços/comentários. mesma_linha=true para antes do '\n' (fim da
    // regra); comentários # vão até o fim da linha.
    void pula_espacos(bool mesma_linha) {
        while (pos < t.size()) {
            char c = t[pos];
            if (c == ' ' || c == '\t' || c == '\r') { ++pos; continue; }
            if (c == '#') {
                while (pos < t.size() && t[pos] != '\n') ++pos;
                continue;
            }
            if (c == '\n' && !mesma_linha) { ++pos; continue; }
            break;
        }
    }

    static bool eh_nome_ini(char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
    }
    static bool eh_nome(char c) {
        return eh_nome_ini(c) || (c >= '0' && c <= '9') || c == '-';
    }
    std::string le_nome() {
        size_t ini = pos;
        while (pos < t.size() && eh_nome(t[pos])) ++pos;
        return t.substr(ini, pos - ini);
    }

    int regra_por_nome(const std::string& nome) {
        auto it = nomes.find(nome);
        if (it != nomes.end()) return it->second;
        int id = (int)regras.size();
        regras.push_back(Regra{nome, {}});
        definida.push_back(0);
        nomes[nome] = id;
        return id;
    }
    int regra_sintetica(std::vector<std::vector<Simbolo>> alts) {
        int id = (int)regras.size();
        regras.push_back(Regra{"", std::move(alts)});
        definida.push_back(1);
        return id;
    }
    static Simbolo ref(int r) {
        Simbolo s; s.eh_ref = true; s.ref = r; return s;
    }
    static Simbolo terminal(Classe c) {
        Simbolo s; s.eh_ref = false; s.classe = std::move(c); return s;
    }
    void conta(size_t n) {
        total_simbolos += n;
        if (total_simbolos > 200000 || regras.size() > 10000)
            falha("gramatica grande demais (teto de simbolos/regras)");
    }

    uint32_t le_escape() {  // pos já passou da barra
        if (pos >= t.size()) falha("escape no fim do texto");
        char c = t[pos++];
        switch (c) {
            case 'n': return '\n';
            case 'r': return '\r';
            case 't': return '\t';
            case 'x': case 'u': {
                int digitos = c == 'x' ? 2 : 4;
                uint32_t v = 0;
                for (int i = 0; i < digitos; ++i) {
                    if (pos >= t.size()) falha("escape \\x/\\u incompleto");
                    char h = t[pos++];
                    v <<= 4;
                    if (h >= '0' && h <= '9') v |= (uint32_t)(h - '0');
                    else if (h >= 'a' && h <= 'f') v |= (uint32_t)(h - 'a' + 10);
                    else if (h >= 'A' && h <= 'F') v |= (uint32_t)(h - 'A' + 10);
                    else falha("digito hexadecimal invalido em escape");
                }
                if (v >= 0xD800 && v < 0xE000) falha("escape surrogate nao vale");
                return v;
            }
            default:
                // Pontuação escapada é ela mesma (\\ \" \] \- \/ ...).
                // Letra desconhecida (\d, \w) é erro: não fingir suporte.
                if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                    (c >= '0' && c <= '9'))
                    falha(std::string("escape nao suportado: \\") + c +
                          " (use classe, ex. [0-9])");
                return (uint32_t)(unsigned char)c;
        }
    }

    uint32_t le_char_texto() {  // um codepoint UTF-8 estrito do texto
        uint32_t cp; size_t len;
        if (!tenta_utf8(t, pos, cp, len)) falha("UTF-8 invalido na gramatica");
        pos += len;
        return cp;
    }

    // "..." -> um terminal por caractere
    std::vector<Simbolo> le_literal() {
        ++pos;  // aspas
        std::vector<Simbolo> out;
        while (true) {
            if (pos >= t.size() || t[pos] == '\n')
                falha("literal sem aspas de fechamento");
            if (t[pos] == '"') { ++pos; break; }
            uint32_t cp = t[pos] == '\\' ? (++pos, le_escape())
                                         : le_char_texto();
            Classe cl; cl.faixas.push_back({cp, cp});
            out.push_back(terminal(std::move(cl)));
        }
        conta(out.size());
        return out;
    }

    uint32_t le_char_classe() {
        if (pos >= t.size() || t[pos] == '\n') falha("classe sem fechar");
        if (t[pos] == '\\') { ++pos; return le_escape(); }
        return le_char_texto();
    }

    std::vector<Simbolo> le_classe() {
        ++pos;  // [
        Classe cl;
        if (espiar() == '^') { cl.negada = true; ++pos; }
        bool algum = false;
        while (true) {
            if (pos >= t.size() || t[pos] == '\n') falha("classe sem fechar");
            if (t[pos] == ']') { ++pos; break; }
            uint32_t lo = le_char_classe();
            // Faixa a-z, mas '-' colado no ']' é literal.
            if (espiar() == '-' && pos + 1 < t.size() && t[pos + 1] != ']') {
                ++pos;
                uint32_t hi = le_char_classe();
                if (hi < lo) falha("faixa invertida em classe");
                cl.faixas.push_back({lo, hi});
            } else {
                cl.faixas.push_back({lo, lo});
            }
            algum = true;
        }
        if (!algum) falha("classe vazia");
        conta(1);
        return {terminal(std::move(cl))};
    }

    std::vector<Simbolo> primario(int prof) {
        // Parenteses aninhados recursam aqui sem teto: 5 mil '(' ja
        // estouravam a pilha (grammar vem da rede/CLI, nao confiavel).
        if (prof > 128) falha("gramatica aninhada demais (teto de 128 parenteses)");
        char c = espiar();
        if (c == '"') return le_literal();
        if (c == '[') return le_classe();
        if (c == '(') {
            ++pos;
            auto alts = alternativas(prof + 1);
            pula_espacos(false);
            if (espiar() != ')') falha("grupo sem ')' de fechamento");
            ++pos;
            return {ref(regra_sintetica(std::move(alts)))};
        }
        if (c == '.') {
            ++pos;
            Classe cl; cl.qualquer = true;
            conta(1);
            return {terminal(std::move(cl))};
        }
        if (eh_nome_ini(c)) return {ref(regra_por_nome(le_nome()))};
        falha(std::string("caractere inesperado na gramatica: '") +
              (c ? std::string(1, c) : std::string("fim")) + "'");
    }

    // Item = primário + quantificador opcional (* + ? {m,n})
    std::vector<Simbolo> item(int prof) {
        std::vector<Simbolo> base_seq = primario(prof);
        size_t guarda = pos;
        pula_espacos(true);
        char c = espiar();
        long minimo, maximo;  // maximo -1 = sem teto
        if (c == '*') { minimo = 0; maximo = -1; ++pos; }
        else if (c == '+') { minimo = 1; maximo = -1; ++pos; }
        else if (c == '?') { minimo = 0; maximo = 1; ++pos; }
        else if (c == '{') {
            ++pos;
            auto numero = [&]() -> long {
                pula_espacos(true);
                if (espiar() < '0' || espiar() > '9')
                    falha("numero esperado em {m,n}");
                long v = 0;
                while (espiar() >= '0' && espiar() <= '9') {
                    v = v * 10 + (t[pos++] - '0');
                    if (v > 10000) falha("repeticao grande demais (teto 10000)");
                }
                return v;
            };
            minimo = numero();
            pula_espacos(true);
            if (espiar() == ',') {
                ++pos;
                pula_espacos(true);
                maximo = espiar() == '}' ? -1 : numero();
            } else maximo = minimo;
            pula_espacos(true);
            if (espiar() != '}') falha("'}' esperado em repeticao");
            ++pos;
            if (maximo >= 0 && maximo < minimo)
                falha("repeticao {m,n} com n < m");
        } else {
            pos = guarda;  // sem quantificador: devolve os espaços
            return base_seq;
        }

        // Quantificador age sobre um símbolo só: sequência vira regra.
        Simbolo base = base_seq.size() == 1
            ? base_seq[0]
            : ref(regra_sintetica({base_seq}));
        std::vector<Simbolo> out;
        for (long i = 0; i < minimo; ++i) out.push_back(base);
        if (maximo < 0) {
            // S ::= base S | (vazio)
            int s = regra_sintetica({{base}, {}});
            regras[s].alternativas[0].push_back(ref(s));
            out.push_back(ref(s));
        } else if (maximo > minimo) {
            int opcional = regra_sintetica({{base}, {}});
            for (long i = minimo; i < maximo; ++i) out.push_back(ref(opcional));
        }
        conta(out.size());
        return out;
    }

    std::vector<Simbolo> sequencia(int prof) {
        std::vector<Simbolo> out;
        while (true) {
            pula_espacos(prof == 0);
            char c = espiar();
            if (c == '\0' || c == '|' || c == ')' || c == '\n') break;
            auto parte = item(prof);
            out.insert(out.end(), parte.begin(), parte.end());
            conta(0);
        }
        return out;
    }

    std::vector<std::vector<Simbolo>> alternativas(int prof) {
        std::vector<std::vector<Simbolo>> alts;
        alts.push_back(sequencia(prof));
        while (true) {
            size_t guarda = pos;
            pula_espacos(false);  // '|' pode vir na linha seguinte
            if (espiar() != '|') { pos = guarda; break; }
            ++pos;
            alts.push_back(sequencia(prof));
        }
        return alts;
    }

    void parse() {
        while (true) {
            pula_espacos(false);
            if (pos >= t.size()) break;
            if (!eh_nome_ini(espiar()))
                falha("nome de regra esperado");
            std::string nome = le_nome();
            int id = regra_por_nome(nome);
            if (definida[id]) falha("regra duplicada: " + nome);
            pula_espacos(false);
            if (t.compare(pos, 3, "::=") != 0)
                falha("'::=' esperado depois de " + nome);
            pos += 3;
            auto alts = alternativas(0);
            regras[id].alternativas = std::move(alts);
            definida[id] = 1;
            pula_espacos(true);
            if (pos < t.size() && t[pos] != '\n')
                falha("lixo depois da regra " + nome);
        }
        if (regras.empty()) falha("gramatica vazia");
        for (size_t i = 0; i < regras.size(); ++i)
            if (!definida[i])
                falha("regra referenciada mas nao definida: " + regras[i].nome);
        if (!nomes.count("root"))
            falha("gramatica sem regra 'root' (a inicial)");
    }
};

bool Grammar::compilar(const std::string& texto, Grammar& out,
                       std::string& erro) {
    if (texto.size() > 1024 * 1024) {
        erro = "gramatica grande demais (teto 1 MB)";
        return false;
    }
    GrammarParser p(texto);
    try {
        p.parse();
    } catch (const std::string& e) {
        erro = e;
        return false;
    }
    Grammar g;
    g.regras_ = std::move(p.regras);
    g.raiz_ = p.nomes["root"];
    g.reiniciar();
    out = std::move(g);
    erro.clear();
    return true;
}

const char* Grammar::texto_json() {
    return R"GBNF(
root   ::= ws valor ws
valor  ::= objeto | lista | texto | numero | "true" | "false" | "null"
objeto ::= "{" ws ( texto ws ":" ws valor
                    ( ws "," ws texto ws ":" ws valor )* )? ws "}"
lista  ::= "[" ws ( valor ( ws "," ws valor )* )? ws "]"
texto  ::= "\"" ( [^"\\\x00-\x1F]
                  | "\\" ( ["\\/bfnrt] | "u" [0-9a-fA-F]{4} ) )* "\""
numero ::= "-"? ( "0" | [1-9] [0-9]* ) ( "." [0-9]+ )? ( [eE] [-+]? [0-9]+ )?
ws     ::= [ \t\n\r]*
)GBNF";
}

Grammar Grammar::json() {
    Grammar g;
    std::string erro;
    compilar(texto_json(), g, erro);  // se falhar, os testes pegam
    return g;
}

// ---------------------------------------------------------------------------
// Estado: conjunto de pilhas esperando terminal (+ flag completo)
// ---------------------------------------------------------------------------
void Grammar::reiniciar() {
    configs_.clear();
    completo_ = false;
    estourou_ = false;
    if (!valida()) return;
    std::vector<Pilha> sementes;
    for (size_t a = 0; a < regras_[raiz_].alternativas.size(); ++a)
        sementes.push_back(Pilha{Quadro{raiz_, (int)a, 0}});
    fecho(std::move(sementes), configs_, completo_, estourou_);
}

void Grammar::fecho(std::vector<Pilha> sementes, std::vector<Pilha>& out,
                    bool& completo, bool& estourou) const {
    out.clear();
    completo = false;
    const size_t kMaxProfundidade = 512;
    const size_t kMaxConfigs = 8192;
    std::unordered_set<std::string> vistos;
    std::vector<Pilha> pilha_trabalho = std::move(sementes);
    auto chave = [](const Pilha& p) {
        std::string k;
        k.resize(p.size() * sizeof(Quadro));
        if (!p.empty())
            std::copy((const char*)p.data(),
                      (const char*)p.data() + k.size(), k.begin());
        return k;
    };
    while (!pilha_trabalho.empty()) {
        Pilha atual = std::move(pilha_trabalho.back());
        pilha_trabalho.pop_back();
        if (!vistos.insert(chave(atual)).second) continue;
        if (vistos.size() > 65536) { estourou = true; break; }
        // Desce por fins de regra / referências até terminal ou fim.
        while (true) {
            if (atual.empty()) { completo = true; break; }
            Quadro& topo = atual.back();
            const auto& alt = regras_[topo.regra].alternativas[topo.alt];
            if (topo.pos >= (int)alt.size()) {
                atual.pop_back();
                if (!atual.empty()) atual.back().pos++;
                continue;
            }
            const Simbolo& s = alt[topo.pos];
            if (!s.eh_ref) {
                out.push_back(atual);
                if (out.size() > kMaxConfigs) estourou = true;
                break;
            }
            for (size_t a = 0; a < regras_[s.ref].alternativas.size(); ++a) {
                if (atual.size() >= kMaxProfundidade) {
                    estourou = true;  // recursão à esquerda cai aqui
                    continue;
                }
                Pilha nova = atual;
                nova.push_back(Quadro{s.ref, (int)a, 0});
                pilha_trabalho.push_back(std::move(nova));
            }
            break;
        }
        if (out.size() > kMaxConfigs) break;
    }
}

bool Grammar::simular(const std::vector<Pilha>& configs, bool completo,
                      const std::string& peca, size_t ini,
                      std::vector<Pilha>& out, bool& out_completo,
                      bool& estourou) const {
    std::vector<Pilha> cur = configs;
    bool cur_completo = completo;
    size_t i = ini;
    while (i < peca.size()) {
        size_t len;
        uint32_t cp = decodifica_peca(peca, i, len);
        std::vector<Pilha> sementes;
        for (const Pilha& p : cur) {
            const Quadro& topo = p.back();
            const Simbolo& s =
                regras_[topo.regra].alternativas[topo.alt][topo.pos];
            if (!s.eh_ref && s.classe.casa(cp)) {
                Pilha nova = p;
                nova.back().pos++;
                sementes.push_back(std::move(nova));
            }
        }
        if (sementes.empty()) return false;
        fecho(std::move(sementes), cur, cur_completo, estourou);
        i += len;
    }
    out = std::move(cur);
    out_completo = cur_completo;
    return !out.empty() || out_completo;
}

bool Grammar::pode_aceitar(const std::string& peca) const {
    if (!valida() || peca.empty()) return false;
    std::vector<Pilha> out;
    bool comp, est = false;
    return simular(configs_, completo_, peca, 0, out, comp, est);
}

bool Grammar::avancar(const std::string& peca) {
    if (!valida() || peca.empty()) return false;
    std::vector<Pilha> out;
    bool comp, est = false;
    if (!simular(configs_, completo_, peca, 0, out, comp, est))
        return false;
    configs_ = std::move(out);
    completo_ = comp;
    estourou_ = estourou_ || est;
    return true;
}

int Grammar::mascarar(std::vector<float>& logits,
                      const std::vector<std::string>& pecas,
                      const std::vector<char>& especiais,
                      const std::vector<int32_t>& stop_ids,
                      const IndiceVocab* indice) const {
    const int n = (int)logits.size();
    int liberados = 0;
    auto eh_especial = [&](int id) {
        return id < (int)especiais.size() && especiais[id] != 0;
    };
    auto eh_stop = [&](int id) {
        return std::find(stop_ids.begin(), stop_ids.end(), id) !=
               stop_ids.end();
    };
    // true = já decidiu (especial/vazia/fora do vocab); ok diz o veredito.
    auto decide_especial_ou_vazia = [&](int id, bool& ok) -> bool {
        if (id >= (int)pecas.size()) { ok = false; return true; }
        if (eh_especial(id)) { ok = completo_ && eh_stop(id); return true; }
        if (pecas[id].empty()) { ok = false; return true; }
        return false;
    };

    // Cache de transições desta máscara. Simular cada peça do vocab
    // inteiro do zero (pilhas copiadas + fecho por caractere) custava
    // segundos por token em vocab de 150k. Observação: a transição por
    // um caractere só depende de QUAIS classes terminais das
    // configurações casam com ele (a "assinatura") — dentro de uma
    // string JSON, quase todo caractere tem a mesma assinatura e cai
    // no mesmo estado seguinte. Então estados são internados e a
    // transição (estado, assinatura) é calculada uma vez só; para
    // ASCII (a maioria das peças BPE) há tabela direta por estado.
    struct Estado {
        std::vector<Pilha> configs;
        bool completo = false;
    };
    std::vector<Estado> estados;
    estados.push_back(Estado{configs_, completo_});
    // Tabela ASCII por estado: -2 = não calculado, -1 = morto.
    std::vector<std::array<int, 128>> ascii;
    ascii.push_back({});
    ascii[0].fill(-2);
    auto novo_estado = [&](Estado&& e) -> int {
        int id = (int)estados.size();
        estados.push_back(std::move(e));
        ascii.push_back({});
        ascii.back().fill(-2);
        return id;
    };
    // Poucas transições distintas existem de fato (estados x
    // assinaturas), então cache linear + memo da última ganha do
    // unordered_map: dentro de string, quase todo caractere repete a
    // mesma transição.
    std::vector<std::pair<uint64_t, int>> transicoes;
    uint64_t ultima_chave = ~0ull;
    int ultimo_resultado = -1;

    // Estado depois de consumir cp a partir de `estado`, ou -1 (morto).
    // Pressupõe configs.size() <= 32 (assinatura cabe em 32 bits);
    // acima disso quem chama cai no caminho direto (simular).
    auto transicao = [&](int estado, uint32_t cp) -> int {
        if (cp < 128 && ascii[estado][cp] != -2)
            return ascii[estado][cp];
        const Estado& e = estados[estado];
        uint32_t assinatura = 0;
        for (size_t i = 0; i < e.configs.size(); ++i) {
            const Quadro& topo = e.configs[i].back();
            const Simbolo& s =
                regras_[topo.regra].alternativas[topo.alt][topo.pos];
            if (!s.eh_ref && s.classe.casa(cp)) assinatura |= 1u << i;
        }
        int resultado = -1;
        if (assinatura != 0) {
            uint64_t chave =
                ((uint64_t)(uint32_t)estado << 32) | assinatura;
            bool achou = false;
            if (chave == ultima_chave) {
                resultado = ultimo_resultado;
                achou = true;
            } else {
                for (auto& par : transicoes)
                    if (par.first == chave) {
                        resultado = par.second;
                        achou = true;
                        break;
                    }
            }
            if (!achou) {
                std::vector<Pilha> sementes;
                for (size_t i = 0; i < e.configs.size(); ++i) {
                    if (!(assinatura & (1u << i))) continue;
                    Pilha nova = e.configs[i];
                    nova.back().pos++;
                    sementes.push_back(std::move(nova));
                }
                Estado novo;
                bool est = false;
                fecho(std::move(sementes), novo.configs, novo.completo,
                      est);
                if (!novo.configs.empty() || novo.completo)
                    resultado = novo_estado(std::move(novo));
                transicoes.push_back({chave, resultado});
            }
            ultima_chave = chave;
            ultimo_resultado = resultado;
        }
        if (cp < 128) ascii[estado][cp] = resultado;
        return resultado;
    };

    // Consome codepoints a partir de um estado; devolve o estado final
    // ou -1 se a peça morre no meio. Estado com >32 configs (assinatura
    // não cabe) cai na simulação direta e o resultado vira estado novo.
    auto consome_cps = [&](int estado, const uint32_t* cps,
                           size_t qtd) -> int {
        if (!valida()) return -1;
        for (size_t i = 0; i < qtd; ++i) {
            if (estados[estado].configs.size() > 32) {
                // Reconstrói o texto restante p/ o caminho direto.
                std::string resto;
                for (size_t j = i; j < qtd; ++j) {
                    uint32_t cp = cps[j];
                    if (cp >= 0x110000) resto += (char)(cp - 0x110000);
                    else if (cp < 0x80) resto += (char)cp;
                    else if (cp < 0x800) {
                        resto += (char)(0xC0 | (cp >> 6));
                        resto += (char)(0x80 | (cp & 0x3F));
                    } else if (cp < 0x10000) {
                        resto += (char)(0xE0 | (cp >> 12));
                        resto += (char)(0x80 | ((cp >> 6) & 0x3F));
                        resto += (char)(0x80 | (cp & 0x3F));
                    } else {
                        resto += (char)(0xF0 | (cp >> 18));
                        resto += (char)(0x80 | ((cp >> 12) & 0x3F));
                        resto += (char)(0x80 | ((cp >> 6) & 0x3F));
                        resto += (char)(0x80 | (cp & 0x3F));
                    }
                }
                std::vector<Pilha> out;
                bool comp, est = false;
                if (!simular(estados[estado].configs,
                             estados[estado].completo, resto, 0, out, comp,
                             est))
                    return -1;
                return novo_estado(Estado{std::move(out), comp});
            }
            estado = transicao(estado, cps[i]);
            if (estado < 0) return -1;
        }
        return estado;
    };

    // Peça como texto (sem índice): decodifica em blocos e consome.
    auto peca_ok = [&](int estado, const std::string& peca) -> bool {
        uint32_t buf[128];
        size_t qtd = 0, i = 0;
        while (i < peca.size()) {
            size_t len;
            buf[qtd++] = decodifica_peca(peca, i, len);
            i += len;
            if (qtd == 128) {
                estado = consome_cps(estado, buf, qtd);
                if (estado < 0) return false;
                qtd = 0;
            }
        }
        return consome_cps(estado, buf, qtd) >= 0;
    };

    if (!indice) {
        for (int id = 0; id < n; ++id) {
            bool ok;
            if (!decide_especial_ou_vazia(id, ok))
                ok = peca_ok(0, pecas[id]);
            if (ok) ++liberados;
            else logits[id] = -INFINITY;
        }
        return liberados;
    }

    const bool indice_com_cps =
        (int)indice->cps_inicio.size() == (int)pecas.size() + 1;
    std::vector<char> coberto(n, 0);
    for (const auto& [cp, ids] : indice->por_primeiro) {
        // Transição do primeiro caractere, uma vez por grupo.
        int estado1 = (valida() && estados[0].configs.size() <= 32)
                          ? transicao(0, cp) : -2;  // -2 = sem atalho
        for (int32_t id32 : ids) {
            int id = id32;
            if (id < 0 || id >= n) continue;
            coberto[id] = 1;
            bool ok;
            if (!decide_especial_ou_vazia(id, ok)) {
                if (estado1 == -1) ok = false;
                else if (estado1 == -2) ok = peca_ok(0, pecas[id]);
                else if (indice_com_cps) {
                    int ini = indice->cps_inicio[id] + 1;  // pula o 1º cp
                    int fim = indice->cps_inicio[id + 1];
                    ok = consome_cps(estado1, indice->cps.data() + ini,
                                     (size_t)(fim - ini)) >= 0;
                } else {
                    // Índice antigo sem cps: decodifica a peça inteira
                    // a partir do estado inicial (correto, só mais lento).
                    ok = peca_ok(0, pecas[id]);
                }
            }
            if (ok) ++liberados;
            else logits[id] = -INFINITY;
        }
    }
    for (int id = 0; id < n; ++id) {
        if (coberto[id]) continue;
        bool ok = false;
        // vazia/especial decide aqui; peça fora do índice (índice de
        // outro vocab) cai na simulação direta, nunca em veredito torto.
        if (!decide_especial_ou_vazia(id, ok)) ok = peca_ok(0, pecas[id]);
        if (ok) ++liberados;
        else logits[id] = -INFINITY;
    }
    return liberados;
}

}  // namespace luna
