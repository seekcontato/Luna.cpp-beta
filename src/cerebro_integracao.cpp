#include "luna/cerebro_integracao.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <utility>

namespace luna::cerebro {

static std::string sanitizar(std::string s) {
    for (auto& c : s) { if (c == '<') c = '('; else if (c == '>') c = ')'; }
    return s;
}
static std::string norm(const std::string& s) {
    std::string o;
    for (size_t i = 0; i < s.size();) {
        unsigned char c = (unsigned char)s[i];
        if (c < 0x80) { o += (char)std::tolower(c); ++i; }
        else if (c == 0xC3 && i + 1 < s.size()) {
            unsigned char d = (unsigned char)s[i+1];
            char m = '?';
            if (d >= 0xA0 && d <= 0xA5) m='a'; else if (d==0xA7) m='c';
            else if (d >= 0xA8 && d <= 0xAB) m='e'; else if (d >= 0xAC && d <= 0xAF) m='i';
            else if (d >= 0xB2 && d <= 0xB6) m='o'; else if (d >= 0xB9 && d <= 0xBC) m='u';
            else if (d >= 0x80 && d <= 0x85) m='a'; else if (d==0x87) m='c';
            else if (d >= 0x88 && d <= 0x8B) m='e'; else if (d >= 0x8C && d <= 0x8F) m='i';
            else if (d >= 0x92 && d <= 0x96) m='o'; else if (d >= 0x99 && d <= 0x9C) m='u';
            o += m; i += 2;
        } else { o += '?'; ++i; while (i < s.size() && ((unsigned char)s[i] & 0xC0) == 0x80) ++i; }
    }
    return o;
}
static std::set<std::string> palavras_conteudo(const std::string& s) {
    static const std::set<std::string> stop = {"o","a","os","as","um","uma","de","do","da","dos","das","em","no","na","nos","nas","e","ou","que","qual","quais","quem","como","quando","onde","por","para","pra","com","sem","meu","minha","seu","sua","voce","eu","ele","ela","isso","isto","esta","este","sao","foi","ser","ter","tem","me","te","se","ao","aos","muito","mais","ja","nao","sim","bem","dia","oi","ola"};
    std::set<std::string> out; std::string cur;
    auto flush = [&]{ if (cur.size() >= 3 && !stop.count(cur)) out.insert(cur); cur.clear(); };
    for (char c : norm(s)) { if (std::isalnum((unsigned char)c)) cur += c; else flush(); }
    flush(); return out;
}
static bool saudacao_curta(const std::string& fala) {
    auto p = palavras_conteudo(fala);
    std::string n = norm(fala);
    return p.empty() || n.find("bom dia") != std::string::npos ||
           n.find("boa tarde") != std::string::npos || n.find("boa noite") != std::string::npos;
}

// Pergunta pelo estado/sentimento da própria luna, nas formas que o
// Sergio realmente usa ("vc tem sentimentos?", "eai como vc ta?",
// "vc ta com raiva"). Exige referência a ela (vc/você/seu/sua): pergunta
// de conceito ("o que é sentimento?") não injeta humor.
static bool pede_estado_emocional(const std::string& nf) {
    auto tem = [&](const char* trecho) {
        return nf.find(trecho) != std::string::npos;
    };
    if (tem("como voce esta") || tem("como vc esta") ||
        tem("como voce se sente") || tem("como vc se sente") ||
        tem("como vai voce") || tem("como vai vc") ||
        tem("como voce ta") || tem("como vc ta") ||
        tem("voce esta bem") || tem("vc esta bem") ||
        tem("voce ta bem") || tem("vc ta bem") ||
        tem("tudo bem com voce") || tem("tudo bem com vc") ||
        tem("seu humor") || tem("seu estado") ||
        tem("sua emocao") || tem("suas emocoes") ||
        tem("seu sentimento") || tem("seus sentimentos"))
        return true;
    const bool ela = tem("voce") || tem(" vc") || nf.rfind("vc ", 0) == 0 ||
                     nf == "vc";
    if (!ela) return false;
    if (tem("sentimento") || tem("emocao") || tem("emocoes") ||
        tem("voce sente") || tem("vc sente") ||
        tem("voce esta sentindo") || tem("vc esta sentindo") ||
        tem("voce ta sentindo") || tem("vc ta sentindo"))
        return true;
    // "vc ta com raiva", "voce esta triste?" e afins.
    static const char* estados[] = {
        "triste", "feliz", "com raiva", "irritada", "calma", "ansiosa",
        "com medo", "assustada", "entediada", "cansada", "bem", "mal",
    };
    if (tem("voce esta ") || tem("vc esta ") || tem("voce ta ") ||
        tem("vc ta ")) {
        for (const char* e : estados) if (tem(e)) return true;
    }
    return false;
}


// Fato guardado ("gato do usuário: Biscoito") vira afirmação simples
// ("O gato dele se chama Biscoito."). Nada de rótulo nem de palavra de
// engrenagem: modelo pequeno repete o que lê, então o contexto tem de
// parecer conversa, não manual interno.
static std::string fato_para_frase(const std::string& fato) {
    const size_t dois = fato.find(':');
    if (dois == std::string::npos) {
        std::string f = sanitizar(fato);
        if (!f.empty() && f.back() != '.') f += '.';
        return f;
    }
    const std::string chave = norm(fato.substr(0, dois));
    std::string valor = sanitizar(fato.substr(dois + 1));
    const size_t a = valor.find_first_not_of(" \t");
    if (a != std::string::npos) valor = valor.substr(a);
    if (valor.empty()) return "";
    auto frase = [&](const std::string& molde) {
        std::string f = molde + valor;
        if (f.back() != '.') f += '.';
        return f;
    };
    if (chave.find("nome do usuario") != std::string::npos)
        return frase("Você conversa com ");
    if (chave.find("gato do usuario") != std::string::npos)
        return frase("O gato dele se chama ");
    if (chave.find("gata do usuario") != std::string::npos)
        return frase("A gata dele se chama ");
    if (chave.find("cachorro do usuario") != std::string::npos)
        return frase("O cachorro dele se chama ");
    if (chave.find("cachorra do usuario") != std::string::npos)
        return frase("A cachorra dele se chama ");
    if (chave.find("cidade do usuario") != std::string::npos)
        return frase("Ele mora em ");
    if (chave.find("idade do usuario") != std::string::npos)
        return frase("Ele tem ");
    if (chave.find("gosto do usuario") != std::string::npos)
        return frase("Ele gosta de ");
    // Chave desconhecida: afirmação curta com a chave como veio.
    return frase(sanitizar(fato.substr(0, dois)) + ": ");
}

// A fala pede este fato? (gatilho estreito, anti-atrator: "nome do seu
// criador" não puxa o nome do usuário; "meu nome" puxa.)
static bool fato_pedido(const std::string& chave_norm,
                        const std::string& fala_norm) {
    auto tem = [&](const char* trecho) {
        return fala_norm.find(trecho) != std::string::npos;
    };
    if (chave_norm.find("nome do usuario") != std::string::npos)
        return tem("meu nome") || tem("me chamo") || tem("como me chama");
    if (chave_norm.find("gato") != std::string::npos)
        return tem("meu gato") || tem("minha gata") || tem("nome do gato") ||
               tem("nome da gata");
    if (chave_norm.find("cachorr") != std::string::npos)
        return tem("meu cachorro") || tem("minha cachorra") ||
               tem("nome do cachorro") || tem("nome da cachorra");
    if (chave_norm.find("cidade") != std::string::npos)
        return tem("onde eu moro") || tem("minha cidade") || tem("eu moro");
    if (chave_norm.find("idade") != std::string::npos)
        return tem("minha idade") || tem("quantos anos eu");
    if (chave_norm.find("gosto") != std::string::npos)
        return tem("eu gosto") || tem("do que eu gosto");
    return false;
}

// Sinal de estado quando perguntado: MÍNIMO e factual. O estado mora
// no motor (peça Emocao), não no prompt -- aqui vão só os fatos do
// retrato consultado (nome/intensidade/valência/motivo), sem instrução
// teatral que o modelo pequeno não entende ou repete inventando. Quem
// garante a resposta afirmativa e honesta é o gate no pos_turno.
static std::string frase_estado(const EstadoEmocional& estado) {
    const int porcento = static_cast<int>(
        std::lround(std::clamp(estado.intensidade, 0.0, 1.0) * 100.0));
    std::string motivo = sanitizar(estado.motivo);
    const std::string prefixo = "regra: ";
    if (motivo.rfind(prefixo, 0) == 0) motivo = motivo.substr(prefixo.size());
    std::string o = "Seu estado atual é " + sanitizar(estado.nome) +
                    " (intensidade " + std::to_string(porcento) +
                    "%, valência " +
                    (estado.valencia >= 0.2
                         ? "positiva"
                         : (estado.valencia <= -0.2 ? "negativa" : "neutra")) +
                    ").";
    if (!motivo.empty()) {
        if (estado.de_sessao_anterior &&
            motivo.find("retomada") == std::string::npos &&
            motivo.find("sessão anterior") == std::string::npos &&
            motivo.find("sessao anterior") == std::string::npos)
            o += " Motivo registrado na sessão anterior: " + motivo +
                 "; estado decaindo na retomada.";
        else
            o += " Motivo registrado: " + motivo + ".";
    }
    return o;
}

std::string dir_padrao(const std::string& opt_dir) {
    if (!opt_dir.empty()) return opt_dir;
    if (const char* e = std::getenv("LUNA_CEREBRO_DIR"); e && *e) return e;
    if (const char* h = std::getenv("HOME"); h && *h) return std::string(h) + "/.luna/cerebro";
    return ".luna/cerebro";
}

bool abrir(Integracao& ig, const std::string& dir, bool verbose) {
    ig.dir = dir;
    if (!ig.memoria.abrir(dir)) {
        if (verbose) std::fprintf(stderr, "[cerebro] nao consegui abrir a memoria em '%s' -- cerebro desligado\n", dir.c_str());
        return false;
    }
    if (!ig.emocao.abrir(dir) && verbose)
        std::fprintf(stderr, "[cerebro] emocao corrompida -- recomecando em calma\n");
    ig.vocab_ok = ig.vocabulario.abrir(dir);
    ig.opiniao.abrir(dir);
    ig.sono.abrir(dir);
    ig.ramificacoes.abrir(dir);
    if (!ig.vocab_ok && verbose)
        std::fprintf(stderr, "[cerebro] vocabulario ilegivel -- palavras novas nao serao guardadas\n");
    if (verbose)
        std::fprintf(stderr, "[cerebro] ligado (beta): %zu episodio(s), %zu fato(s), emocao %s, dir %s\n",
                     ig.memoria.total_episodios(), ig.memoria.fatos().size(),
                     ig.emocao.atual().nome.c_str(), dir.c_str());
    return true;
}

std::string sinal_sistema(const Integracao& ig) {
    // Papel em frase curta + afirmações simples + honestidade curta.
    // O estado/memória moram no motor; o prompt só carrega fatos que o
    // modelo entende, sem instrução teatral pra ele repetir/inventar.
    std::string o =
        "Você é o módulo de linguagem da Luna; a memória e o estado "
        "dela ficam no motor.";
    if (!ig.memoria.fatos().empty()) o += ' ';
    for (auto& f : ig.memoria.fatos()) {
        const std::string frase = fato_para_frase(f);
        if (frase.empty()) continue;
        if (!o.empty() && o.size() + frase.size() > 520) break;
        if (!o.empty()) o += ' ';
        o += frase;
    }
    if (!o.empty()) o += ' ';
    o += "Se não souber algo, diga que não sabe, sem inventar nomes, "
         "lugares ou datas.";
    return o;
}

std::string sinal_turno(Integracao& ig, const std::string& fala,
                        std::string& contexto_conhecido) {
    // contexto_conhecido é âncora do gate (não vai ao modelo): fatos
    // crus "chave: valor" + episódios relevantes.
    contexto_conhecido.clear();
    for (auto& f : ig.memoria.fatos()) contexto_conhecido += f + "\n";

    const std::string nf = norm(fala);
    const bool pede_estado = pede_estado_emocional(nf);
    // Retrato do turno anterior não vale pra este.
    ig.emocao_injetada.clear();
    ig.estado_injetado_ok = false;
    ig.afeto_injetado_ok = false;

    // Saudação pura: nada é injetado (anti-atrator 1.8.2).
    if (saudacao_curta(fala) && !pede_estado) return "";

    std::string bloco;
    auto junta = [&](const std::string& frase) {
        if (frase.empty()) return;
        if (!bloco.empty()) bloco += ' ';
        bloco += frase;
    };
    if (!saudacao_curta(fala)) {
        const auto alvo = palavras_conteudo(fala);
        int n_fatos = 0;
        for (auto& f : ig.memoria.fatos()) {
            if (n_fatos >= 3) break;
            bool relevante = fato_pedido(norm(f), nf);
            if (!relevante) {
                for (auto& w : alvo) {
                    if (w == "nome" || w == "usuario") continue;
                    if (palavras_conteudo(f).count(w)) {
                        relevante = true;
                        break;
                    }
                }
            }
            if (!relevante) continue;
            junta(fato_para_frase(f));
            ++n_fatos;
        }
        int n_ep = 0;
        for (auto& ep : ig.memoria.recordar(fala, 12)) {
            // Galhos não misturam: lembrança episódica só do galho atual.
            // (Fatos/identidade são do cérebro e valem em todos os galhos.)
            if (ep.origem != "chat:galho:" + ig.galho_id) continue;
            if (n_ep >= 2) break;
            auto pw = palavras_conteudo(ep.usuario + " " + ep.resposta);
            bool comum = false;
            for (auto& w : alvo) if (pw.count(w)) { comum = true; break; }
            if (!comum) continue;  // sem relevância, sem lembrança
            const std::string nep = norm(ep.usuario);
            if (n_fatos > 0 &&
                (nep.find("meu nome") != std::string::npos ||
                 nep.find("se chama") != std::string::npos)) {
                contexto_conhecido += ep.usuario + "\n" + ep.resposta + "\n";
                continue;
            }
            std::string dito = sanitizar(ep.usuario);
            if (dito.size() > 160) dito = dito.substr(0, 160);
            const bool pergunta =
                ep.usuario.find('?') != std::string::npos;
            junta(std::string(pergunta ? "Ele já perguntou: "
                                       : "Ele já contou: ") +
                  dito);
            contexto_conhecido += ep.usuario + "\n" + ep.resposta + "\n";
            ++n_ep;
        }
    }
    // Opiniao: tema extraido de "acha de X"/"opiniao sobre X"; frase
    // natural, sem rotulo de engrenagem. Sem experiencia, nada entra.
    {
        std::string tema;
        bool pergunta_afeto = false;
        for (const char* marca : {"acha de ", "opiniao sobre ", "opinião sobre ",
                                  "voce ama ", "vc ama ", "voce adora ",
                                  "vc adora ", "afeto por ",
                                  "voce gosta de ", "vc gosta de "}) {
            size_t pos = nf.find(marca);
            if (pos != std::string::npos) {
                // Tema sai do texto normalizado: offsets em bytes da
                // fala original deslocam com acentos ("você").
                tema = nf.substr(pos + std::string(marca).size());
                const std::string m = marca;
                pergunta_afeto = m.find("ama") != std::string::npos ||
                                 m.find("adora") != std::string::npos ||
                                 m.find("afeto") != std::string::npos ||
                                 m.find("gosta") != std::string::npos;
                break;
            }
        }
        while (!tema.empty() && (tema.back()=='?'||tema.back()=='.'||tema.back()==' ')) tema.pop_back();
        while (!tema.empty() && tema.front()==' ') tema.erase(tema.begin());
        if (!tema.empty()) {
            ig.tema_atual = tema;
            if (pergunta_afeto) {
                // Afeto = preferência forte + episódios com a coisa.
                int episodios = 0;
                const std::string nt = norm(tema);
                for (const auto& ep : ig.memoria.recordar(tema, 512)) {
                    if (norm(ep.usuario + " " + ep.resposta).find(nt) !=
                        std::string::npos)
                        ++episodios;
                }
                const Afeto af = ig.opiniao.afeto(tema, episodios);
                ig.afeto_texto_injetado = af.texto;
                ig.afeto_tem_injetado = af.tem;
                ig.afeto_injetado_ok = true;
                if (af.tem) {
                    char buf[256];
                    std::snprintf(
                        buf, sizeof(buf),
                        "Sua preferência aprendida por %s é forte "
                        "(valência %.2f, confiança %.2f, %d experiências, "
                        "%d episódios guardados).",
                        sanitizar(tema).c_str(), af.valencia, af.confianca,
                        af.experiencias, af.episodios);
                    junta(buf);
                } else {
                    junta("Você ainda não tem afeto formado por " +
                          sanitizar(tema) + ".");
                }
            } else {
                auto op = ig.opiniao.opiniao(tema);
                if (op.tem)
                    junta("Sua posição aprendida sobre " + sanitizar(tema) +
                          (op.valencia < 0 ? " é desfavorável."
                                           : " é favorável."));
                else
                    junta("Você ainda não tem opinião própria sobre " +
                          sanitizar(tema) + ".");
            }
        }
    }
    // Estado só quando perguntado; nunca por intensidade sozinha. A
    // consulta é no estado atual do próprio motor, e o retrato fica
    // guardado pro gate conferir a resposta contra ele.
    if (pede_estado) {
        ig.estado_injetado = ig.emocao.atual();
        ig.estado_injetado_ok = true;
        ig.emocao_injetada = ig.estado_injetado.nome;
        junta(frase_estado(ig.estado_injetado));
    }
    return bloco;
}

std::string pos_turno(Integracao& ig, const std::string& fala,
                      const std::string& resposta,
                      const std::string& contexto_conhecido,
                      const std::string& origem,
                      std::string& resposta_honesta,
                      bool& fatos_mudaram) {
    size_t fatos_antes = ig.memoria.fatos().size();
    VereditoGate v = conferir(fala, resposta, contexto_conhecido);
    // Corrigida (metalinguagem removida ou frase certa) é o que fica
    // guardado; a nota devolvida é a frase natural a mostrar.
    resposta_honesta = !v.resposta_corrigida.empty()
                           ? v.resposta_corrigida
                           : (v.aceita ? resposta : v.nota);
    ig.ultimo_gate = v.aceita ? "aceita" : ("rejeitada: " + v.nota);
    if (ig.vocab_ok && !v.palavras_novas.empty()) {
        ig.vocabulario.registrar(v.palavras_novas, origem);
        ig.vocabulario.salvar();
    }
    if (!ig.tema_atual.empty())
        ig.opiniao.detectar_e_registrar(fala, ig.tema_atual, origem);
    // Emoção perguntada: a resposta tem de afirmar o estado consultado
    // no motor, pelo nome, sem negar emoções e sem fingir sentimento
    // humano. Modelo pequeno nega ("não tenho emoções") ou inventa
    // sentimento humano mesmo nomeando o estado — nos dois casos, e
    // também se o gate rejeitou por outro motivo, quem responde é o
    // cérebro, com o retrato consultado (nome/intensidade/motivo).
    std::string nota_emocao;
    if (ig.estado_injetado_ok) {
        const std::string nr = norm(resposta);
        auto tem = [&](const char* trecho) {
            return nr.find(trecho) != std::string::npos;
        };
        const bool nomeou =
            tem(norm(ig.estado_injetado.nome).c_str());
        const bool negou =
            tem("nao tenho emoc") || tem("nao tenho sentimento") ||
            tem("nao possuo emoc") || tem("nao possuo sentimento") ||
            tem("sem emocoes") || tem("sem sentimentos") ||
            tem("nao sinto nada") || tem("nao sinto emoc");
        const bool fingiu_humano =
            (tem("sentimento humano") || tem("sentimentos humanos") ||
             tem("emocoes humanas") || tem("como uma pessoa") ||
             tem("como um humano")) &&
            !tem("nao e sentimento humano") &&
            !tem("nao sao sentimentos humanos") &&
            !tem("nao e emocao humana");
        if (!v.aceita || !nomeou || negou || fingiu_humano) {
            nota_emocao = Emocao::resposta_estado(ig.estado_injetado);
            resposta_honesta = nota_emocao;
        }
    }
    ig.emocao_injetada.clear();  // vale só pro turno em que foi injetada
    ig.estado_injetado_ok = false;
    // Afeto perguntado: gate barra invenção vinda do sinal -- amor
    // humano fingido, negação de afeto formado ou afeto inventado sem
    // preferência/memória. Quem responde é o texto honesto do motor.
    if (nota_emocao.empty() && ig.afeto_injetado_ok) {
        const std::string nr = norm(resposta);
        auto tem = [&](const char* trecho) {
            return nr.find(trecho) != std::string::npos;
        };
        const bool amor_humano =
            (tem("amor humano") || tem("amo como uma pessoa") ||
             tem("amo como um humano") || tem("te amo")) &&
            !tem("nao e amor humano");
        const bool negou = tem("nao tenho afeto") ||
                           tem("nao sinto afeto") ||
                           tem("nao tenho sentimentos");
        const bool inventou = !ig.afeto_tem_injetado &&
                              (tem("tenho afeto") || tem("eu amo") ||
                               tem("adoro"));
        if (!v.aceita || amor_humano ||
            (ig.afeto_tem_injetado && negou) || inventou) {
            nota_emocao = ig.afeto_texto_injetado;
            resposta_honesta = nota_emocao;
            ig.ultimo_gate = "afeto nomeado pelo cerebro";
        }
    }
    ig.afeto_injetado_ok = false;
    ig.memoria.registrar(fala, resposta_honesta, origem);
    ig.emocao.atualizar(fala, resposta_honesta);
    fatos_mudaram = ig.memoria.fatos().size() != fatos_antes;
    if (!nota_emocao.empty()) {
        ig.ultimo_gate = "emocao nomeada pelo cerebro";
        return nota_emocao;
    }
    return v.aceita ? std::string() : v.nota;
}

std::string relatorio(const Integracao& ig) {
    auto est = ig.emocao.atual();
    return "cerebro (beta) em " + ig.dir + "\n" + ig.memoria.relatorio() +
           "\nemocao funcional: " + est.nome + " (" + est.motivo + ")" +
           "\npalavras reconstruídas: " + std::to_string(ig.vocabulario.total()) +
           "\n" + ig.opiniao.relatorio() +
           "\n" + ig.ramificacoes.relatorio(ig.galho_id) +
           "ultimo gate: " + (ig.ultimo_gate.empty() ? std::string("(nenhum turno ainda)") : ig.ultimo_gate) + "\n";
}
std::string palavras(const Integracao& ig) { return ig.vocabulario.relatorio(); }

} // namespace luna::cerebro
