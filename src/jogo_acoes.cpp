#include "luna/jogo_acoes.h"
#include "luna/jsonlite.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sys/stat.h>

namespace luna {
namespace jogo {

static bool coord_ok(double v) { return std::isfinite(v) && v >= 0.0 && v <= 1.0; }

// acao_tipo: lista fechada (igual tipo da acao + "texto"), minusculo.
// Vazio = sem tipo (comando so). Fora da lista: invalido.
static bool sanear_acao_tipo(std::string& tipo) {
    for (auto& c : tipo) c = (char)std::tolower((unsigned char)c);
    if (tipo.size() > 24) tipo.resize(24);
    return tipo.empty() || tipo == "toque" || tipo == "arrastar" ||
           tipo == "tecla" || tipo == "esperar" || tipo == "texto";
}
// Rotulo curto seguro ([a-z0-9._-], <=40): fonte/frame_fonte/id.
static std::string sanear_rotulo(const std::string& v, size_t teto = 40) {
    std::string o;
    for (char c : v) {
        char l = (char)std::tolower((unsigned char)c);
        if ((l >= 'a' && l <= 'z') || (l >= '0' && l <= '9') || l == '.' ||
            l == '_' || l == '-')
            o += l;
        if (o.size() >= teto) break;
    }
    while (!o.empty() && (o.front() == '.' || o.front() == '-'))
        o.erase(o.begin());
    return o;
}
static void sanear_demonstracao(Demonstracao& d) {
    d.fonte = sanear_rotulo(d.fonte);
    d.frame_fonte = sanear_rotulo(d.frame_fonte);
    d.id = sanear_rotulo(d.id, 64);
    if (d.comando.size() > 500) d.comando.resize(500);
    if (d.resultado.size() > 500) d.resultado.resize(500);
    if (d.nota.size() > 500) d.nota.resize(500);
    if (d.frame_w < 0) d.frame_w = 0;
    if (d.frame_w > 8192) d.frame_w = 8192;
    if (d.frame_h < 0) d.frame_h = 0;
    if (d.frame_h > 8192) d.frame_h = 8192;
}

bool validar_acao(Acao& a, std::string& erro) {
    for (auto& c : a.tipo) c = (char)std::tolower((unsigned char)c);
    if (a.tipo == "toque") {
        if (!coord_ok(a.x) || !coord_ok(a.y)) {
            erro = "toque precisa de x,y entre 0 e 1 (fracao da tela)";
            return false;
        }
    } else if (a.tipo == "arrastar") {
        if (!coord_ok(a.x) || !coord_ok(a.y) || !coord_ok(a.x2) ||
            !coord_ok(a.y2)) {
            erro = "arrastar precisa de x,y,x2,y2 entre 0 e 1";
            return false;
        }
    } else if (a.tipo == "tecla") {
        if (a.tecla.empty() || a.tecla.size() > 24) {
            erro = "tecla obrigatoria (ate 24 caracteres)";
            return false;
        }
        for (char c : a.tecla) {
            unsigned char u = (unsigned char)c;
            if (!std::isalnum(u) && c != '_' && c != '-' && c != ' ') {
                erro = "tecla com caractere nao permitido";
                return false;
            }
        }
    } else if (a.tipo == "esperar") {
        if (a.duracao_ms < 0 || a.duracao_ms > 10000) {
            erro = "esperar: duracao_ms entre 0 e 10000";
            return false;
        }
    } else {
        erro = "tipo de acao desconhecido: '" + a.tipo +
               "' (toque|arrastar|tecla|esperar)";
        return false;
    }
    if (a.duracao_ms < 0) a.duracao_ms = 0;
    if (a.duracao_ms > 10000) a.duracao_ms = 10000;
    if (a.motivo.size() > 280) a.motivo.resize(280);
    a.executada = false;  // nesta rodada, nunca
    return true;
}

size_t FilaAcoes::pendentes() const {
    size_t n = 0;
    for (const auto& a : acoes_)
        if (a.estado == "aguardando_aprovacao") ++n;
    return n;
}

bool FilaAcoes::propor(Acao a, std::string& erro) {
    if (pendentes() >= 20) {
        erro = "muitas acoes aguardando aprovacao (decida as pendentes)";
        return false;
    }
    a.id = "acao_" + std::to_string(++seq_);
    a.estado = "aguardando_aprovacao";
    a.executada = false;
    acoes_.push_back(std::move(a));
    if (acoes_.size() > 200)
        acoes_.erase(acoes_.begin(), acoes_.begin() + 100);
    return true;
}

bool FilaAcoes::decidir(const std::string& id, bool aprovar) {
    for (auto& a : acoes_) {
        if (a.id != id) continue;
        if (a.estado != "aguardando_aprovacao") return false;
        a.estado = aprovar ? "aprovada_registrada" : "recusada";
        a.executada = false;
        return true;
    }
    return false;
}

std::string MemoriaDemonstracoes::para_json(const Demonstracao& d) {
    return std::string("{\"id\":\"") + json::escape(d.id) +
           "\",\"fonte\":\"" + json::escape(d.fonte) +
           "\",\"comando\":\"" + json::escape(d.comando) +
           "\",\"acao_tipo\":\"" + json::escape(d.acao_tipo) +
           "\",\"resultado\":\"" + json::escape(d.resultado) +
           "\",\"nota\":\"" + json::escape(d.nota) +
           "\",\"frame_fonte\":\"" + json::escape(d.frame_fonte) +
           "\",\"frame_w\":" + std::to_string(d.frame_w) +
           ",\"frame_h\":" + std::to_string(d.frame_h) +
           ",\"criada_em\":" + std::to_string(d.criada_em) +
           ",\"aprendizado\":\"demonstracao/memoria (nao e treino do GGUF)\"}";
}

bool MemoriaDemonstracoes::registrar(Demonstracao d,
                                     const std::string& caminho_jsonl,
                                     std::string& erro) {
    if (!sanear_acao_tipo(d.acao_tipo)) {
        erro = "acao_tipo desconhecido (toque|arrastar|tecla|esperar|texto)";
        return false;
    }
    sanear_demonstracao(d);
    if (d.comando.empty() && d.acao_tipo.empty()) {
        erro = "demonstracao precisa de comando ou acao_tipo";
        return false;
    }
    if (d.id.empty()) d.id = "demo_" + std::to_string(++seq_);
    if (!caminho_jsonl.empty()) {
        size_t barra = caminho_jsonl.find_last_of('/');
        if (barra != std::string::npos && barra > 0)
            ::mkdir(caminho_jsonl.substr(0, barra).c_str(), 0700);
        // Teto do arquivo: acima dele, compacta reescrevendo so as
        // recentes em memoria + a nova (nao cresce sem fim).
        long long tam = 0;
        {
            struct stat st {};
            if (::stat(caminho_jsonl.c_str(), &st) == 0)
                tam = (long long)st.st_size;
        }
        if (tam > kMaxDemonstracoesJsonlBytes) {
            std::ofstream f(caminho_jsonl, std::ios::trunc);
            if (!f) {
                erro = "nao consegui gravar a memoria local em " + caminho_jsonl;
                return false;
            }
            for (const auto& antiga : demos_)
                f << para_json(antiga) << "\n";
            f << para_json(d) << "\n";
            if (!f) { erro = "falha gravando a memoria local"; return false; }
        } else {
            std::ofstream f(caminho_jsonl, std::ios::app);
            if (!f) {
                erro = "nao consegui gravar a memoria local em " + caminho_jsonl;
                return false;
            }
            f << para_json(d) << "\n";
            if (!f) { erro = "falha gravando a memoria local"; return false; }
        }
    }
    demos_.push_back(std::move(d));
    if (demos_.size() > kMaxDemonstracoesMemoria)
        demos_.erase(demos_.begin(),
                     demos_.begin() + (long)(kMaxDemonstracoesMemoria / 2));
    return true;
}

int MemoriaDemonstracoes::carregar(const std::string& caminho_jsonl) {
    std::ifstream f(caminho_jsonl, std::ios::binary);
    if (!f) return 0;
    // So a cauda (teto de bytes): arquivo gigante/envenenado nao
    // entra inteiro na RAM na subida do serve.
    f.seekg(0, std::ios::end);
    std::streamoff tam = f.tellg();
    bool cortou = false;
    if (tam > (std::streamoff)kMaxDemonstracoesJsonlBytes) {
        f.seekg(tam - (std::streamoff)kMaxDemonstracoesJsonlBytes);
        cortou = true;
    } else {
        f.seekg(0, std::ios::beg);
    }
    std::vector<std::string> linhas;
    std::string linha;
    while (std::getline(f, linha)) {
        if (cortou) { cortou = false; continue; }  // 1a linha parcial
        if (linha.size() > 4096) continue;         // linha absurda fora
        if (!linha.empty()) linhas.push_back(linha);
    }
    if (linhas.size() > kMaxDemonstracoesMemoria)
        linhas.erase(linhas.begin(),
                     linhas.end() - (long)kMaxDemonstracoesMemoria);
    int n = 0;
    for (const auto& l : linhas) {
        Demonstracao d;
        json::get_string(l, "id", d.id);
        json::get_string(l, "fonte", d.fonte);
        json::get_string(l, "comando", d.comando);
        json::get_string(l, "acao_tipo", d.acao_tipo);
        json::get_string(l, "resultado", d.resultado);
        json::get_string(l, "nota", d.nota);
        json::get_string(l, "frame_fonte", d.frame_fonte);
        double v = 0;
        if (json::get_number(l, "frame_w", v)) d.frame_w = (int)v;
        if (json::get_number(l, "frame_h", v)) d.frame_h = (int)v;
        if (json::get_number(l, "criada_em", v)) d.criada_em = (long long)v;
        if (!sanear_acao_tipo(d.acao_tipo)) d.acao_tipo = "texto";
        sanear_demonstracao(d);
        if (d.comando.empty() && d.acao_tipo.empty()) continue;
        demos_.push_back(std::move(d));
        ++n;
    }
    seq_ = demos_.size();
    return n;
}

std::vector<Demonstracao> MemoriaDemonstracoes::recentes(size_t limite) const {
    if (limite > kMaxDemonstracoesMemoria) limite = kMaxDemonstracoesMemoria;
    std::vector<Demonstracao> out;
    for (size_t i = demos_.size(); i-- > 0 && out.size() < limite;)
        out.push_back(demos_[i]);
    return out;
}

std::map<std::string, int> MemoriaDemonstracoes::padroes() const {
    std::map<std::string, int> p;
    for (const auto& d : demos_) {
        std::string chave = (d.acao_tipo.empty() ? "texto" : d.acao_tipo) +
                            ":" + d.comando;
        ++p[chave];
    }
    return p;
}

}  // namespace jogo
}  // namespace luna
