// arquiteturas_projetor.h — registro de arquiteturas para o projetor
// visual global da Luna.
//
// Este registro responde a uma pergunta estreita e mecânica: o backend
// atual desta família sabe receber um vetor já projetado no lugar do
// embedding de um token (forward_embd), e qual é a largura desse vetor?
// Ele NÃO prova alinhamento semântico. Um projetor montado aqui nasce
// NaoTreinado e continua recusando forward até treino/transplante e
// validação de verdade (ver projetor_universal.h).
//
// A identidade alvo do projetor é "familia-hNNN" (ex.: "qwen2-h896",
// "llama-h2048"). Isso impede a troca silenciosa entre famílias com o
// mesmo hidden — mesma dimensão não é o mesmo espaço semântico —, mas
// não distingue checkpoints diferentes da mesma família e do mesmo
// hidden. Quem precisar dessa distinção deve amarrar também o arquivo/
// checkpoint na rota que descobre o .lproj; este cabeçalho não finge
// que "familia-hNNN" faz isso sozinho.
#pragma once

#include "luna/backend.h"
#include "luna/gguf.h"
#include "luna/projetor_universal.h"

#include <cstdint>
#include <limits>
#include <new>
#include <string>
#include <vector>

namespace luna {

// Uma linha do registro. `familia` é a família canônica de backend.h
// ("llama3"/"llama3.2" caem em "llama"; "qwen2.5" cai em "qwen2").
// Sufixo com letras não casa: "qwen2vl" não é "qwen2".
struct ArquiteturaProjetorDef {
    const char* familia;
    bool injetavel;             // backend atual tem forward_embd utilizável
    const char* motivo_recusa;  // pt-BR; nullptr quando injetavel
};

inline const ArquiteturaProjetorDef* arquiteturas_projetor_defs(size_t& n_out) {
    static const ArquiteturaProjetorDef kDefs[] = {
        {"qwen2", true, nullptr},
        {"llama", true, nullptr},
        {"qwen3", true, nullptr},
        {"lfm2", true, nullptr},
        {"lfm3", true, nullptr},
        // GPT-2 tem backend de texto, mas não injeta embedding neste
        // build: a entrada dele é token_embd + position_embd. Jogar um
        // vetor visual cru na sequência pularia a soma da posição (e o
        // backend nem expõe forward_embd), então a recusa é explícita
        // em vez de degradar em silêncio.
        {"gpt2", false,
         "gpt2 nao e injetavel neste build: o backend nao tem "
         "forward_embd e a entrada soma position_embd.weight ao "
         "token_embd.weight; injetar um vetor cru pularia a posicao"},
    };
    n_out = sizeof(kDefs) / sizeof(kDefs[0]);
    return kDefs;
}

// Definição da família canônica de `arch`, ou nullptr se a arquitetura
// não está no registro do projetor (desconhecida, reconhecida sem
// backend, encoder "clip", etc.).
inline const ArquiteturaProjetorDef* arquitetura_projetor_def(
    const std::string& arch) {
    const std::string familia = arch_family(arch);
    size_t n = 0;
    const ArquiteturaProjetorDef* defs = arquiteturas_projetor_defs(n);
    for (size_t i = 0; i < n; ++i)
        if (familia == defs[i].familia) return &defs[i];
    return nullptr;
}

inline bool arquitetura_projetor_injetavel(const std::string& arch) {
    const ArquiteturaProjetorDef* def = arquitetura_projetor_def(arch);
    return def && def->injetavel;
}

// Motivo, em pt-BR, para mostrar quando a arquitetura não pode receber
// o projetor. Vazio somente quando ela é injetável.
inline std::string motivo_recusa_projetor(const std::string& arch) {
    if (arch.empty())
        return "sem general.architecture no GGUF: nao da para saber a "
               "familia do modelo nem se ele aceita injecao de embedding";
    if (const ArquiteturaProjetorDef* def = arquitetura_projetor_def(arch)) {
        if (def->injetavel) return std::string();
        return def->motivo_recusa ? std::string(def->motivo_recusa)
                                  : std::string("arquitetura nao injetavel");
    }
    if (lower_arch(arch) == "clip")
        return "arquitetura 'clip' e encoder/mmproj de visao, nao um "
               "modelo de linguagem que receba o projetor";
    if (arch_support(arch) == ArchSupport::RecognizedNoBackend)
        return "familia '" + arch_family(arch) +
               "' reconhecida (arch '" + arch +
               "'), mas sem backend/injecao de embedding neste build: " +
               family_note(arch);
    return "arquitetura '" + arch +
           "' fora do registro do projetor global; injecao de embedding "
           "nao comprovada para ela neste build";
}

inline std::vector<std::string> familias_projetor_injetaveis() {
    std::vector<std::string> out;
    size_t n = 0;
    const ArquiteturaProjetorDef* defs = arquiteturas_projetor_defs(n);
    for (size_t i = 0; i < n; ++i)
        if (defs[i].injetavel) out.push_back(defs[i].familia);
    return out;
}

// Ficha mínima do modelo alvo, lida do GGUF.
//
// `n_embd` é a largura que o projetor precisa entregar. A fonte
// autoritativa é token_embd.weight (dims[0] no GGUF): é a tabela cuja
// linha o forward_embd substitui. O metadado
// "<arch>.embedding_length" (ou "<familia>.embedding_length" nas
// sub-versões) é lido como conferência e fica registrado em
// `n_embd_metadata`; se divergir, o token_embd vence e
// `metadata_diverge` marca a divergência para quem chama decidir se
// mostra o aviso. Sem token_embd.weight a ficha recusa: metadado
// sozinho não prova a largura real da tabela de embeddings.
struct FichaModeloProjetor {
    std::string arquitetura;       // general.architecture, como veio
    std::string familia;           // família canônica ("llama", "qwen2", ...)
    int n_embd = 0;                // largura alvo (token_embd vence)
    int n_embd_metadata = 0;       // <arch|familia>.embedding_length; 0 = ausente
    bool metadata_diverge = false; // metadata presente e != token_embd
    std::string fonte_n_embd;      // "token_embd.weight"
    bool injetavel = false;
    std::string motivo_recusa;     // vazio quando injetavel
    std::string modelo_id;         // "familia-hNNN"
};

// Identidade alvo canônica. Vazia se família/n_embd não fazem sentido.
inline std::string modelo_id_projetor(const std::string& familia, int n_embd) {
    const std::string fam = arch_family(familia);
    if (fam.empty() || n_embd <= 0) return std::string();
    return fam + "-h" + std::to_string(n_embd);
}

inline bool ler_ficha_modelo_projetor(const GgufFile& g,
                                      FichaModeloProjetor& ficha,
                                      std::string& err) {
    FichaModeloProjetor out;
    out.arquitetura = g.get_str("general.architecture", g.arch());
    if (out.arquitetura.empty()) {
        err = motivo_recusa_projetor(out.arquitetura);
        return false;
    }
    out.familia = arch_family(out.arquitetura);

    // Conferência pelo metadado. Nas sub-versões as chaves podem vir no
    // prefixo exato da arch ("lfm2.5.embedding_length") ou no da família
    // ("qwen2.embedding_length" num GGUF "qwen2.5"; "llama.*" num
    // "llama3"): procura nos dois, nessa ordem.
    const std::string arch_lower = lower_arch(out.arquitetura);
    const std::string prefixos[2] = {arch_lower, out.familia};
    for (const std::string& prefixo : prefixos) {
        const std::string chave = prefixo + ".embedding_length";
        if (!g.metadata().count(chave)) continue;
        const int64_t v = g.get_int(chave, -1);
        if (v > 0) {
            out.n_embd_metadata =
                v > std::numeric_limits<int>::max()
                    ? std::numeric_limits<int>::max()
                    : (int)v;
            break;
        }
    }

    const TensorInfo* token_embd = g.tensor("token_embd.weight");
    if (!token_embd) {
        err = "GGUF sem token_embd.weight: nao da para provar o n_embd "
              "real do modelo (metadado embedding_length sozinho nao "
              "basta para montar o projetor)";
        return false;
    }
    if (token_embd->n_dims != 2 || token_embd->dims[0] == 0 ||
        token_embd->dims[0] > 65536 || token_embd->dims[1] == 0) {
        err = "token_embd.weight com dimensoes invalidas para o "
              "projetor (esperava [n_embd, vocab] no GGUF, n_embd em "
              "1..65536)";
        return false;
    }

    out.n_embd = (int)token_embd->dims[0];
    out.fonte_n_embd = "token_embd.weight";
    out.metadata_diverge =
        out.n_embd_metadata > 0 && out.n_embd_metadata != out.n_embd;
    out.injetavel = arquitetura_projetor_injetavel(out.arquitetura);
    out.motivo_recusa = motivo_recusa_projetor(out.arquitetura);
    out.modelo_id = modelo_id_projetor(out.familia, out.n_embd);
    ficha = out;
    err.clear();
    return true;
}

inline bool ler_ficha_modelo_projetor(const std::string& path,
                                      FichaModeloProjetor& ficha,
                                      std::string& err) {
    GgufFile g;
    if (!g.load(path)) {
        err = "nao consegui ler o GGUF do modelo: " + path;
        return false;
    }
    return ler_ficha_modelo_projetor(g, ficha, err);
}

namespace detalhe_arquiteturas_projetor {

// Normaliza uma ficha (lida do GGUF ou montada à mão) e devolve a
// família/modelo_id canônicos. Não confia nos campos derivados da
// ficha: arquitetura, família, n_embd e modelo_id precisam concordar,
// senão a ficha é recusada em vez de montar/validar contra o alvo
// errado.
inline bool normalizar_ficha(const FichaModeloProjetor& ficha,
                             std::string& familia,
                             std::string& modelo_id,
                             std::string& err) {
    if (ficha.n_embd <= 0 || ficha.n_embd > 65536) {
        err = "ficha do modelo com n_embd invalido (" +
              std::to_string(ficha.n_embd) + ")";
        return false;
    }
    familia = ficha.familia.empty() ? arch_family(ficha.arquitetura)
                                    : arch_family(ficha.familia);
    if (familia.empty()) {
        err = motivo_recusa_projetor(ficha.arquitetura);
        return false;
    }
    if (!ficha.arquitetura.empty() &&
        arch_family(ficha.arquitetura) != familia) {
        err = "ficha inconsistente: general.architecture '" +
              ficha.arquitetura + "' e da familia '" +
              arch_family(ficha.arquitetura) + "', nao '" + familia + "'";
        return false;
    }
    modelo_id = modelo_id_projetor(familia, ficha.n_embd);
    if (!ficha.modelo_id.empty() && ficha.modelo_id != modelo_id) {
        err = "ficha inconsistente: modelo_id '" + ficha.modelo_id +
              "' nao bate com familia/n_embd ('" + modelo_id + "')";
        return false;
    }
    return true;
}

inline bool forma_projetor_valida(const ProjetorUniversal& p,
                                  std::string& err) {
    const ProjetorConfig& c = p.cfg;
    if (c.d_in <= 0 || c.d_in > 65536 || c.d_out <= 0 || c.d_out > 65536 ||
        c.d_hidden < 0 || c.d_hidden > 65536) {
        err = "projetor com dimensoes invalidas (d_in=" +
              std::to_string(c.d_in) + ", d_hidden=" +
              std::to_string(c.d_hidden) + ", d_out=" +
              std::to_string(c.d_out) + ")";
        return false;
    }
    bool ok = p.ln_g.size() == (size_t)c.d_in &&
              p.ln_b.size() == (size_t)c.d_in &&
              p.vies_saida.size() == (size_t)c.d_out;
    if (c.d_hidden > 0) {
        ok = ok && p.w1.size() == (size_t)c.d_hidden * (size_t)c.d_in &&
             p.b1.size() == (size_t)c.d_hidden &&
             p.w2.size() == (size_t)c.d_out * (size_t)c.d_hidden &&
             p.b2.size() == (size_t)c.d_out;
    } else {
        ok = ok && p.wl.size() == (size_t)c.d_out * (size_t)c.d_in &&
             p.bl.size() == (size_t)c.d_out;
    }
    if (!ok)
        err = "projetor com tensores incompativeis com as dimensoes "
              "declaradas";
    return ok;
}

}  // namespace detalhe_arquiteturas_projetor

// Monta um projetor NOVO para o par encoder/modelo da ficha, amarrado
// em encoder_id + modelo_id "familia-hNNN".
//
// d_hidden = -1 (padrão) monta a MLP estilo mmproj com
// d_hidden = n_embd; d_hidden = 0 monta o projetor linear puro.
// O resultado nasce NaoTreinado de propósito: montar na medida certa
// não é alinhar significado, e forward() recusa até treino/transplante
// validado. Em caso de recusa, `out` não é alterado.
inline bool montar_projetor_para_modelo(const FichaModeloProjetor& ficha,
                                        int d_in_encoder,
                                        const std::string& encoder_id,
                                        ProjetorUniversal& out,
                                        std::string& err,
                                        int d_hidden = -1,
                                        int merge = 1,
                                        uint64_t seed = 42) {
    std::string familia, modelo_id;
    if (!detalhe_arquiteturas_projetor::normalizar_ficha(
            ficha, familia, modelo_id, err))
        return false;
    if (!arquitetura_projetor_injetavel(familia)) {
        err = motivo_recusa_projetor(
            ficha.arquitetura.empty() ? familia : ficha.arquitetura);
        return false;
    }
    if (d_in_encoder <= 0 || d_in_encoder > 65536) {
        err = "d_in do encoder invalido (" + std::to_string(d_in_encoder) +
              ")";
        return false;
    }
    if (encoder_id.empty()) {
        err = "encoder_id vazio: projetor novo precisa nascer amarrado "
              "ao encoder (sem ID nao da para validar troca de encoder)";
        return false;
    }
    if (merge <= 0) {
        err = "merge do encoder invalido (" + std::to_string(merge) + ")";
        return false;
    }
    if (d_hidden < -1 || d_hidden > 65536) {
        err = "d_hidden invalido (" + std::to_string(d_hidden) +
              "; use -1 para d_hidden=n_embd ou 0 para linear)";
        return false;
    }

    ProjetorConfig cfg;
    cfg.d_in = d_in_encoder;
    cfg.d_hidden = d_hidden < 0 ? ficha.n_embd : d_hidden;
    cfg.d_out = ficha.n_embd;
    cfg.merge = merge;
    cfg.encoder_id = encoder_id;
    cfg.modelo_id = modelo_id;
    cfg.metodo = "montado pelo registro de arquiteturas para " + modelo_id +
                 "; NAO treinado (dimensao adaptavel nao e alinhamento "
                 "semantico)";

    ProjetorUniversal novo;
    try {
        if (!novo.inicializar(cfg, seed)) {
            err = "nao consegui inicializar o projetor para " + modelo_id;
            return false;
        }
    } catch (const std::bad_alloc&) {
        err = "sem memoria para montar o projetor para " + modelo_id +
              " (d_in=" + std::to_string(cfg.d_in) + ", d_hidden=" +
              std::to_string(cfg.d_hidden) + ", d_out=" +
              std::to_string(cfg.d_out) + ")";
        return false;
    }
    out = novo;
    err.clear();
    return true;
}

// Compatibilidade ESTRUTURAL projetor <-> modelo/encoder atuais:
// família, hidden, d_in, IDs amarrados e forma dos tensores. Não olha
// o estado de treino — um projetor recém-montado é compatível e mesmo
// assim inutilizável até treinar. Para o portão completo use
// validar_projetor_para_modelo().
//
// IDs vazios recusam aqui: sem modelo_id/encoder_id não dá para provar
// que não houve troca de família/encoder. Uma rota que aceite .lproj
// explícito sem IDs precisa rotular essa exceção fora daqui, não
// enfraquecer esta validação.
inline bool projetor_compativel_com_modelo(const ProjetorUniversal& projetor,
                                           const FichaModeloProjetor& ficha,
                                           int d_in_encoder,
                                           const std::string& encoder_id,
                                           std::string& err) {
    std::string familia, modelo_id;
    if (!detalhe_arquiteturas_projetor::normalizar_ficha(
            ficha, familia, modelo_id, err))
        return false;
    if (!arquitetura_projetor_injetavel(familia)) {
        err = motivo_recusa_projetor(
            ficha.arquitetura.empty() ? familia : ficha.arquitetura);
        return false;
    }
    if (!detalhe_arquiteturas_projetor::forma_projetor_valida(projetor, err))
        return false;
    if (projetor.cfg.modelo_id.empty()) {
        err = "projetor sem modelo_id: nao da para provar a familia "
              "dele (esperava '" +
              modelo_id + "')";
        return false;
    }
    if (projetor.cfg.modelo_id != modelo_id) {
        err = "projetor e para '" + projetor.cfg.modelo_id +
              "', modelo atual e '" + modelo_id +
              "' (troca de familia/dimensao recusada: mesmo hidden nao "
              "e mesmo espaco semantico)";
        return false;
    }
    if (encoder_id.empty() || projetor.cfg.encoder_id.empty()) {
        err = "encoder_id vazio: nao da para provar que o projetor e "
              "para o encoder atual";
        return false;
    }
    if (projetor.cfg.encoder_id != encoder_id) {
        err = "projetor treinado para encoder '" +
              projetor.cfg.encoder_id + "', atual e '" + encoder_id + "'";
        return false;
    }
    if (d_in_encoder <= 0 || projetor.cfg.d_in != d_in_encoder) {
        err = "projetor espera d_in=" + std::to_string(projetor.cfg.d_in) +
              ", encoder entrega " + std::to_string(d_in_encoder);
        return false;
    }
    if (projetor.cfg.d_out != ficha.n_embd) {
        err = "projetor entrega d_out=" +
              std::to_string(projetor.cfg.d_out) +
              ", modelo espera n_embd=" + std::to_string(ficha.n_embd);
        return false;
    }
    err.clear();
    return true;
}

// Portão completo antes de usar como visão: compatibilidade estrutural
// (família/hidden/encoder/IDs/forma) E estado utilizável
// (destilado/treinado/transplantado). Projetor compatível mas não
// treinado recusa aqui, como deve.
inline bool validar_projetor_para_modelo(const ProjetorUniversal& projetor,
                                         const FichaModeloProjetor& ficha,
                                         int d_in_encoder,
                                         const std::string& encoder_id,
                                         std::string& err) {
    if (!projetor_compativel_com_modelo(projetor, ficha, d_in_encoder,
                                        encoder_id, err))
        return false;
    const std::string modelo_id =
        modelo_id_projetor(ficha.familia.empty() ? ficha.arquitetura
                                                 : ficha.familia,
                           ficha.n_embd);
    return projetor.validar_para(d_in_encoder, ficha.n_embd, encoder_id,
                                 modelo_id, err);
}

}  // namespace luna
