#include "luna/visao_sinal.h"
#include "luna/mmproj.h"
#include <algorithm>
#include <cctype>
#include <filesystem>
#include <mutex>
#include <set>

namespace luna {
namespace visao {

bool base64_decode(const std::string& texto_in, std::vector<uint8_t>& out) {
    std::string texto = texto_in;
    // Aceita data URI: data:image/jpeg;base64,....
    size_t virgula = texto.find(',');
    if (texto.rfind("data:", 0) == 0 && virgula != std::string::npos)
        texto = texto.substr(virgula + 1);
    auto valor = [](char c) -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a' + 26;
        if (c >= '0' && c <= '9') return c - '0' + 52;
        if (c == '+') return 62;
        if (c == '/') return 63;
        return -1;
    };
    out.clear();
    int acc = 0, bits = 0;
    bool padding = false;
    for (char c : texto) {
        if (c == ' ' || c == '\n' || c == '\r' || c == '\t') continue;
        if (c == '=') { padding = true; continue; }
        if (padding) return false;  // dado depois do padding
        int v = valor(c);
        if (v < 0) return false;
        acc = (acc << 6) | v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back((uint8_t)((acc >> bits) & 0xff));
        }
        if (out.size() > kMaxFrameBytes) return false;
    }
    return !out.empty();
}

std::string detectar_formato(const std::vector<uint8_t>& b) {
    if (b.size() >= 4 && b[0] == 0x89 && b[1] == 'P' && b[2] == 'N' &&
        b[3] == 'G')
        return "png";
    if (b.size() >= 3 && b[0] == 0xFF && b[1] == 0xD8 && b[2] == 0xFF)
        return "jpeg";
    if (b.size() >= 2 && b[0] == 'B' && b[1] == 'M') return "bmp";
    if (b.size() >= 2 && b[0] == 'P' && b[1] == '6') return "ppm";
    return "";
}

std::string sanear_fonte(const std::string& fonte) {
    std::string o;
    for (char c : fonte) {
        char l = (char)std::tolower((unsigned char)c);
        if ((l >= 'a' && l <= 'z') || (l >= '0' && l <= '9') || l == '.' ||
            l == '_' || l == '-')
            o += l;
        if (o.size() >= 40) break;
    }
    while (!o.empty() && (o.front() == '.' || o.front() == '-'))
        o.erase(o.begin());
    return o.empty() ? "plugin" : o;
}

bool validar_frame(FrameSinal& frame, std::string& erro) {
    if (frame.bytes.empty()) { erro = "frame vazio"; return false; }
    if (frame.bytes.size() > kMaxFrameBytes) {
        erro = "frame grande demais (" +
               std::to_string(frame.bytes.size() / 1024) +
               " KiB; teto " + std::to_string(kMaxFrameBytes / 1024) +
               " KiB) — reduza a resolucao/qualidade do plugin";
        return false;
    }
    frame.formato = detectar_formato(frame.bytes);
    if (frame.formato.empty()) {
        erro = "formato nao reconhecido (mande JPEG, PNG, PPM ou BMP)";
        return false;
    }
    ImagePixels px;
    // Limites do frame entram no decoder: dimensao/inflate fora do
    // teto recusam ANTES de alocar pixels (PNG bomba nao expande).
    if (!decode_image_bytes(frame.bytes, px, erro, kMaxFrameLado,
                            (long long)kMaxFrameLado * kMaxFrameLado,
                            /*permitir_parcial=*/true, &frame.aviso)) {
        erro = "imagem nao decodifica: " + erro;
        // JPEG sem o marcador final EOI (FF D9) = arquivo cortado no
        // caminho (upload interrompido), nao "imagem ruim": diz isso
        // com o tamanho recebido p/ nao confundir com erro do decoder.
        if (frame.formato == "jpeg" &&
            (frame.bytes.size() < 2 ||
             frame.bytes[frame.bytes.size() - 2] != 0xFF ||
             frame.bytes[frame.bytes.size() - 1] != 0xD9))
            erro += " [sem marcador final EOI: JPEG provavelmente "
                    "truncado no envio, " +
                    std::to_string(frame.bytes.size()) +
                    " bytes recebidos]";
        return false;
    }
    if (px.w < 8 || px.h < 8 || px.w > kMaxFrameLado ||
        px.h > kMaxFrameLado) {
        erro = "dimensoes fora do aceito (" + std::to_string(px.w) + "x" +
               std::to_string(px.h) + "; lados entre 8 e " +
               std::to_string(kMaxFrameLado) + " px)";
        return false;
    }
    frame.w = px.w;
    frame.h = px.h;
    frame.fonte = sanear_fonte(frame.fonte);
    return true;
}

bool LimitadorTaxa::permitir(const std::string& fonte, long long agora_ms) {
    auto it = ultimo_.find(fonte);
    if (it != ultimo_.end() && agora_ms - it->second < intervalo_ms_)
        return false;
    if (it == ultimo_.end() && ultimo_.size() >= kMaxFontesTaxa) {
        // Teto de fontes: carimbos vencidos nao seguram vaga.
        for (auto i = ultimo_.begin(); i != ultimo_.end();) {
            if (agora_ms - i->second >= intervalo_ms_)
                i = ultimo_.erase(i);
            else
                ++i;
        }
        if (ultimo_.size() >= kMaxFontesTaxa) return false;
    }
    ultimo_[fonte] = agora_ms;
    return true;
}

static bool expirado(const FrameSinal& f, long long agora_unix) {
    return agora_unix - f.recebido_em > kSinalValidadeS;
}

void GuardaSinais::guardar(FrameSinal frame) {
    // Expirados nao ocupam vaga; fonte nova com a guarda cheia
    // expulsa o frame mais velho (teto kMaxFontes: rotacionar
    // fonte nao acumula frames de 2 MiB sem fim).
    for (auto i = por_fonte_.begin(); i != por_fonte_.end();) {
        if (expirado(i->second, frame.recebido_em))
            i = por_fonte_.erase(i);
        else
            ++i;
    }
    if (por_fonte_.find(frame.fonte) == por_fonte_.end()) {
        while (por_fonte_.size() >= kMaxFontes) {
            auto velho = por_fonte_.begin();
            for (auto i = por_fonte_.begin(); i != por_fonte_.end(); ++i)
                if (i->second.recebido_em < velho->second.recebido_em)
                    velho = i;
            por_fonte_.erase(velho);
        }
    }
    por_fonte_[frame.fonte] = std::move(frame);
}

FrameSinal GuardaSinais::espiar(long long agora_unix) const {
    FrameSinal melhor;
    for (const auto& kv : por_fonte_) {
        if (expirado(kv.second, agora_unix)) continue;
        if (melhor.vazio() || kv.second.recebido_em > melhor.recebido_em)
            melhor = kv.second;
    }
    return melhor;
}

FrameSinal GuardaSinais::consumir(long long agora_unix) {
    FrameSinal f = espiar(agora_unix);
    por_fonte_.clear();
    return f;
}

// ---------------------------------------------------------------------
// Rota do projetor visual (--projetor auto|mmproj|universal|desligado)
// ---------------------------------------------------------------------

bool parse_modo_projetor(const std::string& texto, ModoProjetor& out) {
    std::string t;
    for (char c : texto) t += (char)std::tolower((unsigned char)c);
    if (t == "auto") { out = ModoProjetor::Auto; return true; }
    if (t == "mmproj") { out = ModoProjetor::Mmproj; return true; }
    if (t == "universal") { out = ModoProjetor::Universal; return true; }
    if (t == "desligado") { out = ModoProjetor::Desligado; return true; }
    return false;
}

const char* nome_modo_projetor(ModoProjetor modo) {
    switch (modo) {
        case ModoProjetor::Auto: return "auto";
        case ModoProjetor::Mmproj: return "mmproj";
        case ModoProjetor::Universal: return "universal";
        case ModoProjetor::Desligado: return "desligado";
    }
    return "auto";
}

bool familia_injetavel(const std::string& arch) {
    const std::string fam = arch_family(arch);
    return fam == "qwen2" || fam == "llama" || fam == "qwen3" ||
           fam == "lfm2" || fam == "lfm3";
}

std::string encoder_id_siglip2(int embedding_length, int scale_factor) {
    int scale = scale_factor > 1 ? scale_factor : 1;
    return "siglip2-" + std::to_string(embedding_length) + "x" +
           std::to_string(scale * scale);
}

std::string modelo_id_familia(const std::string& arch, int hidden) {
    return arch_family(arch) + "-h" + std::to_string(hidden);
}

namespace {

int hidden_modelo(const ChatState& S) {
    if (const TensorInfo* te = S.gguf.tensor("token_embd.weight"))
        return (int)te->dims[0];
    return 0;
}

std::string nome_base(const std::string& path) {
    size_t barra = path.find_last_of("/\\");
    return barra == std::string::npos ? path : path.substr(barra + 1);
}

std::string sem_extensao(std::string nome) {
    size_t ponto = nome.find_last_of('.');
    if (ponto != std::string::npos && ponto > 0) nome.resize(ponto);
    return nome;
}

std::string minusculo(std::string s) {
    for (char& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

// modelo_id do .lproj casa com este modelo? familia-h<hidden> ou o
// nome (general.name / arquivo sem extensao), exato: mesma dimensao
// em outra familia nao e o mesmo espaco semantico.
bool modelo_id_casa(const ChatState& S, int hidden,
                    const std::string& modelo_id) {
    if (modelo_id == modelo_id_familia(S.identity.arch, hidden))
        return true;
    if (!S.identity.name.empty() && modelo_id == S.identity.name)
        return true;
    std::string arq = sem_extensao(nome_base(S.model_path));
    return !arq.empty() && modelo_id == arq;
}

// mmproj como rota NATIVA: valido, encoder implementado (lfm2/
// SigLIP2) e par compativel (familia + hidden).
bool validar_mmproj_nativo(const ChatState& S, int hidden,
                           const std::string& path, MmprojInfo& info,
                           std::string& motivo) {
    std::string erro;
    if (!load_mmproj(path, info, erro)) {
        motivo = "'" + nome_base(path) + "': " + erro;
        return false;
    }
    if (!info.valid) {
        motivo = "'" + nome_base(path) + "' invalido";
        if (!info.problems.empty()) motivo += ": " + info.problems[0];
        return false;
    }
    if (info.projector_type != "lfm2") {
        motivo = "'" + nome_base(path) + "' e do tipo '" +
                 info.projector_type +
                 "': encoder nao implementado neste build (so "
                 "lfm2/SigLIP2) — rota nativa indisponivel";
        return false;
    }
    std::string comp = mmproj_compat(info, S.identity.arch, hidden);
    if (!comp.empty()) {
        motivo = "'" + nome_base(path) + "': " + comp;
        return false;
    }
    return true;
}

// mmproj como PORTADOR da torre p/ a rota universal: so o encoder
// importa (encode_cru); familia/hidden do projetor dele nao mandam.
bool validar_mmproj_portador(const std::string& path, MmprojInfo& info,
                             std::string& motivo) {
    std::string erro;
    if (!load_mmproj(path, info, erro)) {
        motivo = "'" + nome_base(path) + "': " + erro;
        return false;
    }
    if (!info.valid) {
        motivo = "'" + nome_base(path) + "' invalido";
        if (!info.problems.empty()) motivo += ": " + info.problems[0];
        return false;
    }
    if (info.projector_type != "lfm2") {
        motivo = "'" + nome_base(path) + "' e do tipo '" +
                 info.projector_type +
                 "': torre nao implementada neste build (so "
                 "lfm2/SigLIP2) — nao serve de portador";
        return false;
    }
    if (info.vision.embedding_length <= 0) {
        motivo = "'" + nome_base(path) +
                 "' sem clip.vision.embedding_length";
        return false;
    }
    return true;
}

// Uma fonte de encoder p/ a rota universal ja validada.
struct FonteEncoder {
    std::string encoder_path;  // luna-encoder ("" = portador)
    std::string mmproj_path;   // portador ("" = proprio)
    std::string encoder_id;
    int d_in = 0;
    int scale = 1;
    MmprojInfo preproc;  // patch/scale/mean/std/tiling
    bool fallback_sem_suporte = false;  // encoder pedido, portador usado
};

// .lproj carregado + o que falta conferir contra o encoder.
struct LprojCandidato {
    std::string path;
    bool explicito = false;
    std::shared_ptr<const ProjetorUniversal> projetor;
};

bool carregar_lproj(const ChatState& S, int hidden, const std::string& path,
                    bool explicito, LprojCandidato& out,
                    std::string& motivo) {
    auto p = std::make_shared<ProjetorUniversal>();
    std::string erro;
    if (!p->carregar(path, erro)) {
        motivo = "'" + nome_base(path) + "': " + erro;
        return false;
    }
    if (!p->utilizavel()) {
        motivo = "'" + nome_base(path) + "' nao utilizavel: estado=" +
                 ProjetorUniversal::nome_estado(p->cfg.estado) +
                 " (so treinado/destilado/transplantado entra como "
                 "visao; dimensao adaptavel nao e alinhamento)";
        return false;
    }
    if (p->cfg.d_out != hidden) {
        motivo = "'" + nome_base(path) + "' entrega d_out=" +
                 std::to_string(p->cfg.d_out) + ", modelo espera hidden=" +
                 std::to_string(hidden);
        return false;
    }
    // IDs: descoberto exige os dois; explicito sem ID entra rotulado
    // id-nao-amarrado (quem apontou o arquivo assume), mas ID
    // presente e errado recusa nos dois casos.
    if (!explicito &&
        (p->cfg.encoder_id.empty() || p->cfg.modelo_id.empty())) {
        motivo = "'" + nome_base(path) +
                 "' descoberto sem encoder_id/modelo_id: descoberta "
                 "automatica exige amarracao (aponte com --lproj se "
                 "for ele mesmo)";
        return false;
    }
    if (!p->cfg.modelo_id.empty() &&
        !modelo_id_casa(S, hidden, p->cfg.modelo_id)) {
        motivo = "'" + nome_base(path) + "' treinado p/ modelo '" +
                 p->cfg.modelo_id + "', atual e '" +
                 modelo_id_familia(S.identity.arch, hidden) + "' (" +
                 S.identity.name + ")";
        return false;
    }
    out.path = path;
    out.explicito = explicito;
    out.projetor = p;
    return true;
}

// Combo encoder+.lproj fecha? Confere d_in, merge e encoder_id.
bool combo_fecha(const FonteEncoder& fonte, const LprojCandidato& cand,
                 bool& id_nao_amarrado, std::string& motivo) {
    const ProjetorConfig& c = cand.projetor->cfg;
    id_nao_amarrado = c.encoder_id.empty() || c.modelo_id.empty();
    if (c.d_in != fonte.d_in) {
        motivo = "'" + nome_base(cand.path) + "' espera d_in=" +
                 std::to_string(c.d_in) + ", encoder '" +
                 fonte.encoder_id + "' entrega " +
                 std::to_string(fonte.d_in);
        return false;
    }
    if (c.merge > 1 && c.merge != fonte.scale) {
        motivo = "'" + nome_base(cand.path) + "' declara merge=" +
                 std::to_string(c.merge) + ", encoder usa scale=" +
                 std::to_string(fonte.scale);
        return false;
    }
    if (!c.encoder_id.empty() && c.encoder_id != fonte.encoder_id) {
        motivo = "'" + nome_base(cand.path) + "' treinado p/ encoder '" +
                 c.encoder_id + "', atual e '" + fonte.encoder_id + "'";
        return false;
    }
    return true;
}

void juntar_motivo(std::vector<std::string>& motivos,
                   const std::string& motivo) {
    if (!motivo.empty() &&
        std::find(motivos.begin(), motivos.end(), motivo) == motivos.end())
        motivos.push_back(motivo);
}

std::string resumir_motivos(const std::vector<std::string>& motivos) {
    std::string out;
    for (size_t i = 0; i < motivos.size() && i < 3; ++i) {
        if (!out.empty()) out += "; ";
        out += motivos[i];
    }
    if (motivos.size() > 3)
        out += "; (+" + std::to_string(motivos.size() - 3) + " motivos)";
    return out;
}

FonteEncoder fonte_do_portador(const std::string& path,
                               const MmprojInfo& info) {
    FonteEncoder f;
    f.mmproj_path = path;
    int scale = info.vision.scale_factor > 1 ? info.vision.scale_factor : 1;
    f.scale = scale;
    f.d_in = info.vision.embedding_length * scale * scale;
    f.encoder_id = encoder_id_siglip2(info.vision.embedding_length, scale);
    f.preproc = info;
    return f;
}

}  // namespace

namespace {

// Rota nativa. explicito_invalido=true quando o usuario apontou um
// --mmproj que nao valida: no auto isso recusa sem cair no universal
// (flag explicita errada nao e ignorada em silencio).
DecisaoProjetor avaliar_nativa(const ChatState& S, int hidden,
                               const ConfigProjetor& cfg,
                               bool& explicito_invalido) {
    DecisaoProjetor d;
    d.modo = cfg.modo;
    d.modelo_id = modelo_id_familia(S.identity.arch, hidden);
    explicito_invalido = false;
    std::vector<std::string> motivos;
    std::vector<std::pair<std::string, MmprojInfo>> validos;
    if (cfg.mmproj_explicito) {
        MmprojInfo info;
        std::string motivo;
        if (validar_mmproj_nativo(S, hidden, cfg.mmproj_path, info, motivo))
            validos.push_back({cfg.mmproj_path, info});
        else {
            explicito_invalido = true;
            juntar_motivo(motivos, motivo);
        }
    } else {
        for (const auto& path : cfg.candidatos_mmproj) {
            MmprojInfo info;
            std::string motivo;
            if (validar_mmproj_nativo(S, hidden, path, info, motivo))
                validos.push_back({path, info});
            else
                juntar_motivo(motivos, motivo);
        }
        if (cfg.candidatos_mmproj.empty())
            juntar_motivo(motivos,
                          "nenhum *mmproj*.gguf nas pastas de modelo "
                          "(aponte com --mmproj)");
    }
    if (validos.size() > 1) {
        std::string lista;
        for (auto& v : validos) lista += " " + nome_base(v.first);
        d.motivo = "mmproj ambiguo:" + lista +
                   " — mais de um compativel descoberto, nao chuto; "
                   "aponte com --mmproj";
        return d;
    }
    if (validos.empty()) {
        d.motivo = resumir_motivos(motivos);
        return d;
    }
    d.pronta = true;
    d.efetivo = "mmproj";
    d.mmproj_path = validos[0].first;
    d.mmproj_info = validos[0].second;
    d.tem_mmproj_info = true;
    int scale = d.mmproj_info.vision.scale_factor > 1
                    ? d.mmproj_info.vision.scale_factor
                    : 1;
    d.encoder_id = encoder_id_siglip2(
        d.mmproj_info.vision.embedding_length, scale);
    d.rota = "visao:siglip2+lfm2(mmproj)";
    return d;
}

// Fontes de encoder p/ a rota universal, ja validadas. Explicito
// manda: com --encoder-visao/--mmproj explicitos, descoberta nao
// entra. Encoder proprio sem suporte neste build nao vira fonte —
// marca fallback p/ o portador (rotulado), ou motivo se nao houver.
void fontes_encoder(const ConfigProjetor& cfg,
                    std::vector<FonteEncoder>& fontes,
                    std::vector<std::string>& motivos,
                    bool& quer_fallback_portador,
                    bool& explicito_invalido) {
    quer_fallback_portador = false;
    explicito_invalido = false;
    auto tenta_portador = [&](const std::string& path, bool explicito) {
        MmprojInfo info;
        std::string motivo;
        if (validar_mmproj_portador(path, info, motivo))
            fontes.push_back(fonte_do_portador(path, info));
        else {
            juntar_motivo(motivos, motivo);
            if (explicito) explicito_invalido = true;
        }
    };
    auto tenta_encoder = [&](const std::string& path, bool explicito) {
#if LUNA_TEM_ENCODER_VISUAL
        MmprojInfo info;
        std::string erro;
        if (!load_encoder_visual(path, info, erro) || !info.valid) {
            juntar_motivo(motivos, "'" + nome_base(path) + "': " +
                                       (erro.empty()
                                            ? std::string("encoder invalido")
                                            : erro));
            if (explicito) explicito_invalido = true;
            return;
        }
        FonteEncoder f = fonte_do_portador("", info);
        f.mmproj_path.clear();
        f.encoder_path = path;
        fontes.push_back(f);
#else
        (void)path;
        // Sem o header da frente do encoder neste build: nao leio o
        // arquivo nem finjo que li. Portador assume, rotulado.
        quer_fallback_portador = true;
        if (!explicito)
            juntar_motivo(motivos,
                          "encoder proprio descoberto ignorado: "
                          "suporte a luna-encoder ausente neste build");
#endif
    };
    if (cfg.encoder_explicito) tenta_encoder(cfg.encoder_path, true);
    if (cfg.mmproj_explicito) tenta_portador(cfg.mmproj_path, true);
    if (!cfg.encoder_explicito && !cfg.mmproj_explicito) {
        for (const auto& p : cfg.candidatos_encoder) tenta_encoder(p, false);
        for (const auto& p : cfg.candidatos_mmproj) tenta_portador(p, false);
    }
    if (quer_fallback_portador)
        for (auto& f : fontes)
            if (!f.mmproj_path.empty()) f.fallback_sem_suporte = true;
}

DecisaoProjetor avaliar_universal(const ChatState& S, int hidden,
                                  const ConfigProjetor& cfg,
                                  bool& explicito_invalido) {
    DecisaoProjetor d;
    d.modo = cfg.modo;
    d.modelo_id = modelo_id_familia(S.identity.arch, hidden);
    explicito_invalido = false;
    std::vector<std::string> motivos;

    std::vector<LprojCandidato> lprojs;
    if (cfg.lproj_explicito) {
        LprojCandidato c;
        std::string motivo;
        if (carregar_lproj(S, hidden, cfg.lproj_path, true, c, motivo))
            lprojs.push_back(c);
        else {
            explicito_invalido = true;
            juntar_motivo(motivos, motivo);
        }
    } else {
        for (const auto& path : cfg.candidatos_lproj) {
            LprojCandidato c;
            std::string motivo;
            if (carregar_lproj(S, hidden, path, false, c, motivo))
                lprojs.push_back(c);
            else
                juntar_motivo(motivos, motivo);
        }
        if (cfg.candidatos_lproj.empty())
            juntar_motivo(motivos,
                          "nenhum .lproj nas pastas de modelo (aponte "
                          "com --lproj; sem projetor treinado nao ha "
                          "visao universal)");
    }

    std::vector<FonteEncoder> fontes;
    bool quer_fallback = false, fonte_explicita_invalida = false;
    fontes_encoder(cfg, fontes, motivos, quer_fallback,
                   fonte_explicita_invalida);
    if (fonte_explicita_invalida) explicito_invalido = true;
    if (fontes.empty() && !explicito_invalido) {
        if (quer_fallback)
            juntar_motivo(motivos,
                          "encoder proprio (--encoder-visao) sem "
                          "suporte neste build e nenhum mmproj "
                          "portador p/ encode_cru (aponte --mmproj "
                          "com a torre SigLIP2)");
        else if (!cfg.encoder_explicito && !cfg.mmproj_explicito &&
                 cfg.candidatos_mmproj.empty() &&
                 cfg.candidatos_encoder.empty())
            juntar_motivo(motivos,
                          "sem encoder: aponte --encoder-visao "
                          "<luna-encoder> ou --mmproj <portador da "
                          "torre SigLIP2>");
    }

    // Combos que fecham de verdade: exatamente um entra; mais de um
    // e ambiguo (nao chuto); zero devolve os motivos de cada par.
    struct Combo {
        FonteEncoder fonte;
        LprojCandidato lproj;
        bool id_nao_amarrado;
    };
    std::vector<Combo> combos;
    for (const auto& fonte : fontes)
        for (const auto& cand : lprojs) {
            bool nao_amarrado = false;
            std::string motivo;
            if (combo_fecha(fonte, cand, nao_amarrado, motivo))
                combos.push_back({fonte, cand, nao_amarrado});
            else
                juntar_motivo(motivos, motivo);
        }
    if (combos.size() > 1) {
        std::string lista;
        for (auto& c : combos)
            lista += " " + nome_base(c.lproj.path) + "+" +
                     (c.fonte.encoder_path.empty()
                          ? nome_base(c.fonte.mmproj_path)
                          : nome_base(c.fonte.encoder_path));
        d.motivo = "rota universal ambigua:" + lista +
                   " — mais de um par encoder+.lproj valido, nao "
                   "chuto; aponte com --lproj/--mmproj";
        return d;
    }
    if (combos.empty()) {
        d.motivo = resumir_motivos(motivos);
        return d;
    }
    const Combo& c = combos[0];
    d.pronta = true;
    d.efetivo = "universal";
    d.lproj_path = c.lproj.path;
    d.projetor = c.lproj.projetor;
    d.encoder_path = c.fonte.encoder_path;
    d.mmproj_path = c.fonte.mmproj_path;
    d.mmproj_info = c.fonte.preproc;
    d.tem_mmproj_info = true;
    d.encoder_id = c.fonte.encoder_id;
    d.id_nao_amarrado = c.id_nao_amarrado;
    d.rota = c.fonte.encoder_path.empty()
                 ? "visao:universal(lproj,mmproj-portador)"
                 : "visao:universal(lproj,luna-encoder)";
    if (c.fonte.fallback_sem_suporte)
        d.rota += " encoder-proprio-sem-suporte(fallback-portador)";
    if (d.id_nao_amarrado) d.rota += " id-nao-amarrado";
    return d;
}

}  // namespace

DecisaoProjetor avaliar_projetor(const ChatState& S,
                                 const ConfigProjetor& cfg) {
    DecisaoProjetor d;
    d.modo = cfg.modo;
    int hidden = hidden_modelo(S);
    d.modelo_id = modelo_id_familia(S.identity.arch, hidden);
    if (cfg.modo == ModoProjetor::Desligado) {
        d.efetivo = "desligado";
        d.rota = "sem-visao:projetor-desligado";
        d.motivo = "projetor visual desligado (--projetor desligado): "
                   "sinal de visao recusado";
        return d;
    }
    if (!S.backend) {
        d.rota = "sem-visao";
        d.motivo = "nenhum modelo carregado no serve";
        return d;
    }
    if (!familia_injetavel(S.identity.arch) ||
        !S.backend->supports_forward_embd()) {
        d.rota = "sem-visao";
        d.motivo = "o modelo carregado (" + S.identity.arch +
                   ") nao injeta embeddings de imagem: visao precisa "
                   "de familia com forward_embd (qwen2/llama/qwen3/"
                   "lfm2/lfm3) — troque o modelo do serve";
        return d;
    }
    if (hidden <= 0) {
        d.rota = "sem-visao";
        d.motivo = "modelo sem token_embd.weight: nao sei o hidden "
                   "p/ conferir o projetor";
        return d;
    }
    bool explicito_invalido = false;
    if (cfg.modo == ModoProjetor::Mmproj) {
        d = avaliar_nativa(S, hidden, cfg, explicito_invalido);
        if (!d.pronta) d.rota = "sem-visao";
        return d;
    }
    if (cfg.modo == ModoProjetor::Universal) {
        d = avaliar_universal(S, hidden, cfg, explicito_invalido);
        if (!d.pronta) d.rota = "sem-visao";
        return d;
    }
    // Auto: nativo compativel primeiro; universal treinado depois.
    DecisaoProjetor nativa = avaliar_nativa(S, hidden, cfg,
                                            explicito_invalido);
    if (nativa.pronta) return nativa;
    if (explicito_invalido && !cfg.lproj_explicito &&
        !cfg.encoder_explicito) {
        nativa.rota = "sem-visao";
        return nativa;  // --mmproj apontado e invalido: nao ignora
    }
    // Com --lproj/--encoder explicitos, o --mmproj explicito e
    // portador da torre (nao candidato nativo): nativo incompativel
    // nao bloqueia a rota universal que o usuario apontou.
    bool uni_explicito_invalido = false;
    DecisaoProjetor universal = avaliar_universal(
        S, hidden, cfg, uni_explicito_invalido);
    if (universal.pronta) return universal;
    d.rota = "sem-visao";
    d.motivo = "sem rota de visao p/ " + d.modelo_id +
               ": mmproj nativo: " + nativa.motivo +
               " | universal: " + universal.motivo;
    return d;
}

void descobrir_candidatos(const std::vector<std::string>& pastas,
                          ConfigProjetor& cfg) {
    namespace fs = std::filesystem;
    std::set<std::string> vistos;
    auto entra = [&](std::vector<std::string>& lista,
                     const std::string& path) {
        std::error_code ec;
        std::string chave = fs::weakly_canonical(path, ec).string();
        if (chave.empty()) chave = path;
        if (!vistos.insert(chave).second) return;
        if (path == cfg.mmproj_path || path == cfg.lproj_path ||
            path == cfg.encoder_path)
            return;
        lista.push_back(path);
    };
    for (const auto& pasta : pastas) {
        std::error_code ec;
        if (pasta.empty() || !fs::is_directory(pasta, ec)) continue;
        for (const auto& e : fs::directory_iterator(pasta, ec)) {
            if (ec) break;
            std::error_code tec;
            if (!e.is_regular_file(tec)) continue;
            std::string nome = minusculo(e.path().filename().string());
            std::string path = e.path().string();
            if (nome.size() > 6 &&
                nome.compare(nome.size() - 6, 6, ".lproj") == 0)
                entra(cfg.candidatos_lproj, path);
            else if (nome.size() > 5 &&
                     nome.compare(nome.size() - 5, 5, ".gguf") == 0 &&
                     nome.find("mmproj") != std::string::npos)
                entra(cfg.candidatos_mmproj, path);
        }
    }
    std::sort(cfg.candidatos_mmproj.begin(), cfg.candidatos_mmproj.end());
    std::sort(cfg.candidatos_lproj.begin(), cfg.candidatos_lproj.end());
}

namespace {

std::string chave_arquivo(const std::string& path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    uint64_t tamanho = fs::file_size(path, ec);
    if (ec) return path + "|ausente";
    auto mtime = fs::last_write_time(path, ec);
    long long ticks = ec ? 0
                         : (long long)mtime.time_since_epoch().count();
    return path + "|" + std::to_string(tamanho) + "|" +
           std::to_string(ticks);
}

std::string chave_cache(const ChatState& S, const ConfigProjetor& cfg) {
    std::string chave = nome_modo_projetor(cfg.modo);
    chave += ";modelo=" +
             (S.model_path.empty()
                  ? S.identity.arch + "/" + S.identity.name
                  : chave_arquivo(S.model_path));
    chave += ";hidden=" + std::to_string(hidden_modelo(S));
    auto campo = [&](const char* nome, const std::string& path,
                     bool explicito,
                     const std::vector<std::string>& candidatos) {
        chave += ";";
        chave += nome;
        chave += explicito ? "=!" : "=";
        if (!path.empty()) chave += chave_arquivo(path);
        std::vector<std::string> ordenados = candidatos;
        std::sort(ordenados.begin(), ordenados.end());
        for (const auto& c : ordenados) chave += "," + chave_arquivo(c);
    };
    campo("mmproj", cfg.mmproj_path, cfg.mmproj_explicito,
          cfg.candidatos_mmproj);
    campo("lproj", cfg.lproj_path, cfg.lproj_explicito,
          cfg.candidatos_lproj);
    campo("encoder", cfg.encoder_path, cfg.encoder_explicito,
          cfg.candidatos_encoder);
    return chave;
}

}  // namespace

DecisaoProjetor CacheAvaliacaoProjetor::avaliar(
    const ChatState& S, const ConfigProjetor& cfg) {
    std::string chave = chave_cache(S, cfg);
    for (size_t i = 0; i < entradas_.size(); ++i) {
        if (entradas_[i].chave == chave) {
            Entrada e = entradas_[i];
            entradas_.erase(entradas_.begin() + (long)i);
            entradas_.insert(entradas_.begin(), e);
            return e.decisao;
        }
    }
    DecisaoProjetor decisao = avaliar_projetor(S, cfg);
    entradas_.insert(entradas_.begin(), {chave, decisao});
    if (entradas_.size() > kMaxEntradas) entradas_.resize(kMaxEntradas);
    return decisao;
}

std::string motivo_sem_visao(const ChatState& S,
                             const std::string& mmproj_path) {
    ConfigProjetor cfg;
    cfg.modo = ModoProjetor::Mmproj;
    cfg.mmproj_path = mmproj_path;
    cfg.mmproj_explicito = !mmproj_path.empty();
    DecisaoProjetor d = avaliar_projetor(S, cfg);
    return d.pronta ? "" : d.motivo;
}

bool codificar_pixels(const ChatState& S, const DecisaoProjetor& decisao,
                      const ImagePixels& px, int teto_tokens,
                      SinalVisualPendente& out, std::string& erro) {
    if (!decisao.pronta) { erro = decisao.motivo; return false; }
    int hidden = hidden_modelo(S);
    if (hidden <= 0) { erro = "modelo sem token_embd.weight"; return false; }
    const MmprojInfo& info = decisao.mmproj_info;
    TileConfig tcfg = tile_config_for(info);
    int patch = info.vision.patch_size > 0 ? info.vision.patch_size : 16;
    int scale = info.vision.scale_factor > 1 ? info.vision.scale_factor : 1;
    TilePlan plan = plan_lfm2_tiling(px.w, px.h, patch, scale, tcfg);
    std::vector<ImageView> views;
    // Tiling que nao cabe na janela vira overview (<=256 tokens):
    // ver a imagem menor vale mais que descartar a imagem inteira;
    // rotulado na rota, nunca finge o tiling que nao entrou.
    bool sem_tiling = false;
    if (plan.tiled && teto_tokens > 0 && plan.total_tokens > teto_tokens) {
        std::vector<float> norm;
        int ow = 0, oh = 0;
        if (!preprocess_image(px, info, norm, ow, oh, erro)) return false;
        ImageView v;
        v.norm = std::move(norm);
        v.w = ow; v.h = oh;
        v.thumbnail = true;
        views.push_back(std::move(v));
        plan.tiled = false;
        sem_tiling = true;
    } else if (!preprocess_image_tiled(px, info, tcfg, views, erro)) {
        return false;
    }

    // Encoder: proprio (luna-encoder) ou torre do mmproj
    // nativo/portador. O mmproj e recarregado por mmap a cada
    // chamada (o encoder aponta p/ ele): nao segura RAM no turno.
    GgufFile gm;
    VisionEncoder enc;
    const std::string& arquivo_encoder = decisao.encoder_path.empty()
                                             ? decisao.mmproj_path
                                             : decisao.encoder_path;
    if (!gm.load(arquivo_encoder)) {
        erro = "nao consegui recarregar o " +
               std::string(decisao.encoder_path.empty()
                               ? "mmproj '"
                               : "luna-encoder '") +
               arquivo_encoder + "'";
        return false;
    }
#if LUNA_TEM_ENCODER_VISUAL
    // Encoder proprio: so a torre (load_torre); mmproj nativo/
    // portador: load completo (encode usa mm.*, encode_cru ignora).
    if (!decisao.encoder_path.empty()) {
        if (!enc.load_torre(gm, info, erro)) return false;
    } else if (!enc.load(gm, info, erro)) {
        return false;
    }
#else
    if (!enc.load(gm, info, erro)) return false;
#endif

    out.limpar();
    out.hidden = hidden;
    out.tiled = plan.tiled;
    out.rota = decisao.rota;
    if (sem_tiling) out.rota += " sem-tiling(pra-caber-na-janela)";
    for (const auto& v : views) {
        std::vector<float> toks;
        if (decisao.efetivo == "universal") {
            std::vector<float> cru;
            if (!enc.encode_cru(v.norm, v.w, v.h, cru, erro))
                return false;
            int d_in = decisao.projetor ? decisao.projetor->cfg.d_in : 0;
            int nt = d_in > 0 ? (int)(cru.size() / (size_t)d_in) : 0;
            if (nt <= 0 || !decisao.projetor) {
                erro = "encoder de visao nao gerou tokens";
                return false;
            }
            if (!decisao.projetor->forward(cru, nt, toks, erro))
                return false;
        } else {
            if (!enc.encode(v.norm, v.w, v.h, toks, erro)) return false;
        }
        int nt = (int)(toks.size() / (size_t)hidden);
        if (nt <= 0) { erro = "encoder de visao nao gerou tokens"; return false; }
        out.view_tokens.push_back(nt);
        out.view_row.push_back(v.row);
        out.view_col.push_back(v.col);
        out.view_thumb.push_back(v.thumbnail ? 1 : 0);
        out.emb.insert(out.emb.end(), toks.begin(), toks.end());
    }
    out.ativo = out.n_tokens() > 0;
    if (!out.ativo) erro = "encoder de visao nao gerou embeddings";
    return out.ativo;
}

DecisaoProjetor avaliar_projetor_cache(const ChatState& S,
                                       const ConfigProjetor& cfg) {
    // Cache global da avaliacao (decisao + .lproj): frame a frame
    // nao relê .lproj nem revalida mmproj; arquivo trocado muda a
    // chave (path+size+mtime) e reavalia.
    static CacheAvaliacaoProjetor cache;
    static std::mutex cache_mutex;
    std::lock_guard<std::mutex> lock(cache_mutex);
    return cache.avaliar(S, cfg);
}

bool codificar_frame(const ChatState& S, const ConfigProjetor& cfg,
                     const FrameSinal& frame, SinalVisualPendente& out,
                     std::string& erro) {
    DecisaoProjetor decisao = avaliar_projetor_cache(S, cfg);
    if (!decisao.pronta) { erro = decisao.motivo; return false; }
    ImagePixels px;
    std::string aviso;
    if (!decode_image_bytes(frame.bytes, px, erro, kMaxFrameLado,
                            (long long)kMaxFrameLado * kMaxFrameLado,
                            /*permitir_parcial=*/true, &aviso))
        return false;
    const int teto = teto_tokens_imagem(context_budget(S), S.max_tokens);
    if (!codificar_pixels(S, decisao, px, teto, out, erro)) return false;
    out.fonte = frame.fonte;
    if (!aviso.empty() || !frame.aviso.empty())
        out.rota += " jpeg-parcial(parte-cinza)";
    return true;
}

bool codificar_frame(const ChatState& S, const std::string& mmproj_path,
                     const FrameSinal& frame, SinalVisualPendente& out,
                     std::string& erro) {
    ConfigProjetor cfg;
    cfg.modo = ModoProjetor::Mmproj;
    cfg.mmproj_path = mmproj_path;
    cfg.mmproj_explicito = !mmproj_path.empty();
    return codificar_frame(S, cfg, frame, out, erro);
}

}  // namespace visao
}  // namespace luna
