#include "luna/visao_sinal.h"
#include "luna/mmproj.h"
#include <cctype>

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

std::string motivo_sem_visao(const ChatState& S,
                             const std::string& mmproj_path) {
    if (!S.backend) return "nenhum modelo carregado no serve";
    if (!S.backend->supports_forward_embd())
        return "o modelo carregado (" + S.identity.arch +
               ") nao enxerga: visao precisa de modelo VL LFM2/LFM3 "
               "(ex: LFM2.5-VL) — troque o modelo do serve";
    if (mmproj_path.empty())
        return "sem mmproj: suba o serve com --mmproj <projetor-do-modelo-vl.gguf>";
    return "";
}

bool codificar_frame(const ChatState& S, const std::string& mmproj_path,
                     const FrameSinal& frame, SinalVisualPendente& out,
                     std::string& erro) {
    std::string motivo = motivo_sem_visao(S, mmproj_path);
    if (!motivo.empty()) { erro = motivo; return false; }
    int hidden = 0;
    if (const TensorInfo* te = S.gguf.tensor("token_embd.weight"))
        hidden = (int)te->dims[0];
    MmprojInfo info;
    if (!load_mmproj(mmproj_path, info, erro)) return false;
    if (!info.valid) {
        erro = "mmproj invalido: " + mmproj_path;
        return false;
    }
    std::string comp = mmproj_compat(info, S.gguf.arch(), hidden);
    if (!comp.empty()) { erro = "par modelo+mmproj: " + comp; return false; }

    ImagePixels px;
    std::string aviso;
    if (!decode_image_bytes(frame.bytes, px, erro, kMaxFrameLado,
                            (long long)kMaxFrameLado * kMaxFrameLado,
                            /*permitir_parcial=*/true, &aviso))
        return false;
    TileConfig tcfg = tile_config_for(info);
    int patch = info.vision.patch_size > 0 ? info.vision.patch_size : 16;
    int scale = info.vision.scale_factor > 1 ? info.vision.scale_factor : 1;
    TilePlan plan = plan_lfm2_tiling(px.w, px.h, patch, scale, tcfg);
    std::vector<ImageView> views;
    // Tiling que nao cabe na janela (ex: 1770 tokens numa janela de
    // 1024) era codificado inteiro e depois
    // DESCARTADO no engine. Em vez disso codifica so o overview
    // (smart resize, <=256 tokens): ve a imagem em resolucao menor,
    // rotulado na rota — nunca finge o tiling que nao entrou.
    const int teto = teto_tokens_imagem(context_budget(S), S.max_tokens);
    bool sem_tiling = false;
    if (plan.tiled && plan.total_tokens > teto) {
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

    GgufFile gm;
    if (!gm.load(mmproj_path)) {
        erro = "nao consegui recarregar o mmproj '" + mmproj_path + "'";
        return false;
    }
    VisionEncoder enc;
    if (!enc.load(gm, info, erro)) return false;

    out.limpar();
    out.hidden = hidden;
    out.tiled = plan.tiled;
    out.fonte = frame.fonte;
    out.rota = "visao:siglip2+lfm2(mmproj)";
    if (sem_tiling) out.rota += " sem-tiling(pra-caber-na-janela)";
    if (!aviso.empty()) out.rota += " jpeg-parcial(parte-cinza)";
    else if (!frame.aviso.empty()) out.rota += " jpeg-parcial(parte-cinza)";
    for (const auto& v : views) {
        std::vector<float> toks;
        if (!enc.encode(v.norm, v.w, v.h, toks, erro)) return false;
        int nt = hidden > 0 ? (int)(toks.size() / (size_t)hidden) : 0;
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

}  // namespace visao
}  // namespace luna
