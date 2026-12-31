#include "luna/encoder_visual.h"
#include "luna/backend.h"  // lower_arch
#include "luna/quant.h"    // get_dequant
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <set>
#include <utility>
#include <vector>
#include <unistd.h>

namespace luna {

namespace {

namespace fs = std::filesystem;

// ---- leitura de metadados (mesmas convencoes de src/mmproj.cpp) -------------

bool get_float_array(const GgufFile& g, const std::string& k,
                     std::vector<float>& out) {
    auto it = g.metadata().find(k);
    if (it == g.metadata().end()) return false;
    auto* arr = std::get_if<std::shared_ptr<GgufArray>>(&it->second);
    if (!arr || !*arr) return false;
    out.clear();
    for (auto& v : (*arr)->items) {
        if (auto* f = std::get_if<float>(&v)) out.push_back(*f);
        else if (auto* d = std::get_if<double>(&v)) out.push_back((float)*d);
        else return false;
    }
    return !out.empty();
}

bool get_bool_meta(const GgufFile& g, const std::string& k, bool def) {
    auto it = g.metadata().find(k);
    if (it == g.metadata().end()) return def;
    if (auto* b = std::get_if<bool>(&it->second)) return *b;
    return def;
}

// Config da torre a partir dos metadados clip.vision.* (identico ao
// load_mmproj: o luna-encoder guarda as mesmas chaves de proposito, para
// preprocess/tiling funcionarem sem traducao).
void le_config_visao(const GgufFile& g, MmprojInfo& out) {
    auto& v = out.vision;
    v.block_count = (int)g.get_int("clip.vision.block_count", 0);
    v.embedding_length = (int)g.get_int("clip.vision.embedding_length", 0);
    v.feed_forward_length = (int)g.get_int("clip.vision.feed_forward_length", 0);
    v.head_count = (int)g.get_int("clip.vision.attention.head_count", 0);
    v.patch_size = (int)g.get_int("clip.vision.patch_size", 0);
    v.image_size = (int)g.get_int("clip.vision.image_size", 0);
    v.projection_dim = (int)g.get_int("clip.vision.projection_dim", 0);
    v.scale_factor = (int)g.get_int("clip.vision.projector.scale_factor", 1);
    if (v.scale_factor <= 0) v.scale_factor = 1;
    v.feature_layer = (int)g.get_int("clip.vision.feature_layer", -1);
    v.spatial_merge_size = (int)g.get_int("clip.vision.spatial_merge_size", 0);
    v.min_tiles = (int)g.get_int("clip.vision.preproc_min_tiles", 2);
    v.max_tiles = (int)g.get_int("clip.vision.preproc_max_tiles", 10);
    v.tile_size = (int)g.get_int("clip.vision.preproc_tile_size", 512);
    v.max_pixels_tolerance =
        g.get_float("clip.vision.preproc_max_pixels_tolerance", 2.0f);
    {
        int tf = (v.patch_size > 0 ? v.patch_size : 16) *
                 (v.scale_factor > 1 ? v.scale_factor : 1);
        int64_t min_px = g.get_int("clip.vision.image_min_pixels", 0);
        int64_t max_px = g.get_int("clip.vision.image_max_pixels", 0);
        v.min_image_tokens = min_px > 0 ? (int)(min_px / ((int64_t)tf * tf)) : 64;
        v.max_image_tokens = max_px > 0 ? (int)(max_px / ((int64_t)tf * tf)) : 256;
        if (v.min_image_tokens <= 0) v.min_image_tokens = 64;
        if (v.max_image_tokens <= 0) v.max_image_tokens = 256;
    }
    // No mmproj estas chaves sao clip.use_gelu/clip.use_silu; no
    // luna-encoder elas moram na proveniencia (luna.encoder.*), porque
    // so clip.vision.* e copiado da origem. Aceita as duas.
    v.use_gelu = get_bool_meta(g, "luna.encoder.use_gelu",
                               get_bool_meta(g, "clip.use_gelu", false));
    v.use_silu = get_bool_meta(g, "luna.encoder.use_silu",
                               get_bool_meta(g, "clip.use_silu", false));
    v.eps = g.get_float("clip.vision.attention.layer_norm_epsilon", 0.f);
    get_float_array(g, "clip.vision.image_mean", v.image_mean);
    get_float_array(g, "clip.vision.image_std", v.image_std);
}

void valida_config(const MmprojVision& v, std::vector<std::string>& problems,
                   std::vector<std::string>& warnings) {
    if (v.block_count <= 0)
        problems.push_back("sem 'clip.vision.block_count' (numero de camadas do encoder).");
    if (v.embedding_length <= 0)
        problems.push_back("sem 'clip.vision.embedding_length' (hidden do encoder).");
    if (v.feed_forward_length <= 0)
        problems.push_back("sem 'clip.vision.feed_forward_length'.");
    if (v.head_count <= 0)
        problems.push_back("sem 'clip.vision.attention.head_count'.");
    if (v.patch_size <= 0)
        problems.push_back("sem 'clip.vision.patch_size' (tamanho do patch, ex: 16).");
    if (v.embedding_length > 0 && v.head_count > 0 &&
        v.embedding_length % v.head_count != 0)
        problems.push_back("embedding_length (" +
                           std::to_string(v.embedding_length) +
                           ") nao e multiplo de head_count (" +
                           std::to_string(v.head_count) + ").");
    if (v.image_mean.size() != 3)
        warnings.push_back("'clip.vision.image_mean' ausente ou diferente de 3 valores — a normalizacao usa o padrao 0.5.");
    if (v.image_std.size() != 3)
        warnings.push_back("'clip.vision.image_std' ausente ou diferente de 3 valores — a normalizacao usa o padrao 0.5.");
}

// ---- inventario de tensores da torre ---------------------------------------
// Lista fechada do que uma torre SigLIP2 (projetor lfm2) pode ter. Tensor
// fora dela e "estranho": num luna-encoder ele nao deveria existir (a
// extracao so copia v.* conhecidos), entao a presenca dele indica arquivo
// montado a mao/corrompido — recusa em vez de ignorar em silencio.

std::string dims_txt(const TensorInfo& t) {
    std::string s = "[";
    for (uint32_t d = 0; d < t.n_dims; ++d) {
        if (d) s += ", ";
        s += std::to_string(t.dims[d]);
    }
    return s + "]";
}

void espera_dims(const TensorInfo& t, const std::vector<uint64_t>& dims,
                 std::vector<std::string>& problems) {
    bool ok = t.n_dims == dims.size();
    for (size_t d = 0; ok && d < dims.size(); ++d) ok = t.dims[d] == dims[d];
    if (!ok) {
        std::string esp = "[";
        for (size_t d = 0; d < dims.size(); ++d) {
            if (d) esp += ", ";
            esp += std::to_string(dims[d]);
        }
        esp += "]";
        problems.push_back("tensor '" + t.name + "' com dims " + dims_txt(t) +
                           " (esperava " + esp + " na ordem GGUF).");
    }
}

// Valida o inventario v.* de `g` contra a config. Com permitir_mm=true
// (origem da extracao), tensores mm.* sao aceitos e ignorados; sem isso
// (arquivo luna-encoder), qualquer mm.* e problema. Tensor que nao e
// v.* nem mm.* e sempre estranho.
void valida_inventario(const GgufFile& g, const MmprojVision& v,
                       bool permitir_mm,
                       std::vector<std::string>& problems) {
    const uint64_t E = (uint64_t)std::max(v.embedding_length, 0);
    const uint64_t FF = (uint64_t)std::max(v.feed_forward_length, 0);
    const uint64_t P = (uint64_t)std::max(v.patch_size, 0);

    // Sufixos conhecidos de v.blk.N.* e as dims GGUF esperadas de cada um
    // (linear GGUF = [entrada, saida]).
    const std::vector<std::pair<std::string, std::vector<uint64_t>>> blk = {
        {"attn_q.weight", {E, E}},   {"attn_q.bias", {E}},
        {"attn_k.weight", {E, E}},   {"attn_k.bias", {E}},
        {"attn_v.weight", {E, E}},   {"attn_v.bias", {E}},
        {"attn_out.weight", {E, E}}, {"attn_out.bias", {E}},
        {"ln1.weight", {E}},         {"ln1.bias", {E}},
        {"ln2.weight", {E}},         {"ln2.bias", {E}},
        {"ffn_up.weight", {E, FF}},  {"ffn_up.bias", {FF}},
        {"ffn_down.weight", {FF, E}}, {"ffn_down.bias", {E}},
    };
    const char* blk_obrigatorios[] = {
        "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_out.weight",
        "ln1.weight", "ln2.weight", "ffn_up.weight", "ffn_down.weight",
    };

    std::set<std::string> vistos;
    for (const auto& t : g.tensors()) {
        if (!vistos.insert(t.name).second) {
            problems.push_back("tensor duplicado '" + t.name + "'.");
            continue;
        }
        if (!get_dequant(t.type))
            problems.push_back("tensor '" + t.name +
                               "' em formato de quantizacao sem suporte no luna.");
        if (t.name.rfind("mm.", 0) == 0) {
            if (!permitir_mm)
                problems.push_back("tensor de projetor '" + t.name +
                                   "' dentro de um luna-encoder: o encoder proprio nao guarda mm.* (o projetor e outro arquivo).");
            continue;
        }
        if (t.name.rfind("v.", 0) != 0) {
            problems.push_back("tensor estranho '" + t.name +
                               "': nao e da torre de visao (v.*)" +
                               (permitir_mm ? " nem do projetor (mm.*)." : "."));
            continue;
        }
        if (t.name == "v.patch_embd.weight") {
            espera_dims(t, {P, P, 3, E}, problems);
        } else if (t.name == "v.patch_embd.bias" ||
                   t.name == "v.post_ln.weight" ||
                   t.name == "v.post_ln.bias") {
            espera_dims(t, {E}, problems);
        } else if (t.name == "v.position_embd.weight") {
            if (t.n_dims != 2 || t.dims[0] != E || t.dims[1] == 0)
                problems.push_back("tensor 'v.position_embd.weight' com dims " +
                                   dims_txt(t) +
                                   " (esperava [embedding_length, n_posicoes] na ordem GGUF).");
        } else if (t.name.rfind("v.blk.", 0) == 0) {
            // v.blk.<i>.<sufixo>
            size_t ini = 6, fim = t.name.find('.', ini);
            bool ok = fim != std::string::npos && fim > ini;
            int camada = -1;
            if (ok) {
                std::string num = t.name.substr(ini, fim - ini);
                ok = num.find_first_not_of("0123456789") == std::string::npos;
                if (ok) camada = std::stoi(num);
            }
            std::string sufixo =
                ok ? t.name.substr(fim + 1) : std::string();
            const std::vector<uint64_t>* dims = nullptr;
            for (auto& [suf, d] : blk)
                if (suf == sufixo) dims = &d;
            if (!ok || !dims || camada < 0 || camada >= v.block_count)
                problems.push_back("tensor estranho '" + t.name +
                                   "': fora do inventario SigLIP2 esperado (v.blk.0.." +
                                   std::to_string(std::max(v.block_count - 1, 0)) +
                                   ".attn_q/k/v/out, ln1/ln2, ffn_up/down).");
            else
                espera_dims(t, *dims, problems);
        } else {
            problems.push_back("tensor estranho '" + t.name +
                               "': fora do inventario SigLIP2 esperado (v.patch_embd, v.position_embd, v.post_ln, v.blk.N.*).");
        }
    }

    // Obrigatorios: sem eles a torre nao roda (VisionEncoder::load_torre).
    if (!g.tensor("v.patch_embd.weight"))
        problems.push_back("falta o tensor 'v.patch_embd.weight' (embedding de patches).");
    if (!g.tensor("v.position_embd.weight"))
        problems.push_back("falta o tensor 'v.position_embd.weight' (posicao dos patches).");
    int camadas_faltando = 0;
    for (int i = 0; i < v.block_count; ++i) {
        std::string p = "v.blk." + std::to_string(i) + ".";
        for (const char* suf : blk_obrigatorios)
            if (!g.tensor(p + suf)) { ++camadas_faltando; break; }
    }
    if (v.block_count > 0 && camadas_faltando > 0)
        problems.push_back(std::to_string(camadas_faltando) + " de " +
                           std::to_string(v.block_count) +
                           " camada(s) do encoder incompleta(s) (falta attn_q/k/v/out, ln1/ln2 ou ffn_up/down em v.blk.N.*).");
}

std::string junta_problemas(const std::vector<std::string>& problems) {
    if (problems.empty()) return "";
    std::string s = problems.front();
    if (problems.size() > 1)
        s += " (e mais " + std::to_string(problems.size() - 1) +
             " problema(s))";
    return s;
}

// ---- escrita GGUF -----------------------------------------------------------

using Meta = std::pair<std::string, GgufValue>;

bool escreve_bytes(std::FILE* f, const void* p, size_t n) {
    return n == 0 || std::fwrite(p, 1, n, f) == n;
}
bool escreve_u32(std::FILE* f, uint32_t v) { return escreve_bytes(f, &v, 4); }
bool escreve_u64(std::FILE* f, uint64_t v) { return escreve_bytes(f, &v, 8); }
bool escreve_str(std::FILE* f, const std::string& s) {
    return escreve_u64(f, (uint64_t)s.size()) &&
           escreve_bytes(f, s.data(), s.size());
}

// Valor de metadado sem a tag de tipo (a tag vai antes, ou e a do array).
bool escreve_valor(std::FILE* f, const GgufValue& v) {
    return std::visit(
        [&](auto&& x) -> bool {
            using T = std::decay_t<decltype(x)>;
            if constexpr (std::is_same_v<T, GgufString>) {
                return escreve_str(f, x.value);
            } else if constexpr (std::is_same_v<T, std::shared_ptr<GgufArray>>) {
                if (!x) return false;
                if (!escreve_u32(f, (uint32_t)x->type) ||
                    !escreve_u64(f, (uint64_t)x->items.size()))
                    return false;
                for (auto& item : x->items)
                    if (!escreve_valor(f, item)) return false;
                return true;
            } else if constexpr (std::is_same_v<T, bool>) {
                uint8_t b = x ? 1 : 0;
                return escreve_bytes(f, &b, 1);
            } else {
                return escreve_bytes(f, &x, sizeof(x));
            }
        },
        v);
}

uint32_t tag_do_valor(const GgufValue& v) {
    return std::visit(
        [](auto&& x) -> uint32_t {
            using T = std::decay_t<decltype(x)>;
            if constexpr (std::is_same_v<T, uint8_t>) return (uint32_t)GgufType::U8;
            else if constexpr (std::is_same_v<T, int8_t>) return (uint32_t)GgufType::I8;
            else if constexpr (std::is_same_v<T, uint16_t>) return (uint32_t)GgufType::U16;
            else if constexpr (std::is_same_v<T, int16_t>) return (uint32_t)GgufType::I16;
            else if constexpr (std::is_same_v<T, uint32_t>) return (uint32_t)GgufType::U32;
            else if constexpr (std::is_same_v<T, int32_t>) return (uint32_t)GgufType::I32;
            else if constexpr (std::is_same_v<T, float>) return (uint32_t)GgufType::F32;
            else if constexpr (std::is_same_v<T, bool>) return (uint32_t)GgufType::Bool;
            else if constexpr (std::is_same_v<T, GgufString>) return (uint32_t)GgufType::String;
            else if constexpr (std::is_same_v<T, std::shared_ptr<GgufArray>>) return (uint32_t)GgufType::Array;
            else if constexpr (std::is_same_v<T, uint64_t>) return (uint32_t)GgufType::U64;
            else if constexpr (std::is_same_v<T, int64_t>) return (uint32_t)GgufType::I64;
            else return (uint32_t)GgufType::F64;
        },
        v);
}

bool escreve_padding(std::FILE* f, uint64_t atual, uint64_t alvo) {
    static const char zeros[32] = {0};
    while (atual < alvo) {
        size_t n = (size_t)std::min<uint64_t>(alvo - atual, sizeof(zeros));
        if (!escreve_bytes(f, zeros, n)) return false;
        atual += n;
    }
    return true;
}

uint64_t alinha32(uint64_t n) { return (n + 31) & ~uint64_t(31); }

// Escreve o GGUF luna-encoder em `tmp_path` (tensores crus da origem).
bool escreve_encoder(const std::string& tmp_path,
                     const std::vector<Meta>& metas,
                     const std::vector<const TensorInfo*>& tensores,
                     std::string& err) {
    std::FILE* f = std::fopen(tmp_path.c_str(), "wb");
    if (!f) {
        err = "nao consegui criar o arquivo temporario '" + tmp_path +
              "' (a pasta de destino existe e e gravavel?).";
        return false;
    }
    auto fecha_falha = [&](const std::string& msg) {
        std::fclose(f);
        std::error_code ec;
        fs::remove(tmp_path, ec);
        err = msg;
        return false;
    };

    // Offsets na secao de dados, alinhados em 32 (general.alignment).
    std::vector<uint64_t> offsets;
    uint64_t off = 0;
    for (auto* t : tensores) {
        off = alinha32(off);
        offsets.push_back(off);
        off += t->n_bytes;
    }

    bool ok = escreve_bytes(f, "GGUF", 4) && escreve_u32(f, 3) &&
              escreve_u64(f, (uint64_t)tensores.size()) &&
              escreve_u64(f, (uint64_t)metas.size());
    for (auto& [k, v] : metas) {
        if (!ok) break;
        ok = escreve_str(f, k) && escreve_u32(f, tag_do_valor(v)) &&
             escreve_valor(f, v);
    }
    for (size_t i = 0; ok && i < tensores.size(); ++i) {
        const TensorInfo& t = *tensores[i];
        ok = escreve_str(f, t.name) && escreve_u32(f, t.n_dims);
        for (uint32_t d = 0; ok && d < t.n_dims; ++d)
            ok = escreve_u64(f, t.dims[d]);
        ok = ok && escreve_u32(f, (uint32_t)t.type) &&
             escreve_u64(f, offsets[i]);
    }
    if (!ok) return fecha_falha("falha escrevendo o cabecalho de '" + tmp_path + "'.");

    long pos = std::ftell(f);
    if (pos < 0) return fecha_falha("falha ao medir '" + tmp_path + "'.");
    uint64_t corpo = alinha32((uint64_t)pos);
    if (!escreve_padding(f, (uint64_t)pos, corpo))
        return fecha_falha("falha escrevendo o alinhamento de '" + tmp_path + "'.");
    for (size_t i = 0; i < tensores.size(); ++i) {
        uint64_t alvo = corpo + offsets[i];
        long agora = std::ftell(f);
        if (agora < 0 || !escreve_padding(f, (uint64_t)agora, alvo) ||
            !escreve_bytes(f, tensores[i]->data, tensores[i]->n_bytes))
            return fecha_falha("falha escrevendo o tensor '" +
                               tensores[i]->name + "' em '" + tmp_path + "'.");
    }
    if (std::fflush(f) != 0 || ::fsync(::fileno(f)) != 0 ||
        std::fclose(f) != 0) {
        std::error_code ec;
        fs::remove(tmp_path, ec);
        err = "falha ao fechar '" + tmp_path + "' (disco cheio?).";
        return false;
    }
    return true;
}

bool mesmo_arquivo(const std::string& a, const std::string& b) {
    std::error_code ec;
    if (fs::exists(a, ec) && fs::exists(b, ec) && fs::equivalent(a, b, ec))
        return true;  // mesmo inode: symlink/hardlink/caminho igual
    ec.clear();
    auto ca = fs::weakly_canonical(fs::absolute(a, ec), ec);
    ec.clear();
    auto cb = fs::weakly_canonical(fs::absolute(b, ec), ec);
    return !ca.empty() && ca == cb;
}

}  // namespace

bool is_encoder_visual_file(const GgufFile& g) {
    return lower_arch(g.arch()) == "luna-encoder";
}

bool load_encoder_visual(GgufFile& g, const std::string& path,
                         MmprojInfo& out, std::string& err) {
    out = MmprojInfo{};
    out.path = path;
    out.file_bytes = g.file_size();
    out.n_tensors = (int)g.tensors().size();

    if (!is_encoder_visual_file(g)) {
        err = "o arquivo nao e um encoder visual da Luna: "
              "general.architecture e '" + g.arch() +
              "', esperava 'luna-encoder'. Um mmproj tem arquitetura "
              "'clip' (extraia a torre dele com extrair_encoder_visual); "
              "um modelo de linguagem tem outra (qwen2, lfm2, ...).";
        return false;
    }
    int64_t formato = g.get_int("luna.encoder.formato", -1);
    if (formato != kEncoderVisualFormato) {
        err = "luna-encoder com luna.encoder.formato=" +
              (formato < 0 ? std::string("(ausente)")
                           : std::to_string(formato)) +
              ": este build le o formato " +
              std::to_string(kEncoderVisualFormato) + ".";
        return false;
    }

    // Proveniencia: formato 1 so existe para a torre SigLIP2 do lfm2.
    out.projector_type = g.get_str("luna.encoder.origem_projector_type", "");
    if (lower_arch(out.projector_type) != "lfm2") {
        err = "luna-encoder de origem '" +
              (out.projector_type.empty() ? std::string("(sem proveniencia)")
                                          : out.projector_type) +
              "': o formato 1 so guarda a torre SigLIP2 do projetor "
              "'lfm2' (a unica que o VisionEncoder roda).";
        return false;
    }
    out.projector_type = "lfm2";
    std::string torre = g.get_str("luna.encoder.torre", "");
    if (!torre.empty() && lower_arch(torre) != "siglip2") {
        err = "luna-encoder com luna.encoder.torre='" + torre +
              "': o formato 1 e a torre 'siglip2'.";
        return false;
    }

    out.encoder = "SigLIP2 (torre extraida de mmproj lfm2, arquivo luna-encoder)";
    out.llm_family = "";  // encoder sozinho nao amarra modelo nenhum
    out.has_vision_encoder = true;
    out.has_text_encoder = false;
    out.has_mm_input_norm = false;  // sem projetor, sem norma de projetor

    le_config_visao(g, out);
    valida_config(out.vision, out.problems, out.warnings);
    valida_inventario(g, out.vision, /*permitir_mm=*/false, out.problems);

    int64_t feature_dim = g.get_int("luna.encoder.feature_dim", -1);
    int esperado = out.vision.embedding_length * out.vision.scale_factor *
                   out.vision.scale_factor;
    if (feature_dim >= 0 && esperado > 0 && feature_dim != esperado)
        out.problems.push_back(
            "luna.encoder.feature_dim=" + std::to_string(feature_dim) +
            " nao bate com embedding_length*scale^2=" +
            std::to_string(esperado) + ".");

    out.valid = out.problems.empty();
    if (!out.valid) {
        err = "luna-encoder invalido: " + junta_problemas(out.problems);
        return false;
    }
    err.clear();
    return true;
}

bool load_encoder_visual(const std::string& path, MmprojInfo& out,
                         std::string& err) {
    GgufFile g;
    if (!g.load(path)) {
        err = "nao consegui carregar '" + path +
              "' (arquivo corrompido ou nao e GGUF valido).";
        return false;
    }
    return load_encoder_visual(g, path, out, err);
}

bool extrair_encoder_visual(const std::string& mmproj_path,
                            const std::string& saida_path,
                            std::string& err) {
    if (mmproj_path.empty() || saida_path.empty()) {
        err = "extrair_encoder_visual: caminho de origem/destino vazio.";
        return false;
    }
    std::error_code ec;
    if (fs::is_directory(saida_path, ec)) {
        err = "o destino '" + saida_path + "' e uma pasta, nao um arquivo.";
        return false;
    }
    if (mesmo_arquivo(mmproj_path, saida_path)) {
        err = "recusando sobrescrever a origem: o destino '" + saida_path +
              "' e o mesmo arquivo que o mmproj '" + mmproj_path +
              "'. Aponte a saida para outro caminho.";
        return false;
    }

    GgufFile g;
    if (!g.load(mmproj_path)) {
        err = "nao consegui carregar '" + mmproj_path +
              "' (arquivo corrompido ou nao e GGUF valido).";
        return false;
    }
    MmprojInfo info;
    if (!load_mmproj(g, mmproj_path, info, err)) return false;
    if (info.projector_type != "lfm2") {
        err = "recusando extrair: este mmproj e do tipo '" +
              info.projector_type +
              "', e a extracao so cobre a torre SigLIP2 do tipo 'lfm2' "
              "(a unica que o VisionEncoder roda).";
        return false;
    }
    if (!info.valid) {
        err = "recusando extrair de mmproj invalido: " +
              junta_problemas(info.problems);
        return false;
    }
    // Inventario estrito tambem na origem: tensor estranho (nem v.* nem
    // mm.*) ou v.* desconhecido nao pode sumir em silencio na extracao.
    {
        std::vector<std::string> problems;
        valida_inventario(g, info.vision, /*permitir_mm=*/true, problems);
        if (!problems.empty()) {
            err = "recusando extrair: " + junta_problemas(problems);
            return false;
        }
    }

    std::vector<const TensorInfo*> torre;
    for (const auto& t : g.tensors())
        if (t.name.rfind("v.", 0) == 0) torre.push_back(&t);
    if (torre.empty()) {
        err = "o mmproj nao tem nenhum tensor v.* (torre de visao).";
        return false;
    }

    const auto& v = info.vision;
    int feature_dim = v.embedding_length * v.scale_factor * v.scale_factor;
    std::string encoder_id = "siglip2-" +
                             std::to_string(v.embedding_length) + "x" +
                             std::to_string(v.scale_factor * v.scale_factor);

    std::vector<Meta> metas;
    metas.emplace_back("general.architecture", GgufString{"luna-encoder"});
    metas.emplace_back("general.name", GgufString{"luna-encoder-" + encoder_id});
    metas.emplace_back("general.alignment", uint32_t{32});
    // clip.vision.* copiado como esta (ordem alfabetica: deterministico,
    // ja que o mapa de metadados da origem nao tem ordem).
    {
        std::vector<std::string> chaves;
        for (auto& [k, valor] : g.metadata())
            if (k.rfind("clip.vision.", 0) == 0) chaves.push_back(k);
        std::sort(chaves.begin(), chaves.end());
        for (auto& k : chaves) metas.emplace_back(k, g.metadata().at(k));
    }
    metas.emplace_back("luna.encoder.formato",
                       uint32_t{(uint32_t)kEncoderVisualFormato});
    metas.emplace_back("luna.encoder.torre", GgufString{"siglip2"});
    metas.emplace_back("luna.encoder.id", GgufString{encoder_id});
    metas.emplace_back("luna.encoder.feature_dim",
                       uint32_t{(uint32_t)feature_dim});
    metas.emplace_back("luna.encoder.origem_arquitetura",
                       GgufString{g.arch()});
    metas.emplace_back("luna.encoder.origem_projector_type",
                       GgufString{info.projector_type});
    metas.emplace_back(
        "luna.encoder.origem_arquivo",
        GgufString{fs::path(mmproj_path).filename().string()});
    metas.emplace_back("luna.encoder.origem_n_tensores",
                       uint32_t{(uint32_t)g.tensors().size()});
    metas.emplace_back("luna.encoder.use_gelu", v.use_gelu);
    metas.emplace_back("luna.encoder.use_silu", v.use_silu);

    // Temporario na MESMA pasta do destino (rename atomico no mesmo
    // sistema de arquivos), nome unico por processo.
    std::string tmp_path = saida_path + ".tmp-luna-encoder-" +
                           std::to_string((long long)::getpid());
    for (int i = 0; fs::exists(tmp_path, ec); ++i)
        tmp_path = saida_path + ".tmp-luna-encoder-" +
                   std::to_string((long long)::getpid()) + "-" +
                   std::to_string(i);

    if (!escreve_encoder(tmp_path, metas, torre, err)) return false;

    // Conferencia antes do rename: reabre o temporario, valida como
    // luna-encoder e compara cada tensor (nome/dims/tipo/bytes) com a
    // origem. Se algo nao bater, o destino nao e tocado.
    {
        GgufFile novo;
        MmprojInfo info_novo;
        std::string err_conf;
        bool ok = novo.load(tmp_path) &&
                  load_encoder_visual(novo, tmp_path, info_novo, err_conf);
        if (ok && novo.tensors().size() != torre.size()) {
            ok = false;
            err_conf = "quantidade de tensores nao bate com a torre da origem";
        }
        for (size_t i = 0; ok && i < torre.size(); ++i) {
            const TensorInfo& a = *torre[i];
            const TensorInfo* b = novo.tensor(a.name);
            if (!b || b->n_dims != a.n_dims || b->type != a.type ||
                b->n_bytes != a.n_bytes ||
                std::memcmp(b->dims, a.dims, sizeof(a.dims)) != 0 ||
                std::memcmp(b->data, a.data, a.n_bytes) != 0) {
                ok = false;
                err_conf = "tensor '" + a.name +
                           "' nao confere byte a byte com a origem";
            }
        }
        if (!ok) {
            fs::remove(tmp_path, ec);
            err = "conferencia do encoder extraido falhou (" + err_conf +
                  "); destino nao foi tocado.";
            return false;
        }
    }

    fs::rename(tmp_path, saida_path, ec);
    if (ec) {
        std::error_code ec2;
        fs::remove(tmp_path, ec2);
        err = "nao consegui mover o encoder extraido para '" + saida_path +
              "': " + ec.message();
        return false;
    }
    err.clear();
    return true;
}

}  // namespace luna
