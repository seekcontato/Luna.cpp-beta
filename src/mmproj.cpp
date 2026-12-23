#include "luna/mmproj.h"
#include "luna/backend.h"
#include "luna/quant.h"
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <fstream>

namespace luna {

namespace {

// Metadados de array de floats (ex: clip.vision.image_mean = [0.5, 0.5, 0.5]).
bool get_float_array(const GgufFile& g, const std::string& k, std::vector<float>& out) {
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

struct ProjectorDef {
    const char* type;        // clip.projector_type
    const char* family;      // família de LLM esperada ("" = depende do LLM)
    const char* encoder;     // rótulo do encoder de visão
    const char* note;        // observação em pt-BR (nullptr quando não há)
};

const ProjectorDef* projector_defs(size_t& n_out) {
    // Fonte: llama.cpp tools/mtmd/clip.cpp / clip-impl.h (PROJECTOR_TYPE_*)
    // e convert_hf_to_gguf.py (VisionProjectorType), consultados em
    // 2026-12-05. O `encoder` é o que o tipo IMPLICA no llama.cpp — o
    // arquivo real é que confirma (metadados + tensores), e é isso que
    // o validador checa; nada aqui é inventado a partir do nome do arquivo.
    static const ProjectorDef kDefs[] = {
        // LFM2-VL / LFM2.5-VL: SigLIP2 NaFlex 400M — 27 camadas, hidden
        // 1152, patch 16, imagem 256 (encoder) com tiling 512,
        // pixel-unshuffle x2, MLP GELU de 2 camadas. Fontes: config do
        // LiquidAI/LFM2.5-VL-3B (encoder SigLIP2, 27 camadas, width
        // 1152, patch 16) e o mmproj real do Sergio (mmproj-LFM2.5-VL-
        // 1.6b-Q8_0.gguf: block_count 27, embedding_length 1152).
        // NÃO é hidden 768 / 12 camadas: esse é o SigLIP2-B/16, outro
        // encoder. O valor que vale é o do metadata do arquivo real
        // (a linha "torre de visao" do relatório); este rótulo só
        // diz qual encoder o tipo `lfm2` implica.
        {"lfm2", "lfm2", "SigLIP2 NaFlex (27 camadas, hidden 1152, patch 16)",
         "LFM2-VL/LFM2.5-VL: resolucao variavel com tiling 512 e pixel-unshuffle x2."},
        // Qwen2-VL / Qwen2.5-VL: ViT próprio, patch 14, merge 2x2.
        {"qwen2vl_merger", "qwen2", "ViT Qwen2-VL (patch 14, merge 2x2)",
         "Qwen2-VL/Qwen2.5-VL: o LLM e qwen2; o projetor tem resampler/merger."},
        {"qwen2vl", "qwen2", "ViT Qwen2-VL (patch 14, merge 2x2)", nullptr},
        // Qwen3-VL: ViT próprio, patch 14.
        {"qwen3vl_merger", "qwen3", "ViT Qwen3-VL (patch 14, merge 2x2)",
         "Qwen3-VL: o LLM e qwen3."},
        {"qwen3vl", "qwen3", "ViT Qwen3-VL (patch 14, merge 2x2)", nullptr},
        // Gemma 3 / 3n: SigLIP 400M, hidden 1152, patch 14.
        {"gemma3", "gemma3", "SigLIP 400M (hidden 1152, patch 14)",
         "Gemma 3: o luna nao tem backend Gemma — o par nao roda aqui."},
        {"gemma3n", "gemma3n", "SigLIP (Gemma 3n, Per-Layer Embeddings)",
         "Gemma 3n: o luna nao tem backend Gemma 3n — o par nao roda aqui."},
        // LLaVA 1.5/1.6: CLIP ViT-L/14, projetor MLP 2 camadas. O LLM
        // varia (llama, mistral...): a família só se confirma com o LLM.
        {"llava", "", "CLIP ViT-L/14 (hidden 1024, patch 14)", "LLaVA: o LLM varia — confira o par com --modelo."},
        {"llava15", "", "CLIP ViT-L/14 (hidden 1024, patch 14)", "LLaVA 1.5: o LLM varia — confira o par com --modelo."},
        {"llava16", "", "CLIP ViT-L/14 (hidden 1024, patch 14)", "LLaVA 1.6: o LLM varia — confira o par com --modelo."},
        // MiniCPM-V / InternVL: encoders próprios (SigLIP / InternViT).
        {"minicpmv", "", "SigLIP (MiniCPM-V)", "MiniCPM-V: o LLM varia — confira o par com --modelo."},
        {"internvl", "", "InternViT (InternVL)", "InternVL: o LLM varia — confira o par com --modelo."},
        {"pixtral", "", "Pixtral ViT", "Pixtral: o LLM varia — confira o par com --modelo."},
    };
    n_out = sizeof(kDefs) / sizeof(kDefs[0]);
    return kDefs;
}

const ProjectorDef* find_projector(const std::string& type) {
    std::string t = lower_arch(type);
    if (t.empty()) return nullptr;
    size_t n = 0;
    const ProjectorDef* defs = projector_defs(n);
    for (size_t i = 0; i < n; ++i)
        if (t == defs[i].type) return &defs[i];
    return nullptr;
}

// get_int() do parser devolve o padrão para metadados booleanos
// (um bool não é um número): clip.has_vision_encoder etc. têm que
// ser lidos direto do variant.
bool get_bool_meta(const GgufFile& g, const std::string& k, bool def) {
    auto it = g.metadata().find(k);
    if (it == g.metadata().end()) return def;
    if (auto* b = std::get_if<bool>(&it->second)) return *b;
    return def;
}

}  // namespace

int MmprojInfo::image_tokens(int w, int h) const {
    if (vision.patch_size <= 0 || w <= 0 || h <= 0) return -1;
    int pw = w / vision.patch_size;
    int ph = h / vision.patch_size;
    if (pw <= 0 || ph <= 0) return -1;
    int patches = pw * ph;
    int s = vision.scale_factor > 1 ? vision.scale_factor : 1;
    if (vision.spatial_merge_size > 1) s *= vision.spatial_merge_size;
    return patches / (s * s);
}

int MmprojInfo::tile_tokens() const {
    if (vision.patch_size <= 0 || vision.tile_size <= 0) return -1;
    int s = vision.scale_factor > 1 ? vision.scale_factor : 1;
    if (vision.spatial_merge_size > 1) s *= vision.spatial_merge_size;
    int pw = vision.tile_size / vision.patch_size;
    if (pw <= 0) return -1;
    int per_side = (pw + s - 1) / s;  // ceil: igual ao pixel-unshuffle
    return per_side * per_side;
}

int MmprojInfo::image_tokens_default() const {
    int sz = vision.image_size > 0 ? vision.image_size : 256;
    return image_tokens(sz, sz);
}

uint64_t MmprojInfo::ram_mb_estimate() const {
    uint64_t mb = file_bytes / (1024 * 1024);
    int toks = image_tokens_default();
    if (toks > 0 && vision.embedding_length > 0 && vision.block_count > 0) {
        // Ativações da torre: ~toks * emb * 4 bytes por camada (ordem de grandeza).
        mb += (uint64_t)((int64_t)toks * vision.embedding_length * 4 * vision.block_count) / (1024 * 1024);
    }
    return mb;
}

bool is_mmproj_file(const GgufFile& g) {
    return lower_arch(g.arch()) == "clip";
}

bool load_mmproj(GgufFile& g, const std::string& path, MmprojInfo& out, std::string& err) {
    out = MmprojInfo{};
    out.path = path;
    out.file_bytes = g.file_size();
    out.n_tensors = (int)g.tensors().size();

    if (!is_mmproj_file(g)) {
        err = "o arquivo nao e um mmproj: general.architecture e '" + g.arch() +
              "', esperava 'clip'. Um mmproj tem arquitetura 'clip'; um modelo de linguagem tem outra (qwen2, lfm2, ...).";
        return false;
    }

    out.projector_type = g.get_str("clip.projector_type", "");
    out.has_vision_encoder = get_bool_meta(g, "clip.has_vision_encoder", false);
    out.has_text_encoder = get_bool_meta(g, "clip.has_text_encoder", false);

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
    // Tiling do LFM2.5-VL (1.5.1): o convert_hf_to_gguf.py recente
    // escreve os parâmetros do processor_config.json nestas chaves
    // (llama.cpp #30840); mmproj antigo não tem — usa os padrões.
    v.min_tiles = (int)g.get_int("clip.vision.preproc_min_tiles", 2);
    v.max_tiles = (int)g.get_int("clip.vision.preproc_max_tiles", 10);
    v.tile_size = (int)g.get_int("clip.vision.preproc_tile_size", 512);
    v.max_pixels_tolerance = g.get_float("clip.vision.preproc_max_pixels_tolerance", 2.0f);
    {
        int tf = (v.patch_size > 0 ? v.patch_size : 16) * (v.scale_factor > 1 ? v.scale_factor : 1);
        int64_t min_px = g.get_int("clip.vision.image_min_pixels", 0);
        int64_t max_px = g.get_int("clip.vision.image_max_pixels", 0);
        v.min_image_tokens = min_px > 0 ? (int)(min_px / ((int64_t)tf * tf)) : 64;
        v.max_image_tokens = max_px > 0 ? (int)(max_px / ((int64_t)tf * tf)) : 256;
        if (v.min_image_tokens <= 0) v.min_image_tokens = 64;
        if (v.max_image_tokens <= 0) v.max_image_tokens = 256;
    }
    if (v.min_tiles < 1 || v.max_tiles < v.min_tiles || v.tile_size < 16 || v.max_pixels_tolerance <= 0.f)
        out.warnings.push_back("parametros de tiling (preproc_*) fora do esperado no metadata — o luna usa valores sanos (min 2, max 10, tile 512, tolerancia 2.0) no lugar.");
    if (v.min_image_tokens > v.max_image_tokens)
        out.warnings.push_back("image_min_pixels maior que image_max_pixels no metadata — o luna usa 64..256 tokens por vista.");
    v.use_gelu = get_bool_meta(g, "clip.use_gelu", false);
    v.use_silu = get_bool_meta(g, "clip.use_silu", false);
    v.eps = g.get_float("clip.vision.attention.layer_norm_epsilon", 0.f);
    get_float_array(g, "clip.vision.image_mean", v.image_mean);
    get_float_array(g, "clip.vision.image_std", v.image_std);

    const ProjectorDef* def = find_projector(out.projector_type);
    if (def) {
        out.encoder = def->encoder;
        out.llm_family = def->family;
        if (def->note) out.warnings.push_back(def->note);
    } else {
        out.encoder = "";
        out.llm_family = "";
        if (out.projector_type.empty())
            out.problems.push_back("sem 'clip.projector_type' no metadata: nao da pra saber qual encoder/projetor este arquivo usa.");
        else
            out.problems.push_back("tipo de projetor '" + out.projector_type + "' desconhecido neste build (tipos conhecidos: lfm2, qwen2vl_merger, qwen3vl_merger, gemma3, llava, minicpmv, internvl, pixtral).");
    }

    if (!out.has_vision_encoder)
        out.problems.push_back("'clip.has_vision_encoder' nao esta marcado: este arquivo nao declara um encoder de visao.");

    // Configuração mínima da torre de visão.
    if (v.block_count <= 0) out.problems.push_back("sem 'clip.vision.block_count' (numero de camadas do encoder).");
    if (v.embedding_length <= 0) out.problems.push_back("sem 'clip.vision.embedding_length' (hidden do encoder).");
    if (v.feed_forward_length <= 0) out.problems.push_back("sem 'clip.vision.feed_forward_length'.");
    if (v.head_count <= 0) out.problems.push_back("sem 'clip.vision.attention.head_count'.");
    if (v.patch_size <= 0) out.problems.push_back("sem 'clip.vision.patch_size' (tamanho do patch, ex: 14 ou 16).");
    if (v.projection_dim <= 0) out.problems.push_back("sem 'clip.vision.projection_dim' (dimensao de saida do projetor).");
    if (v.image_mean.size() != 3) out.warnings.push_back("'clip.vision.image_mean' ausente ou diferente de 3 valores — a normalizacao da imagem usaria o padrao do encoder.");
    if (v.image_std.size() != 3) out.warnings.push_back("'clip.vision.image_std' ausente ou diferente de 3 valores — a normalizacao da imagem usaria o padrao do encoder.");
    if (v.embedding_length > 0 && v.head_count > 0 && v.embedding_length % v.head_count != 0)
        out.problems.push_back("embedding_length (" + std::to_string(v.embedding_length) + ") nao e multiplo de head_count (" +
                              std::to_string(v.head_count) + ") — configuracao inconsistente.");

    // Inventário de tensores: a torre ViT (v.*) e o projetor (mm.*).
    auto has = [&](const std::string& name) { return g.tensor(name) != nullptr; };
    auto dim0 = [&](const std::string& name) -> int64_t {
        const TensorInfo* t = g.tensor(name);
        return t ? (int64_t)t->dims[0] : -1;
    };
    if (!has("v.patch_embd.weight"))
        out.problems.push_back("falta o tensor 'v.patch_embd.weight' (embedding de patches do encoder).");
    else {
        // ORDEM DAS DIMS NO GGUF (1.4.3 — era o bug que marcava o
        // mmproj real do LFM2.5-VL-1.6B como INVALIDO): as dims de um
        // tensor GGUF são o REVERSO da ordem do PyTorch. Um peso de
        // conv PyTorch [saida, canais, altura, largura] =
        // [embedding_length, 3, patch, patch] vira, no GGUF,
        // dims = [patch, patch, 3, embedding_length]. É assim que o
        // resto do luna já lê (ex: token_embd.weight tem
        // dims[0] = hidden, dims[1] = vocab) e é assim que o
        // convert_hf_to_gguf.py escreve o patch_embedding do
        // LFM2-VL (view(..., 16, 16, 3).permute(0, 3, 1, 2) e o
        // escritor GGUF inverte na hora de gravar). O validador
        // antigo lia na ordem PyTorch (dims[0] = hidden,
        // dims[1] = 3, dims[2] = patch) e, no arquivo real
        // [16, 16, 3, 1152], via 3 problemas falsos de uma vez:
        // dims[0]=16 != 1152, dims[2]=3 != 16 e dims[1]=16 != 3.
        // O formato correto, portanto, é:
        //   v.patch_embd.weight: dims GGUF [patch, patch, 3, embedding_length]
        //   ex: LFM2.5-VL-1.6B -> [16, 16, 3, 1152].
        const TensorInfo* t = g.tensor("v.patch_embd.weight");
        auto dims_txt = [&]() {
            std::string s = "[";
            for (uint32_t d = 0; d < t->n_dims; ++d) {
                if (d) s += ", ";
                s += std::to_string(t->dims[d]);
            }
            return s + "]";
        };
        if (t->n_dims != 4)
            out.problems.push_back("'v.patch_embd.weight' com " + std::to_string(t->n_dims) +
                                  " dims (esperava 4, no formato GGUF [patch, patch, 3, embedding_length]): " +
                                  dims_txt() + ".");
        else {
            if ((int64_t)t->dims[3] != v.embedding_length)
                out.problems.push_back("'v.patch_embd.weight' com dims " + dims_txt() +
                                      ": dims[3] (" + std::to_string(t->dims[3]) +
                                      ") diferente de embedding_length (" + std::to_string(v.embedding_length) +
                                      ") — no GGUF, o hidden do encoder e a ULTIMA dim.");
            if (v.patch_size > 0 && ((int64_t)t->dims[0] != v.patch_size || (int64_t)t->dims[1] != v.patch_size))
                out.problems.push_back("'v.patch_embd.weight' com dims " + dims_txt() +
                                      ": patch (" + std::to_string(t->dims[0]) + "x" + std::to_string(t->dims[1]) +
                                      ") diferente de clip.vision.patch_size (" + std::to_string(v.patch_size) +
                                      ") — no GGUF, o patch sao as DUAS PRIMEIRAS dims.");
            if ((int64_t)t->dims[2] != 3)
                out.problems.push_back("'v.patch_embd.weight' com dims " + dims_txt() +
                                      ": dims[2] (" + std::to_string(t->dims[2]) +
                                      ") diferente de 3 canais (RGB) — no GGUF, os canais sao a TERCEIRA dim.");
        }
    }
    if (!has("v.position_embd.weight"))
        out.problems.push_back("falta o tensor 'v.position_embd.weight' (posicao dos patches).");
    else if (v.image_size > 0 && v.patch_size > 0) {
        int64_t patches = (int64_t)(v.image_size / v.patch_size) * (v.image_size / v.patch_size);
        const TensorInfo* t = g.tensor("v.position_embd.weight");
        if ((int64_t)t->n_elements < patches)
            out.problems.push_back("'v.position_embd.weight' tem poucos elementos para image_size/patch_size (" +
                                  std::to_string(t->n_elements) + " < " + std::to_string(patches) + ").");
    }
    if (!has("v.post_ln.weight"))
        out.warnings.push_back("sem 'v.post_ln.weight' (norm final do encoder) — alguns encoders usam outro nome.");

    // Camadas do encoder: cada uma precisa de atencao (q/k/v/out),
    // normas e FFN (up/down, ou gate/up/down nos GLU).
    int camadas_faltando = 0;
    for (int i = 0; i < v.block_count; ++i) {
        std::string p = "v.blk." + std::to_string(i) + ".";
        bool ok = has(p + "attn_q.weight") && has(p + "attn_k.weight") &&
                  has(p + "attn_v.weight") && has(p + "attn_out.weight") &&
                  has(p + "ln1.weight") && has(p + "ln2.weight") &&
                  has(p + "ffn_up.weight") && has(p + "ffn_down.weight");
        if (!ok) ++camadas_faltando;
    }
    if (v.block_count > 0 && camadas_faltando > 0)
        out.problems.push_back(std::to_string(camadas_faltando) + " de " + std::to_string(v.block_count) +
                               " camada(s) do encoder incompleta(s) (falta attn_q/k/v/out, ln1/ln2 ou ffn_up/down em v.blk.N.*).");

    // Projetor (mm.*): precisa existir ao menos um tensor mm.*, e a
    // saída do último linear tem que ser a projection_dim. Os nomes
    // variam por tipo: LLaVA usa mm.0/mm.1; LFM2 usa
    // mm.input_norm + mm.1/mm.2; Gemma3 usa mm.0/mm.1.
    bool tem_mm = false;
    bool tem_mm_linear = false;  // ao menos um mm.N.weight (a MLP)
    int64_t saida_mm = -1;
    int melhor_mm = -1;
    for (auto& t : g.tensors()) {
        if (t.name.rfind("mm.", 0) == 0) {
            tem_mm = true;
            // mm.N.weight: o de maior N é o último linear do projetor.
            // A saída é dims[1], não dims[0]: num tensor 2D GGUF,
            // dims[0] é a dimensão de ENTRADA e dims[1] a de SAÍDA
            // (ordem reversa do PyTorch — mesmo bug do patch_embd,
            // 1.4.3). Ex: mm.2.weight PyTorch [2048, 4608] vira GGUF
            // [4608, 2048]; a saída do projetor é dims[1] = 2048.
            // No LFM2.5-VL-1.6B o mm.2 é [2048, 2048], quadrado, por
            // isso o erro antigo não aparecia nesse tensor — mas em
            // projetores não-quadrados ele marcaria o arquivo como
            // inválido à toa (ou aceitaria um errado).
            if (t.name.size() > 6 && t.name.substr(0, 3) == "mm." &&
                std::isdigit((unsigned char)t.name[3]) &&
                t.name.rfind(".weight") == t.name.size() - 7 &&
                t.n_dims >= 2) {
                tem_mm_linear = true;
                int idx = t.name[3] - '0';
                if (idx > melhor_mm) { melhor_mm = idx; saida_mm = (int64_t)t.dims[1]; }
            }
        }
    }
    if (!tem_mm)
        out.problems.push_back("nenhum tensor 'mm.*' encontrado: falta o projetor (a MLP que mapeia a imagem para o espaco do LLM).");
    else if (!tem_mm_linear)
        out.problems.push_back("o projetor nao tem os lineares mm.1/mm.2 (o arquivo so tem tensores mm.* auxiliares, como mm.input_norm) — falta a MLP do projetor.");
    else if (saida_mm > 0 && v.projection_dim > 0 && saida_mm != v.projection_dim)
        out.problems.push_back("a saida do projetor (" + std::to_string(saida_mm) +
                               ") nao bate com clip.vision.projection_dim (" + std::to_string(v.projection_dim) + ").");

    // Norma de entrada do projetor (mm.input_norm): OPCIONAL (1.5.3).
    // O mmproj oficial do LFM2.5-VL-450M (201 tensores) não tem esse
    // tensor — os únicos mm.* dele são mm.1/mm.2 — e o encoder pula
    // a normalização nesse caso, como o llama.cpp. Só é problema
    // quando o tensor EXISTE com o tamanho errado (a norma cobre os
    // embedding_length*scale^2 canais depois do pixel-unshuffle).
    out.has_mm_input_norm = has("mm.input_norm.weight");
    if (out.has_mm_input_norm) {
        const TensorInfo* n = g.tensor("mm.input_norm.weight");
        int64_t esperado = (int64_t)v.embedding_length * v.scale_factor * v.scale_factor;
        if (n && n->n_elements != esperado)
            out.problems.push_back("'mm.input_norm.weight' com " + std::to_string(n->n_elements) +
                                   " elementos (esperava embedding_length*scale^2 = " +
                                   std::to_string(esperado) + ").");
    }

    // Quantização: todo tensor precisa ter dequantizador (o parser já
    // recusa tipos sem suporte, mas um mmproj com tensor sem dequant
    // não chegaria aqui — este guarda é para o caso de mudança futura).
    int sem_suporte = 0;
    for (auto& t : g.tensors()) if (!get_dequant(t.type)) ++sem_suporte;
    if (sem_suporte > 0)
        out.problems.push_back(std::to_string(sem_suporte) + " tensor(es) em formato de quantizacao sem suporte no luna.");

    out.valid = out.problems.empty();
    (void)dim0;
    return true;
}

bool load_mmproj(const std::string& path, MmprojInfo& out, std::string& err) {
    GgufFile g;
    if (!g.load(path)) {
        err = "nao consegui carregar '" + path + "' (arquivo corrompido ou nao e GGUF valido).";
        return false;
    }
    return load_mmproj(g, path, out, err);
}

std::string mmproj_compat(const MmprojInfo& m, const std::string& llm_arch, int llm_hidden) {
    if (!m.valid) return "mmproj invalido — corrija os problemas acima antes de conferir o par.";
    std::string fam = arch_family(llm_arch);
    std::string out;
    if (!m.llm_family.empty() && fam != m.llm_family) {
        out = "incompativel: este mmproj (tipo '" + m.projector_type + "') espera um LLM da familia '" +
              m.llm_family + "', mas o modelo e '" + llm_arch + "' (familia '" + fam + "').";
    }
    if (llm_hidden > 0 && m.vision.projection_dim > 0 && llm_hidden != m.vision.projection_dim) {
        if (!out.empty()) out += " ";
        out += "incompativel: a saida do projetor (" + std::to_string(m.vision.projection_dim) +
               ") nao bate com o hidden do LLM (" + std::to_string(llm_hidden) + ").";
    }
    if (out.empty() && !m.llm_family.empty() && arch_support(llm_arch) != ArchSupport::Supported)
        out = "o mmproj e do tipo certo para a familia '" + m.llm_family +
              "', mas o LLM '" + llm_arch + "' nao tem backend neste build — o par nao roda aqui.";
    return out;
}

std::string mmproj_report(const MmprojInfo& m) {
    std::string o;
    char buf[256];
    auto line = [&](const char* k, const std::string& v) {
        std::snprintf(buf, sizeof(buf), "  %-22s: %s\n", k, v.c_str());
        o += buf;
    };
    o += "mmproj: " + m.path + "\n";
    line("tipo do projetor", m.projector_type.empty() ? "(sem clip.projector_type)" : m.projector_type);
    line("encoder esperado", m.encoder.empty() ? "(desconhecido — veja os problemas)" : m.encoder);
    line("familia do LLM", m.llm_family.empty() ? "(nao da pra saber pelo tipo)" : m.llm_family);
    line("tem encoder de visao", m.has_vision_encoder ? "sim" : "nao");
    line("tem encoder de texto", m.has_text_encoder ? "sim" : "nao");
    std::snprintf(buf, sizeof(buf), "%d camadas, hidden %d, FF %d, %d heads",
                  m.vision.block_count, m.vision.embedding_length,
                  m.vision.feed_forward_length, m.vision.head_count);
    line("torre de visao", buf);
    std::snprintf(buf, sizeof(buf), "patch %d, imagem %s, projecao %d, unshuffle x%d%s",
                  m.vision.patch_size,
                  m.vision.image_size > 0 ? std::to_string(m.vision.image_size).c_str() : "variavel",
                  m.vision.projection_dim, m.vision.scale_factor,
                  m.vision.use_gelu ? ", GELU" : (m.vision.use_silu ? ", SiLU" : ""));
    line("imagem/projetor", buf);
    line("norma de entrada do projetor",
         m.has_mm_input_norm ? "presente (mm.input_norm.weight)"
                             : "ausente (opcional — o encoder pula a normalizacao, como o llama.cpp)");
    std::snprintf(buf, sizeof(buf), "%d tensores, %.1f MB (RAM estimada: ~%llu MB)",
                  m.n_tensors, m.file_bytes / (1024.0 * 1024.0),
                  (unsigned long long)m.ram_mb_estimate());
    line("tamanho", buf);
    int toks = m.image_tokens_default();
    line("tokens por imagem", toks > 0 ? std::to_string(toks) + " (1 vista, na image_size declarada)" : "(nao da pra calcular)");
    if (m.projector_type == "lfm2") {
        int tt = m.tile_tokens();
        std::snprintf(buf, sizeof(buf), "tile %d, %d..%d tiles, tolerancia %.1f; %d tokens/tile, %d..%d tokens/vista; max com tiling: %d tokens",
                      m.vision.tile_size, m.vision.min_tiles, m.vision.max_tiles,
                      m.vision.max_pixels_tolerance, tt > 0 ? tt : -1,
                      m.vision.min_image_tokens, m.vision.max_image_tokens,
                      tt > 0 ? (m.vision.max_tiles + 1) * tt : -1);
        line("tiling (LFM2.5-VL)", buf);
    }
    if (!m.warnings.empty()) {
        o += "avisos:\n";
        for (auto& w : m.warnings) o += "  - " + w + "\n";
    }
    if (!m.problems.empty()) {
        o += "problemas:\n";
        for (auto& p : m.problems) o += "  - " + p + "\n";
    }
    o += std::string("resultado: ") + (m.valid ? "OK (mmproj valido)" : "INVALIDO (veja os problemas acima)") + "\n";
    if (m.projector_type == "lfm2")
        o += "visao: funciona neste build para projetor 'lfm2' (encoder SigLIP2 + MLP, tiling 512 + thumbnail) — use 'luna describe'. Ver MELHORIAS.md §13.\n";
    else
        o += "visao: encoder de visao so implementado para projetor 'lfm2' neste build — outros tipos sao validados, mas nao rodam. Ver MELHORIAS.md §12.\n";
    return o;
}

bool read_image_size(const std::string& path, int& w, int& h, std::string& fmt, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "nao consegui abrir a imagem '" + path + "'."; return false; }
    unsigned char head[32] = {0};
    f.read((char*)head, 32);
    std::streamsize n = f.gcount();
    if (n < 8) { err = "imagem muito pequena ou vazia."; return false; }

    // PNG: assinatura + IHDR (largura/altura big-endian nos bytes 16..23).
    if (n >= 24 && head[0] == 0x89 && head[1] == 'P' && head[2] == 'N' && head[3] == 'G') {
        w = (head[16] << 24) | (head[17] << 16) | (head[18] << 8) | head[19];
        h = (head[20] << 24) | (head[21] << 16) | (head[22] << 8) | head[23];
        fmt = "PNG";
        if (w <= 0 || h <= 0) { err = "cabecalho PNG com dimensoes invalidas."; return false; }
        return true;
    }
    // JPEG: varre os marcadores até o SOF0/SOF2 (altura/largura big-endian).
    if (n >= 2 && head[0] == 0xFF && head[1] == 0xD8) {
        f.clear();
        f.seekg(2, std::ios::beg);
        for (int guard = 0; guard < 64; ++guard) {
            int b = f.get();
            if (b != 0xFF) { err = "JPEG corrompido (marcador esperado)."; return false; }
            int marker = f.get();
            if (marker < 0) break;
            if (marker == 0xD8 || marker == 0x01) continue;
            if (marker == 0xD9) break;
            unsigned char lenb[2];
            f.read((char*)lenb, 2);
            if (f.gcount() < 2) break;
            int len = (lenb[0] << 8) | lenb[1];
            if (len < 2) { err = "JPEG corrompido (tamanho de segmento invalido)."; return false; }
            if (marker == 0xC0 || marker == 0xC1 || marker == 0xC2) {
                unsigned char sof[5];
                f.read((char*)sof, 5);
                if (f.gcount() < 5) break;
                h = (sof[1] << 8) | sof[2];
                w = (sof[3] << 8) | sof[4];
                fmt = "JPEG";
                if (w <= 0 || h <= 0) { err = "cabecalho JPEG com dimensoes invalidas."; return false; }
                return true;
            }
            f.seekg(len - 2, std::ios::cur);
            if (!f) break;
        }
        err = "nao achei o quadro (SOF) do JPEG — arquivo corrompido ou formato incomum.";
        return false;
    }
    // BMP: "BM" + largura/altura little-endian nos bytes 18..25.
    if (n >= 26 && head[0] == 'B' && head[1] == 'M') {
        w = (int)(head[18] | (head[19] << 8) | (head[20] << 16) | (head[21] << 24));
        h = (int)(head[22] | (head[23] << 8) | (head[24] << 16) | (head[25] << 24));
        if (h < 0) h = -h;
        fmt = "BMP";
        if (w <= 0 || h <= 0) { err = "cabecalho BMP com dimensoes invalidas."; return false; }
        return true;
    }
    // PPM (P6): "P6" + largura altura (texto, comentários com #).
    if (n >= 3 && head[0] == 'P' && head[1] == '6') {
        f.clear();
        f.seekg(0, std::ios::beg);
        std::string tok;
        auto next_tok = [&]() -> bool {
            tok.clear();
            char c;
            while (f.get(c)) {
                if (c == '#') { std::string l; std::getline(f, l); continue; }
                if (std::isspace((unsigned char)c)) { if (!tok.empty()) return true; continue; }
                tok += c;
            }
            return !tok.empty();
        };
        if (!next_tok() || tok != "P6") { err = "PPM invalido."; return false; }
        if (!next_tok()) { err = "PPM sem largura."; return false; }
        w = std::atoi(tok.c_str());
        if (!next_tok()) { err = "PPM sem altura."; return false; }
        h = std::atoi(tok.c_str());
        fmt = "PPM";
        if (w <= 0 || h <= 0) { err = "cabecalho PPM com dimensoes invalidas."; return false; }
        return true;
    }
    err = "formato de imagem nao reconhecido pelo cabecalho (esperava PNG, JPEG, BMP ou PPM).";
    return false;
}

}
