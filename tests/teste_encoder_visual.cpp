// teste_encoder_visual.cpp — arquivo proprio luna-encoder (formato 1):
// extracao da torre SigLIP2 de um mmproj lfm2 (so v.* crus, sem mm.*),
// validacao de arch/formato/inventario, load_torre sem projetor e
// encode() recusando sem projetor. Fixture sintetica, sem modelo real:
// torre 2 camadas, hidden 64, patch 4, imagem 16, scale 2, proj 64.
#include "luna/encoder_visual.h"
#include "luna/vision.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
using namespace luna;

static int g_checks = 0, g_falhas = 0;
#define CHECA(cond)                                                        \
    do {                                                                   \
        ++g_checks;                                                        \
        if (!(cond)) {                                                     \
            ++g_falhas;                                                    \
            std::printf("FALHOU linha %d: %s\n", __LINE__, #cond);         \
        }                                                                  \
    } while (0)

static bool todos_finitos(const std::vector<float>& v) {
    for (float x : v)
        if (!std::isfinite(x)) return false;
    return !v.empty();
}

struct Fixture {
    std::string arch = "clip";       // ou "luna-encoder"
    std::string projetor = "lfm2";   // clip.projector_type / origem
    int formato = 1;                 // luna.encoder.formato
    bool com_projetor = true;        // inclui mm.*
    bool omitir_camada = false;      // so a camada 0 (block_count=2)
    std::string tensor_extra;        // tensor estranho opcional
};

// GGUF minimo com a mesma config do mmproj sintetico de
// tests/teste_unidade.cpp (dims na ordem GGUF), pesos F32 com padrao
// deterministico por tensor/elemento (byte a byte conferivel, e o sinal
// atravessa o encoder). Nao e um mmproj/encoder real.
static void escreve_fixture(const std::string& caminho, const Fixture& fx) {
    const int emb = 64, patch = 4, img = 16, proj = 64, ff = 128, heads = 2;
    struct MT { std::string nome; std::vector<uint64_t> dims; };
    std::vector<MT> tens;
    tens.push_back({"v.patch_embd.weight", {4, 4, 3, 64}});
    tens.push_back({"v.patch_embd.bias", {(uint64_t)emb}});
    tens.push_back({"v.position_embd.weight",
                    {(uint64_t)emb, (uint64_t)((img / patch) * (img / patch))}});
    int camadas = fx.omitir_camada ? 1 : 2;
    for (int i = 0; i < camadas; ++i) {
        std::string p = "v.blk." + std::to_string(i) + ".";
        tens.push_back({p + "attn_q.weight", {64, 64}});
        tens.push_back({p + "attn_q.bias", {64}});
        tens.push_back({p + "attn_k.weight", {64, 64}});
        tens.push_back({p + "attn_k.bias", {64}});
        tens.push_back({p + "attn_v.weight", {64, 64}});
        tens.push_back({p + "attn_v.bias", {64}});
        tens.push_back({p + "attn_out.weight", {64, 64}});
        tens.push_back({p + "attn_out.bias", {64}});
        tens.push_back({p + "ln1.weight", {64}});
        tens.push_back({p + "ln1.bias", {64}});
        tens.push_back({p + "ln2.weight", {64}});
        tens.push_back({p + "ln2.bias", {64}});
        tens.push_back({p + "ffn_up.weight", {64, 128}});
        tens.push_back({p + "ffn_up.bias", {128}});
        tens.push_back({p + "ffn_down.weight", {128, 64}});
        tens.push_back({p + "ffn_down.bias", {64}});
    }
    tens.push_back({"v.post_ln.weight", {(uint64_t)emb}});
    tens.push_back({"v.post_ln.bias", {(uint64_t)emb}});
    if (fx.com_projetor) {
        tens.push_back({"mm.input_norm.weight", {(uint64_t)emb * 4}});
        tens.push_back({"mm.input_norm.bias", {(uint64_t)emb * 4}});
        tens.push_back({"mm.1.weight", {256, 128}});
        tens.push_back({"mm.1.bias", {128}});
        tens.push_back({"mm.2.weight", {128, 64}});
        tens.push_back({"mm.2.bias", {(uint64_t)proj}});
    }
    if (!fx.tensor_extra.empty()) tens.push_back({fx.tensor_extra, {4}});

    std::ofstream f(caminho, std::ios::binary);
    auto u32 = [&](uint32_t v) { f.write((const char*)&v, 4); };
    auto u64 = [&](uint64_t v) { f.write((const char*)&v, 8); };
    auto f32 = [&](float v) { f.write((const char*)&v, 4); };
    auto str = [&](const std::string& s) {
        u64(s.size());
        f.write(s.data(), (std::streamsize)s.size());
    };
    auto meta_str = [&](const std::string& k, const std::string& v) {
        str(k); u32(8); str(v);
    };
    auto meta_u32 = [&](const std::string& k, uint32_t v) {
        str(k); u32(4); u32(v);
    };
    auto meta_f32 = [&](const std::string& k, float v) {
        str(k); u32(6); f32(v);
    };
    auto meta_bool = [&](const std::string& k, bool v) {
        str(k); u32(7);
        uint8_t b = v ? 1 : 0;
        f.write((const char*)&b, 1);
    };
    auto meta_arr_f32 = [&](const std::string& k, std::vector<float> vs) {
        str(k); u32(9); u32(6); u64(vs.size());
        for (float v : vs) f32(v);
    };

    bool encoder = fx.arch == "luna-encoder";
    // 2 general + (4 clip | 6 luna.encoder) + 17 clip.vision
    uint64_t n_meta = encoder ? 25 : 23;
    f.write("GGUF", 4);
    u32(3);
    u64(tens.size());
    u64(n_meta);
    meta_str("general.architecture", fx.arch);
    meta_str("general.name", "fixture-encoder-visual");
    if (encoder) {
        meta_u32("luna.encoder.formato", (uint32_t)fx.formato);
        meta_str("luna.encoder.torre", "siglip2");
        meta_str("luna.encoder.id", "siglip2-64x4");
        meta_u32("luna.encoder.feature_dim", 256);
        meta_str("luna.encoder.origem_projector_type", fx.projetor);
        meta_bool("luna.encoder.use_gelu", true);
    } else {
        meta_str("clip.projector_type", fx.projetor);
        meta_bool("clip.has_vision_encoder", true);
        meta_bool("clip.has_text_encoder", false);
        meta_bool("clip.use_gelu", true);
    }
    meta_u32("clip.vision.block_count", 2);
    meta_u32("clip.vision.embedding_length", (uint32_t)emb);
    meta_u32("clip.vision.feed_forward_length", (uint32_t)ff);
    meta_u32("clip.vision.attention.head_count", (uint32_t)heads);
    meta_u32("clip.vision.patch_size", (uint32_t)patch);
    meta_u32("clip.vision.image_size", (uint32_t)img);
    meta_u32("clip.vision.projection_dim", (uint32_t)proj);
    meta_u32("clip.vision.projector.scale_factor", 2);
    meta_f32("clip.vision.attention.layer_norm_epsilon", 1e-5f);
    meta_arr_f32("clip.vision.image_mean", {0.5f, 0.5f, 0.5f});
    meta_arr_f32("clip.vision.image_std", {0.5f, 0.5f, 0.5f});
    meta_u32("clip.vision.preproc_min_tiles", 2);
    meta_u32("clip.vision.preproc_max_tiles", 10);
    meta_u32("clip.vision.preproc_tile_size", 512);
    meta_f32("clip.vision.preproc_max_pixels_tolerance", 2.0f);
    meta_u32("clip.vision.image_min_pixels", 4096);
    meta_u32("clip.vision.image_max_pixels", 16384);

    std::vector<uint64_t> offs, tamanhos;
    uint64_t off = 0;
    for (auto& t : tens) {
        uint64_t n = 1;
        for (auto d : t.dims) n *= d;
        tamanhos.push_back(4 * n);
        if (off % 32) off += 32 - (off % 32);
        offs.push_back(off);
        off += 4 * n;
    }
    for (size_t i = 0; i < tens.size(); ++i) {
        str(tens[i].nome);
        u32((uint32_t)tens[i].dims.size());
        for (auto d : tens[i].dims) u64(d);
        u32(0);  // F32
        u64(offs[i]);
    }
    size_t corpo = (size_t)f.tellp();
    if (corpo % 32) {
        std::vector<char> pad(32 - (corpo % 32), 0);
        f.write(pad.data(), (std::streamsize)pad.size());
        corpo += pad.size();
    }
    for (size_t i = 0; i < tens.size(); ++i) {
        size_t alvo = corpo + (size_t)offs[i];
        size_t agora = (size_t)f.tellp();
        if (alvo > agora) {
            std::vector<char> pad(alvo - agora, 0);
            f.write(pad.data(), (std::streamsize)pad.size());
        }
        size_t n_floats = tamanhos[i] / 4;
        std::vector<float> vals(n_floats);
        for (size_t k = 0; k < n_floats; ++k)
            vals[k] = 0.01f * (float)((k % 7) + 1) * (float)((i % 3) + 1);
        f.write((const char*)vals.data(), (std::streamsize)tamanhos[i]);
    }
}

int main() {
    const std::string base = "/tmp/luna_testes_encoder_visual";
    std::error_code ec;
    fs::remove_all(base, ec);
    fs::create_directories(base);
    const std::string mmproj = base + "/bom.gguf";
    const std::string encoder = base + "/torre.gguf";
    escreve_fixture(mmproj, Fixture{});
    std::string err;

    // 1) Extracao do mmproj lfm2.
    CHECA(extrair_encoder_visual(mmproj, encoder, err));
    // 2) O arquivo extraido valida como luna-encoder.
    MmprojInfo info_enc;
    CHECA(load_encoder_visual(encoder, info_enc, err) && info_enc.valid);
    // 3) Info p/ preprocess/tiling/load_torre: tipo da torre de origem,
    //    mas sem amarrar familia de LLM e sem projetor.
    CHECA(info_enc.projector_type == "lfm2" && info_enc.llm_family.empty() &&
          info_enc.has_vision_encoder && !info_enc.has_mm_input_norm);
    // 4) Config da torre preservada (clip.vision.* copiado).
    CHECA(info_enc.vision.block_count == 2 &&
          info_enc.vision.embedding_length == 64 &&
          info_enc.vision.feed_forward_length == 128 &&
          info_enc.vision.head_count == 2 &&
          info_enc.vision.patch_size == 4 &&
          info_enc.vision.scale_factor == 2 &&
          info_enc.vision.image_mean.size() == 3 &&
          info_enc.vision.image_std.size() == 3 &&
          info_enc.vision.tile_size == 512 && info_enc.vision.use_gelu);

    GgufFile g_enc, g_mm;
    if (!g_enc.load(encoder) || !g_mm.load(mmproj)) {
        std::printf("setup falhou: nao reabriu fixture/extraido\n");
        return 1;
    }
    MmprojInfo info_mm;
    if (!load_mmproj(g_mm, mmproj, info_mm, err) || !info_mm.valid) {
        std::printf("setup falhou: mmproj sintetico invalido: %s\n", err.c_str());
        return 1;
    }
    // 5) Arquitetura propria.
    CHECA(is_encoder_visual_file(g_enc) && g_enc.arch() == "luna-encoder" &&
          !is_mmproj_file(g_enc));
    // 6) Formato + proveniencia.
    CHECA(g_enc.get_int("luna.encoder.formato", -1) == kEncoderVisualFormato &&
          g_enc.get_str("luna.encoder.origem_projector_type") == "lfm2" &&
          g_enc.get_str("luna.encoder.torre") == "siglip2" &&
          g_enc.get_str("luna.encoder.id") == "siglip2-64x4" &&
          g_enc.get_int("luna.encoder.feature_dim", -1) == 256 &&
          g_enc.get_str("luna.encoder.origem_arquivo") == "bom.gguf");
    // 7) Nenhum tensor de projetor.
    bool tem_mm = false;
    for (auto& t : g_enc.tensors())
        if (t.name.rfind("mm.", 0) == 0) tem_mm = true;
    CHECA(!tem_mm);
    // 8) So v.*, na mesma quantidade da torre da origem.
    size_t n_v_origem = 0;
    for (auto& t : g_mm.tensors())
        if (t.name.rfind("v.", 0) == 0) ++n_v_origem;
    bool so_v = g_enc.tensors().size() == n_v_origem;
    for (auto& t : g_enc.tensors())
        if (t.name.rfind("v.", 0) != 0) so_v = false;
    CHECA(so_v);
    // 9) Tensores crus: nome/dims/tipo/bytes identicos aos da origem.
    bool crus = true;
    for (auto& t : g_enc.tensors()) {
        const TensorInfo* o = g_mm.tensor(t.name);
        if (!o || o->n_dims != t.n_dims || o->type != t.type ||
            o->n_bytes != t.n_bytes ||
            std::memcmp(o->dims, t.dims, sizeof(t.dims)) != 0 ||
            std::memcmp(o->data, t.data, t.n_bytes) != 0)
            crus = false;
    }
    CHECA(crus);

    // Imagem vermelha 16x16 p/ preprocess/encode.
    ImagePixels in;
    in.w = 16; in.h = 16;
    in.rgb.assign(16 * 16 * 3, 0);
    for (int i = 0; i < 16 * 16; ++i) in.rgb[i * 3] = 255;
    std::vector<float> norm_enc, norm_mm;
    int ow_e = 0, oh_e = 0, ow_m = 0, oh_m = 0;
    bool pre_e = preprocess_image(in, info_enc, norm_enc, ow_e, oh_e, err);
    bool pre_m = preprocess_image(in, info_mm, norm_mm, ow_m, oh_m, err);
    // 10) Preprocess com a info do encoder = preprocess com a do mmproj.
    CHECA(pre_e && pre_m && ow_e == ow_m && oh_e == oh_m &&
          norm_enc == norm_mm);
    // 11) Tiling idem.
    TileConfig tc_e = tile_config_for(info_enc);
    TileConfig tc_m = tile_config_for(info_mm);
    CHECA(tc_e.min_tiles == tc_m.min_tiles && tc_e.max_tiles == tc_m.max_tiles &&
          tc_e.tile_size == tc_m.tile_size &&
          tc_e.tolerance == tc_m.tolerance &&
          tc_e.min_tokens == tc_m.min_tokens &&
          tc_e.max_tokens == tc_m.max_tokens);

    // 12) load_torre no arquivo extraido.
    VisionEncoder enc;
    CHECA(enc.load_torre(g_enc, info_enc, err));
    // 13) Sem projetor: llm_hidden 0, feature_dim = 64*2^2.
    CHECA(!enc.tem_projetor() && enc.llm_hidden() == 0 &&
          enc.feature_dim() == 256);
    // 14) encode() sem projetor recusa apontando encode_cru.
    std::vector<float> toks;
    CHECA(!enc.encode(norm_enc, ow_e, oh_e, toks, err) &&
          err.find("encode_cru") != std::string::npos);
    // 15) encode_cru entrega as features (64 tokens x 256), finitas.
    std::vector<float> cru_enc;
    CHECA(enc.encode_cru(norm_enc, ow_e, oh_e, cru_enc, err) &&
          cru_enc.size() == (size_t)64 * 256 && todos_finitos(cru_enc));

    VisionEncoder enc_mm;
    if (!enc_mm.load(g_mm, info_mm, err)) {
        std::printf("setup falhou: load completo do mmproj: %s\n", err.c_str());
        return 1;
    }
    std::vector<float> cru_mm;
    bool cru_ok = enc_mm.encode_cru(norm_mm, ow_m, oh_m, cru_mm, err);
    // 16) Feature crua da torre extraida = feature crua do mmproj.
    CHECA(cru_ok && cru_enc == cru_mm);
    // 17) Regressao: load completo continua com projetor e encode ok.
    std::vector<float> emb;
    CHECA(enc_mm.tem_projetor() && enc_mm.llm_hidden() == 64 &&
          enc_mm.encode(norm_mm, ow_m, oh_m, emb, err) &&
          emb.size() == (size_t)64 * 64 && todos_finitos(emb));

    auto origem_intacta = [&]() {
        MmprojInfo i;
        std::string e;
        return load_mmproj(mmproj, i, e) && i.valid;
    };
    // 18) Recusa sobrescrever a origem (mesmo caminho), origem intacta.
    CHECA(!extrair_encoder_visual(mmproj, mmproj, err) && origem_intacta());
    // 19) Recusa tambem via symlink para a origem.
    fs::create_symlink(mmproj, base + "/atalho.gguf", ec);
    CHECA(!ec && !extrair_encoder_visual(mmproj, base + "/atalho.gguf", err) &&
          origem_intacta());
    // 20) Recusa mmproj que nao e lfm2.
    {
        Fixture fx; fx.projetor = "qwen2vl_merger";
        escreve_fixture(base + "/qwen.gguf", fx);
    }
    CHECA(!extrair_encoder_visual(base + "/qwen.gguf", base + "/qwen-enc.gguf",
                                  err) &&
          err.find("lfm2") != std::string::npos &&
          !fs::exists(base + "/qwen-enc.gguf"));
    // 21) Recusa mmproj invalido (camada faltando).
    {
        Fixture fx; fx.omitir_camada = true;
        escreve_fixture(base + "/ruim.gguf", fx);
    }
    CHECA(!extrair_encoder_visual(base + "/ruim.gguf", base + "/ruim-enc.gguf",
                                  err) &&
          !fs::exists(base + "/ruim-enc.gguf"));
    // 22) load_encoder_visual recusa um mmproj (arch clip).
    {
        MmprojInfo i;
        CHECA(!load_encoder_visual(mmproj, i, err) &&
              err.find("luna-encoder") != std::string::npos);
    }
    // 23) Recusa formato nao suportado.
    {
        Fixture fx; fx.arch = "luna-encoder"; fx.com_projetor = false;
        fx.formato = 2;
        escreve_fixture(base + "/formato2.gguf", fx);
        MmprojInfo i;
        CHECA(!load_encoder_visual(base + "/formato2.gguf", i, err) &&
              err.find("formato") != std::string::npos);
    }
    // 24) Recusa mm.* dentro do luna-encoder.
    {
        Fixture fx; fx.arch = "luna-encoder"; fx.com_projetor = true;
        escreve_fixture(base + "/com-mm.gguf", fx);
        MmprojInfo i;
        CHECA(!load_encoder_visual(base + "/com-mm.gguf", i, err) &&
              err.find("mm.") != std::string::npos);
    }
    // 25) Recusa tensor estranho.
    {
        Fixture fx; fx.arch = "luna-encoder"; fx.com_projetor = false;
        fx.tensor_extra = "x.estranho";
        escreve_fixture(base + "/estranho.gguf", fx);
        MmprojInfo i;
        CHECA(!load_encoder_visual(base + "/estranho.gguf", i, err) &&
              err.find("estranho") != std::string::npos);
    }
    // 26) Recusa inventario incompleto (camada faltando).
    {
        Fixture fx; fx.arch = "luna-encoder"; fx.com_projetor = false;
        fx.omitir_camada = true;
        escreve_fixture(base + "/incompleto.gguf", fx);
        MmprojInfo i;
        CHECA(!load_encoder_visual(base + "/incompleto.gguf", i, err) && !i.valid);
    }
    // 27) Destino existente (que nao e a origem) e substituido via
    //     tmp+rename, sem deixar temporario para tras.
    {
        std::ofstream lixo(base + "/destino.gguf", std::ios::binary);
        lixo << "lixo que nao e gguf";
    }
    bool sobrescreveu = extrair_encoder_visual(mmproj, base + "/destino.gguf", err);
    MmprojInfo i_dest;
    bool destino_ok = sobrescreveu &&
                      load_encoder_visual(base + "/destino.gguf", i_dest, err);
    bool sobrou_tmp = false;
    for (auto& e : fs::directory_iterator(base))
        if (e.path().filename().string().find(".tmp-luna-encoder") !=
            std::string::npos)
            sobrou_tmp = true;
    CHECA(destino_ok && !sobrou_tmp);
    // 28) load_torre recusa torre que nao e lfm2.
    {
        MmprojInfo iq;
        iq.projector_type = "qwen2vl_merger";
        VisionEncoder e;
        CHECA(!e.load_torre(g_enc, iq, err) &&
              err.find("lfm2") != std::string::npos);
    }

    std::printf("encoder_visual: %d/%d checks, %d falhas\n",
                g_checks - g_falhas, g_checks, g_falhas);
    fs::remove_all(base, ec);
    return g_falhas ? 1 : 0;
}
