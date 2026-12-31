#pragma once
#include "luna/gguf.h"
#include "luna/mmproj.h"
#include <string>
#include <vector>

namespace luna {

// -----------------------------------------------------------------------------
// Visão de verdade (1.5.0) — encoder SigLIP2 NaFlex + projetor LFM2.
//
// Pipeline (o mesmo do llama.cpp, tools/mtmd/clip.cpp, PROJECTOR_TYPE_LFM2):
//   foto -> decodifica pixels -> smart resize (clip, LFM2) -> normaliza
//   -> patches 16x16 -> ViT SigLIP2 (LayerNorm, atenção, GELU tanh)
//   -> pixel-unshuffle x2 -> LayerNorm de entrada do projetor
//   (OPCIONAL, 1.5.3: o mmproj oficial do LFM2.5-VL-450M não tem
//   mm.input_norm — o llama.cpp pula a normalização nesse caso)
//   -> MLP (mm.1 GELU, mm.2) -> embeddings no espaço do LLM
//   -> forward_embd() no backend.
//
// O encoder é GENÉRICO: lê block_count, embedding_length, feed_forward,
// head_count, patch_size e image_size do metadata do mmproj — o 450M usa
// o SigLIP2 NaFlex base (86M, hidden 768, 12 camadas) e o 1.6B o
// shape-optimized 400M (hidden 1152, 27 camadas). Nada aqui é fixo para
// um modelo só.
//
// Formatos de imagem: PPM (P6), BMP (24/32 bits, sem compressão), PNG
// (inflate próprio, sem dependência externa) e JPEG baseline (DCT,
// src/jpeg.cpp — SOF0/SOF1, 8 bits, cinza ou YCbCr, com restart).
// JPEG progressivo, aritmético, 12 bits e CMYK são recusados com
// mensagem clara (ver jpeg.h).
//
// Tiling (1.5.1): foto grande vira tiles 512x512 + thumbnail, como o
// processador oficial do LFM2.5-VL (transformers
// Lfm2VlImageProcessorFast e llama.cpp tools/mtmd, PR #19454): a
// imagem é considerada grande quando o smart resize passa de
// max_tokens * patch^2 * scale^2 * tolerância pixels; a grade é a
// de aspecto mais próximo (2..10 tiles); a imagem é esticada para
// a grade e cortada em tiles em ordem de linha; o thumbnail é o
// smart resize (mín. 64, máx. 256 tokens por vista). Cada tile tem
// 256 tokens; o total é (n_tiles + 1) * 256 no máximo (2816).
// -----------------------------------------------------------------------------

struct ImagePixels {
    int w = 0, h = 0;
    std::vector<uint8_t> rgb;  // w*h*3, RGB, linha por linha, de cima para baixo
};

// Decodifica os pixels de uma imagem (PPM P6, BMP, PNG ou JPEG baseline).
// Formatos não cobertos devolvem false com o motivo em pt-BR em `err`.
bool decode_image(const std::string& path, ImagePixels& out, std::string& err);
// Mesma decodificacao a partir de bytes em memoria (sinal visual de
// plugin/camera no serve: frame chega pela rede, sem arquivo).
// max_lado/max_pixels sao conferidos no cabecalho, ANTES de alocar
// pixels ou expandir o inflate do PNG (teto = tamanho declarado da
// imagem; PNG bomba nao expande alem dele). Padrao: 8192 px/lado e
// 16M pixels (igual ao JPEG); o frame do serve passa 4096/4096^2.
bool decode_image_bytes(const std::vector<uint8_t>& bytes, ImagePixels& out,
                        std::string& err, int max_lado = 8192,
                        long long max_pixels = 16LL * 1024 * 1024,
                        bool permitir_parcial = false,
                        std::string* aviso = nullptr);

// Smart resize do clip/transformers, em double (round half-to-even,
// como o round() do Python): dimensões finais (múltiplas de
// total_factor) com min_tokens..max_tokens por vista. É a mesma conta
// do preprocess_image e do thumbnail do tiling.
void smart_resize_dims(int w, int h, int total_factor, int min_tokens,
                       int max_tokens, int& out_w, int& out_h);

// Config de tiling do LFM2.5-VL (padrões do processor_config.json;
// o mmproj pode trazer os valores nos metadados preproc_*).
struct TileConfig {
    int min_tiles = 2, max_tiles = 10, tile_size = 512;
    float tolerance = 2.0f;   // max_pixels_tolerance
    int min_tokens = 64, max_tokens = 256;  // por vista (thumbnail)
};

// Config de tiling a partir do mmproj validado (metadados preproc_*
// quando presentes; senão, os padrões acima). Valores fora do esperado
// são saneados (min >= 1, max >= min, tile >= total_factor, tol > 0).
TileConfig tile_config_for(const MmprojInfo& m);

// Plano de tiling do LFM2.5-VL (puro, sem I/O): decide se a imagem
// precisa de tiles, a grade (cols x rows) e os tamanhos de cada vista.
struct TilePlan {
    bool tiled = false;
    int grid_cols = 0, grid_rows = 0;   // 0 quando sem tiling
    int overview_w = 0, overview_h = 0; // smart resize (thumbnail)
    int refined_w = 0, refined_h = 0;   // tile_size*cols x tile_size*rows
    int overview_tokens = 0, tile_tokens = 0, total_tokens = 0;
};
TilePlan plan_lfm2_tiling(int w, int h, int patch, int scale,
                          const TileConfig& cfg);

// Uma vista da imagem: um tile ou o thumbnail (thumbnail = true).
// A ordem das vistas é a dos marcadores do LFM2.5-VL: tiles em ordem
// de linha (row 1..N, col 1..M) e o thumbnail POR ÚLTIMO.
struct ImageView {
    std::vector<float> norm;  // w*h*3, normalizado como preprocess_image
    int w = 0, h = 0;
    int row = 0, col = 0;     // 1-based; 0,0 = thumbnail
    bool thumbnail = false;
};

// Pré-processa a imagem em vistas (tiles + thumbnail). Sem tiling,
// devolve 1 vista só (o thumbnail = smart resize, igual ao
// preprocess_image). `cfg` vem de tile_config_for() (ou de testes).
bool preprocess_image_tiled(const ImagePixels& in, const MmprojInfo& m,
                            const TileConfig& cfg,
                            std::vector<ImageView>& views, std::string& err);

// Smart resize + normalização do clip para o projetor LFM2: arredonda
// para múltiplos de patch*scale, com mín. 64 e máx. 256 tokens de imagem,
// preenche com rgb(122,116,104) e normaliza com image_mean/image_std do
// mmproj. `out` sai como RGB normalizado entrelaçado [(y*w+x)*3+c].
// `out_w`/`out_h` são as dimensões finais (múltiplas de patch*scale).
bool preprocess_image(const ImagePixels& in, const MmprojInfo& m,
                      std::vector<float>& out, int& out_w, int& out_h,
                      std::string& err);

// Pixel-unshuffle do clip.cpp (PROJECTOR_TYPE_LFM2, scale_factor s):
// agrupa blocos s x s de patches e concatena os canais. `tokens` tem
// [h_patches * w_patches][embd], em ordem linha por linha; a saída tem
// [(h/s)*(w/s)][embd*s*s], com o canal de saída
//   e + embd*(x%s) + embd*s*(y%s)
// para o patch (x, y). Patches fora do múltiplo de s são completados
// com zeros.
std::vector<float> pixel_unshuffle(const std::vector<float>& tokens,
                                   int w_patches, int h_patches,
                                   int embd, int scale);

class VisionEncoder {
public:
    // Carrega SO a torre SigLIP2 (tensores v.*), sem projetor: serve
    // para o arquivo proprio luna-encoder (load_encoder_visual) e
    // tambem para um mmproj quando so as features cruas interessam.
    // Depois dela, tem_projetor() == false, llm_hidden() == 0 e
    // encode() recusa apontando encode_cru(). So a torre do tipo
    // "lfm2" e suportada. `g` precisa continuar vivo enquanto o
    // encoder existir (os tensores apontam para o mmap do arquivo).
    bool load_torre(GgufFile& g, const MmprojInfo& info, std::string& err);

    // Carrega o encoder+projetor de um mmproj já validado (load_mmproj):
    // e load_torre() + os tensores mm.* (mm.input_norm opcional,
    // mm.1/mm.2 obrigatorios). Só o tipo de projetor "lfm2" é suportado
    // (SigLIP2 + MLP GELU). `g` precisa continuar vivo enquanto o
    // encoder existir (os tensores apontam para o mmap do arquivo).
    bool load(GgufFile& g, const MmprojInfo& info, std::string& err);

    // true quando ha projetor mm.* carregado (load() completo). Com
    // load_torre() e false: a saida e feature crua p/ outro projetor.
    bool tem_projetor() const { return mm1_ != nullptr && mm2_ != nullptr; }

    // Codifica uma imagem já pré-processada (preprocess_image) em
    // embeddings do LLM: `out_tokens` sai com [n_tokens * llm_hidden],
    // n_tokens = (w/patch/scale) * (h/patch/scale). Sem projetor
    // (load_torre) recusa: use encode_cru() + um projetor externo.
    bool encode(const std::vector<float>& norm_img, int w, int h,
                std::vector<float>& out_tokens, std::string& err);
    // Features cruas pos pixel-unshuffle [n_tok, feature_dim()], sem o
    // projetor do mmproj: e a entrada do projetor universal da Luna.
    bool encode_cru(const std::vector<float>& norm_img, int w, int h,
                    std::vector<float>& out_tokens, std::string& err);
    int feature_dim() const { return embd_ * scale_ * scale_; }

    int llm_hidden() const { return proj_dim_; }
    int n_tokens_for(int w, int h) const;

private:
    struct Layer {
        const TensorInfo *q = nullptr, *k = nullptr, *v = nullptr, *o = nullptr;
        const TensorInfo *q_b = nullptr, *k_b = nullptr, *v_b = nullptr, *o_b = nullptr;
        const TensorInfo *ln1_w = nullptr, *ln1_b = nullptr;
        const TensorInfo *ln2_w = nullptr, *ln2_b = nullptr;
        const TensorInfo *up = nullptr, *down = nullptr;
        const TensorInfo *up_b = nullptr, *down_b = nullptr;
        // Pesos pequenos dequantizados uma vez (normas).
        std::vector<float> ln1w, ln1b, ln2w, ln2b;
    };

    const GgufFile* g_ = nullptr;
    int embd_ = 0, ff_ = 0, heads_ = 0, layers_ = 0, patch_ = 0;
    int proj_dim_ = 0, proj_hidden_ = 0, scale_ = 1, feature_layer_ = -1;
    float eps_ = 1e-6f;

    const TensorInfo* patch_w_ = nullptr;
    const TensorInfo* patch_b_ = nullptr;
    const TensorInfo* pos_ = nullptr;
    const TensorInfo* post_ln_w_ = nullptr;
    const TensorInfo* post_ln_b_ = nullptr;
    const TensorInfo* mm_norm_w_ = nullptr;
    const TensorInfo* mm_norm_b_ = nullptr;
    const TensorInfo* mm1_ = nullptr;
    const TensorInfo* mm1_b_ = nullptr;
    const TensorInfo* mm2_ = nullptr;
    const TensorInfo* mm2_b_ = nullptr;
    std::vector<Layer> layers_vec_;

    // Pesos pequenos dequantizados uma vez.
    std::vector<float> patch_w_f_, patch_b_f_, pos_f_;
    std::vector<float> post_ln_w_f_, post_ln_b_f_, mm_norm_w_f_, mm_norm_b_f_;

    // Scratch reutilizável (uma matriz dequantizada por vez).
    std::vector<float> scratch_;

    bool dequant_small(const TensorInfo* t, std::vector<float>& out);
    // out[t*n_out+o] = linha_o(W) . x[t*n_in] (+ bias). W é dequantizada
    // uma vez por chamada (não uma vez por token).
    void matmul_batch(float* out, const float* x, int n_tokens,
                      const TensorInfo& t, int n_in, int n_out,
                      const float* bias);
    void layernorm_vec(float* o, const float* x, const float* w,
                       const float* b, int n, float eps);
};

}
