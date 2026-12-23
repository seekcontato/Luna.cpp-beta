#pragma once
#include "luna/gguf.h"
#include <cstdint>
#include <string>
#include <vector>

namespace luna {

// -----------------------------------------------------------------------------
// Projetor de visão (mmproj) — base da versão 1.4.2.
//
// O que é um mmproj: um arquivo GGUF à parte, com
// `general.architecture = "clip"`, que guarda o ENCODER DE VISÃO
// (uma torre ViT, ex: SigLIP) + o PROJETOR (MLP) que mapeia os
// embeddings de imagem para o espaço do LLM. O modelo de linguagem
// (ex: LFM2.5-VL-1.6B) sozinho só gera texto; com o mmproj certo,
// o llama.cpp (llama-mtmd-cli) consegue também "ver" uma foto.
//
// O que este módulo FAZ (1.4.2):
//   - lê e valida o mmproj: metadados `clip.*`, tipo do projetor
//     (`clip.projector_type`), configuração da torre de visão e
//     inventário de tensores, com diagnóstico em pt-BR. As dims dos
//     tensores são lidas na ordem GGUF (reversa do PyTorch): ex,
//     v.patch_embd.weight é [patch, patch, 3, embedding_length]
//     (corrigido na 1.4.3 — antes lia na ordem PyTorch e marcava o
//     mmproj real do LFM2.5-VL-1.6B como inválido);
//   - diz qual família de LLM o projetor espera (ex: `lfm2` espera
//     um LLM `lfm2`) e se o par modelo+mmproj é compatível, inclusive
//     conferindo a dimensão de saída do projetor com o hidden do LLM;
//   - estima quantos tokens de imagem uma foto vira e quanta RAM o
//     par modelo+mmproj precisa, aproximadamente;
//   - lê só o CABEÇALHO de uma imagem (PNG/JPEG/BMP/PPM) para obter
//     largura/altura, sem decodificar pixels.
// O que este módulo NÃO FAZ — a visão em si mora em
// include/luna/vision.h (encoder SigLIP2 + projetor, 1.5.0):
// este arquivo só valida o mmproj. O `luna describe` usa o
// encoder de vision.h e injeta os embeddings com forward_embd().
// Ver MELHORIAS.md §12 para o que funciona e o que falta.
// -----------------------------------------------------------------------------

struct MmprojVision {
    int   block_count = 0;          // clip.vision.block_count
    int   embedding_length = 0;     // clip.vision.embedding_length
    int   feed_forward_length = 0;  // clip.vision.feed_forward_length
    int   head_count = 0;           // clip.vision.attention.head_count
    int   patch_size = 0;           // clip.vision.patch_size
    int   image_size = 0;           // clip.vision.image_size (0 = variável)
    int   projection_dim = 0;       // clip.vision.projection_dim
    int   scale_factor = 1;         // clip.vision.projector.scale_factor (pixel-unshuffle)
    int   feature_layer = -1;       // clip.vision.feature_layer (-1 = última)
    int   spatial_merge_size = 0;   // clip.vision.spatial_merge_size (0 = sem merge)
    bool  use_gelu = false;         // clip.use_gelu
    bool  use_silu = false;         // clip.use_silu
    float eps = 0.f;                // clip.vision.attention.layer_norm_epsilon
    std::vector<float> image_mean;  // clip.vision.image_mean (3 valores)
    std::vector<float> image_std;   // clip.vision.image_std (3 valores)
    // Tiling do LFM2.5-VL (1.5.1; metadados preproc_* do mmproj, com
    // os padrões do processor_config.json quando ausentes):
    int   min_image_tokens = 64;    // clip.vision.image_min_pixels / (patch*scale)^2
    int   max_image_tokens = 256;   // clip.vision.image_max_pixels / (patch*scale)^2
    int   min_tiles = 2;            // clip.vision.preproc_min_tiles
    int   max_tiles = 10;           // clip.vision.preproc_max_tiles
    int   tile_size = 512;          // clip.vision.preproc_tile_size
    float max_pixels_tolerance = 2.0f;  // clip.vision.preproc_max_pixels_tolerance
};

struct MmprojInfo {
    std::string path;
    std::string projector_type;  // clip.projector_type ("lfm2", "gemma3", ...)
    std::string encoder;         // rótulo do encoder esperado por esse tipo
    std::string llm_family;      // família de LLM esperada ("" = não dá pra saber)
    bool has_vision_encoder = false;
    bool has_text_encoder = false;
    // Norma de entrada do projetor (mm.input_norm.weight): OPCIONAL
    // (1.5.3). O mmproj oficial do LFM2.5-VL-450M não tem esse tensor
    // (só mm.1/mm.2) e o encoder pula a normalização nesse caso, como
    // o llama.cpp ("in LFM2-VL input norm is optional"). Não invalida.
    bool has_mm_input_norm = false;
    MmprojVision vision;
    int      n_tensors = 0;
    uint64_t file_bytes = 0;

    bool valid = false;  // true = passou em todas as checagens
    std::vector<std::string> problems;  // em pt-BR; vazio quando válido
    std::vector<std::string> warnings;  // em pt-BR; não invalidam

    // Quantos tokens de imagem uma foto W x H vira (patches depois do
    // pixel-unshuffle). -1 quando não dá pra calcular (patch_size <= 0).
    int image_tokens(int w, int h) const;
    // Tokens de UMA vista de tiling (tile_size x tile_size). -1 quando
    // não dá pra calcular. O total com tiling (tiles + thumbnail) é
    // plan_lfm2_tiling() (vision.h) — o `luna describe` usa ele.
    int tile_tokens() const;
    // Mesmo cálculo para a image_size declarada no arquivo (0 = variável:
    // usa 256, o tamanho do encoder do LFM2.5-VL-450M, como referência).
    int image_tokens_default() const;
    // Estimativa de RAM do mmproj sozinho (arquivo + ativações da torre).
    uint64_t ram_mb_estimate() const;
};

// Carrega e valida um mmproj a partir do caminho. Devolve false (e
// `err` em pt-BR) quando o arquivo nem é um GGUF válido ou nem é um
// mmproj (arch != "clip"). Quando o arquivo É um mmproj mas tem
// problemas, devolve true e os problemas estão em `out.problems`
// (com `out.valid == false`).
bool load_mmproj(const std::string& path, MmprojInfo& out, std::string& err);
// Mesma validação, com o GGUF já carregado.
bool load_mmproj(GgufFile& g, const std::string& path, MmprojInfo& out, std::string& err);

// true quando o GGUF carregado é um mmproj (arch "clip").
bool is_mmproj_file(const GgufFile& g);

// Compatibilidade do par modelo+mmproj, em pt-BR. `llm_hidden` é o
// hidden do LLM (0 = não conferido). Vazio quando o par é compatível;
// senão, o motivo (ou os motivos) da incompatibilidade.
std::string mmproj_compat(const MmprojInfo& m, const std::string& llm_arch, int llm_hidden);

// Relatório completo em pt-BR (para `luna mmproj <arquivo>`).
std::string mmproj_report(const MmprojInfo& m);

// Lê só o cabeçalho de uma imagem para obter largura/altura.
// Formatos: PNG, JPEG, BMP e PPM (P6). NÃO decodifica pixels.
// Devolve false (e `err` em pt-BR) quando o arquivo não existe, não
// é um desses formatos ou o cabeçalho está corrompido. `fmt` recebe
// "PNG", "JPEG", "BMP" ou "PPM".
bool read_image_size(const std::string& path, int& w, int& h, std::string& fmt, std::string& err);

}
