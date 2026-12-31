#pragma once
#include "luna/gguf.h"
#include "luna/mmproj.h"
#include <string>

namespace luna {

// -----------------------------------------------------------------------------
// Encoder visual proprio da Luna (arquivo GGUF "luna-encoder", formato 1).
//
// Ideia (regra do Sergio): a torre de visao (SigLIP2) e do Luna, nao de um
// modelo de linguagem especifico. O mmproj de um modelo mistura duas coisas:
// a torre (tensores v.*) e o projetor daquele modelo (tensores mm.*). Este
// modulo separa as duas:
//
//   extrair_encoder_visual(mmproj, saida)
//       Le um mmproj lfm2 valido e escreve um GGUF novo so com a torre:
//       - general.architecture = "luna-encoder"
//       - luna.encoder.formato = 1 (+ proveniencia luna.encoder.*)
//       - metadados clip.vision.* copiados como estao (config da torre:
//         camadas, hidden, patch, mean/std, tiling preproc_* etc.)
//       - SO os tensores v.*, crus (mesmo tipo ggml/dims/bytes da origem,
//         sem dequantizar nem requantizar); nenhum mm.* entra.
//       A escrita e em arquivo temporario na mesma pasta, com conferencia
//       (reabre, valida e compara tensor a tensor com a origem) e so entao
//       rename por cima do destino. Recusa sobrescrever a origem (mesmo
//       caminho, symlink ou hardlink) e recusa mmproj que nao seja lfm2.
//
//   load_encoder_visual(g/path, out, err)
//       Valida um "luna-encoder": arquitetura, formato, proveniencia,
//       config da torre e inventario completo de tensores (recusa mm.* e
//       qualquer tensor estranho ao inventario SigLIP2 esperado). Devolve
//       um MmprojInfo pronto para preprocess_image/preprocess_image_tiled/
//       tile_config_for e para VisionEncoder::load_torre: projector_type
//       sai "lfm2" (o tipo da torre de origem), mas llm_family sai vazio —
//       o encoder sozinho nao amarra nenhum modelo de linguagem; quem
//       amarra e o projetor (universal da Luna ou mm.* de um mmproj).
//       has_mm_input_norm sai false e nao ha projetor neste arquivo.
//
// Limite honesto: extrair nao treina nada. A torre extraida entrega
// features cruas (encode_cru, feature_dim = embedding_length*scale^2);
// para virar tokens de um LLM continua precisando de um projetor
// treinado/validado para aquele par encoder/modelo.
// -----------------------------------------------------------------------------

// Versao do formato "luna-encoder" que este build escreve e le.
inline constexpr int kEncoderVisualFormato = 1;

// true quando o GGUF carregado e um encoder visual da Luna
// (general.architecture == "luna-encoder"). Nao valida o resto.
bool is_encoder_visual_file(const GgufFile& g);

// Extrai a torre SigLIP2 de um mmproj lfm2 para um arquivo luna-encoder.
// Devolve false com o motivo em pt-BR em `err` (origem invalida/nao-lfm2,
// destino igual a origem, falha de escrita/conferencia). Em caso de
// falha o destino nao e tocado e o temporario e removido.
bool extrair_encoder_visual(const std::string& mmproj_path,
                            const std::string& saida_path,
                            std::string& err);

// Carrega e valida um luna-encoder. Devolve false (com `err` em pt-BR)
// quando o arquivo nao e um luna-encoder, o formato nao e suportado ou
// a config/inventario tem problema; nesse caso `out.problems` tambem
// lista os problemas encontrados. Quando devolve true, out.valid == true.
bool load_encoder_visual(GgufFile& g, const std::string& path,
                         MmprojInfo& out, std::string& err);
bool load_encoder_visual(const std::string& path, MmprojInfo& out,
                         std::string& err);

}  // namespace luna
