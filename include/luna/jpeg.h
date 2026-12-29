#pragma once
#include "luna/vision.h"
#include <cstdint>
#include <string>
#include <vector>

namespace luna {

// -----------------------------------------------------------------------------
// Decodificador JPEG baseline (1.5.1) — sem dependência externa.
//
// Cobre o JPEG que sai de câmera/celular/editor: baseline DCT (SOF0) e
// sequencial estendido (SOF1, que decodifica igual ao baseline), 8 bits,
// 1 componente (cinza) ou 3 (YCbCr, ou RGB quando o APP14 Adobe diz
// transform 0), subsampling 4:4:4 / 4:2:2 / 4:2:0 / 4:1:1 (e outros
// fatores 1..4, com upsampling por repetição do vizinho mais próximo),
// tabelas de Huffman e de quantização quaisquer (lidas do arquivo),
// marcadores de restart (DRI/RSTn) e byte stuffing (FF00).
//
// NÃO cobre (recusa com mensagem clara): progressivo (SOF2 — precisa
// de vários scans e refino de coeficientes), aritmético (SOF9/10/11),
// 12 bits, 4 componentes (CMYK/YCCK) e JPEG sem o quadro SOF.
//
// Limites de segurança: largura/altura <= max_lado (padrao 8192) e
// no máximo max_pixels (padrao 16M; uma foto de celular 4032x3024
// tem 12,2M), conferidos no SOF antes de alocar os planos; arquivo
// truncado ou com tabela inválida devolve false, sem ler fora do
// buffer.
// -----------------------------------------------------------------------------
bool decode_jpeg(const std::vector<uint8_t>& bytes, ImagePixels& out,
                 std::string& err, int max_lado = 8192,
                 long long max_pixels = 16LL * 1024 * 1024);

}
