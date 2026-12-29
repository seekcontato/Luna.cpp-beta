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
// tabelas de Huffman e de quantização quaisquer (lidas do arquivo,
// inclusive otimizadas de canvas/camera, cujos símbolos do DHT não
// vêm em ordem crescente dentro do comprimento),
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
//
// Recuperação parcial (opt-in, permitir_parcial=true): se o scan
// truncar/corromper DEPOIS de pelo menos 1 MCU completo, devolve
// true com a imagem no tamanho declarado e os MCUs que faltam em
// cinza neutro (128 em todos os planos — não é preto nem cor
// inventada). Com restart (DRI>0), tenta ressincronizar no próximo
// RSTn e continua decodificando os MCUs seguintes (os do intervalo
// perdido ficam cinza); sem restart, a entropia dessincronizada não
// tem como retomar, então para no primeiro MCU falho. `info` (se
// dado) diz quantos MCUs saíram e qual foi o primeiro falho, e
// `err` traz o aviso mesmo no sucesso parcial — parcial nunca é
// silencioso. Erro antes do scan (cabeçalho/tabela/SOF truncado) e
// scan sem nenhum MCU completo continuam recusados mesmo no modo
// parcial: não há imagem honesta para devolver. O padrão
// (permitir_parcial=false) mantém a recusa total de sempre — quem
// chama decide se cinza no pedaço que falta serve (ex.: frame de
// câmera cortado) ou se prefere o erro.
// -----------------------------------------------------------------------------
struct JpegDecodeInfo {
    int mcus_total = 0;
    int mcus_decodificados = 0;   // MCUs completos (não conta o falho)
    int primeiro_mcu_falho = -1;  // -1 = nenhum
    bool parcial = false;         // true se algum MCU ficou cinza
};

bool decode_jpeg(const std::vector<uint8_t>& bytes, ImagePixels& out,
                 std::string& err, int max_lado = 8192,
                 long long max_pixels = 16LL * 1024 * 1024,
                 bool permitir_parcial = false,
                 JpegDecodeInfo* info = nullptr);

}
