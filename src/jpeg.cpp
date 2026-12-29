#include "luna/jpeg.h"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace luna {

namespace {

// Huffman canônico (mesmo algoritmo do inflate de vision.cpp:
// counts[len] + symbols ordenados por (comprimento, símbolo)).
// ATENÇÃO: no JPEG o comprimento vai até 16, então counts/offs têm
// 17 posições (índice = comprimento, 0 sem uso) — o inflate usa 16
// porque o DEFLATE só vai até 15.
struct Huff {
    uint16_t counts[17] = {0};
    uint16_t symbols[256] = {0};
    bool build(const uint8_t* lengths, int n) {
        std::memset(counts, 0, sizeof(counts));
        for (int i = 0; i < n; ++i) {
            if (lengths[i] > 16) return false;
            counts[lengths[i]]++;
        }
        counts[0] = 0;
        uint16_t offs[17] = {0};
        for (int i = 1; i <= 16; ++i) offs[i] = offs[i - 1] + counts[i - 1];
        for (int i = 0; i < n; ++i)
            if (lengths[i]) symbols[offs[lengths[i]]++] = (uint16_t)i;
        return true;
    }
    // Devolve o símbolo ou -1 (tabela inválida / fim dos dados).
    // `get_bit` devolve 0/1 ou -1 em EOF.
    template <typename BitFn>
    int decode(BitFn&& get_bit) const {
        int code = 0, first = 0, index = 0;
        for (int len = 1; len <= 16; ++len) {
            int b = get_bit();
            if (b < 0) return -1;
            code |= b;
            int cnt = counts[len];
            if (code - first < cnt) return symbols[index + (code - first)];
            index += cnt;
            first = (first + cnt) << 1;
            code <<= 1;
        }
        return -1;
    }
};

struct Comp {
    int id = 0;
    int hs = 1, vs = 1;      // fator de amostragem
    int tq = 0;              // tabela de quantização
    int td = 0, ta = 0;      // tabelas Huffman DC/AC (do SOS)
    int w = 0, h = 0;        // tamanho do plano, em amostras
    std::vector<uint8_t> plane;  // w*h amostras (0..255)
};

struct Jpeg {
    const uint8_t* d = nullptr;
    size_t n = 0;
    int w = 0, h = 0;
    int ncomp = 0;
    Comp comp[4];
    int hmax = 1, vmax = 1;
    int qtab[4][64];
    bool qtab_ok[4] = {false, false, false, false};
    Huff huff_dc[4], huff_ac[4];
    bool huff_dc_ok[4] = {false, false, false, false};
    bool huff_ac_ok[4] = {false, false, false, false};
    int restart = 0;         // intervalo DRI (0 = sem restart)
    bool is_rgb = false;     // APP14 Adobe transform 0
    bool saw_sof = false, saw_sos = false;

    // --- leitor de bits do scan (com unstuffing FF00 e RSTn) ---
    const uint8_t* scan = nullptr;
    size_t scan_n = 0, scan_pos = 0;
    uint32_t bitbuf = 0;
    int bitcnt = 0;
    int pending_rst = -1;    // marcador RSTn encontrado (0..7), -1 = nenhum
    bool bit_eof = false;

    // Lê o próximo byte do scan, tratando 0xFF00 (byte 0xFF de dados)
    // e 0xFFD0..0xFFD7 (restart). Devolve false em fim/corrupção.
    bool scan_byte(uint8_t& b) {
        if (scan_pos >= scan_n) { bit_eof = true; return false; }
        b = scan[scan_pos++];
        if (b != 0xFF) return true;
        if (scan_pos >= scan_n) { bit_eof = true; return false; }
        uint8_t m = scan[scan_pos++];
        if (m == 0x00) { b = 0xFF; return true; }
        if (m >= 0xD0 && m <= 0xD7) {
            // Restart: o byte 0xFF já foi consumido; o marcador fica
            // pendente para o laço de MCU conferir e alinhar.
            pending_rst = m - 0xD0;
            bit_eof = true;  // o resto do byte atual é lixo (preenchimento)
            return false;
        }
        // Outro marcador (EOI etc.) no meio do scan: fim prematuro.
        bit_eof = true;
        return false;
    }
    int read_bit() {
        if (bitcnt == 0) {
            uint8_t b = 0;
            if (!scan_byte(b)) return -1;
            bitbuf = b;
            bitcnt = 8;
        }
        int v = (bitbuf >> 7) & 1;
        bitbuf <<= 1;
        --bitcnt;
        return v;
    }
    uint32_t read_bits(int k) {
        uint32_t v = 0;
        for (int i = 0; i < k; ++i) {
            int b = read_bit();
            if (b < 0) return 0xFFFFFFFFu;  // marca EOF (o chamador checa bit_eof)
            v = (v << 1) | (uint32_t)b;
        }
        return v;
    }
    // Alinha no próximo byte (para o restart): descarta os bits que
    // faltam no byte atual.
    void align_to_byte() { bitcnt = 0; bitbuf = 0; }
};

// Ordem zig-zag: posição linear -> (linha, coluna) no bloco 8x8.
const uint8_t kZigzag[64] = {
    0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11, 4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13, 6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63};

// Cossenos da IDCT 1-D (8 pontos).
float kCos[8][8];
bool kCosInit = false;

void init_cos() {
    if (kCosInit) return;
    for (int x = 0; x < 8; ++x)
        for (int u = 0; u < 8; ++u)
            kCos[x][u] = std::cos((2 * x + 1) * u * 3.14159265358979323846f / 16.0f);
    kCosInit = true;
}

// IDCT 8x8 separável (float): coef[] em ordem natural [u*8+v] (já
// dequantizado) -> amostras 0..255 em out[] (ordem natural).
void idct_block(const float* coef, uint8_t* out) {
    float tmp[64];
    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x) {
            float s = 0.f;
            for (int u = 0; u < 8; ++u) {
                float cu = (u == 0) ? 0.70710678118654752f : 1.0f;
                s += cu * coef[y * 8 + u] * kCos[x][u];
            }
            tmp[y * 8 + x] = s * 0.5f;
        }
    }
    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x) {
            float s = 0.f;
            for (int v = 0; v < 8; ++v) {
                float cv = (v == 0) ? 0.70710678118654752f : 1.0f;
                s += cv * tmp[v * 8 + x] * kCos[y][v];
            }
            float val = s * 0.5f + 128.0f;
            if (val < 0.f) val = 0.f;
            if (val > 255.f) val = 255.f;
            out[y * 8 + x] = (uint8_t)(val + 0.5f);
        }
    }
}

int extend_value(uint32_t bits, int size) {
    // JPEG: o valor de `size` bits é o complemento a 1 quando o bit
    // alto é 0 (números negativos).
    if (size == 0) return 0;
    int v = (int)bits;
    if (v < (1 << (size - 1))) v -= (1 << size) - 1;
    return v;
}

// Decodifica um bloco 8x8 de um componente: lê DC diferencial + AC,
// dequantiza, faz IDCT e escreve as amostras no plano do componente
// (bx, by = posição do bloco em amostras do plano).
bool decode_block(Jpeg& j, int ci, int bx, int by, int& dc_pred) {
    Comp& c = j.comp[ci];
    const Huff& hdc = j.huff_dc[c.td];
    const Huff& hac = j.huff_ac[c.ta];
    auto get_bit = [&]() { return j.read_bit(); };
    int size = hdc.decode(get_bit);
    if (size < 0 || size > 11) return false;
    uint32_t bits = 0;
    if (size > 0) {
        bits = j.read_bits(size);
        if (j.bit_eof) return false;
    }
    dc_pred += extend_value(bits, size);
    int coef[64] = {0};
    coef[0] = dc_pred;
    int k = 1;
    while (k < 64) {
        int sym = hac.decode(get_bit);
        if (sym < 0) return false;
        int run = sym >> 4, sz = sym & 15;
        if (sz == 0) {
            if (run == 15) { k += 16; continue; }  // ZRL
            break;                                   // EOB
        }
        k += run;
        if (k >= 64) return false;
        uint32_t b = j.read_bits(sz);
        if (j.bit_eof) return false;
        coef[k] = extend_value(b, sz);
        ++k;
    }
    // Dequantiza (a tabela DQT está em ordem zig-zag no arquivo) e
    // passa para ordem natural [u*8+v].
    float fcoef[64];
    for (int i = 0; i < 64; ++i) {
        int zz = kZigzag[i];
        fcoef[zz] = (float)coef[i] * (float)j.qtab[c.tq][i];
    }
    uint8_t px[64];
    idct_block(fcoef, px);
    int pw = c.w, ph = c.h;
    for (int y = 0; y < 8; ++y) {
        int yy = by + y;
        if (yy >= ph) break;
        for (int x = 0; x < 8; ++x) {
            int xx = bx + x;
            if (xx >= pw) break;
            c.plane[(size_t)yy * pw + xx] = px[y * 8 + x];
        }
    }
    return true;
}

bool decode_scan(Jpeg& j, std::string& err) {
    int mcux = (j.w + 8 * j.hmax - 1) / (8 * j.hmax);
    int mcuy = (j.h + 8 * j.vmax - 1) / (8 * j.vmax);
    int n_mcu = mcux * mcuy;
    int dc_pred[4] = {0, 0, 0, 0};
    int next_rst = 0;  // próximo marcador RST esperado (0..7)
    int since_rst = 0;
    for (int m = 0; m < n_mcu; ++m) {
        int mx = m % mcux, my = m / mcux;
        for (int ci = 0; ci < j.ncomp; ++ci) {
            Comp& c = j.comp[ci];
            for (int vy = 0; vy < c.vs; ++vy) {
                for (int hx = 0; hx < c.hs; ++hx) {
                    int bx = (mx * c.hs + hx) * 8;
                    int by = (my * c.vs + vy) * 8;
                    if (!decode_block(j, ci, bx, by, dc_pred[ci])) {
                        err = "dados do scan JPEG corrompidos ou truncados (MCU " +
                              std::to_string(m) + " de " + std::to_string(n_mcu) + ").";
                        return false;
                    }
                }
            }
        }
        if (j.restart > 0 && ++since_rst == j.restart && m + 1 < n_mcu) {
            since_rst = 0;
            // O próximo byte tem que ser o marcador RST esperado.
            j.align_to_byte();
            if (j.pending_rst != next_rst) {
                // O leitor de bits pode ter parado no meio do byte do
                // marcador sem registrá-lo: tenta ler os bytes crus.
                if (j.pending_rst < 0 && j.scan_pos + 1 < j.scan_n &&
                    j.scan[j.scan_pos] == 0xFF && j.scan[j.scan_pos + 1] == (uint8_t)(0xD0 + next_rst)) {
                    j.scan_pos += 2;
                } else {
                    err = "marcador de restart do JPEG fora do esperado (esperava RST" +
                          std::to_string(next_rst) + ").";
                    return false;
                }
            }
            j.pending_rst = -1;
            j.bit_eof = false;
            next_rst = (next_rst + 1) % 8;
            dc_pred[0] = dc_pred[1] = dc_pred[2] = dc_pred[3] = 0;
        }
    }
    return true;
}

}  // namespace

bool decode_jpeg(const std::vector<uint8_t>& bytes, ImagePixels& out,
                 std::string& err, int max_lado, long long max_pixels) {
    init_cos();
    if (bytes.size() < 4 || bytes[0] != 0xFF || bytes[1] != 0xD8) {
        err = "nao e um JPEG (falta o marcador SOI).";
        return false;
    }
    Jpeg j;
    j.d = bytes.data();
    j.n = bytes.size();
    size_t pos = 2;
    auto need = [&](size_t k) { return pos + k <= j.n; };
    auto rd16 = [&](size_t at) { return (int)((j.d[at] << 8) | j.d[at + 1]); };

    // --- varre os marcadores até o SOS ---
    while (pos + 1 < j.n) {
        if (j.d[pos] != 0xFF) {
            err = "JPEG corrompido (esperava um marcador 0xFF).";
            return false;
        }
        uint8_t marker = j.d[pos + 1];
        pos += 2;
        if (marker == 0xD8) continue;              // SOI
        if (marker == 0x01 || (marker >= 0xD0 && marker <= 0xD9)) {
            if (marker == 0xD9) { err = "JPEG sem quadro (SOF) nem scan (SOS) — arquivo incompleto."; return false; }
            continue;                              // standalone
        }
        if (!need(2)) { err = "JPEG truncado (segmento sem tamanho)."; return false; }
        int len = rd16(pos);
        if (len < 2 || pos + (size_t)len > j.n) {
            err = "JPEG corrompido (tamanho de segmento invalido).";
            return false;
        }
        const uint8_t* seg = j.d + pos + 2;
        size_t slen = (size_t)len - 2;
        switch (marker) {
            case 0xDB: {  // DQT
                size_t p = 0;
                while (p < slen) {
                    int pq = seg[p] >> 4, tq = seg[p] & 15;
                    ++p;
                    if (tq > 3) { err = "tabela de quantizacao JPEG com id invalido."; return false; }
                    if (pq == 0) {
                        if (p + 64 > slen) { err = "tabela de quantizacao JPEG truncada."; return false; }
                        for (int i = 0; i < 64; ++i) j.qtab[tq][i] = seg[p + i];
                        p += 64;
                    } else if (pq == 1) {
                        if (p + 128 > slen) { err = "tabela de quantizacao JPEG truncada."; return false; }
                        for (int i = 0; i < 64; ++i) j.qtab[tq][i] = (seg[p + 2 * i] << 8) | seg[p + 2 * i + 1];
                        p += 128;
                    } else {
                        err = "tabela de quantizacao JPEG com precisao invalida.";
                        return false;
                    }
                    j.qtab_ok[tq] = true;
                }
                break;
            }
            case 0xC4: {  // DHT
                size_t p = 0;
                while (p < slen) {
                    if (p + 17 > slen) { err = "tabela de Huffman JPEG truncada."; return false; }
                    int tc = seg[p] >> 4, th = seg[p] & 15;
                    ++p;
                    if (th > 3) { err = "tabela de Huffman JPEG com id invalido."; return false; }
                    uint8_t lengths[256];
                    int total = 0;
                    for (int i = 0; i < 16; ++i) { total += seg[p + i]; }
                    if (total > 256 || p + 16 + (size_t)total > slen) {
                        err = "tabela de Huffman JPEG com contagem invalida.";
                        return false;
                    }
                    // Reconstrói lengths[] por símbolo (ordem canônica).
                    std::memset(lengths, 0, sizeof(lengths));
                    int idx = 0;
                    for (int l = 1; l <= 16; ++l) {
                        for (int k = 0; k < seg[p + l - 1]; ++k) {
                            if (idx >= total) { err = "tabela de Huffman JPEG inconsistente."; return false; }
                            lengths[seg[p + 16 + idx]] = (uint8_t)l;
                            ++idx;
                        }
                    }
                    bool ok = false;
                    if (tc == 0) ok = j.huff_dc[th].build(lengths, 256);
                    else if (tc == 1) ok = j.huff_ac[th].build(lengths, 256);
                    else { err = "tabela de Huffman JPEG com classe invalida."; return false; }
                    if (!ok) { err = "tabela de Huffman JPEG invalida."; return false; }
                    if (tc == 0) j.huff_dc_ok[th] = true;
                    else j.huff_ac_ok[th] = true;
                    p += 16 + (size_t)total;
                }
                break;
            }
            case 0xDD: {  // DRI
                if (slen < 2) { err = "segmento DRI do JPEG truncado."; return false; }
                j.restart = (seg[0] << 8) | seg[1];
                break;
            }
            case 0xC0: case 0xC1: {  // SOF0 (baseline) / SOF1 (sequencial)
                if (slen < 6) { err = "quadro SOF do JPEG truncado."; return false; }
                int prec = seg[0];
                if (prec != 8) {
                    err = "JPEG com " + std::to_string(prec) +
                          " bits por amostra — so o baseline de 8 bits e suportado.";
                    return false;
                }
                j.h = (seg[1] << 8) | seg[2];
                j.w = (seg[3] << 8) | seg[4];
                j.ncomp = seg[5];
                if (j.w <= 0 || j.h <= 0 || j.w > max_lado ||
                    j.h > max_lado) {
                    err = "dimensoes do JPEG invalidas.";
                    return false;
                }
                if ((int64_t)j.w * j.h > max_pixels) {
                    err = "JPEG grande demais (pixels acima do teto) para este decodificador.";
                    return false;
                }
                if (j.ncomp != 1 && j.ncomp != 3) {
                    err = "JPEG com " + std::to_string(j.ncomp) +
                          " componentes — so cinza (1) e cor (3) sao suportados (CMYK nao).";
                    return false;
                }
                if (slen < 6 + (size_t)3 * j.ncomp) { err = "quadro SOF do JPEG truncado."; return false; }
                j.hmax = 1; j.vmax = 1;
                for (int i = 0; i < j.ncomp; ++i) {
                    Comp& c = j.comp[i];
                    c.id = seg[6 + 3 * i];
                    c.hs = seg[7 + 3 * i] >> 4;
                    c.vs = seg[7 + 3 * i] & 15;
                    c.tq = seg[8 + 3 * i];
                    if (c.hs < 1 || c.hs > 4 || c.vs < 1 || c.vs > 4 || c.tq > 3) {
                        err = "componente do JPEG com amostragem ou tabela invalida.";
                        return false;
                    }
                    j.hmax = std::max(j.hmax, c.hs);
                    j.vmax = std::max(j.vmax, c.vs);
                }
                for (int i = 0; i < j.ncomp; ++i) {
                    Comp& c = j.comp[i];
                    // O plano tem (nº de MCUs) x (blocos por MCU) x 8
                    // amostras — NÃO é o tamanho da imagem arredondado:
                    // ex: w=34, hmax=2, hs=2 -> 3 MCUs x 2 blocos x 8
                    // = 48 amostras (o arredondamento daria 40 e o
                    // último bloco da direita seria descartado).
                    int mcux = (j.w + 8 * j.hmax - 1) / (8 * j.hmax);
                    int mcuy = (j.h + 8 * j.vmax - 1) / (8 * j.vmax);
                    c.w = mcux * c.hs * 8;
                    c.h = mcuy * c.vs * 8;
                    try {
                        c.plane.assign((size_t)c.w * c.h, 0);
                    } catch (...) {
                        err = "sem memoria para decodificar o JPEG.";
                        return false;
                    }
                }
                j.saw_sof = true;
                break;
            }
            case 0xC2:  // SOF2 (progressivo)
                err = "JPEG progressivo nao suportado — salve como baseline (a maioria dos editores tem a opcao 'baseline' / sem 'progressivo') ou converta para PNG.";
                return false;
            case 0xC3: case 0xC5: case 0xC6: case 0xC7:
            case 0xC9: case 0xCA: case 0xCB: case 0xCD: case 0xCE: case 0xCF:
                err = "JPEG sem perdas ou aritmetico nao suportado (so baseline DCT).";
                return false;
            case 0xE0: case 0xE1: case 0xE2: case 0xE3: case 0xE4: case 0xE5:
            case 0xE6: case 0xE7: case 0xE8: case 0xE9: case 0xEA: case 0xEB:
            case 0xEC: case 0xED: case 0xEE: case 0xEF: {  // APPn
                if (marker == 0xEE && slen >= 12 &&
                    std::memcmp(seg, "Adobe", 5) == 0) {
                    // APP14 Adobe: byte 11 = transform (0 = RGB, 1 = YCbCr, 2 = YCCK).
                    int transform = seg[11];
                    if (transform == 0) j.is_rgb = true;
                    else if (transform == 2) {
                        err = "JPEG YCCK (4 componentes) nao suportado.";
                        return false;
                    }
                }
                break;
            }
            case 0xDA: {  // SOS
                if (!j.saw_sof) { err = "JPEG com scan (SOS) antes do quadro (SOF)."; return false; }
                if (slen < 4) { err = "segmento SOS do JPEG truncado."; return false; }
                int ns = seg[0];
                if (ns < 1 || ns > j.ncomp || slen < 1 + (size_t)2 * ns + 3) {
                    err = "segmento SOS do JPEG invalido.";
                    return false;
                }
                for (int i = 0; i < ns; ++i) {
                    int id = seg[1 + 2 * i];
                    int td = seg[2 + 2 * i] >> 4, ta = seg[2 + 2 * i] & 15;
                    int ci = -1;
                    for (int k = 0; k < j.ncomp; ++k)
                        if (j.comp[k].id == id) ci = k;
                    if (ci < 0) { err = "scan JPEG cita um componente que nao esta no quadro."; return false; }
                    if (td > 3 || ta > 3 || !j.huff_dc_ok[td] || !j.huff_ac_ok[ta] || !j.qtab_ok[j.comp[ci].tq]) {
                        err = "scan JPEG usa tabela (Huffman/quantizacao) que nao foi definida.";
                        return false;
                    }
                    j.comp[ci].td = td;
                    j.comp[ci].ta = ta;
                }
                if (ns != j.ncomp) {
                    err = "JPEG com scan de menos componentes que o quadro (só 1 scan é suportado).";
                    return false;
                }
                // O scan vai até o fim do arquivo (ou até o EOI); os
                // dados de entropia terminam no último MCU.
                j.scan = j.d + pos + len;
                j.scan_n = j.n - (pos + (size_t)len);
                j.saw_sos = true;
                pos = j.n;  // encerra a varredura de marcadores
                break;
            }
            default:
                break;  // outros marcadores: ignora o segmento
        }
        if (j.saw_sos) break;
        pos += (size_t)len;
    }
    if (!j.saw_sof) {
        err = "JPEG sem quadro (SOF) — arquivo corrompido ou formato incomum.";
        return false;
    }
    if (!j.saw_sos) {
        err = "JPEG sem scan (SOS) — arquivo truncado.";
        return false;
    }
    if (!decode_scan(j, err)) return false;

    // --- monta o RGB: upsampling por repetição + conversão de cor ---
    out.w = j.w;
    out.h = j.h;
    try {
        out.rgb.assign((size_t)j.w * j.h * 3, 0);
    } catch (...) {
        err = "sem memoria para decodificar o JPEG.";
        return false;
    }
    for (int y = 0; y < j.h; ++y) {
        for (int x = 0; x < j.w; ++x) {
            uint8_t* px = &out.rgb[((size_t)y * j.w + (size_t)x) * 3];
            if (j.ncomp == 1) {
                const Comp& c = j.comp[0];
                int sx = x * c.hs / j.hmax, sy = y * c.vs / j.vmax;
                uint8_t v = c.plane[(size_t)sy * c.w + sx];
                px[0] = px[1] = px[2] = v;
            } else {
                const Comp& cy = j.comp[0];
                const Comp& cb = j.comp[1];
                const Comp& cr = j.comp[2];
                int yy = cy.plane[(size_t)(y * cy.vs / j.vmax) * cy.w + (x * cy.hs / j.hmax)];
                int cbv = cb.plane[(size_t)(y * cb.vs / j.vmax) * cb.w + (x * cb.hs / j.hmax)];
                int crv = cr.plane[(size_t)(y * cr.vs / j.vmax) * cr.w + (x * cr.hs / j.hmax)];
                if (j.is_rgb) {
                    px[0] = (uint8_t)yy; px[1] = (uint8_t)cbv; px[2] = (uint8_t)crv;
                } else {
                    float fcb = (float)cbv - 128.f, fcr = (float)crv - 128.f;
                    float r = yy + 1.402f * fcr;
                    float g = yy - 0.34414f * fcb - 0.71414f * fcr;
                    float b = yy + 1.772f * fcb;
                    px[0] = (uint8_t)std::clamp(r + 0.5f, 0.f, 255.f);
                    px[1] = (uint8_t)std::clamp(g + 0.5f, 0.f, 255.f);
                    px[2] = (uint8_t)std::clamp(b + 0.5f, 0.f, 255.f);
                }
            }
        }
    }
    return true;
}

}  // namespace luna
