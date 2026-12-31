#include "luna/vision.h"
#include "luna/jpeg.h"
#include "luna/quant.h"
#include "luna/pool.h"
#include "luna/simd.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <utility>

namespace luna {

namespace {

// -----------------------------------------------------------------------------
// Inflate (DEFLATE, RFC 1951) + wrapper zlib (RFC 1950), sem dependência
// externa. Só o necessário para IDAT de PNG: blocos armazenados, Huffman
// fixo e Huffman dinâmico. O Adler32 do fim do stream zlib é ignorado
// (o PNG já tem CRC32 por chunk).
// -----------------------------------------------------------------------------
struct BitReader {
    const uint8_t* p;
    size_t n, pos = 0;
    uint32_t bitbuf = 0;
    int bitcnt = 0;
    bool read_bit() {
        if (bitcnt == 0) {
            if (pos >= n) return false;
            bitbuf = p[pos++];
            bitcnt = 8;
        }
        bool b = (bitbuf & 1) != 0;
        bitbuf >>= 1;
        --bitcnt;
        return b;
    }
    uint32_t read_bits(int k) {
        uint32_t v = 0;
        for (int i = 0; i < k; ++i)
            if (read_bit()) v |= (1u << i);
        return v;
    }
};

struct Huffman {
    // Decodificação canônica por contagem: counts[len] e symbols ordenados.
    uint16_t counts[16] = {0};
    uint16_t symbols[288] = {0};
    bool build(const uint8_t* lengths, int n) {
        std::memset(counts, 0, sizeof(counts));
        for (int i = 0; i < n; ++i) {
            if (lengths[i] > 15) return false;
            counts[lengths[i]]++;
        }
        counts[0] = 0;
        uint16_t offs[16] = {0};
        for (int i = 1; i < 16; ++i) offs[i] = offs[i - 1] + counts[i - 1];
        for (int i = 0; i < n; ++i)
            if (lengths[i]) symbols[offs[lengths[i]]++] = (uint16_t)i;
        return true;
    }
    int decode(BitReader& br) const {
        int code = 0, first = 0, index = 0;
        for (int len = 1; len < 16; ++len) {
            code |= (int)br.read_bit();
            int cnt = counts[len];
            if (code - first < cnt) return symbols[index + (code - first)];
            index += cnt;
            first = (first + cnt) << 1;
            code <<= 1;
        }
        return -1;
    }
};

// max_out = teto duro da saida (tamanho declarado da imagem):
// passar dele e PNG bomba/corrompido, para na hora sem alocar mais.
bool inflate_block(BitReader& br, const Huffman& lit, const Huffman& dist,
                   std::vector<uint8_t>& out, bool& bad, size_t max_out,
                   bool& estourou) {
    static const int kLenBase[29] = {3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23,
                                     27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
    static const int kLenExtra[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2,
                                      2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
    static const int kDistBase[30] = {1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97,
                                      129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073,
                                      4097, 6145, 8193, 12289, 16385, 24577};
    static const int kDistExtra[30] = {0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5,
                                       6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
    for (;;) {
        int sym = lit.decode(br);
        if (sym < 0) { bad = true; return false; }
        if (sym == 256) return true;
        if (sym < 256) {
            if (out.size() >= max_out) { estourou = true; bad = true; return false; }
            out.push_back((uint8_t)sym);
            continue;
        }
        int li = sym - 257;
        if (li >= 29) { bad = true; return false; }
        int len = kLenBase[li] + (int)br.read_bits(kLenExtra[li]);
        int dsym = dist.decode(br);
        if (dsym < 0 || dsym >= 30) { bad = true; return false; }
        int d = kDistBase[dsym] + (int)br.read_bits(kDistExtra[dsym]);
        if ((size_t)d > out.size()) { bad = true; return false; }
        if ((size_t)len > max_out - out.size()) {
            estourou = true; bad = true; return false;
        }
        size_t from = out.size() - (size_t)d;
        for (int i = 0; i < len; ++i) out.push_back(out[from + (size_t)i]);
    }
}

bool inflate_zlib(const uint8_t* data, size_t n, std::vector<uint8_t>& out,
                  size_t max_out, bool& estourou) {
    estourou = false;
    if (n < 2) return false;
    // Header zlib: CMF=0x78 (deflate, janela 32K) e FLG com checksum.
    if ((data[0] & 0x0F) != 8) return false;
    BitReader br{data + 2, n - 2};
    bool bad = false;
    for (;;) {
        bool final_block = br.read_bit();
        int btype = (int)br.read_bits(2);
        if (btype == 0) {
            // Bloco armazenado: alinha no próximo byte.
            br.bitcnt = 0;
            br.bitbuf = 0;
            if (br.pos + 4 > br.n) return false;
            uint32_t len = br.p[br.pos] | ((uint32_t)br.p[br.pos + 1] << 8);
            br.pos += 4;
            if (br.pos + len > br.n) return false;
            if ((size_t)len > max_out - out.size()) {
                estourou = true; return false;
            }
            out.insert(out.end(), br.p + br.pos, br.p + br.pos + len);
            br.pos += len;
        } else if (btype == 1) {
            uint8_t lit_len[288], dist_len[32];
            for (int i = 0; i < 288; ++i) lit_len[i] = (i < 144) ? 8 : (i < 256) ? 9 : (i < 280) ? 7 : 8;
            for (int i = 0; i < 32; ++i) dist_len[i] = 5;
            Huffman lit, dist;
            if (!lit.build(lit_len, 288) || !dist.build(dist_len, 32)) return false;
            if (!inflate_block(br, lit, dist, out, bad, max_out, estourou)) return false;
        } else if (btype == 2) {
            int hlit = (int)br.read_bits(5) + 257;
            int hdist = (int)br.read_bits(5) + 1;
            int hclen = (int)br.read_bits(4) + 4;
            static const int kOrder[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};
            uint8_t cl_len[19] = {0};
            for (int i = 0; i < hclen; ++i) cl_len[kOrder[i]] = (uint8_t)br.read_bits(3);
            Huffman cl;
            if (!cl.build(cl_len, 19)) return false;
            uint8_t lens[288 + 32] = {0};
            int total = hlit + hdist;
            int i = 0;
            while (i < total) {
                int sym = cl.decode(br);
                if (sym < 0) return false;
                if (sym < 16) lens[i++] = (uint8_t)sym;
                else if (sym == 16) {
                    if (i == 0) return false;
                    int rep = 3 + (int)br.read_bits(2);
                    uint8_t v = lens[i - 1];
                    while (rep-- > 0 && i < total) lens[i++] = v;
                } else if (sym == 17) {
                    int rep = 3 + (int)br.read_bits(3);
                    while (rep-- > 0 && i < total) lens[i++] = 0;
                } else {
                    int rep = 11 + (int)br.read_bits(7);
                    while (rep-- > 0 && i < total) lens[i++] = 0;
                }
            }
            if (i != total) return false;
            Huffman lit, dist;
            if (!lit.build(lens, hlit) || !dist.build(lens + hlit, hdist)) return false;
            if (!inflate_block(br, lit, dist, out, bad, max_out, estourou)) return false;
        } else {
            return false;  // BTYPE 3 = reservado
        }
        if (final_block) break;
        if (bad) return false;
    }
    return !bad;
}

uint32_t be32(const uint8_t* p) { return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | p[3]; }

bool decode_png(const std::vector<uint8_t>& f, ImagePixels& out, std::string& err,
                int max_lado, long long max_pixels) {
    static const uint8_t kSig[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    if (f.size() < 8 || std::memcmp(f.data(), kSig, 8) != 0) { err = "PNG sem assinatura valida."; return false; }
    size_t pos = 8;
    int w = 0, h = 0, bitdepth = 0, colortype = -1, interlace = 0;
    std::vector<uint8_t> idat, palette;
    bool saw_ihdr = false, saw_iend = false;
    while (pos + 8 <= f.size()) {
        uint32_t len = be32(&f[pos]);
        std::string type((const char*)&f[pos + 4], 4);
        if (pos + 12 + len > f.size()) { err = "PNG truncado (chunk maior que o arquivo)."; return false; }
        const uint8_t* data = &f[pos + 8];
        if (type == "IHDR") {
            if (len != 13) { err = "IHDR do PNG com tamanho errado."; return false; }
            if (saw_ihdr) { err = "PNG com IHDR duplicado."; return false; }
            // Dimensoes conferidas JA no IHDR (antes de copiar IDAT/
            // inflar/alocar): lado e total de pixels tem teto.
            uint32_t uw = be32(data), uh = be32(data + 4);
            if (uw == 0 || uh == 0 || uw > (uint32_t)max_lado ||
                uh > (uint32_t)max_lado ||
                (uint64_t)uw * uh > (uint64_t)max_pixels) {
                err = "dimensoes do PNG fora do teto (" +
                      std::to_string(uw) + "x" + std::to_string(uh) + ").";
                return false;
            }
            w = (int)uw; h = (int)uh;
            bitdepth = data[8]; colortype = data[9];
            if (data[10] != 0 || data[11] != 0) { err = "PNG com compressao/filtro nao suportado."; return false; }
            interlace = data[12];
            saw_ihdr = true;
        } else if (type == "PLTE") {
            if (len > 768) { err = "PLTE do PNG grande demais."; return false; }
            palette.assign(data, data + len);
        } else if (type == "IDAT") {
            idat.insert(idat.end(), data, data + len);
        } else if (type == "IEND") {
            saw_iend = true;
            break;
        }
        pos += 12 + len;
    }
    if (!saw_ihdr || !saw_iend) { err = "PNG sem IHDR/IEND."; return false; }
    if (interlace != 0) { err = "PNG entrelacado (Adam7) ainda nao suportado — salve sem entrelacamento."; return false; }
    int channels = (colortype == 0) ? 1 : (colortype == 2) ? 3 : (colortype == 3) ? 1 : (colortype == 4) ? 2 : (colortype == 6) ? 4 : -1;
    if (channels < 0) { err = "tipo de cor do PNG nao suportado."; return false; }
    if (bitdepth != 8 && bitdepth != 16 && !(bitdepth == 1 || bitdepth == 2 || bitdepth == 4)) {
        err = "profundidade de bits do PNG nao suportada.";
        return false;
    }
    // Tamanho exato esperado das scanlines: e o teto do inflate.
    // IDAT que expande alem do declarado (bomba) para no teto, sem
    // alocar alem da imagem que o cabecalho prometeu.
    int bits_pp = channels * bitdepth;
    int bpp = (bits_pp + 7) / 8;
    size_t row_bytes = ((size_t)w * (size_t)bits_pp + 7) / 8;
    size_t esperado = (row_bytes + 1) * (size_t)h;
    std::vector<uint8_t> raw;
    bool estourou = false;
    if (!inflate_zlib(idat.data(), idat.size(), raw, esperado, estourou)) {
        err = estourou
            ? "PNG expande alem do tamanho declarado no cabecalho (recusado)."
            : "nao consegui descomprimir o PNG (IDAT invalido).";
        return false;
    }
    if (raw.size() < esperado) { err = "PNG com dados de imagem incompletos."; return false; }
    std::vector<uint8_t> img(row_bytes * (size_t)h);
    auto paeth = [](int a, int b, int c) {
        int p = a + b - c, pa = std::abs(p - a), pb = std::abs(p - b), pc = std::abs(p - c);
        return (pa <= pb && pa <= pc) ? a : (pb <= pc) ? b : c;
    };
    for (int y = 0; y < h; ++y) {
        const uint8_t* src = &raw[(size_t)y * (row_bytes + 1) + 1];
        uint8_t* dst = &img[(size_t)y * row_bytes];
        const uint8_t* prev = y ? &img[(size_t)(y - 1) * row_bytes] : nullptr;
        int filter = raw[(size_t)y * (row_bytes + 1)];
        for (size_t i = 0; i < row_bytes; ++i) {
            int a = (int)i >= bpp ? dst[i - (size_t)bpp] : 0;
            int b = prev ? prev[i] : 0;
            int c = (prev && (int)i >= bpp) ? prev[i - (size_t)bpp] : 0;
            int v = src[i];
            switch (filter) {
                case 0: break;
                case 1: v += a; break;
                case 2: v += b; break;
                case 3: v += (a + b) / 2; break;
                case 4: v += paeth(a, b, c); break;
                default: err = "filtro de PNG desconhecido."; return false;
            }
            dst[i] = (uint8_t)(v & 0xFF);
        }
    }
    out.w = w; out.h = h;
    out.rgb.assign((size_t)w * h * 3, 0);
    auto sample = [&](int x, int y, int ch) -> int {
        // Valor do canal (0..255) para o pixel (x,y), expandindo
        // profundidades < 8 bits e tratando 16 bits (byte alto).
        if (bitdepth == 8) {
            size_t idx = ((size_t)y * w + (size_t)x) * (size_t)channels + (size_t)ch;
            return img[idx];
        }
        if (bitdepth == 16) {
            size_t idx = (((size_t)y * w + (size_t)x) * (size_t)channels + (size_t)ch) * 2;
            return img[idx];  // byte alto
        }
        size_t bitpos = ((size_t)y * w + (size_t)x) * (size_t)channels + (size_t)ch;
        bitpos *= (size_t)bitdepth;
        size_t byte = bitpos / 8;
        int shift = 8 - bitdepth - (int)(bitpos % 8);
        int mask = (1 << bitdepth) - 1;
        int v = (img[byte] >> shift) & mask;
        return (v * 255) / mask;  // expande para 0..255
    };
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            uint8_t* px = &out.rgb[((size_t)y * w + (size_t)x) * 3];
            if (colortype == 0) { int g = sample(x, y, 0); px[0] = px[1] = px[2] = (uint8_t)g; }
            else if (colortype == 2) { px[0] = (uint8_t)sample(x, y, 0); px[1] = (uint8_t)sample(x, y, 1); px[2] = (uint8_t)sample(x, y, 2); }
            else if (colortype == 3) {
                int idx = sample(x, y, 0);
                if ((size_t)idx * 3 + 2 < palette.size()) { px[0] = palette[(size_t)idx * 3]; px[1] = palette[(size_t)idx * 3 + 1]; px[2] = palette[(size_t)idx * 3 + 2]; }
            } else if (colortype == 4) { int g = sample(x, y, 0); px[0] = px[1] = px[2] = (uint8_t)g; }
            else if (colortype == 6) { px[0] = (uint8_t)sample(x, y, 0); px[1] = (uint8_t)sample(x, y, 1); px[2] = (uint8_t)sample(x, y, 2); }
        }
    }
    return true;
}

bool decode_bmp(const std::vector<uint8_t>& f, ImagePixels& out, std::string& err,
                int max_lado, long long max_pixels) {
    if (f.size() < 54 || f[0] != 'B' || f[1] != 'M') { err = "BMP sem assinatura valida."; return false; }
    auto le32 = [&](size_t o) { return (uint32_t)f[o] | ((uint32_t)f[o + 1] << 8) | ((uint32_t)f[o + 2] << 16) | ((uint32_t)f[o + 3] << 24); };
    auto le16 = [&](size_t o) { return (uint16_t)(f[o] | (f[o + 1] << 8)); };
    uint32_t data_off = le32(10);
    uint32_t header = le32(14);
    int32_t w = (int32_t)le32(18), h = (int32_t)le32(22);
    uint16_t planes = le16(26), bpp = le16(28);
    uint32_t comp = le32(30);
    if (header < 40 || planes != 1 || comp != 0 || (bpp != 24 && bpp != 32) || w <= 0 || h == 0) {
        err = "BMP nao suportado (esperava 24/32 bits, sem compressao).";
        return false;
    }
    bool top_down = h < 0;
    long long hh = top_down ? -(long long)h : h;  // sem overflow em INT_MIN
    if (w > max_lado || hh > max_lado ||
        (long long)w * hh > max_pixels) {
        err = "dimensoes do BMP fora do teto."; return false;
    }
    h = (int)hh;
    int bytes_pp = bpp / 8;
    size_t stride = ((size_t)w * (size_t)bytes_pp + 3) & ~(size_t)3;
    if ((size_t)data_off + stride * (size_t)h > f.size()) { err = "BMP truncado."; return false; }
    out.w = w; out.h = h;
    out.rgb.assign((size_t)w * h * 3, 0);
    for (int y = 0; y < h; ++y) {
        int sy = top_down ? y : (h - 1 - y);
        const uint8_t* row = &f[data_off + (size_t)sy * stride];
        for (int x = 0; x < w; ++x) {
            const uint8_t* p = row + (size_t)x * bytes_pp;
            uint8_t* px = &out.rgb[((size_t)y * w + (size_t)x) * 3];
            px[0] = p[2]; px[1] = p[1]; px[2] = p[0];  // BGR -> RGB
        }
    }
    return true;
}

bool decode_ppm(const std::vector<uint8_t>& f, ImagePixels& out, std::string& err,
                int max_lado, long long max_pixels) {
    if (f.size() < 3 || f[0] != 'P' || f[1] != '6') { err = "PPM sem assinatura P6."; return false; }
    size_t pos = 2;
    auto next_tok = [&](std::string& tok) -> bool {
        tok.clear();
        while (pos < f.size()) {
            char c = (char)f[pos];
            if (c == '#') { while (pos < f.size() && f[pos] != '\n') ++pos; continue; }
            if (std::isspace((unsigned char)c)) { if (!tok.empty()) { ++pos; return true; } ++pos; continue; }
            if (tok.size() >= 16) return false;  // numero absurdo no cabecalho
            tok += c; ++pos;
        }
        return !tok.empty();
    };
    std::string t;
    if (!next_tok(t)) { err = "PPM sem largura."; return false; }
    int w = std::atoi(t.c_str());
    if (!next_tok(t)) { err = "PPM sem altura."; return false; }
    int h = std::atoi(t.c_str());
    if (!next_tok(t)) { err = "PPM sem maxval."; return false; }
    int maxval = std::atoi(t.c_str());
    if (w <= 0 || h <= 0 || w > max_lado || h > max_lado ||
        (long long)w * h > max_pixels ||
        (maxval != 255 && maxval != 65535)) {
        err = "PPM invalido (dimensoes fora do teto ou maxval != 255/65535).";
        return false;
    }
    // next_tok() já consumiu o espaço depois do maxval: o raster
    // começa exatamente em `pos` (sem pular mais um byte).
    size_t need = (size_t)w * h * 3 * (maxval == 65535 ? 2 : 1);
    if (pos + need > f.size()) { err = "PPM truncado."; return false; }
    out.w = w; out.h = h;
    out.rgb.assign((size_t)w * h * 3, 0);
    if (maxval == 255) {
        std::memcpy(out.rgb.data(), &f[pos], (size_t)w * h * 3);
    } else {
        for (size_t i = 0; i < (size_t)w * h * 3; ++i) out.rgb[i] = f[pos + i * 2];  // byte alto
    }
    return true;
}

// Redimensiona (bilinear) + normaliza. Com pad=true, cabe a imagem em
// out_w x out_h preservando a proporção e preenche o resto com a cor
// de fundo do clip (122, 116, 104) — é o comportamento do
// preprocess_image/overview. Com pad=false, estica direto para
// out_w x out_h (PAD_NONE do llama.cpp #30261) — é o resize refinado
// do tiling, antes de cortar os tiles.
void resize_normalize(const ImagePixels& in, int out_w, int out_h, bool pad,
                      const float mean[3], const float stdv[3],
                      std::vector<float>& out) {
    out.assign((size_t)out_w * out_h * 3, 0.f);
    float pad_px[3];
    auto norm = [&](int r, int g, int b, float* px) {
        px[0] = (r / 255.f - mean[0]) / stdv[0];
        px[1] = (g / 255.f - mean[1]) / stdv[1];
        px[2] = (b / 255.f - mean[2]) / stdv[2];
    };
    norm(122, 116, 104, pad_px);
    for (int y = 0; y < out_h; ++y)
        for (int x = 0; x < out_w; ++x) {
            float* px = &out[((size_t)y * out_w + (size_t)x) * 3];
            px[0] = pad_px[0]; px[1] = pad_px[1]; px[2] = pad_px[2];
        }
    float s = pad ? std::min((float)out_w / in.w, (float)out_h / in.h) : 1.f;
    int rw = pad ? std::max(1, (int)std::nearbyint(in.w * s)) : out_w;
    int rh = pad ? std::max(1, (int)std::nearbyint(in.h * s)) : out_h;
    for (int y = 0; y < rh; ++y) {
        float sy = (y + 0.5f) * in.h / rh - 0.5f;
        int y0 = std::max(0, (int)std::floor(sy));
        int y1 = std::min(in.h - 1, y0 + 1);
        float fy = std::clamp(sy - y0, 0.f, 1.f);
        for (int x = 0; x < rw; ++x) {
            float sx = (x + 0.5f) * in.w / rw - 0.5f;
            int x0 = std::max(0, (int)std::floor(sx));
            int x1 = std::min(in.w - 1, x0 + 1);
            float fx = std::clamp(sx - x0, 0.f, 1.f);
            float acc[3] = {0, 0, 0};
            for (int c = 0; c < 3; ++c) {
                float v00 = in.rgb[((size_t)y0 * in.w + x0) * 3 + c];
                float v01 = in.rgb[((size_t)y0 * in.w + x1) * 3 + c];
                float v10 = in.rgb[((size_t)y1 * in.w + x0) * 3 + c];
                float v11 = in.rgb[((size_t)y1 * in.w + x1) * 3 + c];
                acc[c] = (v00 * (1 - fx) + v01 * fx) * (1 - fy) + (v10 * (1 - fx) + v11 * fx) * fy;
            }
            float* px = &out[((size_t)y * out_w + (size_t)x) * 3];
            px[0] = (acc[0] / 255.f - mean[0]) / stdv[0];
            px[1] = (acc[1] / 255.f - mean[1]) / stdv[1];
            px[2] = (acc[2] / 255.f - mean[2]) / stdv[2];
        }
    }
}

void image_mean_std(const MmprojInfo& m, float mean[3], float stdv[3]) {
    mean[0] = mean[1] = mean[2] = 0.5f;
    stdv[0] = stdv[1] = stdv[2] = 0.5f;
    if (m.vision.image_mean.size() == 3)
        for (int c = 0; c < 3; ++c) mean[c] = m.vision.image_mean[c];
    if (m.vision.image_std.size() == 3)
        for (int c = 0; c < 3; ++c) stdv[c] = m.vision.image_std[c] > 1e-6f ? m.vision.image_std[c] : 0.5f;
}

}  // namespace

void smart_resize_dims(int w, int h, int total_factor, int min_tokens,
                       int max_tokens, int& out_w, int& out_h) {
    // A conta do transformers (smart_resize): em double, com round
    // half-to-even (o round() do Python; std::nearbyint usa o modo de
    // arredondamento corrente, que por padrão é half-to-even). O
    // llama.cpp (#30261) trocou float por double aqui porque 31926
    // dos 16,7M tamanhos em [1,4096]^2 mudam de grade/thumbnail com
    // float — ex: 400x600 dá 384x608 (double) e não 416x608 (float).
    if (total_factor <= 0) total_factor = 32;
    if (min_tokens <= 0) min_tokens = 64;
    if (max_tokens <= 0) max_tokens = 256;
    double tf = (double)total_factor;
    auto round_by = [&](double x) {
        return std::max(total_factor, (int)std::nearbyint(x / tf) * total_factor);
    };
    auto ceil_by = [&](double x) {
        return std::max(total_factor, (int)std::ceil(x / tf) * total_factor);
    };
    auto floor_by = [&](double x) {
        return std::max(total_factor, (int)std::floor(x / tf) * total_factor);
    };
    double min_pixels = (double)min_tokens * tf * tf;
    double max_pixels = (double)max_tokens * tf * tf;
    int h_bar = round_by((double)h);
    int w_bar = round_by((double)w);
    if ((double)h_bar * w_bar > max_pixels) {
        double beta = std::sqrt((double)h * w / max_pixels);
        h_bar = floor_by(h / beta);
        w_bar = floor_by(w / beta);
    } else if ((double)h_bar * w_bar < min_pixels) {
        double beta = std::sqrt(min_pixels / ((double)h * w));
        h_bar = ceil_by(h * beta);
        w_bar = ceil_by(w * beta);
    }
    out_w = w_bar;
    out_h = h_bar;
}

bool decode_image(const std::string& path, ImagePixels& out, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "nao consegui abrir a imagem '" + path + "'."; return false; }
    // Teto de leitura do arquivo (foto real cabe folgado): nao
    // carrega arquivo gigante inteiro p/ so depois recusar.
    f.seekg(0, std::ios::end);
    std::streamoff tam = f.tellg();
    if (tam < 0 || tam > (std::streamoff)(64u << 20)) {
        err = "imagem grande demais (arquivo acima de 64 MiB).";
        return false;
    }
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> bytes((size_t)tam);
    if (tam > 0 && !f.read((char*)bytes.data(), tam)) {
        err = "nao consegui ler a imagem '" + path + "'.";
        return false;
    }
    return decode_image_bytes(bytes, out, err);
}

bool decode_image_bytes(const std::vector<uint8_t>& bytes, ImagePixels& out,
                        std::string& err, int max_lado,
                        long long max_pixels, bool permitir_parcial,
                        std::string* aviso) {
    if (aviso) aviso->clear();
    if (max_lado <= 0) max_lado = 8192;
    if (max_pixels <= 0) max_pixels = 16LL * 1024 * 1024;
    if (bytes.size() < 4) { err = "imagem muito pequena ou vazia."; return false; }
    if (bytes[0] == 0x89 && bytes[1] == 'P' && bytes[2] == 'N' && bytes[3] == 'G')
        return decode_png(bytes, out, err, max_lado, max_pixels);
    if (bytes[0] == 'B' && bytes[1] == 'M')
        return decode_bmp(bytes, out, err, max_lado, max_pixels);
    if (bytes[0] == 'P' && bytes[1] == '6')
        return decode_ppm(bytes, out, err, max_lado, max_pixels);
    if (bytes[0] == 0xFF && bytes[1] == 0xD8) {
        bool ok = decode_jpeg(bytes, out, err, max_lado, max_pixels,
                              permitir_parcial, nullptr);
        if (ok && !err.empty()) {  // parcial: aviso rotulado, nao falha
            if (aviso) *aviso = err;
            err.clear();
        }
        return ok;
    }
    err = "formato de imagem nao reconhecido (esperava PNG, JPEG, PPM ou BMP).";
    return false;
}

bool preprocess_image(const ImagePixels& in, const MmprojInfo& m,
                      std::vector<float>& out, int& out_w, int& out_h,
                      std::string& err) {
    int patch = m.vision.patch_size > 0 ? m.vision.patch_size : 16;
    int scale = m.vision.scale_factor > 1 ? m.vision.scale_factor : 1;
    int total_factor = patch * scale;  // 32 no LFM2 (16 x 2)
    // Smart resize do clip.cpp (PROJECTOR_TYPE_LFM2): mín. 64 e máx.
    // 256 tokens de imagem por vista (ou os valores do metadata do
    // mmproj, quando presentes); cada token cobre total_factor x
    // total_factor pixels.
    int min_tok = m.vision.min_image_tokens > 0 ? m.vision.min_image_tokens : 64;
    int max_tok = m.vision.max_image_tokens > 0 ? m.vision.max_image_tokens : 256;
    int w_bar = 0, h_bar = 0;
    smart_resize_dims(in.w, in.h, total_factor, min_tok, max_tok, w_bar, h_bar);
    float mean[3], stdv[3];
    image_mean_std(m, mean, stdv);
    resize_normalize(in, w_bar, h_bar, true, mean, stdv, out);
    out_w = w_bar;
    out_h = h_bar;
    (void)err;
    return true;
}

TileConfig tile_config_for(const MmprojInfo& m) {
    TileConfig cfg;
    int patch = m.vision.patch_size > 0 ? m.vision.patch_size : 16;
    int scale = m.vision.scale_factor > 1 ? m.vision.scale_factor : 1;
    int tf = patch * scale;
    cfg.min_tiles = m.vision.min_tiles;
    cfg.max_tiles = m.vision.max_tiles;
    cfg.tile_size = m.vision.tile_size;
    cfg.tolerance = m.vision.max_pixels_tolerance;
    cfg.min_tokens = m.vision.min_image_tokens;
    cfg.max_tokens = m.vision.max_image_tokens;
    if (cfg.min_tiles < 1) cfg.min_tiles = 1;
    if (cfg.max_tiles < cfg.min_tiles) cfg.max_tiles = cfg.min_tiles;
    if (cfg.tile_size < tf) cfg.tile_size = tf;
    if (cfg.tolerance <= 0.f) cfg.tolerance = 2.0f;
    if (cfg.min_tokens <= 0) cfg.min_tokens = 64;
    if (cfg.max_tokens <= 0) cfg.max_tokens = 256;
    if (cfg.max_tokens < cfg.min_tokens) cfg.max_tokens = cfg.min_tokens;
    return cfg;
}

TilePlan plan_lfm2_tiling(int w, int h, int patch, int scale, const TileConfig& cfg) {
    TilePlan p;
    if (w <= 0 || h <= 0 || patch <= 0) return p;
    int s = scale > 1 ? scale : 1;
    int tf = patch * s;
    TileConfig c = cfg;
    if (c.min_tiles < 1) c.min_tiles = 1;
    if (c.max_tiles < c.min_tiles) c.max_tiles = c.min_tiles;
    if (c.tile_size < tf) c.tile_size = tf;
    if (c.tolerance <= 0.f) c.tolerance = 2.0f;
    if (c.min_tokens <= 0) c.min_tokens = 64;
    if (c.max_tokens <= 0) c.max_tokens = 256;
    if (c.max_tokens < c.min_tokens) c.max_tokens = c.min_tokens;

    smart_resize_dims(w, h, tf, c.min_tokens, c.max_tokens, p.overview_w, p.overview_h);
    auto tokens = [&](int iw, int ih) {
        int pw = iw / patch, ph = ih / patch;
        if (pw <= 0 || ph <= 0) return 0;
        return ((pw + s - 1) / s) * ((ph + s - 1) / s);  // ceil, como o transformers
    };
    p.overview_tokens = tokens(p.overview_w, p.overview_h);
    p.tile_tokens = tokens(c.tile_size, c.tile_size);
    p.total_tokens = p.overview_tokens;

    // _is_image_too_large (transformers): h_bar/w_bar com
    // round_by_factor e piso em patch (não em total_factor).
    auto round_by = [&](int x) {
        return std::max(patch, (int)std::nearbyint((double)x / tf) * tf);
    };
    double max_px = (double)c.max_tokens * patch * patch * s * s * (double)c.tolerance;
    bool too_large = (double)round_by(h) * (double)round_by(w) > max_px;
    // do_image_splitting=false vira min=max=1 no llama.cpp: sem tiling.
    if (!too_large || (c.min_tiles == 1 && c.max_tiles == 1) || p.tile_tokens <= 0)
        return p;

    // Grade: aspecto mais próximo entre as grades (cols, rows) com
    // min..max tiles (transformers find_closest_aspect_ratio, em
    // double; desempate pela área, como o Python).
    struct Ratio { int w, h; };
    std::vector<Ratio> ratios;
    for (int n = c.min_tiles; n <= c.max_tiles; ++n)
        for (int gw = 1; gw <= n; ++gw)
            for (int gh = 1; gh <= n; ++gh)
                if (gw * gh >= c.min_tiles && gw * gh <= c.max_tiles) {
                    bool found = false;
                    for (auto& r : ratios)
                        if (r.w == gw && r.h == gh) { found = true; break; }
                    if (!found) ratios.push_back({gw, gh});
                }
    std::stable_sort(ratios.begin(), ratios.end(),
                     [](const Ratio& a, const Ratio& b) { return a.w * a.h < b.w * b.h; });
    double aspect = (double)w / (double)h;
    double best_diff = 1e300;
    double area = (double)w * (double)h;
    int bw = 1, bh = 1;
    for (auto& r : ratios) {
        double tra = (double)r.w / (double)r.h;
        double diff = std::fabs(aspect - tra);
        if (diff < best_diff) {
            best_diff = diff;
            bw = r.w; bh = r.h;
        } else if (diff == best_diff) {
            double target_area = (double)c.tile_size * (double)c.tile_size * r.w * r.h;
            if (area > 0.5 * target_area) { bw = r.w; bh = r.h; }
        }
    }
    p.tiled = true;
    p.grid_cols = bw;
    p.grid_rows = bh;
    p.refined_w = c.tile_size * bw;
    p.refined_h = c.tile_size * bh;
    p.total_tokens = p.tile_tokens * bw * bh + p.overview_tokens;
    return p;
}

bool preprocess_image_tiled(const ImagePixels& in, const MmprojInfo& m,
                            const TileConfig& cfg,
                            std::vector<ImageView>& views, std::string& err) {
    int patch = m.vision.patch_size > 0 ? m.vision.patch_size : 16;
    int scale = m.vision.scale_factor > 1 ? m.vision.scale_factor : 1;
    TilePlan plan = plan_lfm2_tiling(in.w, in.h, patch, scale, cfg);
    // Thumbnail: o smart resize (igual ao preprocess_image).
    std::vector<float> norm;
    int ow = 0, oh = 0;
    if (!preprocess_image(in, m, norm, ow, oh, err)) return false;
    views.clear();
    if (plan.tiled) {
        // Imagem refinada: estica (sem pad) para a grade e corta os
        // tiles em ordem de linha (llama.cpp #30261: PAD_NONE).
        float mean[3], stdv[3];
        image_mean_std(m, mean, stdv);
        std::vector<float> refined;
        resize_normalize(in, plan.refined_w, plan.refined_h, false, mean, stdv, refined);
        int ts = plan.refined_w / plan.grid_cols;  // tile_size saneado do plano
        for (int row = 0; row < plan.grid_rows; ++row) {
            for (int col = 0; col < plan.grid_cols; ++col) {
                ImageView v;
                v.w = ts; v.h = ts;
                v.row = row + 1; v.col = col + 1;
                v.thumbnail = false;
                v.norm.assign((size_t)ts * ts * 3, 0.f);
                for (int y = 0; y < ts; ++y)
                    for (int x = 0; x < ts; ++x) {
                        int sx = col * ts + x, sy = row * ts + y;
                        const float* src = &refined[((size_t)sy * plan.refined_w + (size_t)sx) * 3];
                        float* dst = &v.norm[((size_t)y * ts + (size_t)x) * 3];
                        dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2];
                    }
                views.push_back(std::move(v));
            }
        }
    }
    ImageView thumb;
    thumb.norm = std::move(norm);
    thumb.w = ow; thumb.h = oh;
    thumb.thumbnail = true;
    views.push_back(std::move(thumb));
    return true;
}

std::vector<float> pixel_unshuffle(const std::vector<float>& tokens,
                                   int w_patches, int h_patches,
                                   int embd, int scale) {
    if (scale <= 1) return tokens;
    int w2 = (w_patches + scale - 1) / scale;
    int h2 = (h_patches + scale - 1) / scale;
    std::vector<float> out((size_t)w2 * h2 * embd * scale * scale, 0.f);
    for (int y = 0; y < h_patches; ++y) {
        for (int x = 0; x < w_patches; ++x) {
            int xo = x / scale, yo = y / scale;
            int rx = x % scale, ry = y % scale;
            size_t src = ((size_t)y * w_patches + (size_t)x) * embd;
            size_t dst_base = ((size_t)yo * w2 + (size_t)xo) * (size_t)embd * scale * scale;
            size_t dst_off = (size_t)ry * scale * embd + (size_t)rx * embd;
            for (int e = 0; e < embd; ++e) out[dst_base + dst_off + (size_t)e] = tokens[src + (size_t)e];
        }
    }
    return out;
}

// -----------------------------------------------------------------------------
// VisionEncoder
// -----------------------------------------------------------------------------

bool VisionEncoder::dequant_small(const TensorInfo* t, std::vector<float>& out) {
    if (!t) { out.clear(); return true; }
    auto dq = get_dequant(t->type);
    if (!dq) return false;
    out.assign((size_t)t->n_elements, 0.f);
    dq(t->data, out.data(), (int64_t)t->n_elements);
    return true;
}

void VisionEncoder::matmul_batch(float* out, const float* x, int n_tokens,
                                 const TensorInfo& t, int n_in, int n_out,
                                 const float* bias) {
    auto dq = get_dequant(t.type);
    if (!dq) { std::memset(out, 0, (size_t)n_tokens * n_out * sizeof(float)); return; }
    // Dequantiza a matriz UMA vez (ordem GGUF: linha = saída).
    scratch_.assign((size_t)n_out * n_in, 0.f);
    dq(t.data, scratch_.data(), (int64_t)t.n_elements);
    const float* W = scratch_.data();
    auto body = [&](int tok) {
        const float* xt = x + (size_t)tok * n_in;
        float* ot = out + (size_t)tok * n_out;
        for (int o = 0; o < n_out; ++o) {
            float acc = dot_f32_simd(W + (size_t)o * n_in, xt, n_in);
            ot[o] = acc + (bias ? bias[o] : 0.f);
        }
    };
    if (n_tokens > 1) global_pool().parallel_for(n_tokens, body);
    else body(0);
}

void VisionEncoder::layernorm_vec(float* o, const float* x, const float* w,
                                  const float* b, int n, float eps) {
    float mean = 0.f;
    for (int i = 0; i < n; ++i) mean += x[i];
    mean /= n;
    float var = 0.f;
    for (int i = 0; i < n; ++i) { float d = x[i] - mean; var += d * d; }
    var /= n;
    float inv = 1.0f / std::sqrt(var + eps);
    for (int i = 0; i < n; ++i)
        o[i] = (x[i] - mean) * inv * (w ? w[i] : 1.0f) + (b ? b[i] : 0.f);
}

bool VisionEncoder::load_torre(GgufFile& g, const MmprojInfo& info, std::string& err) {
    if (info.projector_type != "lfm2") {
        err = "encoder de visao so implementado para a torre do projetor 'lfm2' (SigLIP2); "
              "este arquivo e do tipo '" + info.projector_type + "'.";
        return false;
    }
    // Estado limpo: recarregar nao pode herdar projetor/dims do load
    // anterior (torre sozinha tem llm_hidden 0 e tem_projetor false).
    g_ = &g;
    embd_ = info.vision.embedding_length;
    ff_ = info.vision.feed_forward_length;
    heads_ = info.vision.head_count;
    layers_ = info.vision.block_count;
    patch_ = info.vision.patch_size;
    proj_dim_ = 0;
    proj_hidden_ = 0;
    scale_ = info.vision.scale_factor > 1 ? info.vision.scale_factor : 1;
    feature_layer_ = info.vision.feature_layer;
    eps_ = info.vision.eps > 0 ? info.vision.eps : 1e-6f;
    mm_norm_w_ = mm_norm_b_ = mm1_ = mm1_b_ = mm2_ = mm2_b_ = nullptr;
    mm_norm_w_f_.clear();
    mm_norm_b_f_.clear();
    if (embd_ <= 0 || ff_ <= 0 || heads_ <= 0 || layers_ <= 0 || patch_ <= 0) {
        err = "configuracao de visao incompleta (camadas/hidden/FF/heads/patch).";
        return false;
    }
    auto need = [&](const char* name) -> const TensorInfo* {
        const TensorInfo* t = g.tensor(name);
        if (!t) err = std::string("falta o tensor '") + name + "' no arquivo do encoder.";
        return t;
    };
    patch_w_ = need("v.patch_embd.weight"); if (!patch_w_) return false;
    patch_b_ = g.tensor("v.patch_embd.bias");
    pos_ = need("v.position_embd.weight"); if (!pos_) return false;
    post_ln_w_ = g.tensor("v.post_ln.weight");
    post_ln_b_ = g.tensor("v.post_ln.bias");
    layers_vec_.assign((size_t)layers_, Layer{});
    for (int i = 0; i < layers_; ++i) {
        std::string p = "v.blk." + std::to_string(i) + ".";
        Layer& L = layers_vec_[(size_t)i];
        L.q = need((p + "attn_q.weight").c_str()); if (!L.q) return false;
        L.k = need((p + "attn_k.weight").c_str()); if (!L.k) return false;
        L.v = need((p + "attn_v.weight").c_str()); if (!L.v) return false;
        L.o = need((p + "attn_out.weight").c_str()); if (!L.o) return false;
        L.q_b = g.tensor(p + "attn_q.bias");
        L.k_b = g.tensor(p + "attn_k.bias");
        L.v_b = g.tensor(p + "attn_v.bias");
        L.o_b = g.tensor(p + "attn_out.bias");
        L.ln1_w = need((p + "ln1.weight").c_str()); if (!L.ln1_w) return false;
        L.ln1_b = g.tensor(p + "ln1.bias");
        L.ln2_w = need((p + "ln2.weight").c_str()); if (!L.ln2_w) return false;
        L.ln2_b = g.tensor(p + "ln2.bias");
        L.up = need((p + "ffn_up.weight").c_str()); if (!L.up) return false;
        L.down = need((p + "ffn_down.weight").c_str()); if (!L.down) return false;
        L.up_b = g.tensor(p + "ffn_up.bias");
        L.down_b = g.tensor(p + "ffn_down.bias");
        if (!dequant_small(L.ln1_w, L.ln1w) || !dequant_small(L.ln1_b, L.ln1b) ||
            !dequant_small(L.ln2_w, L.ln2w) || !dequant_small(L.ln2_b, L.ln2b)) {
            err = "nao consegui dequantizar as normas da camada " + std::to_string(i) + ".";
            return false;
        }
    }
    if (!dequant_small(patch_w_, patch_w_f_) || !dequant_small(patch_b_, patch_b_f_) ||
        !dequant_small(pos_, pos_f_) || !dequant_small(post_ln_w_, post_ln_w_f_) ||
        !dequant_small(post_ln_b_, post_ln_b_f_)) {
        err = "nao consegui dequantizar tensores pequenos do encoder.";
        return false;
    }
    return true;
}

bool VisionEncoder::load(GgufFile& g, const MmprojInfo& info, std::string& err) {
    // Torre primeiro; o projetor mm.* entra por cima. Se o projetor
    // falhar, o encoder fica so com a torre (tem_projetor() == false)
    // e encode() recusa apontando encode_cru(), em vez de fingir.
    if (!load_torre(g, info, err)) return false;
    if (info.vision.projection_dim <= 0) {
        err = "mmproj sem clip.vision.projection_dim (dimensao de saida do projetor).";
        return false;
    }
    auto need = [&](const char* name) -> const TensorInfo* {
        const TensorInfo* t = g.tensor(name);
        if (!t) err = std::string("falta o tensor '") + name + "' no mmproj.";
        return t;
    };
    // Norma de entrada do projetor (mm.input_norm): OPCIONAL (1.5.3).
    // O mmproj OFICIAL do LFM2.5-VL-450M (LiquidAI, 201 tensores,
    // 98 MB) NÃO tem mm.input_norm.weight nem .bias — os únicos
    // tensores mm.* dele são mm.1.bias, mm.1.weight, mm.2.bias e
    // mm.2.weight. Conferido lendo o cabeçalho GGUF do arquivo
    // real (só o cabeçalho, com os nomes dos 201 tensores): não
    // há nenhum tensor com "norm" no nome. O nome GGUF é esse
    // mesmo (llama.cpp TN_MM_INP_NORM, tools/mtmd/clip-impl.h;
    // convert_hf_to_gguf.py mapeia multi_modal_projector.layer_norm
    // para ele) — não há outro nome para procurar. O llama.cpp
    // atual (mtmd_graph_siglip::build) diz "in LFM2-VL input norm
    // is optional": só aplica a norma quando o tensor existe; sem
    // ele, pula a normalização (é o forward do transformers com
    // projector_use_layernorm=False). O luna antigo exigia o tensor
    // e parava o describe no mmproj real do Sergio com "falta o
    // tensor 'mm.input_norm.weight' no mmproj".
    // Quando o tensor EXISTE mas tem o tamanho errado, aí sim é
    // problema: recusa (a norma cobre os E*scale^2 canais depois
    // do pixel-unshuffle, igual à entrada do mm.1).
    const TensorInfo* mm_norm_w = g.tensor("mm.input_norm.weight");
    const TensorInfo* mm_norm_b = g.tensor("mm.input_norm.bias");
    if (mm_norm_w && mm_norm_w->n_elements != (size_t)embd_ * scale_ * scale_) {
        err = "mm.input_norm.weight com tamanho errado no mmproj (esperava embedding_length*scale^2 = " +
              std::to_string((int64_t)embd_ * scale_ * scale_) + ").";
        return false;
    }
    if (mm_norm_b && mm_norm_b->n_elements != (size_t)embd_ * scale_ * scale_) {
        err = "mm.input_norm.bias com tamanho errado no mmproj (esperava embedding_length*scale^2 = " +
              std::to_string((int64_t)embd_ * scale_ * scale_) + ").";
        return false;
    }
    const TensorInfo* mm1 = need("mm.1.weight"); if (!mm1) return false;
    const TensorInfo* mm1_b = g.tensor("mm.1.bias");
    const TensorInfo* mm2 = need("mm.2.weight"); if (!mm2) return false;
    const TensorInfo* mm2_b = g.tensor("mm.2.bias");
    if (mm1->n_dims < 2 || mm2->n_dims < 2) { err = "mm.1/mm.2 com dims erradas."; return false; }
    // Dims GGUF [entrada, saida]: mm.1 consome as features cruas
    // (embedding_length*scale^2) e mm.2 entrega a projection_dim.
    if ((int64_t)mm1->dims[0] != (int64_t)feature_dim()) {
        err = "entrada do projetor (mm.1) nao bate com embedding_length*scale^2.";
        return false;
    }
    if ((int)mm2->dims[1] != info.vision.projection_dim) {
        err = "saida do projetor (mm.2) nao bate com clip.vision.projection_dim.";
        return false;
    }
    if (mm2->dims[0] != mm1->dims[1]) {
        err = "mm.2 nao consome a saida do mm.1 (dims do projetor inconsistentes).";
        return false;
    }
    std::vector<float> norm_w_f, norm_b_f;
    if (!dequant_small(mm_norm_w, norm_w_f) || !dequant_small(mm_norm_b, norm_b_f)) {
        err = "nao consegui dequantizar a norma de entrada do projetor.";
        return false;
    }
    // So agora o projetor passa a existir para encode().
    mm_norm_w_ = mm_norm_w;
    mm_norm_b_ = mm_norm_b;
    mm_norm_w_f_ = std::move(norm_w_f);
    mm_norm_b_f_ = std::move(norm_b_f);
    mm1_ = mm1;
    mm1_b_ = mm1_b;
    mm2_ = mm2;
    mm2_b_ = mm2_b;
    proj_hidden_ = (int)mm1->dims[1];
    proj_dim_ = info.vision.projection_dim;
    return true;
}


int VisionEncoder::n_tokens_for(int w, int h) const {
    if (patch_ <= 0) return -1;
    int pw = w / patch_, ph = h / patch_;
    if (pw <= 0 || ph <= 0) return -1;
    int s = scale_ > 1 ? scale_ : 1;
    // ceil: o pixel-unshuffle completa a borda com zeros, então um
    // resto de patch ainda vira um token (o transformers usa ceil no
    // _compute_tokens_per_tile). Antes era divisão inteira (floor) e
    // n_tokens_for() discordava do encode() para tamanhos não
    // múltiplos de patch*scale.
    return ((pw + s - 1) / s) * ((ph + s - 1) / s);
}

bool VisionEncoder::encode_cru(const std::vector<float>& norm_img, int w, int h,
                           std::vector<float>& out_tokens, std::string& err) {
    if (!g_ || embd_ <= 0) { err = "encoder nao carregado (chame load_torre() ou load() antes)."; return false; }
    int pw = w / patch_, ph = h / patch_;
    if (pw <= 0 || ph <= 0 || w % patch_ != 0 || h % patch_ != 0) {
        err = "imagem pre-processada com tamanho nao multiplo do patch (" + std::to_string(patch_) + ").";
        return false;
    }
    int T = pw * ph;
    int E = embd_;
    int hd = E / heads_;
    if (hd * heads_ != E) { err = "embedding_length nao e multiplo de head_count."; return false; }

    // 1) Patch embedding: conv 16x16 stride 16. Peso GGUF
    // [patch, patch, 3, E]: indice ((e*3 + c)*P + dy)*P + dx.
    std::vector<float> x((size_t)T * E, 0.f);
    {
        auto body = [&](int p) {
            int py = p / pw, px = p % pw;
            float* out = &x[(size_t)p * E];
            for (int e = 0; e < E; ++e) {
                float acc = patch_b_f_.empty() ? 0.f : patch_b_f_[(size_t)e];
                for (int c = 0; c < 3; ++c)
                    for (int dy = 0; dy < patch_; ++dy)
                        for (int dx = 0; dx < patch_; ++dx) {
                            float pxv = norm_img[(((size_t)(py * patch_ + dy) * w + (size_t)(px * patch_ + dx)) * 3) + (size_t)c];
                            float wgt = patch_w_f_[(((size_t)e * 3 + (size_t)c) * patch_ + (size_t)dy) * patch_ + (size_t)dx];
                            acc += pxv * wgt;
                        }
                out[e] = acc;
            }
        };
        if (T > 1) global_pool().parallel_for(T, body);
        else body(0);
    }

    // 2) Posição: soma o embedding aprendido (interpola bilinearmente
    // quando o nº de patches difere do guardado no arquivo; para a
    // imagem 256 do LFM2.5-VL é identidade).
    {
        int n_pos = pos_f_.empty() ? 0 : (int)(pos_f_.size() / (size_t)E);
        if (n_pos == T) {
            for (int p = 0; p < T; ++p)
                for (int e = 0; e < E; ++e) x[(size_t)p * E + e] += pos_f_[(size_t)p * E + e];
        } else if (n_pos > 0) {
            int side = (int)std::sqrt((double)n_pos);
            if (side * side != n_pos) { err = "position_embd com nº de posicoes nao quadrado."; return false; }
            for (int py = 0; py < ph; ++py) {
                for (int px = 0; px < pw; ++px) {
                    float sx = (px + 0.5f) * side / pw - 0.5f;
                    float sy = (py + 0.5f) * side / ph - 0.5f;
                    int x0 = std::clamp((int)std::floor(sx), 0, side - 1);
                    int x1 = std::clamp(x0 + 1, 0, side - 1);
                    int y0 = std::clamp((int)std::floor(sy), 0, side - 1);
                    int y1 = std::clamp(y0 + 1, 0, side - 1);
                    float fx = std::clamp(sx - x0, 0.f, 1.f);
                    float fy = std::clamp(sy - y0, 0.f, 1.f);
                    int p = py * pw + px;
                    for (int e = 0; e < E; ++e) {
                        float v00 = pos_f_[((size_t)y0 * side + x0) * E + e];
                        float v01 = pos_f_[((size_t)y0 * side + x1) * E + e];
                        float v10 = pos_f_[((size_t)y1 * side + x0) * E + e];
                        float v11 = pos_f_[((size_t)y1 * side + x1) * E + e];
                        x[(size_t)p * E + e] += (v00 * (1 - fx) + v01 * fx) * (1 - fy) + (v10 * (1 - fx) + v11 * fx) * fy;
                    }
                }
            }
        } else {
            err = "position_embd vazio no mmproj.";
            return false;
        }
    }

    std::vector<float> h1((size_t)T * E), q((size_t)T * E), k((size_t)T * E), v((size_t)T * E);
    std::vector<float> attn((size_t)T * E), h2((size_t)T * E), up((size_t)T * ff_), down((size_t)T * E);
    std::vector<float> scores((size_t)heads_ * T * T);
    auto gelu_tanh = [](float x) {
        return 0.5f * x * (1.f + std::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
    };

    int last_layer = layers_ - 1;
    if (feature_layer_ >= 0 && feature_layer_ < layers_) last_layer = feature_layer_;
    for (int li = 0; li <= last_layer; ++li) {
        Layer& L = layers_vec_[(size_t)li];
        // --- atenção (pre-LN) ---
        for (int t = 0; t < T; ++t)
            layernorm_vec(&h1[(size_t)t * E], &x[(size_t)t * E],
                          L.ln1w.empty() ? nullptr : L.ln1w.data(),
                          L.ln1b.empty() ? nullptr : L.ln1b.data(), E, eps_);
        std::vector<float> qb, kb, vb, ob;
        if (L.q_b) dequant_small(L.q_b, qb);
        if (L.k_b) dequant_small(L.k_b, kb);
        if (L.v_b) dequant_small(L.v_b, vb);
        if (L.o_b) dequant_small(L.o_b, ob);
        matmul_batch(q.data(), h1.data(), T, *L.q, E, E, qb.empty() ? nullptr : qb.data());
        matmul_batch(k.data(), h1.data(), T, *L.k, E, E, kb.empty() ? nullptr : kb.data());
        matmul_batch(v.data(), h1.data(), T, *L.v, E, E, vb.empty() ? nullptr : vb.data());
        float scale = 1.0f / std::sqrt((float)hd);
        // Atenção bidirecional (ViT vê todos os patches).
        {
            auto body = [&](int ht) {
                int head = ht / T, t = ht % T;
                const float* qh = &q[(size_t)t * E + (size_t)head * hd];
                float* scores_t = &scores[((size_t)head * T + t) * T];
                float mx = -1e30f;
                for (int s = 0; s < T; ++s) {
                    const float* kh = &k[(size_t)s * E + (size_t)head * hd];
                    float sc = dot_f32_simd(qh, kh, hd) * scale;
                    scores_t[s] = sc;
                    if (sc > mx) mx = sc;
                }
                float sum = 0.f;
                for (int s = 0; s < T; ++s) { scores_t[s] = std::exp(scores_t[s] - mx); sum += scores_t[s]; }
                float inv = 1.f / sum;
                float* oh = &attn[(size_t)t * E + (size_t)head * hd];
                for (int d = 0; d < hd; ++d) oh[d] = 0.f;
                for (int s = 0; s < T; ++s) {
                    const float* vh = &v[(size_t)s * E + (size_t)head * hd];
                    float wgt = scores_t[s] * inv;
                    for (int d = 0; d < hd; ++d) oh[d] += wgt * vh[d];
                }
            };
            global_pool().parallel_for(heads_ * T, body);
        }
        matmul_batch(h1.data(), attn.data(), T, *L.o, E, E, ob.empty() ? nullptr : ob.data());
        for (size_t i = 0; i < x.size(); ++i) x[i] += h1[i];
        // --- FFN (pre-LN, GELU tanh — SigLIP2: gelu_pytorch_tanh) ---
        for (int t = 0; t < T; ++t)
            layernorm_vec(&h2[(size_t)t * E], &x[(size_t)t * E],
                          L.ln2w.empty() ? nullptr : L.ln2w.data(),
                          L.ln2b.empty() ? nullptr : L.ln2b.data(), E, eps_);
        std::vector<float> ub, db;
        if (L.up_b) dequant_small(L.up_b, ub);
        if (L.down_b) dequant_small(L.down_b, db);
        matmul_batch(up.data(), h2.data(), T, *L.up, E, ff_, ub.empty() ? nullptr : ub.data());
        for (auto& val : up) val = gelu_tanh(val);
        matmul_batch(down.data(), up.data(), T, *L.down, ff_, E, db.empty() ? nullptr : db.data());
        for (size_t i = 0; i < x.size(); ++i) x[i] += down[i];
    }

    // 3) Norm final do encoder.
    if (post_ln_w_) {
        for (int t = 0; t < T; ++t)
            layernorm_vec(&x[(size_t)t * E], &x[(size_t)t * E],
                          post_ln_w_f_.empty() ? nullptr : post_ln_w_f_.data(),
                          post_ln_b_f_.empty() ? nullptr : post_ln_b_f_.data(), E, eps_);
    }

    // 4) Pixel-unshuffle x2 (clip.cpp LFM2).
    std::vector<float> merged = pixel_unshuffle(x, pw, ph, E, scale_);
    int n_tok = (int)(merged.size() / ((size_t)E * scale_ * scale_));
    int E4 = E * scale_ * scale_;

    out_tokens = merged;
    return true;
}

bool VisionEncoder::encode(const std::vector<float>& norm_img, int w, int h,
                           std::vector<float>& out_tokens, std::string& err) {
    if (!tem_projetor()) {
        err = "encoder sem projetor (so a torre foi carregada, ex. arquivo "
              "luna-encoder): encode() precisa dos tensores mm.* de um "
              "mmproj. Use encode_cru() para as features cruas "
              "(feature_dim) e projete com um projetor externo treinado.";
        return false;
    }
    std::vector<float> merged;
    if (!encode_cru(norm_img, w, h, merged, err)) return false;
    int E4 = feature_dim();
    int n_tok = E4 > 0 ? (int)(merged.size() / (size_t)E4) : 0;

    // Projetor MLP: LayerNorm de entrada SÓ quando o mmproj tem
    // mm.input_norm (opcional, 1.5.3 — o mmproj oficial do 450M não
    // tem; o llama.cpp pula a normalização nesse caso, e o luna faz
    // o mesmo). Depois: mm.1 + bias, GELU (erf, como o ggml_gelu do
    // clip), mm.2 + bias.
    std::vector<float> proj_in = merged;
    if (mm_norm_w_) {
        for (int t = 0; t < n_tok; ++t)
            layernorm_vec(&proj_in[(size_t)t * E4], &proj_in[(size_t)t * E4],
                          mm_norm_w_f_.empty() ? nullptr : mm_norm_w_f_.data(),
                          mm_norm_b_f_.empty() ? nullptr : mm_norm_b_f_.data(), E4, 1e-5f);
    }
    std::vector<float> mm1_b, mm2_b;
    if (mm1_b_) dequant_small(mm1_b_, mm1_b);
    if (mm2_b_) dequant_small(mm2_b_, mm2_b);
    std::vector<float> mid((size_t)n_tok * proj_hidden_);
    matmul_batch(mid.data(), proj_in.data(), n_tok, *mm1_, E4, proj_hidden_,
                 mm1_b.empty() ? nullptr : mm1_b.data());
    for (auto& val : mid) val = 0.5f * val * (1.f + std::erf(val / 1.4142135623730951f));
    out_tokens.assign((size_t)n_tok * proj_dim_, 0.f);
    matmul_batch(out_tokens.data(), mid.data(), n_tok, *mm2_, proj_hidden_, proj_dim_,
                 mm2_b.empty() ? nullptr : mm2_b.data());
    return true;
}

}  // namespace luna
