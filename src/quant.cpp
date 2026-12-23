// Dequantização de todos os tipos GGML/GGUF do llama.cpp atual.
//
// Fontes (llama.cpp master, consultado em 2026-12-05):
//   - ggml/src/ggml-quants.c: dequantize_row_q1_0, q2_0, q4_0, q4_1, q5_0,
//     q5_1, q8_0, mxfp4, nvfp4, f8_e4m3, q2_K, q3_K, q4_K, q8_K, iq4_nl,
//     iq4_xs, iq2_xxs, iq2_xs, iq2_s, iq3_xxs, iq3_s, iq1_s, iq1_m,
//     tq1_0, tq2_0
//     (e os quantizadores de referência, usados para
//     conferir Q8_1, MXFP4 e NVFP4, que não têm dequantize_row próprio
//     no ggml — ver os comentários em cada função).
//   - ggml/src/ggml-common.h: layouts dos blocos, kvalues_iq4nl e
//     kvalues_fp4 (valores E2M1 dobrados, usados por MXFP4 e NVFP4).
//   - Grades IQ1/IQ2/IQ3 (iq1s_grid, iq2xxs_grid, iq2xs_grid, iq2s_grid,
//     iq3xxs_grid, iq3s_grid): src/iq_codebooks.h, com a proveniência e
//     a licença MIT do ggml; forma compactada da especificação ONNX
//     DequantizePacked (origem fixada no GGML da8e2a54...), conferida
//     contra as fórmulas de dequantize_row_iq* do ggml-quants.c.
//   - Formatos FP8 E4M3 / UE4M3 / E8M0: especificação OCP de
//     microscaling (MX v1.0); o ggml devolve UE4M3 * 0.5 para combinar
//     com kvalues_fp4 (ver ue4m3_to_fp32 abaixo).
//
// Regras que valem para TODAS as funções aqui:
//   - n pode não ser múltiplo do bloco: a cauda é dequantizada sem
//     escrever além de n (o ggml assume k % bloco == 0; o luna não).
//   - Nenhuma função lê além do bloco que está dequantizando.
//   - Tipos reconhecidos mas sem dequantização (variantes de GPU,
//     tipos removidos) NÃO entram aqui: ficam na tabela com
//     deq == nullptr e um motivo em pt-BR, e o carregador recusa o
//     modelo com esse motivo em vez de ler os bytes como outro tipo.
#include "luna/quant.h"
#include "iq_codebooks.h"
#include <cstring>
#include <cmath>
#include <limits>
#include <unordered_map>

namespace luna {

// ---------------------------------------------------------------------------
// Layouts de bloco (ggml/src/ggml-common.h). A ordem dos campos é a do
// arquivo GGUF: trocar dois campos aqui é ler o tensor errado.
// ---------------------------------------------------------------------------
struct block_q1_0  { uint16_t d; uint8_t qs[16]; };
struct block_q2_0  { uint16_t d; uint8_t qs[16]; };
struct block_q4_0  { uint16_t d; uint8_t qs[16]; };
struct block_q4_1  { uint16_t d, m; uint8_t qs[16]; };
struct block_q5_0  { uint16_t d; uint8_t qh[4]; uint8_t qs[16]; };
struct block_q5_1  { uint16_t d, m; uint8_t qh[4]; uint8_t qs[16]; };
struct block_q8_0  { uint16_t d; int8_t qs[32]; };
struct block_q8_1  { uint16_t d, s; int8_t qs[32]; };
struct block_q2_K  { uint8_t scales[16]; uint8_t qs[64]; uint16_t d, dmin; };
struct block_q3_K  { uint8_t hmask[32]; uint8_t qs[64]; uint8_t scales[12]; uint16_t d; };
struct block_q4_K  { uint16_t d, dmin; uint8_t scales[12]; uint8_t qs[128]; };
struct block_q5_K  { uint16_t d, dmin; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; };
struct block_q6_K  { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; uint16_t d; };
struct block_q8_K  { float d; int8_t qs[256]; int16_t bsums[16]; };
struct block_iq4_nl{ uint16_t d; uint8_t qs[16]; };
struct block_iq4_xs{ uint16_t d; uint16_t scales_h; uint8_t scales_l[4]; uint8_t qs[128]; };
struct block_iq2_xxs{ uint16_t d; uint16_t qs[32]; };
struct block_iq2_xs { uint16_t d; uint16_t qs[32]; uint8_t scales[8]; };
struct block_iq2_s  { uint16_t d; uint8_t qs[64]; uint8_t qh[8]; uint8_t scales[8]; };
struct block_iq3_xxs{ uint16_t d; uint8_t qs[96]; };
struct block_iq3_s  { uint16_t d; uint8_t qs[64]; uint8_t qh[8]; uint8_t signs[32]; uint8_t scales[4]; };
struct block_iq1_s  { uint16_t d; uint8_t qs[32]; uint16_t qh[8]; };
struct block_iq1_m  { uint8_t qs[32]; uint8_t qh[16]; uint16_t scales[4]; };
struct block_tq1_0 { uint8_t qs[48]; uint8_t qh[4]; uint16_t d; };
struct block_tq2_0 { uint8_t qs[64]; uint16_t d; };
struct block_mxfp4 { uint8_t e; uint8_t qs[16]; };
struct block_nvfp4 { uint8_t d[4]; uint8_t qs[32]; };

// Valores não-lineares do IQ4 (ggml-common.h, kvalues_iq4nl): 16 níveis
// fixos, de -127 a 113.
static const int8_t kvalues_iq4nl[16] =
    {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// Valores E2M1 dobrados (ggml-common.h, kvalues_fp4): 0, 0.5, 1, 1.5, 2,
// 3, 4, 6 e os negativos — vezes 2. Usados por MXFP4 e NVFP4.
static const int8_t kvalues_fp4[16] =
    {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

// UE4M3 sem sinal: 4 bits de expoente (bias 7), 3 de mantissa.
// O ggml devolve o valor * 0.5, para combinar com kvalues_fp4 (que são
// 2x os valores E2M1): sem esse 0.5, um NVFP4 com escala amax/6
// dequantizaria 2x maior. Subnormal: man * 2^-9.
static inline float ue4m3_to_fp32(uint8_t x) {
    int exp = (x >> 3) & 0xF;
    int man = x & 0x7;
    float v;
    if (exp == 0) v = (float)man * 0.001953125f;              // man * 2^-9
    else if (exp == 15 && man == 7) return std::numeric_limits<float>::quiet_NaN();
    else v = (1.0f + (float)man / 8.0f) * std::ldexp(1.0f, exp - 7);
    return 0.5f * v;
}

// FP8 E4M3 com sinal (OCP): 1 bit de sinal, expoente bias 7, 3 de
// mantissa; 0x7F/0xFF é NaN, expoente 15 com mantissa < 7 chega a 448.
static inline float f8_e4m3_to_fp32(uint8_t x) {
    int sign = (x >> 7) & 1;
    int exp = (x >> 3) & 0xF;
    int man = x & 0x7;
    float v;
    if (exp == 0) v = (float)man * 0.001953125f;              // man/8 * 2^-6
    else if (exp == 15) v = man == 7 ? std::numeric_limits<float>::quiet_NaN()
                                     : (1.0f + (float)man / 8.0f) * 256.0f;
    else v = (1.0f + (float)man / 8.0f) * std::ldexp(1.0f, exp - 7);
    return sign ? -v : v;
}

// E8M0 "metade": 0.5 * 2^(e-127). O quantizador do MXFP4 escolhe
// e = floor(log2(amax)) - 2 + 127, então d ~= amax/8 e o maior valor
// E2M1 dobrado (8) cai exatamente em amax.
static inline float e8m0_half_to_fp32(uint8_t e) {
    return std::ldexp(0.5f, (int)e - 127);
}

static inline void gsm_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j+4] & 63; }
    else {
        *d = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4);
        *m = (q[j+4] >>  4) | ((q[j]   >> 6) << 4);
    }
}

// ---------------------------------------------------------------------------
// Formatos sem quantização
// ---------------------------------------------------------------------------
void dequant_f32(const void* src, float* y, int64_t n) {
    std::memcpy(y, src, (size_t)n * sizeof(float));
}

void dequant_f16(const void* src, float* y, int64_t n) {
    const uint16_t* p = (const uint16_t*)src;
    for (int64_t i = 0; i < n; ++i) y[i] = fp16_to_fp32(p[i]);
}

void dequant_bf16(const void* src, float* y, int64_t n) {
    // bfloat16 = os 16 bits altos de um float32.
    const uint16_t* p = (const uint16_t*)src;
    for (int64_t i = 0; i < n; ++i) {
        uint32_t f = (uint32_t)p[i] << 16;
        std::memcpy(&y[i], &f, 4);
    }
}

void dequant_i8(const void* src, float* y, int64_t n) {
    const int8_t* p = (const int8_t*)src;
    for (int64_t i = 0; i < n; ++i) y[i] = (float)p[i];
}

void dequant_i16(const void* src, float* y, int64_t n) {
    const int16_t* p = (const int16_t*)src;
    for (int64_t i = 0; i < n; ++i) y[i] = (float)p[i];
}

void dequant_i32(const void* src, float* y, int64_t n) {
    const int32_t* p = (const int32_t*)src;
    for (int64_t i = 0; i < n; ++i) y[i] = (float)p[i];
}

void dequant_i64(const void* src, float* y, int64_t n) {
    const int64_t* p = (const int64_t*)src;
    for (int64_t i = 0; i < n; ++i) y[i] = (float)p[i];
}

void dequant_f64(const void* src, float* y, int64_t n) {
    const double* p = (const double*)src;
    for (int64_t i = 0; i < n; ++i) y[i] = (float)p[i];
}

void dequant_f8_e4m3(const void* src, float* y, int64_t n) {
    const uint8_t* p = (const uint8_t*)src;
    for (int64_t i = 0; i < n; ++i) y[i] = f8_e4m3_to_fp32(p[i]);
}

// ---------------------------------------------------------------------------
// Q1_0 / Q2_0 (1 e 2 bits por valor, blocos de 128 e 64)
// ---------------------------------------------------------------------------
void dequant_q1_0(const void* src, float* y, int64_t n) {
    const auto* x = (const block_q1_0*)src;
    int64_t out = 0;
    for (int64_t i = 0; i < n; i += 128) {
        const auto& b = x[i/128];
        float d = fp16_to_fp32(b.d);
        for (int j = 0; j < 128; ++j) {
            if (out >= n) return;
            // bit 1 -> +d, bit 0 -> -d
            y[out++] = ((b.qs[j/8] >> (j % 8)) & 1) ? d : -d;
        }
    }
}

void dequant_q2_0(const void* src, float* y, int64_t n) {
    const auto* x = (const block_q2_0*)src;
    int64_t out = 0;
    for (int64_t i = 0; i < n; i += 64) {
        const auto& b = x[i/64];
        float d = fp16_to_fp32(b.d);
        for (int j = 0; j < 64; ++j) {
            if (out >= n) return;
            // 00=-1, 01=0, 10=+1, 11=+2 (vezes d)
            y[out++] = (float)(((b.qs[j/4] >> ((j % 4) * 2)) & 3) - 1) * d;
        }
    }
}

// ---------------------------------------------------------------------------
// Q4/Q5/Q8 com escala única por bloco de 32
// ---------------------------------------------------------------------------
void dequant_q4_0(const void* src, float* y, int64_t n) {
    const auto* x = (const block_q4_0*)src;
    for (int64_t i = 0; i < n; i += 32) {
        const auto& b = x[i/32];
        float d = fp16_to_fp32(b.d);
        for (int j = 0; j < 16; ++j) {
            if (i + j < n)      y[i+j]    = d * ((b.qs[j] & 0x0F) - 8);
            if (i + j + 16 < n) y[i+j+16] = d * ((b.qs[j] >> 4)   - 8);
        }
    }
}

void dequant_q4_1(const void* src, float* y, int64_t n) {
    const auto* x = (const block_q4_1*)src;
    for (int64_t i = 0; i < n; i += 32) {
        const auto& b = x[i/32];
        float d = fp16_to_fp32(b.d);
        float m = fp16_to_fp32(b.m);
        for (int j = 0; j < 16; ++j) {
            if (i + j < n)      y[i+j]    = d * (b.qs[j] & 0x0F) + m;
            if (i + j + 16 < n) y[i+j+16] = d * (b.qs[j] >> 4)   + m;
        }
    }
}

void dequant_q5_0(const void* src, float* y, int64_t n) {
    const auto* x = (const block_q5_0*)src;
    for (int64_t i = 0; i < n; i += 32) {
        const auto& b = x[i/32];
        float d = fp16_to_fp32(b.d);
        uint32_t qh;
        std::memcpy(&qh, b.qh, 4);
        for (int j = 0; j < 16; ++j) {
            int xh0 = ((qh >> j) & 1) << 4;
            int xh1 = ((qh >> (j + 16)) & 1) << 4;
            if (i + j < n)      y[i + j]      = d * (((b.qs[j] & 0x0F) | xh0) - 16);
            if (i + j + 16 < n) y[i + j + 16] = d * (((b.qs[j] >> 4)   | xh1) - 16);
        }
    }
}

void dequant_q5_1(const void* src, float* y, int64_t n) {
    const auto* x = (const block_q5_1*)src;
    for (int64_t i = 0; i < n; i += 32) {
        const auto& b = x[i/32];
        float d = fp16_to_fp32(b.d);
        float m = fp16_to_fp32(b.m);
        uint32_t qh;
        std::memcpy(&qh, b.qh, 4);
        for (int j = 0; j < 16; ++j) {
            int xh0 = ((qh >> j) & 1) << 4;
            int xh1 = ((qh >> (j + 16)) & 1) << 4;
            if (i + j < n)      y[i + j]      = d * ((b.qs[j] & 0x0F) | xh0) + m;
            if (i + j + 16 < n) y[i + j + 16] = d * ((b.qs[j] >> 4)   | xh1) + m;
        }
    }
}

void dequant_q8_0(const void* src, float* y, int64_t n) {
    const auto* x = (const block_q8_0*)src;
    for (int64_t i = 0; i < n; i += 32) {
        float d = fp16_to_fp32(x[i/32].d);
        for (int j = 0; j < 32; ++j)
            if (i + j < n) y[i+j] = d * x[i/32].qs[j];
    }
}

void dequant_q8_1(const void* src, float* y, int64_t n) {
    // O campo `s` NÃO entra no valor: ele é a soma do bloco (sum(qs)*d),
    // guardada para o produto escalar ser rápido. O quantizador de
    // referência do ggml (quantize_row_q8_1_ref) faz qs = round(x/d),
    // então o valor é qs*d, igual ao Q8_0.
    const auto* x = (const block_q8_1*)src;
    for (int64_t i = 0; i < n; i += 32) {
        float d = fp16_to_fp32(x[i/32].d);
        for (int j = 0; j < 32; ++j)
            if (i + j < n) y[i+j] = d * x[i/32].qs[j];
    }
}

// ---------------------------------------------------------------------------
// Super-blocos K (256 valores)
// ---------------------------------------------------------------------------
void dequant_q2_K(const void* src, float* y, int64_t n) {
    const auto* x = (const block_q2_K*)src;
    int64_t out = 0;
    for (int64_t i = 0; i < n; i += 256) {
        const auto& B = x[i/256];
        float d = fp16_to_fp32(B.d), mn = fp16_to_fp32(B.dmin);
        const uint8_t* q = B.qs;
        int is = 0;
        for (int nn = 0; nn < 256; nn += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                uint8_t sc = B.scales[is++];
                float dl = d * (sc & 0xF), ml = mn * (sc >> 4);
                for (int l = 0; l < 16; ++l) {
                    if (out < n) y[out] = dl * ((q[l] >> shift) & 3) - ml;
                    ++out;
                }
                sc = B.scales[is++];
                dl = d * (sc & 0xF); ml = mn * (sc >> 4);
                for (int l = 0; l < 16; ++l) {
                    if (out < n) y[out] = dl * ((q[l+16] >> shift) & 3) - ml;
                    ++out;
                }
                shift += 2;
            }
            q += 32;
        }
    }
}

void dequant_q3_K(const void* src, float* y, int64_t n) {
    const auto* x = (const block_q3_K*)src;
    int64_t out = 0;
    const uint32_t kmask1 = 0x03030303, kmask2 = 0x0f0f0f0f;
    for (int64_t i = 0; i < n; i += 256) {
        const auto& B = x[i/256];
        float d_all = fp16_to_fp32(B.d);
        const uint8_t* q = B.qs;
        const uint8_t* hm = B.hmask;
        // Desempacota as 16 escalas de 6 bits guardadas em 12 bytes.
        uint32_t aux[4];
        std::memcpy(aux, B.scales, 12);
        uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        const int8_t* scales = (const int8_t*)aux;
        int is = 0;
        uint8_t m = 1;
        for (int nn = 0; nn < 256; nn += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                float dl = d_all * (scales[is++] - 32);
                for (int l = 0; l < 16; ++l) {
                    if (out < n) y[out] = dl * (((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4));
                    ++out;
                }
                dl = d_all * (scales[is++] - 32);
                for (int l = 0; l < 16; ++l) {
                    if (out < n) y[out] = dl * (((q[l+16] >> shift) & 3) - ((hm[l+16] & m) ? 0 : 4));
                    ++out;
                }
                shift += 2;
                m <<= 1;
            }
            q += 32;
        }
    }
}

void dequant_q4_K(const void* src, float* y, int64_t n) {
    const auto* x = (const block_q4_K*)src;
    int64_t out = 0;
    for (int64_t i = 0; i < n; i += 256) {
        const auto& B = x[i/256];
        const uint8_t* q = B.qs;
        float d = fp16_to_fp32(B.d), mn = fp16_to_fp32(B.dmin);
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            gsm_k4(is+0, B.scales, &sc, &m);
            float d1 = d*sc, m1 = mn*m;
            gsm_k4(is+1, B.scales, &sc, &m);
            float d2 = d*sc, m2 = mn*m;
            for (int l = 0; l < 32; ++l) { if (out < n) y[out] = d1*(q[l]&0xF) - m1; ++out; }
            for (int l = 0; l < 32; ++l) { if (out < n) y[out] = d2*(q[l]>>4)  - m2; ++out; }
            q += 32; is += 2;
        }
    }
}

void dequant_q5_K(const void* src, float* y, int64_t n) {
    const auto* x = (const block_q5_K*)src;
    int64_t out = 0;
    for (int64_t i = 0; i < n; i += 256) {
        const auto& B = x[i/256];
        const uint8_t* ql = B.qs; const uint8_t* qh = B.qh;
        float d = fp16_to_fp32(B.d), mn = fp16_to_fp32(B.dmin);
        uint8_t u1 = 1, u2 = 2; int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            gsm_k4(is+0, B.scales, &sc, &m);
            float d1 = d*sc, m1 = mn*m;
            gsm_k4(is+1, B.scales, &sc, &m);
            float d2 = d*sc, m2 = mn*m;
            for (int l = 0; l < 32; ++l) { if (out < n) y[out] = d1*((ql[l]&0xF) + (qh[l]&u1?16:0)) - m1; ++out; }
            for (int l = 0; l < 32; ++l) { if (out < n) y[out] = d2*((ql[l]>>4)  + (qh[l]&u2?16:0)) - m2; ++out; }
            ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
        }
    }
}

void dequant_q6_K(const void* src, float* y, int64_t n) {
    const auto* x = (const block_q6_K*)src;
    int64_t out = 0;
    for (int64_t i = 0; i < n; i += 256) {
        const auto& B = x[i/256];
        const uint8_t* ql = B.ql; const uint8_t* qh = B.qh;
        const int8_t*  sc = B.scales;
        float d = fp16_to_fp32(B.d);
        for (int half = 0; half < 2; ++half) {
            float vals[128];
            for (int l = 0; l < 32; ++l) {
                int is = l/16;
                int8_t q1 = (int8_t)((ql[l]&0xF)    | (((qh[l]>>0)&3)<<4)) - 32;
                int8_t q2 = (int8_t)((ql[l+32]&0xF) | (((qh[l]>>2)&3)<<4)) - 32;
                int8_t q3 = (int8_t)((ql[l]>>4)     | (((qh[l]>>4)&3)<<4)) - 32;
                int8_t q4 = (int8_t)((ql[l+32]>>4)  | (((qh[l]>>6)&3)<<4)) - 32;
                vals[l+  0] = d * sc[is+0] * q1;
                vals[l+ 32] = d * sc[is+2] * q2;
                vals[l+ 64] = d * sc[is+4] * q3;
                vals[l+ 96] = d * sc[is+6] * q4;
            }
            for (int l = 0; l < 128; ++l) { if (out < n) y[out] = vals[l]; ++out; }
            ql += 64; qh += 32; sc += 8;
        }
    }
}

void dequant_q8_K(const void* src, float* y, int64_t n) {
    // Escala `d` é float32 aqui (não fp16); `bsums` só serve para o
    // produto escalar e não entra na dequantização.
    const auto* x = (const block_q8_K*)src;
    int64_t out = 0;
    for (int64_t i = 0; i < n; i += 256) {
        const auto& b = x[i/256];
        for (int j = 0; j < 256; ++j) {
            if (out < n) y[out] = b.d * (float)b.qs[j];
            ++out;
        }
    }
}

// ---------------------------------------------------------------------------
// IQ4 (sem grade: só a tabela de 16 valores não-lineares)
// ---------------------------------------------------------------------------
void dequant_iq4_nl(const void* src, float* y, int64_t n) {
    const auto* x = (const block_iq4_nl*)src;
    for (int64_t i = 0; i < n; i += 32) {
        const auto& b = x[i/32];
        float d = fp16_to_fp32(b.d);
        for (int j = 0; j < 16; ++j) {
            if (i + j < n)      y[i+j]    = d * (float)kvalues_iq4nl[b.qs[j] & 0xF];
            if (i + j + 16 < n) y[i+j+16] = d * (float)kvalues_iq4nl[b.qs[j] >> 4];
        }
    }
}

void dequant_iq4_xs(const void* src, float* y, int64_t n) {
    const auto* x = (const block_iq4_xs*)src;
    for (int64_t i = 0; i < n; i += 256) {
        const auto& b = x[i/256];
        float d = fp16_to_fp32(b.d);
        const uint8_t* qs = b.qs;
        for (int ib = 0; ib < 8; ++ib) {
            int ls = ((b.scales_l[ib/2] >> (4 * (ib % 2))) & 0xF)
                   | (((b.scales_h >> (2 * ib)) & 3) << 4);
            float dl = d * (float)(ls - 32);
            int64_t base = i + ib * 32;
            for (int j = 0; j < 16; ++j) {
                if (base + j < n)      y[base+j]    = dl * (float)kvalues_iq4nl[qs[j] & 0xF];
                if (base + j + 16 < n) y[base+j+16] = dl * (float)kvalues_iq4nl[qs[j] >> 4];
            }
            qs += 16;
        }
    }
}

// ---------------------------------------------------------------------------
// IQ2/IQ3 com grade (codebook): super-bloco de 256 valores = 8 grupos de
// 32, cada grupo com 4 "lanes" de 8 valores. Cada lane lê uma linha da
// grade (8 valores no IQ2; duas linhas de 4 no IQ3), aplica 8 sinais e
// uma escala local. Fórmulas: dequantize_row_iq2_xxs/iq2_xs/iq2_s/
// iq3_xxs/iq3_s do ggml-quants.c; grades em iq_codebooks.h.
// ---------------------------------------------------------------------------
static_assert(sizeof(block_iq2_xxs) == 66,  "block_iq2_xxs");
static_assert(sizeof(block_iq2_xs)  == 74,  "block_iq2_xs");
static_assert(sizeof(block_iq2_s)   == 82,  "block_iq2_s");
static_assert(sizeof(block_iq3_xxs) == 98,  "block_iq3_xxs");
static_assert(sizeof(block_iq3_s)   == 110, "block_iq3_s");

static inline uint16_t ler_u16(const uint8_t* p) {
    uint16_t v; std::memcpy(&v, p, 2); return v;
}
static inline uint32_t ler_u32(const uint8_t* p) {
    uint32_t v; std::memcpy(&v, p, 4); return v;
}
// 7 bits de sinal guardados + 8º bit = paridade dos 7 (ksigns_iq2xs do
// ggml): bit ligado = valor negativo.
static inline uint8_t sinais_paridade(uint32_t v7) {
    v7 &= 0x7F;
    uint32_t par = v7;
    par ^= par >> 4; par ^= par >> 2; par ^= par >> 1;
    return (uint8_t)(v7 | ((par & 1) << 7));
}
// Escreve uma lane de 8 valores sem passar de n (cauda do bloco).
static inline void escreve_lane(float* y, int64_t base, int64_t n,
                                float escala, const int* valores, uint8_t sinais) {
    for (int j = 0; j < 8; ++j) {
        if (base + j >= n) return;
        float v = escala * (float)valores[j];
        y[base + j] = (sinais & (1u << j)) ? -v : v;
    }
}

void dequant_iq2_xxs(const void* src, float* y, int64_t n) {
    const uint8_t* b = (const uint8_t*)src;
    for (int64_t i = 0; i < n; i += 256, b += 66) {
        float d = fp16_to_fp32(ler_u16(b));
        for (int g = 0; g < 8; ++g) {
            uint32_t aux = ler_u32(b + 6 + 8 * g);
            float escala = d * (0.5f + (float)(aux >> 28)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                int valores[8];
                for (int j = 0; j < 8; ++j)
                    valores[j] = iqcb::grid_value(iqcb::kIq2Xxs, 2, iqcb::kValoresIq2,
                                                  b[2 + 8 * g + l], 8, j);
                escreve_lane(y, i + 32 * g + 8 * l, n, escala, valores,
                             sinais_paridade(aux >> (7 * l)));
            }
        }
    }
}

void dequant_iq2_xs(const void* src, float* y, int64_t n) {
    const uint8_t* b = (const uint8_t*)src;
    for (int64_t i = 0; i < n; i += 256, b += 74) {
        float d = fp16_to_fp32(ler_u16(b));
        for (int g = 0; g < 8; ++g) {
            for (int l = 0; l < 4; ++l) {
                int lane = 4 * g + l;
                uint16_t palavra = ler_u16(b + 2 + 2 * lane);
                int local = (b[66 + g] >> (4 * (l / 2))) & 0xF;
                float escala = d * (0.5f + (float)local) * 0.25f;
                int valores[8];
                for (int j = 0; j < 8; ++j)
                    valores[j] = iqcb::grid_value(iqcb::kIq2Xs, 2, iqcb::kValoresIq2,
                                                  palavra & 511, 8, j);
                escreve_lane(y, i + 8 * lane, n, escala, valores,
                             sinais_paridade(palavra >> 9));
            }
        }
    }
}

void dequant_iq2_s(const void* src, float* y, int64_t n) {
    const uint8_t* b = (const uint8_t*)src;
    for (int64_t i = 0; i < n; i += 256, b += 82) {
        float d = fp16_to_fp32(ler_u16(b));
        for (int g = 0; g < 8; ++g) {
            for (int l = 0; l < 4; ++l) {
                int lane = 4 * g + l;
                int indice = b[2 + lane] | (((b[66 + g] >> (2 * l)) & 3) << 8);
                int local = (b[74 + g] >> (4 * (l / 2))) & 0xF;
                float escala = d * (0.5f + (float)local) * 0.25f;
                int valores[8];
                for (int j = 0; j < 8; ++j)
                    valores[j] = iqcb::grid_value(iqcb::kIq2S, 2, iqcb::kValoresIq2,
                                                  indice, 8, j);
                escreve_lane(y, i + 8 * lane, n, escala, valores, b[34 + lane]);
            }
        }
    }
}

void dequant_iq3_xxs(const void* src, float* y, int64_t n) {
    const uint8_t* b = (const uint8_t*)src;
    for (int64_t i = 0; i < n; i += 256, b += 98) {
        float d = fp16_to_fp32(ler_u16(b));
        for (int g = 0; g < 8; ++g) {
            uint32_t aux = ler_u32(b + 66 + 4 * g);
            float escala = d * (0.5f + (float)(aux >> 28)) * 0.5f;
            for (int l = 0; l < 4; ++l) {
                int lane = 4 * g + l;
                int valores[8];
                for (int j = 0; j < 4; ++j) {
                    valores[j]     = iqcb::grid_value(iqcb::kIq3Xxs, 4, iqcb::kValoresIq3Xxs,
                                                      b[2 + 2 * lane], 4, j);
                    valores[j + 4] = iqcb::grid_value(iqcb::kIq3Xxs, 4, iqcb::kValoresIq3Xxs,
                                                      b[3 + 2 * lane], 4, j);
                }
                escreve_lane(y, i + 8 * lane, n, escala, valores,
                             sinais_paridade(aux >> (7 * l)));
            }
        }
    }
}

void dequant_iq3_s(const void* src, float* y, int64_t n) {
    const uint8_t* b = (const uint8_t*)src;
    for (int64_t i = 0; i < n; i += 256, b += 110) {
        float d = fp16_to_fp32(ler_u16(b));
        for (int g = 0; g < 8; ++g) {
            int local = (b[106 + g / 2] >> (4 * (g % 2))) & 0xF;
            float escala = d * (float)(1 + 2 * local);
            for (int l = 0; l < 4; ++l) {
                int lane = 4 * g + l;
                int valores[8];
                for (int t = 0; t < 2; ++t) {
                    int indice = b[2 + 2 * lane + t]
                               | (((b[66 + g] >> (2 * l + t)) & 1) << 8);
                    for (int j = 0; j < 4; ++j)
                        valores[4 * t + j] =
                            iqcb::grid_value(iqcb::kIq3S, 4, iqcb::kValoresIq3S,
                                             indice, 4, j);
                }
                escreve_lane(y, i + 8 * lane, n, escala, valores, b[74 + lane]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// IQ1_S/IQ1_M: mesma grade ternária iq1s_grid (2048 linhas x 8 valores
// 0/+1/-1), sem sinais separados: cada valor sai como
// escala * (grade + delta), com delta = ±0,125. A escala local é ímpar:
// d * (2t + 1), t de 0 a 7. Fórmulas: dequantize_row_iq1_s/iq1_m do
// ggml-quants.c (especificação ONNX DequantizePacked, seção IQ1).
//   - IQ1_S (50 B): d fp16 + qs[32] (byte baixo do índice de cada lane)
//     + qh[8] u16, um por grupo de 32: bits 3l..3l+2 = bits altos do
//     índice da lane l, bits 12..14 = t do grupo, bit 15 = sinal do
//     delta do grupo.
//   - IQ1_M (56 B): qs[32] + qh[16] (um nibble por lane: 3 bits altos
//     do índice + bit do delta, por lane) + scales[4] u16: os nibbles
//     altos das 4 palavras remontam os bits do d fp16 do bloco, e os
//     12 bits baixos de cada palavra guardam quatro t de 3 bits (um
//     por par de lanes = 16 valores).
// ---------------------------------------------------------------------------
static_assert(sizeof(block_iq1_s) == 50, "block_iq1_s");
static_assert(sizeof(block_iq1_m) == 56, "block_iq1_m");

static inline void escreve_lane_iq1(float* y, int64_t base, int64_t n,
                                    float escala, float delta, int indice) {
    for (int j = 0; j < 8; ++j) {
        if (base + j >= n) return;
        int v = iqcb::grid_value(iqcb::kIq1S, 2, iqcb::kValoresIq1,
                                 indice, 8, j);
        y[base + j] = escala * ((float)v + delta);
    }
}

void dequant_iq1_s(const void* src, float* y, int64_t n) {
    const uint8_t* b = (const uint8_t*)src;
    for (int64_t i = 0; i < n; i += 256, b += 50) {
        float d = fp16_to_fp32(ler_u16(b));
        for (int g = 0; g < 8; ++g) {
            uint16_t qh = ler_u16(b + 34 + 2 * g);
            float escala = d * (float)(2 * ((qh >> 12) & 7) + 1);
            float delta = (qh & 0x8000) ? -0.125f : 0.125f;
            for (int l = 0; l < 4; ++l) {
                int lane = 4 * g + l;
                int indice = b[2 + lane] | (((qh >> (3 * l)) & 7) << 8);
                escreve_lane_iq1(y, i + 8 * lane, n, escala, delta, indice);
            }
        }
    }
}

void dequant_iq1_m(const void* src, float* y, int64_t n) {
    const uint8_t* b = (const uint8_t*)src;
    for (int64_t i = 0; i < n; i += 256, b += 56) {
        uint16_t palavras[4];
        uint16_t d_bits = 0;
        for (int k = 0; k < 4; ++k) {
            palavras[k] = ler_u16(b + 48 + 2 * k);
            d_bits |= (uint16_t)((palavras[k] >> 12) << (4 * k));
        }
        float d = fp16_to_fp32(d_bits);
        for (int g = 0; g < 8; ++g) {
            for (int l = 0; l < 4; ++l) {
                int lane = 4 * g + l;
                int a = (b[32 + lane / 2] >> (4 * (lane % 2))) & 0xF;
                int indice = b[lane] | ((a & 7) << 8);
                int t = (palavras[g / 2] >> (6 * (g % 2) + 3 * (l / 2))) & 7;
                float escala = d * (float)(2 * t + 1);
                float delta = (a & 8) ? -0.125f : 0.125f;
                escreve_lane_iq1(y, i + 8 * lane, n, escala, delta, indice);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// TQ (ternário: valores -1, 0, +1 — e -1..+2 no TQ2_0)
// ---------------------------------------------------------------------------
void dequant_tq1_0(const void* src, float* y, int64_t n) {
    const auto* x = (const block_tq1_0*)src;
    int64_t out = 0;
    static const uint8_t pow3[6] = {1, 3, 9, 27, 81, 243};
    // Cada byte guarda 5 valores ternários (3^5 = 243 < 256): o valor é
    // extraído por (byte * 3^k * 3) >> 8, que devolve 0, 1 ou 2.
    for (int64_t i = 0; i < n; i += 256) {
        const auto& b = x[i/256];
        float d = fp16_to_fp32(b.d);
        for (size_t j = 0; j < 32; j += 32)
            for (size_t k = 0; k < 5; ++k)
                for (size_t m = 0; m < 32; ++m) {
                    if (out >= n) return;
                    uint8_t q = (uint8_t)(b.qs[j + m] * pow3[k]);
                    int xi = ((uint16_t)q * 3) >> 8;
                    y[out++] = (float)(xi - 1) * d;
                }
        for (size_t j = 32; j < 48; j += 16)
            for (size_t k = 0; k < 5; ++k)
                for (size_t m = 0; m < 16; ++m) {
                    if (out >= n) return;
                    uint8_t q = (uint8_t)(b.qs[j + m] * pow3[k]);
                    int xi = ((uint16_t)q * 3) >> 8;
                    y[out++] = (float)(xi - 1) * d;
                }
        for (size_t k = 0; k < 4; ++k)
            for (size_t j = 0; j < 4; ++j) {
                if (out >= n) return;
                uint8_t q = (uint8_t)(b.qh[j] * pow3[k]);
                int xi = ((uint16_t)q * 3) >> 8;
                y[out++] = (float)(xi - 1) * d;
            }
    }
}

void dequant_tq2_0(const void* src, float* y, int64_t n) {
    const auto* x = (const block_tq2_0*)src;
    int64_t out = 0;
    for (int64_t i = 0; i < n; i += 256) {
        const auto& b = x[i/256];
        float d = fp16_to_fp32(b.d);
        for (size_t j = 0; j < 64; j += 32)
            for (size_t l = 0; l < 4; ++l)
                for (size_t m = 0; m < 32; ++m) {
                    if (out >= n) return;
                    int q = (b.qs[j + m] >> (l * 2)) & 3;
                    y[out++] = (float)(q - 1) * d;
                }
    }
}

// ---------------------------------------------------------------------------
// MXFP4 / NVFP4 (FP4 E2M1, escala E8M0 / UE4M3)
// ---------------------------------------------------------------------------
void dequant_mxfp4(const void* src, float* y, int64_t n) {
    const auto* x = (const block_mxfp4*)src;
    for (int64_t i = 0; i < n; i += 32) {
        const auto& b = x[i/32];
        float d = e8m0_half_to_fp32(b.e);
        for (int j = 0; j < 16; ++j) {
            if (i + j < n)      y[i+j]    = (float)kvalues_fp4[b.qs[j] & 0xF] * d;
            if (i + j + 16 < n) y[i+j+16] = (float)kvalues_fp4[b.qs[j] >> 4] * d;
        }
    }
}

void dequant_nvfp4(const void* src, float* y, int64_t n) {
    const auto* x = (const block_nvfp4*)src;
    for (int64_t i = 0; i < n; i += 64) {
        const auto& b = x[i/64];
        for (int s = 0; s < 4; ++s) {
            float d = ue4m3_to_fp32(b.d[s]);
            int64_t base = i + s * 16;
            for (int j = 0; j < 8; ++j) {
                uint8_t byte = b.qs[s * 8 + j];
                if (base + j < n)     y[base+j]    = (float)kvalues_fp4[byte & 0xF] * d;
                if (base + j + 8 < n) y[base+j+8]  = (float)kvalues_fp4[byte >> 4] * d;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tabela única de tipos
// ---------------------------------------------------------------------------
// block = bytes por bloco (0 = tipo removido, sem tamanho definido);
// blck  = valores por bloco; deq = nullptr = reconhecido, sem suporte;
// motivo = explicação em pt-BR quando deq == nullptr (nullptr = ok).
struct TypeInfo {
    size_t block;
    int blck;
    DequantFn deq;
    const char* name;
    const char* motivo;
};

static const char* kMotivoGpu44 =
    "reordenacao de blocos especifica de GPU; o ggml removeu o suporte "
    "a esse tipo em arquivos GGUF";
static const char* kMotivoRemovido =
    "tipo removido do ggml; nenhum arquivo GGUF valido o usa";

static const std::unordered_map<GgmlType, TypeInfo>& table() {
    static const std::unordered_map<GgmlType, TypeInfo> t = {
        { GgmlType::F32,      { 4,   1, dequant_f32,  "F32",      nullptr } },
        { GgmlType::F16,      { 2,   1, dequant_f16,  "F16",      nullptr } },
        { GgmlType::Q4_0,     { 18,  32, dequant_q4_0, "Q4_0",    nullptr } },
        { GgmlType::Q4_1,     { 20,  32, dequant_q4_1, "Q4_1",    nullptr } },
        { GgmlType::Q4_2,     { 0,   0, nullptr,       "Q4_2",    kMotivoRemovido } },
        { GgmlType::Q4_3,     { 0,   0, nullptr,       "Q4_3",    kMotivoRemovido } },
        { GgmlType::Q5_0,     { 22,  32, dequant_q5_0, "Q5_0",    nullptr } },
        { GgmlType::Q5_1,     { 24,  32, dequant_q5_1, "Q5_1",    nullptr } },
        { GgmlType::Q8_0,     { 34,  32, dequant_q8_0, "Q8_0",    nullptr } },
        { GgmlType::Q8_1,     { 36,  32, dequant_q8_1, "Q8_1",    nullptr } },
        { GgmlType::Q2_K,     { 84,  256, dequant_q2_K, "Q2_K",   nullptr } },
        { GgmlType::Q3_K,     { 110, 256, dequant_q3_K, "Q3_K",   nullptr } },
        { GgmlType::Q4_K,     { 144, 256, dequant_q4_K, "Q4_K",   nullptr } },
        { GgmlType::Q5_K,     { 176, 256, dequant_q5_K, "Q5_K",   nullptr } },
        { GgmlType::Q6_K,     { 210, 256, dequant_q6_K, "Q6_K",   nullptr } },
        { GgmlType::Q8_K,     { 292, 256, dequant_q8_K, "Q8_K",   nullptr } },
        { GgmlType::IQ2_XXS,  { 66,  256, dequant_iq2_xxs, "IQ2_XXS", nullptr } },
        { GgmlType::IQ2_XS,   { 74,  256, dequant_iq2_xs,  "IQ2_XS",  nullptr } },
        { GgmlType::IQ3_XXS,  { 98,  256, dequant_iq3_xxs, "IQ3_XXS", nullptr } },
        { GgmlType::IQ1_S,    { 50,  256, dequant_iq1_s, "IQ1_S",  nullptr } },
        { GgmlType::IQ4_NL,   { 18,  32, dequant_iq4_nl, "IQ4_NL", nullptr } },
        { GgmlType::IQ3_S,    { 110, 256, dequant_iq3_s,   "IQ3_S",   nullptr } },
        { GgmlType::IQ2_S,    { 82,  256, dequant_iq2_s,   "IQ2_S",   nullptr } },
        { GgmlType::IQ4_XS,   { 136, 256, dequant_iq4_xs, "IQ4_XS", nullptr } },
        { GgmlType::I8,       { 1,   1, dequant_i8,    "I8",      nullptr } },
        { GgmlType::I16,      { 2,   1, dequant_i16,   "I16",     nullptr } },
        { GgmlType::I32,      { 4,   1, dequant_i32,   "I32",     nullptr } },
        { GgmlType::I64,      { 8,   1, dequant_i64,   "I64",     nullptr } },
        { GgmlType::F64,      { 8,   1, dequant_f64,   "F64",     nullptr } },
        { GgmlType::IQ1_M,    { 56,  256, dequant_iq1_m, "IQ1_M",  nullptr } },
        { GgmlType::BF16,     { 2,   1, dequant_bf16,  "BF16",    nullptr } },
        { GgmlType::Q4_0_4_4, { 18,  32, nullptr,       "Q4_0_4_4", kMotivoGpu44 } },
        { GgmlType::Q4_0_4_8, { 18,  32, nullptr,       "Q4_0_4_8", kMotivoGpu44 } },
        { GgmlType::Q4_0_8_8, { 18,  32, nullptr,       "Q4_0_8_8", kMotivoGpu44 } },
        { GgmlType::TQ1_0,    { 54,  256, dequant_tq1_0, "TQ1_0",  nullptr } },
        { GgmlType::TQ2_0,    { 66,  256, dequant_tq2_0, "TQ2_0",  nullptr } },
        { GgmlType::MXFP4,    { 17,  32, dequant_mxfp4, "MXFP4",  nullptr } },
        { GgmlType::NVFP4,    { 36,  64, dequant_nvfp4, "NVFP4",  nullptr } },
        { GgmlType::Q1_0,     { 18,  128, dequant_q1_0, "Q1_0",   nullptr } },
        { GgmlType::Q2_0,     { 18,  64, dequant_q2_0, "Q2_0",   nullptr } },
        { GgmlType::F8_E4M3,  { 1,   1, dequant_f8_e4m3, "F8_E4M3", nullptr } },
    };
    return t;
}

size_t ggml_type_size(GgmlType t) {
    auto it = table().find(t);
    return it == table().end() ? 0 : it->second.block;
}
int ggml_blck_size(GgmlType t) {
    auto it = table().find(t);
    return it == table().end() ? 0 : it->second.blck;
}
size_t ggml_row_bytes(GgmlType t, int n) {
    auto it = table().find(t);
    if (it == table().end()) return 0;
    const auto& info = it->second;
    if (n <= 0) return 0;
    if (info.blck <= 1) return (size_t)n * info.block;
    // Arredonda para cima: uma linha com n elementos ocupa ceil(n/blck)
    // blocos. Antes era (n/blck)*block (divisão inteira truncada): com
    // n=384 e Q4_K (bloco 256) devolvia 144 bytes em vez de 288, e o
    // matmul lia só metade da linha — resultado errado, sem nenhum aviso.
    // Isso atinge qualquer modelo cujo hidden/FF não seja múltiplo do
    // bloco de quantização (ex: MiniGPT, hidden 384, em Q4_K).
    size_t blocks = ((size_t)n + (size_t)info.blck - 1) / (size_t)info.blck;
    return blocks * info.block;
}
DequantFn get_dequant(GgmlType t) {
    auto it = table().find(t);
    return it == table().end() ? nullptr : it->second.deq;
}
const char* ggml_type_name(GgmlType t) {
    auto it = table().find(t);
    return it == table().end() ? "?" : it->second.name;
}
const char* ggml_type_unsupported_reason(GgmlType t) {
    auto it = table().find(t);
    return it == table().end() ? nullptr : it->second.motivo;
}

}
