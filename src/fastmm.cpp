#include "luna/fastmm.h"
#include "luna/sdot.h"
#include <cstdint>

// -----------------------------------------------------------------------------
// Kernels int8 portáteis. São C++ puro (acumuladores int32), escritos pra o
// compilador vetorizar: reduções INTEIRAS vetorizam sem -ffast-math, ao
// contrário do `acc += row[j]*x[j]` em float que o caminho antigo usava
// (ordem de soma fixa => loop escalar). No x86 cada kernel é compilado em
// versões AVX-512/AVX2/genérica e o loader escolhe a melhor no startup, então
// o mesmo binário roda em qualquer PC sem -march=native.
// -----------------------------------------------------------------------------
#if defined(__x86_64__) && defined(__GNUC__) && defined(__linux__) && !defined(__ANDROID__)
#define LUNA_MV __attribute__((target_clones("arch=skylake-avx512", "avx2", "default")))
#else
#define LUNA_MV
#endif

namespace luna {

namespace {

struct bq4k { uint16_t d, dmin; uint8_t scales[12]; uint8_t qs[128]; };
struct bq5_0 { uint16_t d; uint8_t qh[4]; uint8_t qs[16]; };
struct bq8_0 { uint16_t d; int8_t qs[32]; };
struct bq6k { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; uint16_t d; };

inline float h2f(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exp  = (h >> 10) & 0x1F;
    uint32_t man  = h & 0x3FF;
    uint32_t f;
    if (exp == 0) {
        if (man == 0) f = sign;
        else {
            exp = 127 - 15 + 1;
            while (!(man & 0x400)) { man <<= 1; --exp; }
            man &= 0x3FF;
            f = sign | (exp << 23) | (man << 13);
        }
    } else if (exp == 31) f = sign | 0x7F800000u | (man << 13);
    else f = sign | ((exp + 112) << 23) | (man << 13);
    float r; __builtin_memcpy(&r, &f, 4); return r;
}

inline void gsm(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >>  4) | ((q[j]     >> 6) << 4);
    }
}

LUNA_MV float dot_q8_0_i8(const void* src, const int8_t* qx, const float* d_act,
                          const int*, int n) {
    const bq8_0* b = (const bq8_0*)src;
    const int nb = n / 32;
    float acc = 0.f;
    for (int k = 0; k < nb; ++k) {
        int s = 0;
        for (int i = 0; i < 32; ++i) s += (int)b[k].qs[i] * (int)qx[k * 32 + i];
        acc += h2f(b[k].d) * d_act[k] * (float)s;
    }
    return acc;
}

LUNA_MV float dot_q5_0_i8(const void* src, const int8_t* qx, const float* d_act,
                          const int*, int n) {
    const bq5_0* b = (const bq5_0*)src;
    const int nb = n / 32;
    float acc = 0.f;
    for (int k = 0; k < nb; ++k) {
        uint32_t qh; __builtin_memcpy(&qh, b[k].qh, 4);
        const int8_t* x = qx + k * 32;
        int s = 0;
        for (int j = 0; j < 16; ++j) {
            int lo = (b[k].qs[j] & 0xF) | (((qh >> j) & 1) << 4);
            int hi = (b[k].qs[j] >> 4)  | (((qh >> (j + 16)) & 1) << 4);
            s += (lo - 16) * (int)x[j] + (hi - 16) * (int)x[j + 16];
        }
        acc += h2f(b[k].d) * d_act[k] * (float)s;
    }
    return acc;
}

LUNA_MV float dot_q4_K_i8(const void* src, const int8_t* qx, const float* d_act,
                          const int* sum_qx, int n) {
    const bq4k* b = (const bq4k*)src;
    const int nb = n / 256;
    float acc = 0.f;
    for (int k = 0; k < nb; ++k) {
        const float d = h2f(b[k].d), dmin = h2f(b[k].dmin);
        const uint8_t* q = b[k].qs;
        const int8_t* x = qx + k * 256;
        const float* da = d_act + k * 8;
        const int* sq = sum_qx + k * 8;
        for (int c = 0; c < 4; ++c) {
            int lo = 0, hi = 0;
            for (int i = 0; i < 32; ++i) {
                lo += (int)(q[i] & 0xF) * (int)x[i];
                hi += (int)(q[i] >> 4)  * (int)x[32 + i];
            }
            uint8_t s0, m0, s1, m1;
            gsm(2 * c,     b[k].scales, &s0, &m0);
            gsm(2 * c + 1, b[k].scales, &s1, &m1);
            acc += da[2 * c]     * (d * s0 * (float)lo - dmin * m0 * (float)sq[2 * c]);
            acc += da[2 * c + 1] * (d * s1 * (float)hi - dmin * m1 * (float)sq[2 * c + 1]);
            q += 32; x += 64;
        }
    }
    return acc;
}

// Q6_K: escalas por 16 valores, ativação por 32 -> soma parcial por metade.
LUNA_MV float dot_q6_K_i8(const void* src, const int8_t* qx, const float* d_act,
                          const int*, int n) {
    const bq6k* b = (const bq6k*)src;
    const int nb = n / 256;
    float acc = 0.f;
    for (int k = 0; k < nb; ++k) {
        const float d = h2f(b[k].d);
        const uint8_t* ql = b[k].ql;
        const uint8_t* qh = b[k].qh;
        const int8_t* sc = b[k].scales;
        const int8_t* x = qx + k * 256;
        const float* da = d_act + k * 8;
        for (int half = 0; half < 2; ++half) {
            for (int g = 0; g < 4; ++g) {          // 4 grupos de 32 valores
                int p0 = 0, p1 = 0;
                for (int l = 0; l < 32; ++l) {
                    int v;
                    switch (g) {
                        case 0:  v = ((ql[l]      & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32; break;
                        case 1:  v = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32; break;
                        case 2:  v = ((ql[l]      >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32; break;
                        default: v = ((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32; break;
                    }
                    int pr = v * (int)x[g * 32 + l];
                    if (l < 16) p0 += pr; else p1 += pr;
                }
                acc += d * da[half * 4 + g] *
                       ((float)sc[g * 2] * (float)p0 + (float)sc[g * 2 + 1] * (float)p1);
            }
            ql += 64; qh += 32; sc += 8; x += 128;
        }
    }
    return acc;
}

} // namespace

bool fastmm_supported(GgmlType t, int n_in) {
    switch (t) {
        case GgmlType::Q4_K:
        case GgmlType::Q6_K: return n_in % 256 == 0;
        case GgmlType::Q5_0:
        case GgmlType::Q8_0: return n_in % 32 == 0;
        default: return false;
    }
}

float row_dot_q8(GgmlType t, const void* row, const int8_t* qx,
                 const float* d_act, const int* sum_qx, int n) {
    static const bool dp = has_dotprod();
    switch (t) {
        case GgmlType::Q4_K: return dp ? dot_q4_K_sdot(row, qx, d_act, sum_qx, n)
                                       : dot_q4_K_i8  (row, qx, d_act, sum_qx, n);
        case GgmlType::Q5_0: return dp ? dot_q5_0_sdot(row, qx, d_act, sum_qx, n)
                                       : dot_q5_0_i8  (row, qx, d_act, sum_qx, n);
        case GgmlType::Q8_0: return dp ? dot_q8_0_sdot(row, qx, d_act, sum_qx, n)
                                       : dot_q8_0_i8  (row, qx, d_act, sum_qx, n);
        case GgmlType::Q6_K: return dp ? dot_q6_K_sdot(row, qx, d_act, sum_qx, n)
                                       : dot_q6_K_i8  (row, qx, d_act, sum_qx, n);
        default: return 0.f;
    }
}

}
