#include "luna/fastmm.h"
#include "luna/sdot.h"
#include "luna/pool.h"
#include "luna/quant.h"
#include <cstdint>
#include <cstdlib>
#include <vector>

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

// ---- Lote (prefill): unpack do peso 1x, reusado pelos B tokens ----
// acc[] tem teto de 32 tokens por passada; B maior é fatiado (o peso é
// re-desempacotado por fatia, ainda 32x menos que o loop antigo).
// A ordem das somas em float por token copia a dos kernels de 1 token
// acima: resultado bit a bit igual (teste_fastmm_batch confere com ==).

inline int dot32_i8(const int8_t* w, const int8_t* x) {
    int s = 0;
    for (int i = 0; i < 32; ++i) s += (int)w[i] * (int)x[i];
    return s;
}

LUNA_MV void dot_q8_0_i8_batch(const void* src, const int8_t* qx,
                               const float* d_act, const int*, int n,
                               int B, float* out, int out_stride) {
    const bq8_0* b = (const bq8_0*)src;
    const int nb = n / 32;
    for (int t0 = 0; t0 < B; t0 += 32) {
        const int bt = B - t0 < 32 ? B - t0 : 32;
        float acc[32] = {};
        for (int k = 0; k < nb; ++k) {
            const float d = h2f(b[k].d);
            for (int t = 0; t < bt; ++t) {
                const int s = dot32_i8(b[k].qs, qx + (size_t)(t0 + t) * n + k * 32);
                acc[t] += d * d_act[(size_t)(t0 + t) * nb + k] * (float)s;
            }
        }
        for (int t = 0; t < bt; ++t) out[(size_t)(t0 + t) * out_stride] = acc[t];
    }
}

LUNA_MV void dot_q5_0_i8_batch(const void* src, const int8_t* qx,
                               const float* d_act, const int*, int n,
                               int B, float* out, int out_stride) {
    const bq5_0* b = (const bq5_0*)src;
    const int nb = n / 32;
    for (int t0 = 0; t0 < B; t0 += 32) {
        const int bt = B - t0 < 32 ? B - t0 : 32;
        float acc[32] = {};
        for (int k = 0; k < nb; ++k) {
            uint32_t qh; __builtin_memcpy(&qh, b[k].qh, 4);
            int8_t w[32];
            for (int j = 0; j < 16; ++j) {
                w[j]      = (int8_t)(((b[k].qs[j] & 0xF) | (((qh >> j) & 1) << 4)) - 16);
                w[j + 16] = (int8_t)(((b[k].qs[j] >> 4)  | (((qh >> (j + 16)) & 1) << 4)) - 16);
            }
            const float d = h2f(b[k].d);
            for (int t = 0; t < bt; ++t) {
                const int s = dot32_i8(w, qx + (size_t)(t0 + t) * n + k * 32);
                acc[t] += d * d_act[(size_t)(t0 + t) * nb + k] * (float)s;
            }
        }
        for (int t = 0; t < bt; ++t) out[(size_t)(t0 + t) * out_stride] = acc[t];
    }
}

LUNA_MV void dot_q4_K_i8_batch(const void* src, const int8_t* qx,
                               const float* d_act, const int* sum_qx, int n,
                               int B, float* out, int out_stride) {
    const bq4k* b = (const bq4k*)src;
    const int nb = n / 256;
    const int nb32 = n / 32;
    for (int t0 = 0; t0 < B; t0 += 32) {
        const int bt = B - t0 < 32 ? B - t0 : 32;
        float acc[32] = {};
        for (int k = 0; k < nb; ++k) {
            const float d = h2f(b[k].d), dmin = h2f(b[k].dmin);
            const uint8_t* q = b[k].qs;
            for (int c = 0; c < 4; ++c) {
                int8_t lo_w[32], hi_w[32];
                for (int i = 0; i < 32; ++i) {
                    lo_w[i] = (int8_t)(q[i] & 0xF);
                    hi_w[i] = (int8_t)(q[i] >> 4);
                }
                uint8_t s0, m0, s1, m1;
                gsm(2 * c,     b[k].scales, &s0, &m0);
                gsm(2 * c + 1, b[k].scales, &s1, &m1);
                const int base = k * 256 + c * 64;
                for (int t = 0; t < bt; ++t) {
                    const int8_t* x = qx + (size_t)(t0 + t) * n + base;
                    const float* da = d_act + (size_t)(t0 + t) * nb32 + k * 8;
                    const int* sq = sum_qx + (size_t)(t0 + t) * nb32 + k * 8;
                    const int lo = dot32_i8(lo_w, x);
                    const int hi = dot32_i8(hi_w, x + 32);
                    acc[t] += da[2 * c]     * (d * s0 * (float)lo - dmin * m0 * (float)sq[2 * c]);
                    acc[t] += da[2 * c + 1] * (d * s1 * (float)hi - dmin * m1 * (float)sq[2 * c + 1]);
                }
                q += 32;
            }
        }
        for (int t = 0; t < bt; ++t) out[(size_t)(t0 + t) * out_stride] = acc[t];
    }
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

void row_dot_q8_batch(GgmlType t, const void* row, const int8_t* qx,
                      const float* d_act, const int* sum_qx, int n,
                      int B, float* out, int out_stride) {
    if (B <= 0) return;
    if (B == 1) { out[0] = row_dot_q8(t, row, qx, d_act, sum_qx, n); return; }
    static const bool dp = has_dotprod();
    switch (t) {
        case GgmlType::Q4_K:
            if (dp) dot_q4_K_sdot_batch(row, qx, d_act, sum_qx, n, B, out, out_stride);
            else    dot_q4_K_i8_batch  (row, qx, d_act, sum_qx, n, B, out, out_stride);
            break;
        case GgmlType::Q5_0:
            if (dp) dot_q5_0_sdot_batch(row, qx, d_act, sum_qx, n, B, out, out_stride);
            else    dot_q5_0_i8_batch  (row, qx, d_act, sum_qx, n, B, out, out_stride);
            break;
        case GgmlType::Q8_0:
            if (dp) dot_q8_0_sdot_batch(row, qx, d_act, sum_qx, n, B, out, out_stride);
            else    dot_q8_0_i8_batch  (row, qx, d_act, sum_qx, n, B, out, out_stride);
            break;
        case GgmlType::Q6_K:
            if (dp) dot_q6_K_sdot_batch(row, qx, d_act, sum_qx, n, B, out, out_stride);
            else {
                // Medido na VM (x86, formas do Qwen2.5-0.5B, B=8/14/32):
                // o batch portátil do Q6_K saiu 0,63-0,67x do loop antigo
                // (o kernel de 1 token vetoriza melhor que unpack+dot16).
                // Sem dotprod, fica o loop antigo; com dotprod (A32) o
                // batch NEON economiza o unpack e mantém os mesmos vdot.
                const int nb32 = n / 32;
                for (int b = 0; b < B; ++b)
                    out[(size_t)b * out_stride] = dot_q6_K_i8(
                        row, qx + (size_t)b * n, d_act + (size_t)b * nb32,
                        sum_qx + (size_t)b * nb32, n);
            }
            break;
        default:
            for (int b = 0; b < B; ++b) out[(size_t)b * out_stride] = 0.f;
            break;
    }
}

bool matvec_fused_q8(const MatvecItem* items, int n_items,
                     const float* x, int n_in) {
    // Interruptor de emergência/medição A/B no mesmo binário.
    static const bool desligado = [] {
        const char* e = std::getenv("LUNA_NO_FUSE");
        return e && e[0] && !(e[0] == '0' && e[1] == '\0');
    }();
    if (desligado || !items || n_items < 2 || n_items > 8 || !x || n_in <= 0) return false;
    int total = 0;
    for (int i = 0; i < n_items; ++i) {
        if (!items[i].o || !items[i].t || items[i].n_out <= 0) return false;
        if (!fastmm_supported(items[i].t->type, n_in)) return false;
        total += items[i].n_out;
    }
    // Ativação quantizada 1x (antes: 1x por item). Buffers thread_local
    // da thread chamadora; os workers só leem. Backend já não é
    // thread-safe entre chamadas simultâneas (buffers próprios), então
    // isto não muda o contrato.
    thread_local std::vector<int8_t> qx;
    thread_local std::vector<float> d_act;
    thread_local std::vector<int> sum_qx;
    const int nb32 = n_in / 32;
    if ((int)qx.size() < n_in) qx.resize(n_in);
    if ((int)d_act.size() < nb32) { d_act.resize(nb32); sum_qx.resize(nb32); }
    quantize_q8(x, qx.data(), d_act.data(), sum_qx.data(), n_in);
    const int8_t* qxp = qx.data();
    const float* dap = d_act.data();
    const int* sqp = sum_qx.data();

    // Pré-calcula base/bytes-por-linha/fim acumulado de cada item (≤3 na
    // prática; teto generoso pra não alocar no hot path).
    struct Prep { float* o; const uint8_t* base; size_t bpr; GgmlType ty; int fim; };
    Prep prep[8];
    int acc = 0;
    for (int i = 0; i < n_items; ++i) {
        acc += items[i].n_out;
        prep[i] = {items[i].o, (const uint8_t*)items[i].t->data,
                   ggml_row_bytes(items[i].t->type, n_in), items[i].t->type, acc};
    }
    auto body = [&](int i) {
        int k = 0;
        while (i >= prep[k].fim) ++k;
        const int ini = k ? prep[k - 1].fim : 0;
        const int r = i - ini;
        prep[k].o[r] = row_dot_q8(prep[k].ty, prep[k].base + (size_t)r * prep[k].bpr,
                                  qxp, dap, sqp, n_in);
    };
    if (total < 64) for (int i = 0; i < total; ++i) body(i);
    else global_pool().parallel_for(total, body);
    return true;
}

}
