#include "luna/sdot.h"
#include "luna/gguf.h"   // fp16_to_fp32
#include <cstring>
#include <cmath>

// -----------------------------------------------------------------------------
// Por que isso é diferente da versão anterior do projeto:
//
// Antes, o CMakeLists ligava "-march=armv8.2-a+dotprod" pra QUALQUER build
// aarch64, e has_dotprod() só refletia se a build tinha sido compilada
// assim — não se o chip de verdade tem a extensão. Em um SoC ARM que não
// implementa dotprod (alguns Cortex-A55 de orçamento, dependendo de como o
// fabricante sintetizou o core), isso crasha com SIGILL na primeira vez que
// o código tenta executar essa instrução.
//
// Aqui, as três funções que usam vdotq_s32 ficam marcadas com um atributo
// de "target" — o compilador sabe gerar aquela instrução dentro delas sem
// que o -march GLOBAL da build precise incluir dotprod. Isso é suportado
// tanto pelo Clang (Termux usa Clang) quanto pelo GCC em ARM. O resultado:
// um ÚNICO binário, compilado sem flags especiais, funciona em qualquer PC
// (x86/x64 — cai direto no "else" e nunca toca nessas funções) e em
// qualquer Android/ARM64 — rápido se o chip tiver dotprod, correto
// (só mais lento, via dequant genérico no backend) se não tiver.
//
// A decisão de USAR ou não essas funções é feita em runtime por
// has_dotprod(), lendo a capability real do kernel via getauxval(), não
// por uma macro de compilação.
// -----------------------------------------------------------------------------

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(__linux__) && defined(__aarch64__)
#include <sys/auxv.h>
#ifndef HWCAP_ASIMDDP
#define HWCAP_ASIMDDP (1UL << 20)  // bionic/glibc antigos podem não ter essa constante
#endif
#endif

namespace luna {

struct block_q4_K { uint16_t d, dmin; uint8_t scales[12]; uint8_t qs[128]; };
struct block_q5_0 { uint16_t d; uint8_t qh[4]; uint8_t qs[16]; };
struct block_q8_0 { uint16_t d; int8_t qs[32]; };

static inline void gsm_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j+4] & 63; }
    else {
        *d = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4);
        *m = (q[j+4] >>  4) | ((q[j]   >> 6) << 4);
    }
}

// Quantização de ativação pra int8 — pura escalar, portátil, sem NEON.
void quantize_q8(const float* x, int8_t* qx, float* d_act, int* sum_qx, int n) {
    int nb = n / 32;
    for (int b = 0; b < nb; ++b) {
        const float* xb = x + b * 32;
        float amax = 0.f;
        for (int i = 0; i < 32; ++i) {
            float a = std::fabs(xb[i]);
            if (a > amax) amax = a;
        }
        float d = amax / 127.f;
        float id = d > 1e-20f ? 1.f / d : 0.f;
        d_act[b] = d;
        int8_t* q = qx + b * 32;
        int s = 0;
        for (int i = 0; i < 32; ++i) {
            int v = (int)std::lround(xb[i] * id);
            if (v > 127) v = 127;
            if (v < -128) v = -128;
            q[i] = (int8_t)v;
            s += v;
        }
        sum_qx[b] = s;
    }
}

#if defined(__aarch64__)

#if defined(__clang__)
#define LUNA_DOTPROD_TARGET __attribute__((target("dotprod")))
#else
#define LUNA_DOTPROD_TARGET __attribute__((target("+dotprod")))
#endif

LUNA_DOTPROD_TARGET
float dot_q4_K_sdot(const void* src, const int8_t* qx,
                     const float* d_act, const int* sum_qx, int n) {
    const auto* blk = (const block_q4_K*)src;
    int nb = n / 256;
    float acc = 0.f;

    for (int b = 0; b < nb; ++b) {
        const auto& B = blk[b];
        float d  = fp16_to_fp32(B.d);
        float dm = fp16_to_fp32(B.dmin);
        const uint8_t* q = B.qs;
        const int8_t* xb = qx + b * 256;
        const float* d_act_b = d_act + b * 8;
        const int*   sum_b   = sum_qx + b * 8;
        int is = 0;

        for (int j = 0; j < 128; j += 32) {
            uint8_t sc0, m0, sc1, m1;
            gsm_k4(is+0, B.scales, &sc0, &m0);
            gsm_k4(is+1, B.scales, &sc1, &m1);

            uint8x16_t qa = vld1q_u8(q);
            uint8x16_t qb = vld1q_u8(q + 16);
            int8x16_t loa = vreinterpretq_s8_u8(vandq_u8(qa, vdupq_n_u8(0x0F)));
            int8x16_t lob = vreinterpretq_s8_u8(vandq_u8(qb, vdupq_n_u8(0x0F)));
            int8x16_t hia = vreinterpretq_s8_u8(vshrq_n_u8(qa, 4));
            int8x16_t hib = vreinterpretq_s8_u8(vshrq_n_u8(qb, 4));

            const int8_t* xp = xb + j * 2;

            int32x4_t a0 = vdupq_n_s32(0);
            int32x4_t a1 = vdupq_n_s32(0);
            int32x4_t a2 = vdupq_n_s32(0);
            int32x4_t a3 = vdupq_n_s32(0);
            a0 = vdotq_s32(a0, loa, vld1q_s8(xp +  0));
            a1 = vdotq_s32(a1, lob, vld1q_s8(xp + 16));
            a2 = vdotq_s32(a2, hia, vld1q_s8(xp + 32));
            a3 = vdotq_s32(a3, hib, vld1q_s8(xp + 48));
            int dot_lo = vaddvq_s32(vaddq_s32(a0, a1));
            int dot_hi = vaddvq_s32(vaddq_s32(a2, a3));

            acc += d_act_b[is+0] * (d*sc0 * (float)dot_lo - dm*m0 * (float)sum_b[is+0]);
            acc += d_act_b[is+1] * (d*sc1 * (float)dot_hi - dm*m1 * (float)sum_b[is+1]);

            q  += 32;
            is += 2;
        }
    }
    return acc;
}

LUNA_DOTPROD_TARGET
float dot_q5_0_sdot(const void* src, const int8_t* qx,
                     const float* d_act, const int* sum_qx, int n) {
    (void)sum_qx;
    const auto* blk = (const block_q5_0*)src;
    int nb = n / 32;
    float acc = 0.f;
    for (int b = 0; b < nb; ++b) {
        const auto& B = blk[b];
        float d = fp16_to_fp32(B.d);
        uint32_t qh;
        std::memcpy(&qh, B.qh, 4);
        int8_t vals[32];
        for (int j = 0; j < 16; ++j) {
            int lo = (B.qs[j] & 0x0F) | (((qh >> j) & 1) << 4);
            int hi = (B.qs[j] >> 4)   | (((qh >> (j + 16)) & 1) << 4);
            vals[j]      = (int8_t)(lo - 16);
            vals[j + 16] = (int8_t)(hi - 16);
        }
        int8x16_t v0 = vld1q_s8(vals);
        int8x16_t v1 = vld1q_s8(vals + 16);
        int8x16_t x0 = vld1q_s8(qx + b*32);
        int8x16_t x1 = vld1q_s8(qx + b*32 + 16);
        int32x4_t a = vdotq_s32(vdupq_n_s32(0), v0, x0);
        a = vdotq_s32(a, v1, x1);
        acc += d_act[b] * d * (float)vaddvq_s32(a);
    }
    return acc;
}

LUNA_DOTPROD_TARGET
float dot_q8_0_sdot(const void* src, const int8_t* qx,
                     const float* d_act, const int* sum_qx, int n) {
    (void)sum_qx;
    const auto* blk = (const block_q8_0*)src;
    int nb = n / 32;
    float acc = 0.f;
    for (int b = 0; b < nb; ++b) {
        float d = fp16_to_fp32(blk[b].d);
        int8x16_t v0 = vld1q_s8(blk[b].qs);
        int8x16_t v1 = vld1q_s8(blk[b].qs + 16);
        int8x16_t x0 = vld1q_s8(qx + b*32);
        int8x16_t x1 = vld1q_s8(qx + b*32 + 16);
        int32x4_t a = vdotq_s32(vdupq_n_s32(0), v0, x0);
        a = vdotq_s32(a, v1, x1);
        acc += d_act[b] * d * (float)vaddvq_s32(a);
    }
    return acc;
}

bool has_dotprod() {
    static int cached = -1;
    if (cached < 0) {
#if defined(__linux__)
        unsigned long hw = getauxval(AT_HWCAP);
        cached = (hw & HWCAP_ASIMDDP) ? 1 : 0;
#else
        // macOS/iOS em arm64 (ex: Apple Silicon) — sem checagem de HWCAP
        // implementada aqui; assume ausente por segurança (cai no caminho
        // genérico, correto e só um pouco mais lento).
        cached = 0;
#endif
    }
    return cached != 0;
}

#else // x86/x64 (PC comum) — nunca entra no caminho dotprod

float dot_q4_K_sdot(const void*, const int8_t*, const float*, const int*, int) { return 0.f; }
float dot_q5_0_sdot(const void*, const int8_t*, const float*, const int*, int) { return 0.f; }
float dot_q8_0_sdot(const void*, const int8_t*, const float*, const int*, int) { return 0.f; }

bool has_dotprod() { return false; }

#endif

}
