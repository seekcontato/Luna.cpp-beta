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
// Aqui, as funções que usam vdotq_s32 ficam marcadas com um atributo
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
struct block_q6_K { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; uint16_t d; };
static_assert(sizeof(block_q6_K) == 210, "bloco Q6_K tem 210 bytes");

static inline void gsm_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j+4] & 63; }
    else {
        *d = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4);
        *m = (q[j+4] >>  4) | ((q[j]   >> 6) << 4);
    }
}

// Quantização de ativação pra int8.
// No decode do Qwen2.5-0.5B são 182.144 elementos/token (97 chamadas:
// 4/camada + LM head), TODOS seriais na thread principal antes de cada
// matvec. A versão escalar faz 1 chamada lroundf() por elemento (o
// compilador não inlineia: verificado no binário x86 e esperado no
// bionic). A versão NEON abaixo é BIT A BIT igual à escalar:
//  - amax: max é exato, ordem não importa (sem NaN na ativação);
//  - d/id: mesmas contas escalares;
//  - arredondamento: lround = "metade pra longe de zero". Aqui:
//    trunc(v + copysign(0.5, v)), exato para |v| < 2^22 (a soma não
//    perde bits nessa faixa) e aqui |v| <= ~127 por construção;
//    empates k+0.5 vão pra longe de zero, igual ao lround;
//  - clamp [-128,127] e soma inteira: idênticos.
// Só usa NEON base (ARMv8.0: vmaxvq/vcvtq truncante), sem dotprod e
// sem instrução de arredondamento v8.2 — roda em qualquer aarch64.
#if defined(__aarch64__)
static void quantize_q8_neon(const float* x, int8_t* qx, float* d_act,
                             int* sum_qx, int n) {
    const int nb = n / 32;
    const uint32x4_t sinal = vdupq_n_u32(0x80000000u);
    const uint32x4_t meio  = vdupq_n_u32(0x3F000000u);  // bits de 0.5f
    for (int b = 0; b < nb; ++b) {
        const float* xb = x + b * 32;
        float32x4_t v[8];
        for (int i = 0; i < 8; ++i) v[i] = vld1q_f32(xb + i * 4);
        float32x4_t a = vabsq_f32(v[0]);
        for (int i = 1; i < 8; ++i) a = vmaxq_f32(a, vabsq_f32(v[i]));
        const float amax = vmaxvq_f32(a);
        const float d = amax / 127.f;
        const float id = d > 1e-20f ? 1.f / d : 0.f;
        d_act[b] = d;
        const float32x4_t vid = vdupq_n_f32(id);
        int32x4_t iv[8];
        int32x4_t soma = vdupq_n_s32(0);
        for (int i = 0; i < 8; ++i) {
            float32x4_t t = vmulq_f32(v[i], vid);
            float32x4_t hs = vreinterpretq_f32_u32(vorrq_u32(
                vandq_u32(vreinterpretq_u32_f32(t), sinal), meio));
            iv[i] = vcvtq_s32_f32(vaddq_f32(t, hs));  // trunca p/ zero
            iv[i] = vmaxq_s32(iv[i], vdupq_n_s32(-128));
            iv[i] = vminq_s32(iv[i], vdupq_n_s32(127));
            soma = vaddq_s32(soma, iv[i]);
        }
        sum_qx[b] = vaddvq_s32(soma);
        // empacota 8x int32x4 -> 2x int8x16, ordem original preservada
        int16x8_t p0 = vcombine_s16(vmovn_s32(iv[0]), vmovn_s32(iv[1]));  // 0..7
        int16x8_t p1 = vcombine_s16(vmovn_s32(iv[2]), vmovn_s32(iv[3]));  // 8..15
        int16x8_t p2 = vcombine_s16(vmovn_s32(iv[4]), vmovn_s32(iv[5]));  // 16..23
        int16x8_t p3 = vcombine_s16(vmovn_s32(iv[6]), vmovn_s32(iv[7]));  // 24..31
        vst1q_s8(qx + b * 32,
                 vcombine_s8(vmovn_s16(p0), vmovn_s16(p1)));
        vst1q_s8(qx + b * 32 + 16,
                 vcombine_s8(vmovn_s16(p2), vmovn_s16(p3)));
    }
}
#endif

void quantize_q8(const float* x, int8_t* qx, float* d_act, int* sum_qx, int n) {
#if defined(__aarch64__)
    quantize_q8_neon(x, qx, d_act, sum_qx, n);
    return;
#endif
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
        // Unpack NEON (antes: loop escalar de 16 + ida/volta à stack).
        // O 5º bit do valor j é o bit j do qh (j+16 pro hi). Pra cada
        // lane: tbl pega o byte do qh que contém o bit (j/8, ou 2+j/8),
        // o shift variável leva o bit (j%8) pra posição 4 e a máscara
        // 0x10 isola. Resultado idêntico ao escalar, lane a lane.
        static const uint8_t idx_lo[16] = {0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1};
        static const uint8_t idx_hi[16] = {2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3};
        static const int8_t  sh_bit[16] = {4,3,2,1,0,-1,-2,-3,4,3,2,1,0,-1,-2,-3};
        uint8x16_t qhb = vreinterpretq_u8_u32(vdupq_n_u32(qh));
        int8x16_t sh = vld1q_s8(sh_bit);
        uint8x16_t bit_lo = vandq_u8(vshlq_u8(vqtbl1q_u8(qhb, vld1q_u8(idx_lo)), sh),
                                     vdupq_n_u8(0x10));
        uint8x16_t bit_hi = vandq_u8(vshlq_u8(vqtbl1q_u8(qhb, vld1q_u8(idx_hi)), sh),
                                     vdupq_n_u8(0x10));
        uint8x16_t qs = vld1q_u8(B.qs);
        int8x16_t v0 = vsubq_s8(vreinterpretq_s8_u8(
            vorrq_u8(vandq_u8(qs, vdupq_n_u8(0x0F)), bit_lo)), vdupq_n_s8(16));
        int8x16_t v1 = vsubq_s8(vreinterpretq_s8_u8(
            vorrq_u8(vshrq_n_u8(qs, 4), bit_hi)), vdupq_n_s8(16));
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

LUNA_DOTPROD_TARGET
float dot_q6_K_sdot(const void* src, const int8_t* qx,
                     const float* d_act, const int* sum_qx, int n) {
    (void)sum_qx;  // o -32 entra no valor int8, não precisa de correção
    const auto* blk = (const block_q6_K*)src;
    int nb = n / 256;
    float acc = 0.f;
    const uint8x16_t m0F = vdupq_n_u8(0x0F);
    const uint8x16_t m30 = vdupq_n_u8(0x30);
    const int8x16_t  c32 = vdupq_n_s8(32);
    for (int b = 0; b < nb; ++b) {
        const auto& B = blk[b];
        const float d = fp16_to_fp32(B.d);
        const uint8_t* ql = B.ql;
        const uint8_t* qh = B.qh;
        const int8_t*  sc = B.scales;
        const int8_t*  x  = qx + b * 256;
        const float*   da = d_act + b * 8;
        for (int half = 0; half < 2; ++half) {
            // 128 valores: ql[0..63] (nibbles), qh[0..31] (2 bits altos
            // de cada um dos 4 grupos de 32). Grupo g, posição l:
            //   g0: (ql[l]    &0xF) | ((qh[l]>>0 &3)<<4)
            //   g1: (ql[l+32] &0xF) | ((qh[l]>>2 &3)<<4)
            //   g2: (ql[l]    >>4 ) | ((qh[l]>>4 &3)<<4)
            //   g3: (ql[l+32] >>4 ) | ((qh[l]>>6 &3)<<4)
            // Os 2 bits altos viram máscara 0x30 com um shift só:
            // ((qh>>0)&3)<<4 == (qh<<4)&0x30, ((qh>>2)&3)<<4 == (qh<<2)&0x30,
            // ((qh>>4)&3)<<4 == qh&0x30,       ((qh>>6)&3)<<4 == (qh>>2)&0x30.
            uint8x16_t ql0 = vld1q_u8(ql),      ql1 = vld1q_u8(ql + 16);
            uint8x16_t ql2 = vld1q_u8(ql + 32), ql3 = vld1q_u8(ql + 48);
            uint8x16_t qh0 = vld1q_u8(qh),      qh1 = vld1q_u8(qh + 16);
            // v[g][metade de 16], já com o -32 (faixa -32..31 cabe em int8)
            int8x16_t v[4][2];
            v[0][0] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, m0F), vandq_u8(vshlq_n_u8(qh0, 4), m30))), c32);
            v[0][1] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, m0F), vandq_u8(vshlq_n_u8(qh1, 4), m30))), c32);
            v[1][0] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql2, m0F), vandq_u8(vshlq_n_u8(qh0, 2), m30))), c32);
            v[1][1] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql3, m0F), vandq_u8(vshlq_n_u8(qh1, 2), m30))), c32);
            v[2][0] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4), vandq_u8(qh0, m30))), c32);
            v[2][1] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1, 4), vandq_u8(qh1, m30))), c32);
            v[3][0] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql2, 4), vandq_u8(vshrq_n_u8(qh0, 2), m30))), c32);
            v[3][1] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql3, 4), vandq_u8(vshrq_n_u8(qh1, 2), m30))), c32);
            for (int g = 0; g < 4; ++g) {
                const int8_t* xg = x + g * 32;
                int p0 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), v[g][0], vld1q_s8(xg)));
                int p1 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), v[g][1], vld1q_s8(xg + 16)));
                // Mesma fórmula/ordem do dot_q6_K_i8 portátil.
                acc += d * da[half * 4 + g] *
                       ((float)sc[g * 2] * (float)p0 + (float)sc[g * 2 + 1] * (float)p1);
            }
            ql += 64; qh += 32; sc += 8; x += 128;
        }
    }
    return acc;
}

// ---- Lote (prefill): unpack NEON 1x por bloco, vdot reusado p/ B tokens ----
// Mesma ordem de soma em float dos kernels de 1 token acima (bit a bit
// igual ao loop antigo). acc[] fatura até 32 tokens por passada.

LUNA_DOTPROD_TARGET
void dot_q4_K_sdot_batch(const void* src, const int8_t* qx,
                         const float* d_act, const int* sum_qx, int n,
                         int B, float* out, int out_stride) {
    const auto* blk = (const block_q4_K*)src;
    const int nb = n / 256, nb32 = n / 32;
    for (int t0 = 0; t0 < B; t0 += 32) {
        const int bt = B - t0 < 32 ? B - t0 : 32;
        float acc[32] = {};
        for (int b = 0; b < nb; ++b) {
            const auto& Blk = blk[b];
            const float d = fp16_to_fp32(Blk.d);
            const float dm = fp16_to_fp32(Blk.dmin);
            const uint8_t* q = Blk.qs;
            int is = 0;
            for (int j = 0; j < 128; j += 32) {
                uint8_t sc0, m0, sc1, m1;
                gsm_k4(is + 0, Blk.scales, &sc0, &m0);
                gsm_k4(is + 1, Blk.scales, &sc1, &m1);
                uint8x16_t qa = vld1q_u8(q);
                uint8x16_t qb = vld1q_u8(q + 16);
                int8x16_t loa = vreinterpretq_s8_u8(vandq_u8(qa, vdupq_n_u8(0x0F)));
                int8x16_t lob = vreinterpretq_s8_u8(vandq_u8(qb, vdupq_n_u8(0x0F)));
                int8x16_t hia = vreinterpretq_s8_u8(vshrq_n_u8(qa, 4));
                int8x16_t hib = vreinterpretq_s8_u8(vshrq_n_u8(qb, 4));
                for (int t = 0; t < bt; ++t) {
                    const int8_t* xp = qx + (size_t)(t0 + t) * n + b * 256 + j * 2;
                    const float* d_act_b = d_act + (size_t)(t0 + t) * nb32 + b * 8;
                    const int* sum_b = sum_qx + (size_t)(t0 + t) * nb32 + b * 8;
                    int32x4_t a0 = vdotq_s32(vdupq_n_s32(0), loa, vld1q_s8(xp + 0));
                    int32x4_t a1 = vdotq_s32(vdupq_n_s32(0), lob, vld1q_s8(xp + 16));
                    int32x4_t a2 = vdotq_s32(vdupq_n_s32(0), hia, vld1q_s8(xp + 32));
                    int32x4_t a3 = vdotq_s32(vdupq_n_s32(0), hib, vld1q_s8(xp + 48));
                    int dot_lo = vaddvq_s32(vaddq_s32(a0, a1));
                    int dot_hi = vaddvq_s32(vaddq_s32(a2, a3));
                    acc[t] += d_act_b[is + 0] * (d * sc0 * (float)dot_lo - dm * m0 * (float)sum_b[is + 0]);
                    acc[t] += d_act_b[is + 1] * (d * sc1 * (float)dot_hi - dm * m1 * (float)sum_b[is + 1]);
                }
                q += 32;
                is += 2;
            }
        }
        for (int t = 0; t < bt; ++t) out[(size_t)(t0 + t) * out_stride] = acc[t];
    }
}

LUNA_DOTPROD_TARGET
void dot_q5_0_sdot_batch(const void* src, const int8_t* qx,
                         const float* d_act, const int* sum_qx, int n,
                         int B, float* out, int out_stride) {
    (void)sum_qx;
    const auto* blk = (const block_q5_0*)src;
    const int nb = n / 32;
    static const uint8_t idx_lo[16] = {0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1};
    static const uint8_t idx_hi[16] = {2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3};
    static const int8_t  sh_bit[16] = {4,3,2,1,0,-1,-2,-3,4,3,2,1,0,-1,-2,-3};
    for (int t0 = 0; t0 < B; t0 += 32) {
        const int bt = B - t0 < 32 ? B - t0 : 32;
        float acc[32] = {};
        for (int b = 0; b < nb; ++b) {
            const auto& Blk = blk[b];
            const float d = fp16_to_fp32(Blk.d);
            uint32_t qh;
            std::memcpy(&qh, Blk.qh, 4);
            uint8x16_t qhb = vreinterpretq_u8_u32(vdupq_n_u32(qh));
            int8x16_t sh = vld1q_s8(sh_bit);
            uint8x16_t bit_lo = vandq_u8(vshlq_u8(vqtbl1q_u8(qhb, vld1q_u8(idx_lo)), sh),
                                         vdupq_n_u8(0x10));
            uint8x16_t bit_hi = vandq_u8(vshlq_u8(vqtbl1q_u8(qhb, vld1q_u8(idx_hi)), sh),
                                         vdupq_n_u8(0x10));
            uint8x16_t qs = vld1q_u8(Blk.qs);
            int8x16_t v0 = vsubq_s8(vreinterpretq_s8_u8(
                vorrq_u8(vandq_u8(qs, vdupq_n_u8(0x0F)), bit_lo)), vdupq_n_s8(16));
            int8x16_t v1 = vsubq_s8(vreinterpretq_s8_u8(
                vorrq_u8(vshrq_n_u8(qs, 4), bit_hi)), vdupq_n_s8(16));
            for (int t = 0; t < bt; ++t) {
                const int8_t* x = qx + (size_t)(t0 + t) * n + b * 32;
                int32x4_t a = vdotq_s32(vdupq_n_s32(0), v0, vld1q_s8(x));
                a = vdotq_s32(a, v1, vld1q_s8(x + 16));
                acc[t] += d_act[(size_t)(t0 + t) * nb + b] * d * (float)vaddvq_s32(a);
            }
        }
        for (int t = 0; t < bt; ++t) out[(size_t)(t0 + t) * out_stride] = acc[t];
    }
}

LUNA_DOTPROD_TARGET
void dot_q8_0_sdot_batch(const void* src, const int8_t* qx,
                         const float* d_act, const int* sum_qx, int n,
                         int B, float* out, int out_stride) {
    (void)sum_qx;
    const auto* blk = (const block_q8_0*)src;
    const int nb = n / 32;
    for (int t0 = 0; t0 < B; t0 += 32) {
        const int bt = B - t0 < 32 ? B - t0 : 32;
        float acc[32] = {};
        for (int b = 0; b < nb; ++b) {
            const float d = fp16_to_fp32(blk[b].d);
            int8x16_t v0 = vld1q_s8(blk[b].qs);
            int8x16_t v1 = vld1q_s8(blk[b].qs + 16);
            for (int t = 0; t < bt; ++t) {
                const int8_t* x = qx + (size_t)(t0 + t) * n + b * 32;
                int32x4_t a = vdotq_s32(vdupq_n_s32(0), v0, vld1q_s8(x));
                a = vdotq_s32(a, v1, vld1q_s8(x + 16));
                acc[t] += d_act[(size_t)(t0 + t) * nb + b] * d * (float)vaddvq_s32(a);
            }
        }
        for (int t = 0; t < bt; ++t) out[(size_t)(t0 + t) * out_stride] = acc[t];
    }
}

LUNA_DOTPROD_TARGET
void dot_q6_K_sdot_batch(const void* src, const int8_t* qx,
                         const float* d_act, const int* sum_qx, int n,
                         int B, float* out, int out_stride) {
    (void)sum_qx;
    const auto* blk = (const block_q6_K*)src;
    const int nb = n / 256, nb32 = n / 32;
    const uint8x16_t m0F = vdupq_n_u8(0x0F);
    const uint8x16_t m30 = vdupq_n_u8(0x30);
    const int8x16_t  c32 = vdupq_n_s8(32);
    for (int t0 = 0; t0 < B; t0 += 32) {
        const int bt = B - t0 < 32 ? B - t0 : 32;
        float acc[32] = {};
        for (int b = 0; b < nb; ++b) {
            const auto& Blk = blk[b];
            const float d = fp16_to_fp32(Blk.d);
            const uint8_t* ql = Blk.ql;
            const uint8_t* qh = Blk.qh;
            const int8_t*  sc = Blk.scales;
            for (int half = 0; half < 2; ++half) {
                uint8x16_t ql0 = vld1q_u8(ql),      ql1 = vld1q_u8(ql + 16);
                uint8x16_t ql2 = vld1q_u8(ql + 32), ql3 = vld1q_u8(ql + 48);
                uint8x16_t qh0 = vld1q_u8(qh),      qh1 = vld1q_u8(qh + 16);
                // Grupo a grupo (2 registradores de peso vivos, não 8):
                // unpack uma vez, vdot reusado pelos bt tokens. As
                // máscaras 0x30 são as do kernel de 1 token.
                for (int g = 0; g < 4; ++g) {
                    int8x16_t v0, v1;
                    switch (g) {
                        case 0:
                            v0 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, m0F), vandq_u8(vshlq_n_u8(qh0, 4), m30))), c32);
                            v1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, m0F), vandq_u8(vshlq_n_u8(qh1, 4), m30))), c32);
                            break;
                        case 1:
                            v0 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql2, m0F), vandq_u8(vshlq_n_u8(qh0, 2), m30))), c32);
                            v1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql3, m0F), vandq_u8(vshlq_n_u8(qh1, 2), m30))), c32);
                            break;
                        case 2:
                            v0 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4), vandq_u8(qh0, m30))), c32);
                            v1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1, 4), vandq_u8(qh1, m30))), c32);
                            break;
                        default:
                            v0 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql2, 4), vandq_u8(vshrq_n_u8(qh0, 2), m30))), c32);
                            v1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql3, 4), vandq_u8(vshrq_n_u8(qh1, 2), m30))), c32);
                            break;
                    }
                    for (int t = 0; t < bt; ++t) {
                        const int8_t* xg = qx + (size_t)(t0 + t) * n + b * 256 + half * 128 + g * 32;
                        const float* da = d_act + (size_t)(t0 + t) * nb32 + b * 8;
                        int p0 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), v0, vld1q_s8(xg)));
                        int p1 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), v1, vld1q_s8(xg + 16)));
                        acc[t] += d * da[half * 4 + g] *
                                  ((float)sc[g * 2] * (float)p0 + (float)sc[g * 2 + 1] * (float)p1);
                    }
                }
                ql += 64; qh += 32; sc += 8;
            }
        }
        for (int t = 0; t < bt; ++t) out[(size_t)(t0 + t) * out_stride] = acc[t];
    }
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
float dot_q6_K_sdot(const void*, const int8_t*, const float*, const int*, int) { return 0.f; }
// Lote: inalcançável sem dotprod (o despacho do fastmm só chama com
// has_dotprod()); zera a saída em vez de devolver lixo se alguém chamar.
static void zera_batch(int B, float* out, int out_stride) {
    for (int b = 0; b < B; ++b) out[(size_t)b * out_stride] = 0.f;
}
void dot_q4_K_sdot_batch(const void*, const int8_t*, const float*, const int*, int,
                         int B, float* out, int out_stride) { zera_batch(B, out, out_stride); }
void dot_q5_0_sdot_batch(const void*, const int8_t*, const float*, const int*, int,
                         int B, float* out, int out_stride) { zera_batch(B, out, out_stride); }
void dot_q8_0_sdot_batch(const void*, const int8_t*, const float*, const int*, int,
                         int B, float* out, int out_stride) { zera_batch(B, out, out_stride); }
void dot_q6_K_sdot_batch(const void*, const int8_t*, const float*, const int*, int,
                         int B, float* out, int out_stride) { zera_batch(B, out, out_stride); }

bool has_dotprod() { return false; }

#endif

}
