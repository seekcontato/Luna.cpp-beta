#include "luna/simd.h"
#include <cmath>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#define LUNA_NEON_SIMD 1
#else
#define LUNA_NEON_SIMD 0
#endif

namespace luna {

#if LUNA_NEON_SIMD

float dot_f32_simd(const float* a, const float* b, int n) {
    float32x4_t a0 = vdupq_n_f32(0);
    float32x4_t a1 = vdupq_n_f32(0);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        a0 = vfmaq_f32(a0, vld1q_f32(a + i),     vld1q_f32(b + i));
        a1 = vfmaq_f32(a1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    float s = vaddvq_f32(vaddq_f32(a0, a1));
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

void axpy_simd(float* y, const float* x, float alpha, int n) {
    float32x4_t va = vdupq_n_f32(alpha);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        float32x4_t y0 = vld1q_f32(y + i);
        float32x4_t y1 = vld1q_f32(y + i + 4);
        y0 = vfmaq_f32(y0, va, vld1q_f32(x + i));
        y1 = vfmaq_f32(y1, va, vld1q_f32(x + i + 4));
        vst1q_f32(y + i,     y0);
        vst1q_f32(y + i + 4, y1);
    }
    for (; i < n; ++i) y[i] += alpha * x[i];
}

void rmsnorm_simd(float* o, const float* x, const float* w, int n, float eps) {
    if (n <= 0 || !o || !x) return;
    float32x4_t ss0 = vdupq_n_f32(0);
    float32x4_t ss1 = vdupq_n_f32(0);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        float32x4_t x0 = vld1q_f32(x + i);
        float32x4_t x1 = vld1q_f32(x + i + 4);
        ss0 = vfmaq_f32(ss0, x0, x0);
        ss1 = vfmaq_f32(ss1, x1, x1);
    }
    float ss = vaddvq_f32(vaddq_f32(ss0, ss1));
    for (; i < n; ++i) ss += x[i] * x[i];
    float inv = 1.0f / std::sqrt(ss / n + eps);

    float32x4_t vi = vdupq_n_f32(inv);
    i = 0;
    for (; i + 8 <= n; i += 8) {
        float32x4_t o0 = vmulq_f32(vld1q_f32(x + i), vi);
        float32x4_t o1 = vmulq_f32(vld1q_f32(x + i + 4), vi);
        if (w) { o0 = vmulq_f32(o0, vld1q_f32(w + i)); o1 = vmulq_f32(o1, vld1q_f32(w + i + 4)); }
        vst1q_f32(o + i,     o0);
        vst1q_f32(o + i + 4, o1);
    }
    for (; i < n; ++i) o[i] = x[i] * inv * (w ? w[i] : 1.0f);
}

void layernorm_simd(float* o, const float* x,
                     const float* w, const float* b, int n, float eps) {
    if (n <= 0 || !o || !x) return;
    float32x4_t s0 = vdupq_n_f32(0);
    float32x4_t s1 = vdupq_n_f32(0);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        s0 = vaddq_f32(s0, vld1q_f32(x + i));
        s1 = vaddq_f32(s1, vld1q_f32(x + i + 4));
    }
    float sum = vaddvq_f32(vaddq_f32(s0, s1));
    for (; i < n; ++i) sum += x[i];
    float mean = sum / n;

    float32x4_t vm = vdupq_n_f32(mean);
    float32x4_t vv0 = vdupq_n_f32(0);
    float32x4_t vv1 = vdupq_n_f32(0);
    i = 0;
    for (; i + 8 <= n; i += 8) {
        float32x4_t d0 = vsubq_f32(vld1q_f32(x + i), vm);
        float32x4_t d1 = vsubq_f32(vld1q_f32(x + i + 4), vm);
        vv0 = vfmaq_f32(vv0, d0, d0);
        vv1 = vfmaq_f32(vv1, d1, d1);
    }
    float var = vaddvq_f32(vaddq_f32(vv0, vv1));
    for (; i < n; ++i) { float d = x[i] - mean; var += d * d; }
    var /= n;
    float inv = 1.0f / std::sqrt(var + eps);

    float32x4_t vi = vdupq_n_f32(inv);
    i = 0;
    for (; i + 8 <= n; i += 8) {
        float32x4_t d0 = vmulq_f32(vsubq_f32(vld1q_f32(x + i), vm), vi);
        float32x4_t d1 = vmulq_f32(vsubq_f32(vld1q_f32(x + i + 4), vm), vi);
        if (w) {
            d0 = vmulq_f32(d0, vld1q_f32(w + i));
            d1 = vmulq_f32(d1, vld1q_f32(w + i + 4));
            if (b) { d0 = vaddq_f32(d0, vld1q_f32(b + i)); d1 = vaddq_f32(d1, vld1q_f32(b + i + 4)); }
        }
        vst1q_f32(o + i,     d0);
        vst1q_f32(o + i + 4, d1);
    }
    for (; i < n; ++i) {
        float v = (x[i] - mean) * inv;
        o[i] = w ? v * w[i] + b[i] : v;
    }
}

void softmax_simd(float* x, int n) {
    if (n <= 0 || !x) return;
    float mx = x[0];
    for (int i = 1; i < n; ++i) if (x[i] > mx) mx = x[i];
    float sum = 0.f;
    for (int i = 0; i < n; ++i) { x[i] = std::exp(x[i] - mx); sum += x[i]; }
    float inv = 1.f / sum;
    for (int i = 0; i < n; ++i) x[i] *= inv;
}

#else

// Sem NEON: `s += a[i]*b[i]` com UM acumulador nao vetoriza (a ordem da soma
// float e fixa), entao era um loop escalar puro. Com 8 acumuladores
// independentes o compilador gera AVX/SSE; no x86 ha versoes AVX2+FMA e
// AVX-512 escolhidas em tempo de execucao.
#if defined(__x86_64__) && defined(__GNUC__) && defined(__linux__) && !defined(__ANDROID__)
#define LUNA_SIMD_MV __attribute__((target_clones("arch=skylake-avx512", "avx2,fma", "default")))
#else
#define LUNA_SIMD_MV
#endif

LUNA_SIMD_MV float dot_f32_simd(const float* a, const float* b, int n) {
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int i = 0;
    for (; i + 8 <= n; i += 8)
        for (int j = 0; j < 8; ++j) acc[j] += a[i + j] * b[i + j];
    float s = ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

LUNA_SIMD_MV void axpy_simd(float* y, const float* x, float alpha, int n) {
    for (int i = 0; i < n; ++i) y[i] += alpha * x[i];
}

void rmsnorm_simd(float* o, const float* x, const float* w, int n, float eps) {
    if (n <= 0 || !o || !x) return;
    float ss = dot_f32_simd(x, x, n);
    float inv = 1.0f / std::sqrt(ss / n + eps);
    for (int i = 0; i < n; ++i) o[i] = x[i] * inv * (w ? w[i] : 1.0f);
}

void layernorm_simd(float* o, const float* x,
                     const float* w, const float* b, int n, float eps) {
    if (n <= 0 || !o || !x) return;
    float mean = 0.f;
    for (int i = 0; i < n; ++i) mean += x[i];
    mean /= n;
    float var = 0.f;
    for (int i = 0; i < n; ++i) { float d = x[i] - mean; var += d * d; }
    var /= n;
    float inv = 1.0f / std::sqrt(var + eps);
    for (int i = 0; i < n; ++i) {
        float v = (x[i] - mean) * inv;
        o[i] = w ? v * w[i] + (b ? b[i] : 0.f) : v;
    }
}

void softmax_simd(float* x, int n) {
    if (n <= 0 || !x) return;
    float mx = x[0];
    for (int i = 1; i < n; ++i) if (x[i] > mx) mx = x[i];
    float sum = 0.f;
    for (int i = 0; i < n; ++i) { x[i] = std::exp(x[i] - mx); sum += x[i]; }
    float inv = 1.f / sum;
    for (int i = 0; i < n; ++i) x[i] *= inv;
}

#endif

}
