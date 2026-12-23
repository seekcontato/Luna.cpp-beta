#pragma once

namespace luna {

// Dot product a·b com NEON
float dot_f32_simd(const float* a, const float* b, int n);

// y[i] += alpha * x[i]
void axpy_simd(float* y, const float* x, float alpha, int n);

// o = rmsnorm(x, w) — 1 passada pra sum(x²), 1 pra escalar
void rmsnorm_simd(float* o, const float* x, const float* w, int n, float eps);

// o = layernorm(x, w, b) — com bias
void layernorm_simd(float* o, const float* x,
                     const float* w, const float* b, int n, float eps);

// softmax in-place (usa exp escalar, mas soma com SIMD)
void softmax_simd(float* x, int n);

}
