#pragma once
#include "luna/gguf.h"

namespace luna {

// Detecta em tempo de execução se o chip tem dotprod
bool has_dotprod();

// Quantiza x em int8 (blocos de 32). Preenche qx, d_act, sum_qx.
//   qx[i]      : valor int8 (escala d_act[i/32])
//   d_act[k]   : max|x| / 127 do bloco k
//   sum_qx[k]  : soma dos qx no bloco k
void quantize_q8(const float* x, int8_t* qx, float* d_act, int* sum_qx, int n);

// Dot product de uma linha Q4_K com x já quantizado.
// Fórmula: sum(dequant_q4k[i] * x[i])
//          ≈ sum_k d_act[k] * (d*scale_k*vdot_k - dmin*min_k*sum_qx[k])
float dot_q4_K_sdot(const void* src, const int8_t* qx,
                     const float* d_act, const int* sum_qx, int n);
float dot_q5_0_sdot(const void* src, const int8_t* qx,
                     const float* d_act, const int* sum_qx, int n);
float dot_q8_0_sdot(const void* src, const int8_t* qx,
                     const float* d_act, const int* sum_qx, int n);
// Q6_K: valor = d * scales[i/16] * (q6 - 32), q6 de 6 bits (ql nibble +
// 2 bits do qh). Escala do peso muda a cada 16, a da ativação a cada 32:
// dois vdot de 16 por grupo de 32, somados com as duas escalas — mesma
// fórmula (e mesma ordem de soma) do kernel portátil dot_q6_K_i8, então o
// resultado é bit a bit igual ao dele; só o unpack/dot é NEON.
float dot_q6_K_sdot(const void* src, const int8_t* qx,
                     const float* d_act, const int* sum_qx, int n);

// Versões em lote (prefill): mesma linha contra B ativações (layout de
// lote do fastmm.h), out[b*out_stride]. O unpack NEON de cada bloco é
// feito uma vez e os registradores int8 são reusados nos vdot dos B
// tokens. Só chamar com has_dotprod() (x86: stubs que zeram a saída).
void dot_q4_K_sdot_batch(const void* src, const int8_t* qx,
                         const float* d_act, const int* sum_qx, int n,
                         int B, float* out, int out_stride);
void dot_q5_0_sdot_batch(const void* src, const int8_t* qx,
                         const float* d_act, const int* sum_qx, int n,
                         int B, float* out, int out_stride);
void dot_q8_0_sdot_batch(const void* src, const int8_t* qx,
                         const float* d_act, const int* sum_qx, int n,
                         int B, float* out, int out_stride);
void dot_q6_K_sdot_batch(const void* src, const int8_t* qx,
                         const float* d_act, const int* sum_qx, int n,
                         int B, float* out, int out_stride);

}
