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

}
