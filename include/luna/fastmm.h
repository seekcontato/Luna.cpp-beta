#pragma once
#include "luna/gguf.h"

namespace luna {

// Tipos que têm kernel rápido (ativação int8 x peso quantizado, sem
// dequantizar a linha pra float). n_in precisa ser múltiplo do bloco
// (256 para Q4_K/Q6_K, 32 para Q5_0/Q8_0).
bool fastmm_supported(GgmlType t, int n_in);

// Produto escalar de UMA linha de peso com a ativação já quantizada por
// quantize_q8() (mesmo formato do sdot). Escolhe sozinho: dotprod (ARM) se o
// chip tiver, senão o kernel portátil abaixo (AVX2/AVX-512 em x86 via
// despacho em tempo de execução; NEON básico em ARM sem dotprod).
float row_dot_q8(GgmlType t, const void* row, const int8_t* qx,
                 const float* d_act, const int* sum_qx, int n);

}
