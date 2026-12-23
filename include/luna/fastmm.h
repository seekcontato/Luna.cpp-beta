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

// GEMM de prefill: a MESMA linha de peso contra B ativações quantizadas
// (qx/d_act/sum_qx no layout de lote: token b em b*n / b*(n/32)).
// out[b*out_stride] recebe o dot do token b. Diferença pro loop de
// row_dot_q8: cada bloco do peso é desempacotado (nibbles, escalas,
// h2f) UMA vez e reusado pelos B tokens — antes era B vezes por linha.
// A ordem de soma em float por token é a mesma do kernel de 1 token,
// então o resultado é bit a bit igual ao loop antigo (teste cobre).
// B=1 cai no kernel simples. Quem chama decide o limiar (nos backends
// Qwen2/Qwen3: B>=8; abaixo disso o unpack não se paga — medido).
void row_dot_q8_batch(GgmlType t, const void* row, const int8_t* qx,
                      const float* d_act, const int* sum_qx, int n,
                      int B, float* out, int out_stride);

// ---- Fusão de decode: vários matvecs com a MESMA entrada, um dispatch só ----
// Q/K/V e gate/up compartilham a entrada xb. O caminho antigo fazia, por
// camada: 3+2 quantize_q8 da MESMA ativação (lround por elemento, serial)
// e 3+2 parallel_for (acordar o pool, barreira no fim) — e K/V sozinhos
// têm poucas linhas (ex. 128 no Qwen2.5-0.5B), então a sincronização
// pesava mais que o trabalho. Aqui: quantiza 1x e um parallel_for só
// sobre a soma das linhas de todos os itens. Cada linha continua sendo
// row_dot_q8 com a mesma ativação quantizada => resultado BIT A BIT
// igual ao caminho separado (teste cobre). Sem repack/cópia de pesos:
// zero RAM extra (repack duplicaria o modelo no A32).
// Devolve false (sem escrever nada) se algum item não tiver kernel
// rápido ou se LUNA_NO_FUSE=1 — quem chama cai no caminho antigo.
struct MatvecItem {
    float* o = nullptr;            // saída (n_out floats)
    const TensorInfo* t = nullptr; // pesos
    int n_out = 0;
};
bool matvec_fused_q8(const MatvecItem* items, int n_items,
                     const float* x, int n_in);

}
