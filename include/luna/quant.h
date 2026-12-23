#pragma once
#include "luna/gguf.h"

namespace luna {

using DequantFn = void(*)(const void* src, float* dst, int64_t n);

size_t      ggml_type_size  (GgmlType t);
int         ggml_blck_size  (GgmlType t);
size_t      ggml_row_bytes  (GgmlType t, int n);
DequantFn   get_dequant     (GgmlType t);
const char* ggml_type_name  (GgmlType t);
// Motivo em pt-BR quando o tipo é reconhecido mas NÃO tem dequantização
// (ex: IQ com grade, variantes de GPU, tipos removidos). Retorna nullptr
// quando o tipo é suportado ou totalmente desconhecido.
const char* ggml_type_unsupported_reason(GgmlType t);

void dequant_f32 (const void*, float*, int64_t);
void dequant_f16 (const void*, float*, int64_t);
void dequant_bf16(const void*, float*, int64_t);
void dequant_i8  (const void*, float*, int64_t);
void dequant_i16 (const void*, float*, int64_t);
void dequant_i32 (const void*, float*, int64_t);
void dequant_i64 (const void*, float*, int64_t);
void dequant_f64 (const void*, float*, int64_t);
void dequant_f8_e4m3(const void*, float*, int64_t);
void dequant_q1_0(const void*, float*, int64_t);
void dequant_q2_0(const void*, float*, int64_t);
void dequant_q4_0(const void*, float*, int64_t);
void dequant_q4_1(const void*, float*, int64_t);
void dequant_q5_0(const void*, float*, int64_t);
void dequant_q5_1(const void*, float*, int64_t);
void dequant_q8_0(const void*, float*, int64_t);
void dequant_q8_1(const void*, float*, int64_t);
void dequant_q2_K(const void*, float*, int64_t);
void dequant_q3_K(const void*, float*, int64_t);
void dequant_q4_K(const void*, float*, int64_t);
void dequant_q5_K(const void*, float*, int64_t);
void dequant_q6_K(const void*, float*, int64_t);
void dequant_q8_K(const void*, float*, int64_t);
void dequant_iq4_nl(const void*, float*, int64_t);
void dequant_iq4_xs(const void*, float*, int64_t);
void dequant_iq2_xxs(const void*, float*, int64_t);
void dequant_iq2_xs (const void*, float*, int64_t);
void dequant_iq2_s  (const void*, float*, int64_t);
void dequant_iq3_xxs(const void*, float*, int64_t);
void dequant_iq3_s  (const void*, float*, int64_t);
void dequant_iq1_s  (const void*, float*, int64_t);
void dequant_iq1_m  (const void*, float*, int64_t);
void dequant_tq1_0(const void*, float*, int64_t);
void dequant_tq2_0(const void*, float*, int64_t);
void dequant_mxfp4(const void*, float*, int64_t);
void dequant_nvfp4(const void*, float*, int64_t);

}
