#pragma once
// Backend Whisper real (ggml legado .bin do whisper.cpp) — Luna.cpp-beta.
// Lê o formato oficial ggml-base-q5_1.bin (magic "ggml", NÃO GGUF):
// header/hparams, filtros mel do próprio arquivo, vocabulário BPE e
// tensores (f32/f16/q5_1 e demais tipos com dequant no quant.cpp).
// Encoder conv+transformer, decoder greedy/beam com cross-attention e
// KV cache do self-attention. Sem dependência externa.
#include "luna/transcricao.h"
#include <memory>

namespace luna {
namespace stt {

// Cria o backend Whisper (arch "whisper", formato ggml legado .bin).
// GGUF arch whisper de terceiros é recusado na carga com o motivo
// (layout não padronizado), nunca rodado no chute.
std::unique_ptr<ITranscriptionBackend> create_whisper_backend();

}  // namespace stt
}  // namespace luna
