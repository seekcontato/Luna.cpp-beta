#pragma once
#include "luna/qwen2.h"

namespace luna {

// Backend da familia "llama" (general.architecture = "llama" no GGUF:
// Llama 2/3/3.1/3.2, Mistral denso, TinyLlama, SmolLM2, ...).
//
// Nao e um forward novo: e o Qwen2Backend com as opcoes da familia
// (ver o comentario em qwen2.h). O que muda de verdade:
//   - RoPE intercalado (NORM), que e o layout dos pesos Q/K permutados
//     pelo conversor GGUF do llama.cpp — usar o split-half do Qwen2
//     aqui degrada a atencao sem gerar lixo obvio.
//   - Sem bias em Q/K/V (ausente no tensor = no-op, ja era assim).
//   - rope_freqs.weight do Llama 3.1+ e rope.scaling linear aplicados;
//     YaRN e recusado no load (sem implementar, seria degradacao muda).
//   - Template de conversa detectado pelo vocab: headers do Llama 3
//     (<|start_header_id|>...<|eot_id|>) quando os tokens existem,
//     ChatML nas derivadas, [INST] do Llama 2-Chat/Mistral-Instruct,
//     senao texto puro com BOS (modelo base BPE ou SentencePiece).
//   - Tokenizer BPE ("gpt2": Llama 3, SmolLM2) e SentencePiece
//     ("llama": Llama 2, Mistral, TinyLlama — merges por score, ▁,
//     byte fallback <0xXX>; ver Tokenizer::load_spm).
//   - Validacao estrita: tensor faltando/com dimensao errada, MoE
//     (expert_count > 0, ex. Mixtral na mesma arch), YaRN e
//     SentencePiece sem scores compativeis sao recusados com o
//     motivo em pt-BR, em vez de rodar errado.
//   - Janela: min(2048, context_length, sliding_window se houver) —
//     com a sequencia dentro da janela deslizante, atencao causal
//     cheia e identica a deslizante, entao nao precisa de mascara.
class LlamaBackend : public Qwen2Backend {
public:
    LlamaBackend() {
        family_ = "llama";
        tag_ = "llama";
        chat_template_ = "plain";  // load_impl detecta pelo vocab
        def_name_ = "Llama";
        def_layers_ = 32;          // Llama 2 7B; GGUF real traz tudo
        def_heads_ = 32;
        def_kv_heads_ = 32;
        def_ff_ = 11008;
        def_head_dim_ = 128;
        def_rope_theta_ = 10000.0f;  // Llama 2/Mistral; Llama 3 traz 500000
        def_rms_eps_ = 1e-5f;
        def_bos_ = 1;
        def_eos_ = 2;
        rope_interleaved_ = true;
        strict_ = true;
    }
    bool load(GgufFile& g) override { return load_impl(g); }
};

}
