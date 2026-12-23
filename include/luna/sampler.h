#pragma once
#include <vector>
#include <random>
#include <cstdint>

namespace luna {

struct SamplingParams {
    float    temperature = 0.5f;      // mais baixo = menos criativo
    float    top_p       = 0.85f;     // mais estreito = menos variação
    int      top_k       = 25;        // só os 25 melhores
    float    min_p       = 0.08f;     // corta cauda longa
    float    presence_penalty = 0.0f; // evita repetir tópico
    float    repeat_penalty   = 1.05f;// evita loop de palavras
    int      repeat_last_n    = 64;  // só penaliza últimos N tokens
    uint64_t seed = 42;
};

class Sampler {
public:
    explicit Sampler(SamplingParams p);
    int32_t sample(std::vector<float>& logits, int n,
                   const std::vector<int32_t>& history);
    // Ids especiais do modelo carregado (bos/eos do GGUF). Sem eles, o
    // sampler usava ids fixos de Qwen/Llama para todo modelo.
    void set_special_ids(int32_t bos, int32_t eos) { bos_ = bos; eos_ = eos; }
private:
    SamplingParams     p_;
    std::mt19937_64    rng_;
    std::vector<int>   idx_;
    std::vector<float> probs_;
    int32_t bos_ = -1, eos_ = -1;
};

}
