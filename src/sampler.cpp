#include "luna/sampler.h"
#include <cmath>
#include <algorithm>

namespace luna {

// Tokens que NUNCA devem ser penalizados (EOS, fim de turno, etc).
// Os ids fixos de Qwen/Llama só valem para vocabs grandes: num vocab
// pequeno (ex: MiniGPT, 113 tokens) os ids 0-2 são caracteres comuns
// ('\n', ' ', ...) e isentá-los da penalidade de repetição mudava o
// comportamento do modelo à toa. Por isso, em vocabs <= 1000 só valem
// bos/eos do próprio modelo.
static bool is_special(int id, int vocab, int32_t bos, int32_t eos) {
    if (id == bos || id == eos) return true;
    if (vocab <= 1000) return false;
    // Qwen: bos 151643, eos 151645 (im_end)
    if (id == 151643 || id == 151645) return true;
    // Llama 3: 128000-128009 são especiais
    if (id >= 128000 && id <= 128009) return true;
    // SmolLM2: 0-2 são especiais
    if (id >= 0 && id <= 2) return true;
    return false;
}

Sampler::Sampler(SamplingParams p) : p_(p), rng_(p.seed) {}

int32_t Sampler::sample(std::vector<float>& logits, int n,
                        const std::vector<int32_t>& history) {
    if (n <= 0 || (int)logits.size() < n) return 0;
    // Parâmetros fora da faixa viram valores seguros em vez de NaN/divisão
    // por zero (ex: --temp negativo, top_p > 1, repeat_penalty 0).
    if (p_.top_p <= 0.f || p_.top_p > 1.f) p_.top_p = 1.f;
    if (p_.min_p < 0.f) p_.min_p = 0.f;
    if (p_.min_p >= 1.f) p_.min_p = 0.f;
    if (p_.top_k < 0) p_.top_k = 0;
    if (p_.repeat_penalty <= 0.f) p_.repeat_penalty = 1.f;
    if (p_.repeat_last_n < 0) p_.repeat_last_n = 0;

    int start = (int)history.size() - p_.repeat_last_n;
    if (start < 0) start = 0;

    if (p_.presence_penalty != 0.0f)
        for (int i = start; i < (int)history.size(); ++i) {
            int32_t t = history[i];
            if (t >= 0 && t < n && !is_special(t, n, bos_, eos_))
                logits[t] -= p_.presence_penalty;
        }

    if (p_.repeat_penalty != 1.0f)
        for (int i = start; i < (int)history.size(); ++i) {
            int32_t t = history[i];
            if (t < 0 || t >= n || is_special(t, n, bos_, eos_)) continue;
            if (logits[t] > 0) logits[t] /= p_.repeat_penalty;
            else               logits[t] *= p_.repeat_penalty;
        }

    // temperatura <= 0 = guloso (argmax). Antes caia aqui sem dividir e
    // amostrava em T=1, ou seja, "--temp 0" ficava MAIS aleatorio.
    if (p_.temperature <= 0.f) {
        int best = 0;
        for (int i = 1; i < n; ++i) if (logits[i] > logits[best]) best = i;
        return best;
    }
    // Temperatura minúscula estourava os logits para +-inf e o softmax
    // virava NaN. Trava em 0.05: abaixo disso o resultado já é guloso.
    float temp = p_.temperature < 0.05f ? 0.05f : p_.temperature;
    for (int i = 0; i < n; ++i) logits[i] /= temp;

    // Softmax
    float mx = logits[0];
    for (int i = 1; i < n; ++i) if (logits[i] > mx) mx = logits[i];
    float sum = 0.f;
    for (int i = 0; i < n; ++i) { logits[i] = std::exp(logits[i] - mx); sum += logits[i]; }
    if (!(sum > 0.f) || !std::isfinite(sum)) {
        int best = 0;
        for (int i = 1; i < n; ++i) if (logits[i] > logits[best]) best = i;
        return best;
    }
    float inv = 1.f / sum;
    for (int i = 0; i < n; ++i) logits[i] *= inv;

    int k = p_.top_k > 0 ? std::min(p_.top_k, n) : n;
    idx_.resize(n);
    for (int i = 0; i < n; ++i) idx_[i] = i;
    std::partial_sort(idx_.begin(), idx_.begin() + k, idx_.end(),
        [&](int a, int b){ return logits[a] > logits[b]; });

    float cum = 0.f;
    int keep = k;
    for (int i = 0; i < k; ++i) {
        cum += logits[idx_[i]];
        if (cum >= p_.top_p) { keep = i + 1; break; }
    }

    if (p_.min_p > 0.f) {
        float thr = p_.min_p * logits[idx_[0]];
        int m = 0;
        while (m < keep && logits[idx_[m]] >= thr) ++m;
        if (m > 0) keep = m;
    }

    probs_.resize(keep);
    float s = 0.f;
    for (int i = 0; i < keep; ++i) { probs_[i] = logits[idx_[i]]; s += probs_[i]; }
    for (int i = 0; i < keep; ++i) probs_[i] /= s;

    std::discrete_distribution<int> dist(probs_.begin(), probs_.end());
    return idx_[dist(rng_)];
}

}
