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
    // por zero (ex: --temp negativo, top_p > 1, repeat_penalty 0). As
    // comparações são escritas na forma !(faixa) para NaN também cair no
    // valor seguro: com NaN, toda comparação direta é falsa e o NaN
    // atravessava a sanitização antiga.
    if (!(p_.top_p > 0.f && p_.top_p <= 1.f)) p_.top_p = 1.f;
    if (!(p_.min_p >= 0.f && p_.min_p < 1.f)) p_.min_p = 0.f;
    if (p_.top_k < 0) p_.top_k = 0;
    if (!(p_.repeat_penalty > 0.f) || !std::isfinite(p_.repeat_penalty))
        p_.repeat_penalty = 1.f;
    if (!std::isfinite(p_.presence_penalty)) p_.presence_penalty = 0.f;
    if (std::isnan(p_.temperature)) p_.temperature = 0.f;  // NaN = guloso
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
        // Argmax ignorando NaN (NaN no id 0 travava o guloso no 0);
        // empate fica com o menor id. Tudo NaN devolve 0.
        int best = -1;
        for (int i = 0; i < n; ++i)
            if (!std::isnan(logits[i]) &&
                (best < 0 || logits[i] > logits[best])) best = i;
        return best < 0 ? 0 : best;
    }
    // Temperatura minúscula estourava os logits para +-inf e o softmax
    // virava NaN. Trava em 0.05: abaixo disso o resultado já é guloso.
    float temp = p_.temperature < 0.05f ? 0.05f : p_.temperature;

    // Top-k PRIMEIRO, softmax só nos k melhores. Antes: temperatura +
    // exp() + normalização no vocab inteiro (151936 exps por token no
    // Qwen) pra depois descartar tudo menos 25.
    // ATENÇÃO, mudança de semântica do top_p: antes o cum do núcleo era
    // medido sobre a massa do vocab inteiro; agora, sobre as probs
    // renormalizadas dentro dos k (ordem padrão das cadeias de sampler).
    // O keep só pode encolher, nunca crescer (ex: probs .45/.35/.10/.10,
    // k=3, top_p=.85: antes keep=3, agora keep=2). O min_p não muda:
    // p_i/p_max é invariante à renormalização. Com top_p=1 as duas
    // distribuições coincidem. Ver frentes/sampler/DESENHO.md.
    // As penalidades acima já foram aplicadas — a seleção vê os logits
    // finais. Com top_k desligado (0), k = n e o caminho é o antigo.
    int k = p_.top_k > 0 ? std::min(p_.top_k, n) : n;
    // NaN conta como -inf na ordenação (comparador precisa ser uma ordem
    // estrita fraca; NaN cru quebraria nth_element/sort).
    auto maior = [&](int a, int b) {
        float la = logits[a], lb = logits[b];
        if (std::isnan(la)) return std::isnan(lb) && a < b;
        if (std::isnan(lb)) return true;
        if (la != lb) return la > lb;
        return a < b;  // empate: menor id primeiro (determinístico)
    };
    if (k < n && k <= 256) {
        // Varredura com limiar: mantém os k melhores num buffer pequeno;
        // cada token custa 1 comparação contra o menor do buffer (troca
        // é rara). Medido na VM: nth_element sobre 151936 ids saiu MAIS
        // lento que o caminho antigo; esta varredura é a barata.
        idx_.resize(k);
        for (int i = 0; i < k; ++i) idx_[i] = i;
        auto valor = [&](int id) {
            float v = logits[id];
            return std::isnan(v) ? -INFINITY : v;
        };
        int pior = 0;
        for (int i = 1; i < k; ++i) if (valor(idx_[i]) < valor(idx_[pior])) pior = i;
        float limiar = valor(idx_[pior]);
        for (int i = k; i < n; ++i) {
            if (!(logits[i] > limiar)) continue;  // NaN nunca entra
            idx_[pior] = i;
            pior = 0;
            for (int j = 1; j < k; ++j) if (valor(idx_[j]) < valor(idx_[pior])) pior = j;
            limiar = valor(idx_[pior]);
        }
    } else {
        idx_.resize(n);
        for (int i = 0; i < n; ++i) idx_[i] = i;
        if (k < n) std::nth_element(idx_.begin(), idx_.begin() + k, idx_.end(), maior);
    }
    std::sort(idx_.begin(), idx_.begin() + k, maior);
    while (k > 0 && std::isnan(logits[idx_[k - 1]])) --k;  // cauda NaN fora
    if (k == 0) return 0;                                  // tudo NaN
    float mx = logits[idx_[0]];
    if (!std::isfinite(mx)) return idx_[0];  // mx +inf/-inf: sem softmax

    probs_.resize(k);
    float sum = 0.f;
    for (int i = 0; i < k; ++i) {
        probs_[i] = std::exp((logits[idx_[i]] - mx) / temp);
        sum += probs_[i];
    }
    if (!(sum > 0.f) || !std::isfinite(sum)) return idx_[0];
    float inv = 1.f / sum;
    for (int i = 0; i < k; ++i) probs_[i] *= inv;

    int keep = k;
    if (p_.top_p < 1.f) {  // top_p=1 desliga o núcleo de verdade (antes o
        float cum = 0.f;   // cum float chegava a 1.0 e cortava a cauda)
        for (int i = 0; i < k; ++i) {
            cum += probs_[i];
            if (cum >= p_.top_p) { keep = i + 1; break; }
        }
    }

    if (p_.min_p > 0.f) {
        float thr = p_.min_p * probs_[0];
        int m = 0;
        while (m < keep && probs_[m] >= thr) ++m;
        if (m > 0) keep = m;
    }

    probs_.resize(keep);
    float s = 0.f;
    for (int i = 0; i < keep; ++i) s += probs_[i];
    for (int i = 0; i < keep; ++i) probs_[i] /= s;

    std::discrete_distribution<int> dist(probs_.begin(), probs_.end());
    return idx_[dist(rng_)];
}

}
