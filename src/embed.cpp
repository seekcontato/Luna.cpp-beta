#include "luna/embed.h"
#include <cmath>
#include <cstdio>
#include <cstring>

namespace luna {

float cosine_similarity(const float* a, const float* b, int dim) {
    if (!a || !b || dim <= 0) return 0.f;
    double dot = 0, na = 0, nb = 0;
    for (int i = 0; i < dim; ++i) {
        dot += (double)a[i] * b[i];
        na += (double)a[i] * a[i];
        nb += (double)b[i] * b[i];
    }
    if (na <= 0 || nb <= 0) return 0.f;
    return (float)(dot / (std::sqrt(na) * std::sqrt(nb)));
}

float cosine_similarity(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) return 0.f;
    return cosine_similarity(a.data(), b.data(), (int)a.size());
}

std::vector<float> l2_normalize(std::vector<float> v) {
    double n = 0;
    for (float x : v) n += (double)x * x;
    n = std::sqrt(n);
    if (n <= 0) return v;
    for (float& x : v) x = (float)(x / n);
    return v;
}

bool embed_tokens(IArchBackend& b, const std::vector<int32_t>& tokens,
                  const std::string& pooling, Embedding& out,
                  std::string* err) {
    auto fail = [&](const std::string& m) {
        if (err) *err = m;
        return false;
    };
    if (pooling != "last" && pooling != "mean")
        return fail("pooling desconhecido '" + pooling + "' (use 'last' ou 'mean')");
    if (tokens.empty())
        return fail("texto vazio: nenhum token para embutir");
    const int H = b.hidden_size();
    if (H <= 0)
        return fail("este backend nao expoe hidden state (modelo sem suporte a embeddings)");
    const int n = (int)tokens.size();
    if (n > b.max_seq_len())
        return fail("texto com " + std::to_string(n) + " tokens passa do contexto do modelo (" +
                    std::to_string(b.max_seq_len()) + ")");

    b.reset();
    std::vector<float> acc((size_t)H, 0.f);
    std::vector<float> last;
    for (int i = 0; i < n; ++i) {
        b.forward_no_logits(tokens[i], i);
        const float* h = b.hidden_state();
        if (!h) return fail("backend nao devolveu hidden state no token " + std::to_string(i));
        if (pooling == "mean") {
            for (int j = 0; j < H; ++j) acc[j] += h[j];
        } else {
            last.assign(h, h + H);
        }
    }
    std::vector<float> v = (pooling == "mean") ? l2_normalize(std::move(acc)) : l2_normalize(std::move(last));
    // l2_normalize de vetor nulo devolve nulo: confere se o modelo
    // devolveu um hidden de verdade (e não zeros).
    double norm = 0;
    for (float x : v) norm += (double)x * x;
    if (norm <= 0) return fail("hidden state zerado — o modelo nao produziu embedding");
    out.vec = std::move(v);
    out.dim = H;
    out.pooling = pooling;
    out.model = b.model_name();
    return true;
}

bool embed_text(IArchBackend& b, const std::string& text, int max_tokens,
                const std::string& pooling, Embedding& out,
                std::string* err) {
    if (max_tokens <= 0) max_tokens = 128;
    std::vector<int32_t> toks = b.tokenizer().encode(text);
    if (toks.empty()) {
        if (err) *err = "texto vazio ou sem tokens no vocabulario do modelo";
        return false;
    }
    if ((int)toks.size() > max_tokens) {
        std::fprintf(stderr,
            "[embed] aviso: texto com %zu tokens, cortado para %d (o embedding e do comeco do texto)\n",
            toks.size(), max_tokens);
        toks.resize((size_t)max_tokens);
    }
    return embed_tokens(b, toks, pooling, out, err);
}

static const char kEmbMagic[8] = {'L', 'U', 'N', 'A', 'E', 'M', 'B', '1'};

bool save_embedding(const std::string& path, const Embedding& e) {
    if (e.dim <= 0 || (int)e.vec.size() != e.dim) return false;
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    bool ok = std::fwrite(kEmbMagic, 1, 8, f) == 8;
    int32_t dim = e.dim;
    if (ok) ok = std::fwrite(&dim, sizeof(dim), 1, f) == 1;
    if (ok) ok = std::fwrite(e.vec.data(), sizeof(float), (size_t)e.dim, f) == (size_t)e.dim;
    std::fclose(f);
    return ok;
}

bool load_embedding(const std::string& path, Embedding& e) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    char magic[8];
    int32_t dim = 0;
    bool ok = std::fread(magic, 1, 8, f) == 8 &&
              std::memcmp(magic, kEmbMagic, 8) == 0 &&
              std::fread(&dim, sizeof(dim), 1, f) == 1 &&
              dim > 0 && dim <= 65536;
    std::vector<float> v;
    if (ok) {
        v.resize((size_t)dim);
        ok = std::fread(v.data(), sizeof(float), (size_t)dim, f) == (size_t)dim;
    }
    // Rejeita lixo depois do vetor (arquivo truncado ao contrário: sobra).
    if (ok) {
        char extra;
        ok = std::fread(&extra, 1, 1, f) == 0;
    }
    std::fclose(f);
    if (!ok) return false;
    e.vec = std::move(v);
    e.dim = dim;
    e.pooling.clear();
    e.model.clear();
    return true;
}

}
