// Bench da fusão de decode (matvec_fused_q8) — ferramenta de medição,
// não faz parte do luna. Compilar contra a lib já construída:
//   g++ -O2 -std=c++20 -I include tools/bench_fusao_decode.cpp \
//       build/libluna_core.a -o /tmp/bench_fusao -pthread
// Modos:
//   bench_fusao micro          formas reais do Qwen2.5-0.5B, A/B intercalado
//   bench_fusao e2e <modelo>   decode greedy ponta a ponta (LUNA_NO_FUSE=1 = antes)
#include "luna/backend.h"
#include "luna/fastmm.h"
#include "luna/pool.h"
#include "luna/quant.h"
#include "luna/sdot.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace luna;
using clk = std::chrono::steady_clock;
static double seg(clk::time_point a, clk::time_point b) {
    return std::chrono::duration<double>(b - a).count();
}

// Caminho antigo replicado fielmente (matmul() dos backends): por item,
// quantize_q8 da mesma ativação + parallel_for próprio.
static void separado(const MatvecItem* itens, int n, const float* x, int n_in) {
    std::vector<int8_t> qx(n_in);
    std::vector<float> d_act(n_in / 32);
    std::vector<int> sum_qx(n_in / 32);
    for (int i = 0; i < n; ++i) {
        quantize_q8(x, qx.data(), d_act.data(), sum_qx.data(), n_in);
        const uint8_t* base = (const uint8_t*)itens[i].t->data;
        const size_t bpr = ggml_row_bytes(itens[i].t->type, n_in);
        const GgmlType ty = itens[i].t->type;
        float* o = itens[i].o;
        const int n_out = itens[i].n_out;
        auto body = [&](int r) {
            o[r] = row_dot_q8(ty, base + (size_t)r * bpr, qx.data(),
                              d_act.data(), sum_qx.data(), n_in);
        };
        if (n_out < 64) for (int r = 0; r < n_out; ++r) body(r);
        else global_pool().parallel_for(n_out, body);
    }
}

struct Grupo {
    const char* nome;
    std::vector<TensorInfo> tens;
    std::vector<std::vector<uint8_t>> pesos;
    std::vector<std::vector<float>> saidas;
    std::vector<MatvecItem> itens;
};

static Grupo monta(const char* nome, std::vector<std::pair<GgmlType,int>> formas,
                   int H, uint32_t& s) {
    Grupo g; g.nome = nome;
    auto rndb = [&]() { s = s * 1664525u + 1013904223u; return (uint8_t)(s >> 24); };
    for (auto [ty, n_out] : formas) {
        const size_t bpr = ggml_row_bytes(ty, H);
        std::vector<uint8_t> w(bpr * n_out);
        for (auto& v : w) v = rndb();
        const size_t blk = ty == GgmlType::Q8_0 ? 34 : 22;
        for (size_t off = 0; off < w.size(); off += blk) {
            uint16_t d = 0x3400; std::memcpy(w.data() + off, &d, 2);
        }
        g.pesos.push_back(std::move(w));
        TensorInfo t; t.type = ty;
        g.tens.push_back(t);
        g.saidas.emplace_back(n_out, 0.f);
        g.itens.push_back({nullptr, nullptr, n_out});
    }
    for (size_t i = 0; i < formas.size(); ++i) {
        g.tens[i].data = g.pesos[i].data();
        g.itens[i].o = g.saidas[i].data();
        g.itens[i].t = &g.tens[i];
    }
    return g;
}

static int micro() {
    const int H = 896;  // Qwen2.5-0.5B: Q=896, KV=128, FF=4864
    uint32_t s = 987654;
    std::vector<float> x(H);
    for (auto& v : x) { s = s * 1664525u + 1013904223u;
                        v = (float)((s >> 8) & 0xFFFF) / 32767.5f - 1.0f; }
    Grupo grupos[2] = {
        monta("QKV (896+128+128, Q5_0/Q5_0/Q8_0)",
              {{GgmlType::Q5_0,896},{GgmlType::Q5_0,128},{GgmlType::Q8_0,128}}, H, s),
        monta("gate+up (4864+4864, Q5_0)",
              {{GgmlType::Q5_0,4864},{GgmlType::Q5_0,4864}}, H, s),
    };
    std::printf("threads=%d\n", global_pool().size());
    for (auto& g : grupos) {
        const int n = (int)g.itens.size();
        // equivalência exata antes de medir
        separado(g.itens.data(), n, x.data(), H);
        std::vector<std::vector<float>> ref = g.saidas;
        if (!matvec_fused_q8(g.itens.data(), n, x.data(), H)) {
            std::printf("%s: fusao recusou (LUNA_NO_FUSE?)\n", g.nome);
            return 1;
        }
        bool igual = (ref == g.saidas);
        std::printf("%s: bit a bit igual=%s\n", g.nome, igual ? "SIM" : "NAO");
        if (!igual) return 1;
        // A/B intercalado: rodadas alternando a ordem, mediana da razão.
        const int REPS = 200, RODADAS = 9;
        std::vector<double> razoes, tA, tB;
        volatile float sink = 0;
        for (int r = 0; r < RODADAS; ++r) {
            double a = 0, b = 0;
            for (int ordem = 0; ordem < 2; ++ordem) {
                const bool fazA = (ordem == 0) == (r % 2 == 0);
                auto t0 = clk::now();
                for (int i = 0; i < REPS; ++i) {
                    if (fazA) separado(g.itens.data(), n, x.data(), H);
                    else matvec_fused_q8(g.itens.data(), n, x.data(), H);
                }
                double dt = seg(t0, clk::now());
                sink += g.saidas[0][0];
                if (fazA) a = dt; else b = dt;
            }
            razoes.push_back(a / b); tA.push_back(a); tB.push_back(b);
        }
        auto med = [](std::vector<double> v) {
            std::sort(v.begin(), v.end()); return v[v.size() / 2];
        };
        double somaA = 0, somaB = 0;
        for (double v : tA) somaA += v;
        for (double v : tB) somaB += v;
        std::printf("  separado %.3f ms/chamada  fundido %.3f ms/chamada  "
                    "razao mediana %.3fx  razao das somas %.3fx (min %.3f max %.3f)\n",
                    med(tA) / REPS * 1e3, med(tB) / REPS * 1e3,
                    med(razoes), somaA / somaB,
                    *std::min_element(razoes.begin(), razoes.end()),
                    *std::max_element(razoes.begin(), razoes.end()));
        (void)sink;
    }
    return 0;
}

static int e2e(const char* modelo) {
    force_link_backends();
    GgufFile g;
    if (!g.load(modelo)) { std::printf("falha ao abrir %s\n", modelo); return 1; }
    auto backend = create_backend(g.arch());
    if (!backend || !backend->load(g)) { std::printf("falha no load\n"); return 1; }
    auto ids = backend->tokenizer().encode(
        "Explique em uma frase o que e recursao em programacao.");
    backend->reset();
    backend->forward_batch(ids.data(), (int)ids.size(), 0);
    int pos = (int)ids.size();
    const int D = 32;
    std::vector<int32_t> gerados;
    auto t0 = clk::now();
    for (int i = 0; i < D; ++i) {
        const float* lg = backend->logits();
        int best = 0;
        for (int v = 1; v < backend->vocab_size(); ++v)
            if (lg[v] > lg[best]) best = v;
        gerados.push_back(best);
        backend->forward(best, pos++);
    }
    double dt = seg(t0, clk::now());
    uint64_t h = 1469598103934665603ull;
    for (int32_t t : gerados) { h ^= (uint64_t)(uint32_t)t; h *= 1099511628211ull; }
    std::printf("threads=%d decode %.2f tok/s (%d tokens em %.2fs) ids_hash=%016llx primeiro=%d\n",
                global_pool().size(), D / dt, D, dt,
                (unsigned long long)h, gerados[0]);
    return 0;
}

int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "micro") return micro();
    if (argc >= 3 && std::string(argv[1]) == "e2e") return e2e(argv[2]);
    std::printf("uso: %s micro | e2e <modelo.gguf>\n", argv[0]);
    return 1;
}
