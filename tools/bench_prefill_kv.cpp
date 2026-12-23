// Bench da frente performance (chunk de prefill + KV f16 no qwen2/llama).
// Ferramenta de medicao, nao faz parte do luna. Compilar contra a lib:
//   g++ -O2 -std=c++20 -I include tools/bench_prefill_kv.cpp \
//       build/libluna_core.a -o /tmp/bench_prefill_kv -pthread
// Modos:
//   bench_prefill_kv prefill <modelo> <ntok> <reps>
//       forward_batch de ntok ids (padrao repetido), reset a cada rep.
//       O chunk vem do LUNA_BATCH do processo (padrao 32, teto 128) e o
//       KV do LUNA_KV_F16 — pra A/B justo, alternar PROCESSOS com envs
//       diferentes (intercalado), nao rodar um bloco de cada.
//       Imprime tok/s por rep, mediana e hash dos logits finais
//       (equivalencia entre chunks/modos: hash igual = bit a bit).
//   bench_prefill_kv decode <modelo> <ctx> <ntok>
//       prefill de ctx ids + decode greedy de ntok; tok/s + hash dos ids.
//   bench_prefill_kv kv
//       KvCache nas dims do Qwen2.5-0.5B (24 camadas, kv_dim=128,
//       2 cabecas KV x 64, 14 cabecas de query): bytes alocados e custo
//       da varredura de leitura do decode, agrupada por cabeca KV
//       (caminho novo) vs por cabeca de query (padrao antigo, que
//       converteria a mesma linha 7x em f16), f16 e f32.
#include "luna/backend.h"
#include "luna/kv_cache.h"
#include "luna/pool.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
#include <vector>

using namespace luna;
using clk = std::chrono::steady_clock;
static double seg(clk::time_point a, clk::time_point b) {
    return std::chrono::duration<double>(b - a).count();
}
static uint64_t hash_logits(const float* lg, int n) {
    uint64_t h = 1469598103934665603ull;
    for (int i = 0; i < n; ++i) {
        uint32_t u; std::memcpy(&u, lg + i, 4);
        h ^= u; h *= 1099511628211ull;
    }
    return h;
}
static std::vector<int32_t> ids_padrao(int n, int vocab) {
    std::vector<int32_t> ids(n);
    for (int i = 0; i < n; ++i) ids[i] = 100 + (i * 37) % (vocab - 200);
    return ids;
}

static int prefill(const char* modelo, int ntok, int reps) {
    force_link_backends();
    GgufFile g;
    if (!g.load(modelo)) { std::printf("falha ao abrir %s\n", modelo); return 1; }
    auto backend = create_backend(g.arch());
    if (!backend || !backend->load(g)) { std::printf("falha no load\n"); return 1; }
    if (ntok > backend->max_seq_len()) ntok = backend->max_seq_len();
    auto ids = ids_padrao(ntok, backend->vocab_size());
    std::vector<double> taxas;
    uint64_t h = 0;
    for (int r = 0; r < reps; ++r) {
        backend->reset();
        auto t0 = clk::now();
        backend->forward_batch(ids.data(), ntok, 0);
        double dt = seg(t0, clk::now());
        taxas.push_back(ntok / dt);
        h = hash_logits(backend->logits(), backend->vocab_size());
        std::printf("  rep %d: %.2f tok/s (%.3fs)\n", r, ntok / dt, dt);
    }
    std::sort(taxas.begin(), taxas.end());
    const char* lb = std::getenv("LUNA_BATCH");
    std::printf("prefill ntok=%d LUNA_BATCH=%s threads=%d mediana=%.2f tok/s "
                "logits_hash=%016llx\n",
                ntok, lb ? lb : "(padrao)", global_pool().size(),
                taxas[taxas.size() / 2], (unsigned long long)h);
    return 0;
}

static int decode(const char* modelo, int ctx, int ntok) {
    force_link_backends();
    GgufFile g;
    if (!g.load(modelo)) { std::printf("falha ao abrir %s\n", modelo); return 1; }
    auto backend = create_backend(g.arch());
    if (!backend || !backend->load(g)) { std::printf("falha no load\n"); return 1; }
    if (ctx + ntok > backend->max_seq_len()) {
        std::printf("ctx+ntok passa da janela (%d)\n", backend->max_seq_len());
        return 1;
    }
    auto ids = ids_padrao(ctx, backend->vocab_size());
    backend->reset();
    backend->forward_batch(ids.data(), ctx, 0);
    int pos = ctx;
    uint64_t h = 1469598103934665603ull;
    auto t0 = clk::now();
    for (int i = 0; i < ntok; ++i) {
        const float* lg = backend->logits();
        int best = 0;
        for (int v = 1; v < backend->vocab_size(); ++v)
            if (lg[v] > lg[best]) best = v;
        h ^= (uint64_t)(uint32_t)best; h *= 1099511628211ull;
        backend->forward(best, pos++);
    }
    double dt = seg(t0, clk::now());
    std::printf("decode ctx=%d ntok=%d threads=%d %.2f tok/s ids_hash=%016llx\n",
                ctx, ntok, global_pool().size(), ntok / dt,
                (unsigned long long)h);
    return 0;
}

static int kv() {
    const int L = 24, KD = 128, HD = 64, KH = 2, QH = 14, CTX = 2048;
    std::vector<float> linha(KD), cabeca(HD);
    for (int i = 0; i < KD; ++i) linha[i] = std::sin(i * 0.05f) * 0.7f;
    for (bool f16 : {true, false}) {
        KvCache c;
        if (!c.init(L, KD, CTX, f16)) return 1;
        for (int p = 0; p < 300; ++p)
            for (int l = 0; l < L; ++l) {
                c.store(l, p, 0, linha.data());
                c.store(l, p, 1, linha.data());
            }
        std::printf("%s: conversa 300 pos alocados %.2f MiB (cap %d) | "
                    "teto 2048 pos seria %.1f MiB\n",
                    f16 ? "f16" : "f32", c.bytes_allocated() / 1048576.0,
                    c.cap(),
                    (double)L * 2 * CTX * KD * (f16 ? 2 : 4) / 1048576.0);
        for (int p = 300; p < CTX; ++p)
            for (int l = 0; l < L; ++l) {
                c.store(l, p, 0, linha.data());
                c.store(l, p, 1, linha.data());
            }
        std::printf("   cheio: alocados %.2f MiB\n",
                    c.bytes_allocated() / 1048576.0);
        for (int ctx : {128, 512, 1024, 2048}) {
            // Leitura de 1 token de decode, serial (sem pool): isola o
            // custo de carregar/converter K+V de todas as camadas.
            auto mede = [&](bool agrupado) {
                double melhor = 1e30;
                volatile float sink = 0;
                for (int r = 0; r < 7; ++r) {
                    auto t0 = clk::now();
                    float acc = 0;
                    const int grupos = agrupado ? KH : QH;
                    for (int l = 0; l < L; ++l)
                        for (int w = 0; w < 2; ++w)
                            for (int t = 0; t < ctx; ++t)
                                for (int h = 0; h < grupos; ++h) {
                                    const int kh = agrupado ? h : h / (QH / KH);
                                    c.load_head(l, t, w, kh * HD,
                                                cabeca.data(), HD);
                                    acc += cabeca[0] + cabeca[HD - 1];
                                }
                    sink = acc;
                    melhor = std::min(melhor, seg(t0, clk::now()) * 1e3);
                }
                (void)sink;
                return melhor;
            };
            const double agr = mede(true), porq = mede(false);
            std::printf("   ctx=%4d leitura K+V serial: agrupado %.3f ms/token"
                        "  por-cabeca-query %.3f ms/token  (%.2fx)\n",
                        ctx, agr, porq, porq / agr);
        }
    }
    return 0;
}

// dump <modelo> <ntok> <arquivo>: logits finais crus (f32) apos prefill,
// pra comparar Δlogit entre binarios/modos fora da ferramenta.
static int dump(const char* modelo, int ntok, const char* arquivo) {
    force_link_backends();
    GgufFile g;
    if (!g.load(modelo)) { std::printf("falha ao abrir %s\n", modelo); return 1; }
    auto backend = create_backend(g.arch());
    if (!backend || !backend->load(g)) { std::printf("falha no load\n"); return 1; }
    auto ids = ids_padrao(ntok, backend->vocab_size());
    backend->reset();
    backend->forward_batch(ids.data(), ntok, 0);
    std::FILE* f = std::fopen(arquivo, "wb");
    if (!f) return 1;
    std::fwrite(backend->logits(), sizeof(float), backend->vocab_size(), f);
    std::fclose(f);
    std::printf("dump ntok=%d vocab=%d hash=%016llx -> %s\n", ntok,
                backend->vocab_size(),
                (unsigned long long)hash_logits(backend->logits(),
                                                backend->vocab_size()),
                arquivo);
    return 0;
}

int main(int argc, char** argv) {
    if (argc >= 5 && std::string(argv[1]) == "dump")
        return dump(argv[2], std::atoi(argv[3]), argv[4]);
    if (argc >= 5 && std::string(argv[1]) == "prefill")
        return prefill(argv[2], std::atoi(argv[3]), std::atoi(argv[4]));
    if (argc >= 5 && std::string(argv[1]) == "decode")
        return decode(argv[2], std::atoi(argv[3]), std::atoi(argv[4]));
    if (argc >= 2 && std::string(argv[1]) == "kv") return kv();
    std::printf("uso: %s prefill <modelo> <ntok> <reps> | "
                "decode <modelo> <ctx> <ntok> | kv\n", argv[0]);
    return 1;
}
