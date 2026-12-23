// Bench do KvCache (frente KV) — número da VM, NÃO do A32.
//   g++ -O3 -std=c++20 -Iinclude tools/bench_kv_cache.cpp -o /tmp/bench_kv
// Dims tipo Qwen3-0.6B: 28 camadas, kv_dim=1024 (8 kv heads x 128), ctx 2048.
// Mede: store de 1 token (todas camadas K+V), varredura de atenção de
// 1 token de decode (ler K e V de todas as posições/camadas, cabeça a
// cabeça como o qwen3 faz), serialize/restore, snapshot, rollback.
#include "luna/kv_cache.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>
using namespace luna;
using clk = std::chrono::steady_clock;
static double ms(clk::time_point a, clk::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}
template <typename F> static double melhor(int reps, F&& f) {
    double best = 1e30;
    for (int r = 0; r < reps; ++r) {
        auto a = clk::now(); f(); auto b = clk::now();
        best = std::min(best, ms(a, b));
    }
    return best;
}

int main() {
    const int L = 28, KD = 1024, HD = 128, CTX = 2048;
    std::vector<float> linha(KD), cabeca(HD);
    for (int i = 0; i < KD; ++i) linha[i] = std::sin(i * 0.01f) * 0.5f;

    for (bool f16 : {true, false}) {
        KvCache kv;
        if (!kv.init(L, KD, CTX, f16)) return 1;
        // Preenche 2048 posições (prefill sintético).
        auto t0 = clk::now();
        for (int p = 0; p < CTX; ++p)
            for (int l = 0; l < L; ++l) {
                kv.store(l, p, 0, linha.data());
                kv.store(l, p, 1, linha.data());
            }
        auto t1 = clk::now();
        std::printf("%s: preencher %d pos: %.1f ms | alocado %.1f MiB | valido %.1f MiB\n",
                    f16 ? "f16" : "f32", CTX, ms(t0, t1),
                    kv.bytes_allocated() / 1048576.0,
                    kv.bytes_valid() / 1048576.0);
        for (int ctx : {128, 512, 1024, 2048}) {
            volatile float sink = 0;
            // Decode: p/ cada camada, ler K e V de ctx posições (8 cabeças).
            double t = melhor(5, [&] {
                float acc = 0;
                for (int l = 0; l < L; ++l)
                    for (int w = 0; w < 2; ++w)
                        for (int p = 0; p < ctx; ++p)
                            for (int h = 0; h < KD / HD; ++h) {
                                kv.load_head(l, p, w, h * HD, cabeca.data(), HD);
                                acc += cabeca[0];
                            }
                sink = acc;
            });
            std::printf("  leitura decode ctx=%4d: %7.3f ms/token (so KV, sem matmul)\n",
                        ctx, t);
        }
        // Store de 1 token novo (sobrescreve pos 2047).
        double tstore = melhor(50, [&] {
            for (int l = 0; l < L; ++l) {
                kv.store(l, CTX - 1, 0, linha.data());
                kv.store(l, CTX - 1, 1, linha.data());
            }
        });
        std::printf("  store 1 token (28 camadas K+V): %.3f ms\n", tstore);

        // Persistência/snapshot/rollback no teto (2048 pos).
        std::vector<uint8_t> bytes;
        double tser = melhor(3, [&] { bytes = kv.serialize("bench"); });
        KvCache outro; outro.init(L, KD, CTX, f16);
        double tdes = melhor(3, [&] { outro.deserialize(bytes, "bench"); });
        std::printf("  serialize: %.1f ms (%zu bytes) | restore: %.1f ms\n",
                    tser, bytes.size(), tdes);
        double trb = melhor(1000, [&] {
            kv.rollback_to(1024); kv.rollback_to(0);
            // volta a marca sem reescrever: só p/ medir a operação
            for (int l = 0; l < L; ++l) kv.store(l, CTX - 1, 0, linha.data());
        });
        std::printf("  rollback (marca, sem zerar): %.4f ms (inclui 1 store/camada p/ repor)\n", trb);
        // Conversa curta: quanto fica residente com 300 tokens.
        KvCache curta; curta.init(L, KD, CTX, f16);
        for (int p = 0; p < 300; ++p)
            for (int l = 0; l < L; ++l) {
                curta.store(l, p, 0, linha.data());
                curta.store(l, p, 1, linha.data());
            }
        std::printf("  conversa de 300 tokens: alocado %.1f MiB (cap %d pos)\n",
                    curta.bytes_allocated() / 1048576.0, curta.cap());
    }
    return 0;
}
