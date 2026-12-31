// teste_projetor.cpp — testes do protótipo (dados sintéticos, rotulados).
// Sintético prova a MECÂNICA (dims, treino, formato, recusa). Não prova
// visão real: isso exige encoder+modelo reais e teste ponta-a-ponta.
#include "luna/projetor_universal.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <random>
using namespace luna;

static int falhas = 0, total = 0;
static void check(bool ok, const char* nome) {
    ++total;
    std::printf("%s %s\n", ok ? "[ok]  " : "[FALHA]", nome);
    if (!ok) ++falhas;
}
static std::vector<float> randn(int n, std::mt19937& rng, float esc = 1.f) {
    std::normal_distribution<float> d(0.f, esc);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}

int main() {
    std::mt19937 rng(1234);
    std::string err;

    // 1) Dimensão adaptável: pares reais de tamanho (só forma/parâmetros)
    struct Par { const char* nome; int d_in, d_hidden, d_out; };
    for (auto p : {Par{"SigLIP2 1152x4 -> Qwen2.5-0.5B h896", 4608, 896, 896},
                   Par{"SigLIP2 1152x4 -> LFM h2048 (estilo mmproj)", 4608, 2048, 2048},
                   Par{"CLIP 768 -> modelo h1024 (linear)", 768, 0, 1024},
                   Par{"encoder 1152 sem merge -> h1536", 1152, 1536, 1536}}) {
        ProjetorUniversal pr;
        ProjetorConfig c; c.d_in = p.d_in; c.d_hidden = p.d_hidden; c.d_out = p.d_out;
        bool ok = pr.inicializar(c);
        auto x = randn(4 * p.d_in, rng);
        std::vector<float> y;
        ok = ok && pr.forward(x, 4, y, err, /*experimental=*/true) &&
             (int)y.size() == 4 * p.d_out;
        std::printf("    %s: %zu params, %.1f MB f32 / %.1f MB f16\n", p.nome,
                    pr.n_params(), pr.n_params() * 4 / 1048576.0,
                    pr.n_params() * 2 / 1048576.0);
        check(ok, p.nome);
    }

    // 2) Recusa honesta sem treino
    {
        ProjetorUniversal pr; ProjetorConfig c; c.d_in = 64; c.d_hidden = 32; c.d_out = 16;
        pr.inicializar(c);
        auto x = randn(2 * 64, rng); std::vector<float> y;
        bool recusou = !pr.forward(x, 2, y, err);
        std::printf("    motivo: %s\n", err.c_str());
        check(recusou, "forward recusa projetor nao treinado");
    }

    // 3) Calibração estatística casa RMS mas CONTINUA recusando
    {
        ProjetorUniversal pr; ProjetorConfig c; c.d_in = 128; c.d_hidden = 64; c.d_out = 32;
        pr.inicializar(c);
        auto x = randn(64 * 128, rng, 3.f);  // encoder com escala grande
        bool ok = pr.calibrar_escala(x, 64, /*media_alvo=*/0.01f,
                                     /*rms_alvo=*/0.05f, err);
        std::vector<float> y;
        ok = ok && pr.forward(x, 64, y, err, true);
        double soma = 0, soma2 = 0;
        for (float v : y) { soma += v; soma2 += (double)v * v; }
        double media = soma / y.size(), rms = std::sqrt(soma2 / y.size());
        std::printf("    media=%.4f (alvo 0.0100) rms=%.4f (alvo 0.0500) estado=%s\n",
                    media, rms, ProjetorUniversal::nome_estado(pr.cfg.estado));
        check(ok && std::fabs(rms - 0.05) < 0.002 && std::fabs(media - 0.01) < 0.002,
              "calibracao casa media/RMS");
        check(!pr.forward(x, 64, y, err),
              "calibrado-so-escala continua recusando (sem semantica)");
    }

    // 4) Ridge dual aprende mapa linear sintético (held-out)
    {
        const int D = 64, O = 32, N = 200, NV = 100;
        auto Wtrue = randn(O * D, rng, 0.15f);
        auto gera = [&](int n, std::vector<float>& X, std::vector<float>& Y) {
            X = randn(n * D, rng); Y.assign(n * O, 0.f);
            // alvo sobre LN(x) aprox.: usa x padronizado por linha
            for (int t = 0; t < n; ++t) {
                double m = 0, v = 0;
                for (int i = 0; i < D; ++i) m += X[t * D + i];
                m /= D;
                for (int i = 0; i < D; ++i) v += (X[t * D + i] - m) * (X[t * D + i] - m);
                double inv = 1.0 / std::sqrt(v / D + 1e-5);
                for (int j = 0; j < O; ++j) {
                    double acc = 0.1 * j / O;
                    for (int i = 0; i < D; ++i)
                        acc += Wtrue[j * D + i] * (X[t * D + i] - m) * inv;
                    Y[t * O + j] = (float)acc;
                }
            }
            auto ruido = randn(n * O, rng, 0.01f);
            for (size_t i = 0; i < Y.size(); ++i) Y[i] += ruido[i];
        };
        std::vector<float> X, Y, Xv, Yv;
        gera(N, X, Y); gera(NV, Xv, Yv);
        ProjetorUniversal pr; ProjetorConfig c; c.d_in = D; c.d_hidden = 0; c.d_out = O;
        c.encoder_id = "enc-sintetico"; c.modelo_id = "modelo-sintetico";
        pr.inicializar(c);
        auto antes = pr.avaliar(Xv, Yv, NV);
        bool ok = pr.treinar_ridge(X, Y, N, /*lambda=*/1.0f, Xv, Yv, NV, err);
        auto depois = pr.avaliar(Xv, Yv, NV);
        std::printf("    ridge: cos held-out %.3f -> %.3f, mse %.4f -> %.4f, estado=%s\n",
                    antes.cos, depois.cos, antes.mse, depois.mse,
                    ProjetorUniversal::nome_estado(pr.cfg.estado));
        check(ok && depois.cos > 0.95f && pr.utilizavel(),
              "ridge dual aprende e promove com validacao");

        // 5) arquivo .lproj: roundtrip exato + corrupção recusada
        // (a pasta precisa existir: sem ela salvar falha e o fopen
        // abaixo devolvia NULL -> segfault no fseek)
        std::error_code ec_dir;
        std::filesystem::create_directories("/tmp/luna-projetor-frente3", ec_dir);
        ok = pr.salvar("/tmp/luna-projetor-frente3/teste.lproj", err);
        ProjetorUniversal pr2;
        ok = ok && pr2.carregar("/tmp/luna-projetor-frente3/teste.lproj", err);
        std::vector<float> y1, y2;
        ok = ok && pr.forward(Xv, NV, y1, err) && pr2.forward(Xv, NV, y2, err);
        float maxd = 0;
        for (size_t i = 0; i < y1.size(); ++i)
            maxd = std::max(maxd, std::fabs(y1[i] - y2[i]));
        std::printf("    roundtrip .lproj: max|diff|=%.2g estado=%s metodo='%s'\n",
                    maxd, ProjetorUniversal::nome_estado(pr2.cfg.estado),
                    pr2.cfg.metodo.c_str());
        check(ok && maxd == 0.f, "salvar/carregar .lproj exato");
        // corrompe 1 byte
        FILE* f = std::fopen("/tmp/luna-projetor-frente3/teste.lproj", "r+b");
        check(f != nullptr, "abre .lproj p/ corromper (sem segfault se faltar)");
        if (f) { std::fseek(f, 100, SEEK_SET); std::fputc(0xFF, f); std::fclose(f); }
        ProjetorUniversal pr3;
        check(!pr3.carregar("/tmp/luna-projetor-frente3/teste.lproj", err),
              "CRC detecta corrupcao e recusa");
        // validação de par
        check(!pr.validar_para(D, O + 1, "", "", err),
              "validar_para recusa hidden errado");
        check(!pr.validar_para(D, O, "outro-encoder", "", err),
              "validar_para recusa encoder diferente");
        check(pr.validar_para(D, O, "enc-sintetico", "modelo-sintetico", err),
              "validar_para aceita o par certo");
    }

    // 6) MLP Adam destila um professor MLP sintético (held-out)
    {
        const int D = 32, H = 64, O = 16, N = 512, NV = 128;
        ProjetorUniversal prof; ProjetorConfig cp; cp.d_in = D; cp.d_hidden = H; cp.d_out = O;
        prof.inicializar(cp, 777);
        auto X = randn(N * D, rng), Xv = randn(NV * D, rng);
        std::vector<float> Y, Yv;
        prof.forward(X, N, Y, err, true);
        prof.forward(Xv, NV, Yv, err, true);
        ProjetorUniversal aluno; ProjetorConfig c; c.d_in = D; c.d_hidden = H; c.d_out = O;
        aluno.inicializar(c, 42);
        auto antes = aluno.avaliar(Xv, Yv, NV);
        auto t0 = std::chrono::steady_clock::now();
        bool ok = aluno.treinar_mlp(X, Y, N, /*epocas=*/60, /*lr=*/3e-3f,
                                    /*wd=*/1e-5f, Xv, Yv, NV, err,
                                    EstadoProjetor::DestiladoMmproj);
        double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
        auto depois = aluno.avaliar(Xv, Yv, NV);
        std::printf("    destilacao MLP: cos held-out %.3f -> %.3f, mse %.4f -> %.4f "
                    "(%d pares, 60 epocas, %.0f ms VM)\n",
                    antes.cos, depois.cos, antes.mse, depois.mse, N, ms);
        check(ok && depois.cos > 0.90f, "MLP Adam destila professor e promove");
    }

    // 7) Portão: poucos pares não promovem, mesmo decorando
    {
        const int D = 16, O = 8, N = 10, NV = 32;
        auto X = randn(N * D, rng), Y = randn(N * O, rng, 0.1f);
        auto Xv = randn(NV * D, rng), Yv = randn(NV * O, rng, 0.1f);
        ProjetorUniversal pr; ProjetorConfig c; c.d_in = D; c.d_hidden = 0; c.d_out = O;
        pr.inicializar(c);
        bool promoveu = pr.treinar_ridge(X, Y, N, 0.1f, Xv, Yv, NV, err);
        std::printf("    motivo: %s\n", err.c_str());
        check(!promoveu && !pr.utilizavel(), "10 pares nao promovem (portao)");
    }

    // 8) Transplante 1:1 = saída idêntica ao "mmproj" sintético
    {
        const int D = 48, H = 32, O = 24;
        ProjetorUniversal mm; ProjetorConfig c; c.d_in = D; c.d_hidden = H; c.d_out = O;
        mm.inicializar(c, 999);
        ProjetorUniversal pr; pr.inicializar(c, 1);
        bool ok = pr.transplantar(mm.ln_g, mm.ln_b, mm.w1, mm.b1, mm.w2, mm.b2, err);
        auto x = randn(8 * D, rng);
        std::vector<float> y1, y2;
        ok = ok && mm.forward(x, 8, y1, err, true) && pr.forward(x, 8, y2, err);
        float maxd = 0;
        for (size_t i = 0; i < y1.size(); ++i)
            maxd = std::max(maxd, std::fabs(y1[i] - y2[i]));
        std::printf("    transplante: max|diff|=%.2g\n", maxd);
        check(ok && maxd == 0.f, "transplante mmproj identico");
        // sem input_norm: recusa fingir equivalência
        ProjetorUniversal pr2; pr2.inicializar(c, 1);
        check(!pr2.transplantar({}, {}, mm.w1, mm.b1, mm.w2, mm.b2, err),
              "transplante sem input_norm recusa (precisa usar_ln=false)");
    }

    // 9) Custo em dimensão real: 64 tokens 4608->896->896 (VM, 1 thread)
    {
        ProjetorUniversal pr; ProjetorConfig c; c.d_in = 4608; c.d_hidden = 896; c.d_out = 896;
        pr.inicializar(c);
        auto x = randn(64 * 4608, rng);
        std::vector<float> y;
        auto t0 = std::chrono::steady_clock::now();
        pr.forward(x, 64, y, err, true);
        double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
        double macs = 64.0 * (4608.0 * 896 + 896.0 * 896);
        std::printf("    forward 64 tok 4608->896->896: %.1f ms VM 1-thread "
                    "(%.0f M MAC; no A32 esperar varias vezes mais)\n",
                    ms, macs / 1e6);
        check(y.size() == (size_t)64 * 896, "forward dimensao real");
    }

    std::printf("\n%d/%d testes passaram\n", total - falhas, total);
    return falhas ? 1 : 0;
}
