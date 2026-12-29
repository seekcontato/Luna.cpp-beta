// projetor_universal.h — Módulo da Luna (primeira fatia, não publicado). Sem dependências além da stdlib.
//
// Ideia (regra do Sergio): projetor visual UNIVERSAL da Luna, em vez de
// depender do mmproj específico de cada modelo. "Universal" aqui significa
// DIMENSÃO ADAPTÁVEL: lê d_in do encoder (embedding_length * scale^2, após
// pixel-unshuffle) e d_out do modelo de linguagem (hidden_size/n_embd) e
// monta a MLP certa para o par. NÃO significa alinhamento semântico
// automático: um projetor recém-inicializado projeta ruído bem-formado, e
// este código RECUSA usá-lo até ele ser treinado/destilado e validado.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace luna {

// EstadoProjetor de confiança. Só os três últimos permitem inferência.
enum class EstadoProjetor : uint32_t {
    NaoTreinado       = 0,  // init aleatório: recusar
    CalibradoSoEscala = 1,  // média/RMS casados, semântica NÃO: recusar
    DestiladoMmproj   = 2,  // treinado p/ imitar projetor-professor válido
    TreinadoPares     = 3,  // treinado em pares (encoder -> alvo) validados
    Transplantado     = 4,  // pesos copiados 1:1 de um mmproj do mesmo par
};

struct ProjetorConfig {
    int d_in = 0;        // encoder: embedding_length * scale^2
    int d_hidden = 0;    // 0 = linear puro; >0 = MLP 2 camadas GELU
    int d_out = 0;       // modelo: hidden_size (n_embd)
    int merge = 1;       // scale do pixel-unshuffle (informativo/validação)
    EstadoProjetor estado = EstadoProjetor::NaoTreinado;
    std::string encoder_id;  // ex. "siglip2-1152x4" (vazio = não amarrado)
    std::string modelo_id;   // ex. "qwen2.5-0.5b-h896"
    std::string metodo;      // proveniência: como foi treinado
    uint32_t n_pares = 0;    // pares usados no treino
    float cos_valid = 0.f;   // cosseno médio no conjunto de validação
    float mse_valid = 0.f;
};

struct ProjetorMetricas { float mse = 0.f; float cos = 0.f; int n = 0; };

class ProjetorUniversal {
public:
    ProjetorConfig cfg;
    // Pesos (row-major). LN de entrada sempre presente (gamma=1,beta=0 no
    // início): encoders diferentes têm escalas muito diferentes e a LN é a
    // primeira linha de defesa — mas ela sozinha não alinha semântica.
    std::vector<float> ln_g, ln_b;   // [d_in]
    std::vector<float> w1, b1;       // MLP: [d_hidden][d_in], [d_hidden]
    std::vector<float> w2, b2;       // MLP: [d_out][d_hidden], [d_out]
    std::vector<float> wl, bl;       // linear: [d_out][d_in], [d_out]
    float escala_saida = 1.f;        // calibração estatística (ver abaixo)
    std::vector<float> vies_saida;   // [d_out]

    // ---- construção / inicialização -------------------------------------
    // Init determinística (splitmix64 + Box-Muller): mesma seed = mesmos
    // pesos no celular e na VM, reprodutível para teste.
    // W1: He (sqrt(2/d_in), casa com GELU). W2: Xavier (sqrt(2/(h+out))).
    // Biases 0, LN identidade. Isto é ponto de partida de TREINO, não um
    // projetor utilizável: estado nasce NaoTreinado e forward() recusa.
    bool inicializar(const ProjetorConfig& c, uint64_t seed = 42) {
        if (c.d_in <= 0 || c.d_out <= 0 || c.d_hidden < 0) return false;
        cfg = c;
        cfg.estado = EstadoProjetor::NaoTreinado;
        ln_g.assign(cfg.d_in, 1.f); ln_b.assign(cfg.d_in, 0.f);
        vies_saida.assign(cfg.d_out, 0.f); escala_saida = 1.f;
        uint64_t s = seed ? seed : 1;
        auto gauss = [&]() {
            auto next = [&]() {  // splitmix64
                s += 0x9E3779B97F4A7C15ull;
                uint64_t z = s;
                z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
                z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
                return z ^ (z >> 31);
            };
            double u1 = (next() >> 11) * (1.0 / 9007199254740992.0) + 1e-12;
            double u2 = (next() >> 11) * (1.0 / 9007199254740992.0);
            return (float)(std::sqrt(-2.0 * std::log(u1)) *
                           std::cos(6.283185307179586 * u2));
        };
        if (cfg.d_hidden > 0) {
            float s1 = std::sqrt(2.f / cfg.d_in);
            float s2 = std::sqrt(2.f / (cfg.d_hidden + cfg.d_out));
            w1.resize((size_t)cfg.d_hidden * cfg.d_in);
            for (auto& v : w1) v = gauss() * s1;
            b1.assign(cfg.d_hidden, 0.f);
            w2.resize((size_t)cfg.d_out * cfg.d_hidden);
            for (auto& v : w2) v = gauss() * s2;
            b2.assign(cfg.d_out, 0.f);
            wl.clear(); bl.clear();
        } else {
            float sl = std::sqrt(2.f / (cfg.d_in + cfg.d_out));
            wl.resize((size_t)cfg.d_out * cfg.d_in);
            for (auto& v : wl) v = gauss() * sl;
            bl.assign(cfg.d_out, 0.f);
            w1.clear(); b1.clear(); w2.clear(); b2.clear();
        }
        return true;
    }

    size_t n_params() const {
        return ln_g.size() + ln_b.size() + w1.size() + b1.size() +
               w2.size() + b2.size() + wl.size() + bl.size() +
               vies_saida.size();
    }
    bool utilizavel() const {
        return cfg.estado == EstadoProjetor::DestiladoMmproj ||
               cfg.estado == EstadoProjetor::TreinadoPares ||
               cfg.estado == EstadoProjetor::Transplantado;
    }

    // ---- forward ---------------------------------------------------------
    // tokens: [n_tok][d_in] -> out: [n_tok][d_out].
    // RECUSA HONESTA: sem treino validado, retorna false com o motivo,
    // a menos que permitir_experimental=true (só p/ diagnóstico/medição —
    // nunca apresentar a saída disso como "visão funcionando").
    bool forward(const std::vector<float>& tokens, int n_tok,
                 std::vector<float>& out, std::string& err,
                 bool permitir_experimental = false) const {
        if ((int)tokens.size() != n_tok * cfg.d_in || n_tok <= 0) {
            err = "projetor: entrada com tamanho errado (esperava n_tok*d_in=" +
                  std::to_string(n_tok * cfg.d_in) + ")";
            return false;
        }
        if (!utilizavel() && !permitir_experimental) {
            err = std::string("projetor universal NAO treinado para este par "
                              "encoder/modelo (estado=") +
                  nome_estado(cfg.estado) +
                  "): dimensao adaptavel nao e alinhamento semantico. "
                  "Treine/destile e valide antes de usar como visao.";
            return false;
        }
        out.assign((size_t)n_tok * cfg.d_out, 0.f);
        std::vector<float> xn(cfg.d_in), h;
        for (int t = 0; t < n_tok; ++t) {
            normalizar(&tokens[(size_t)t * cfg.d_in], xn.data());
            float* o = &out[(size_t)t * cfg.d_out];
            if (cfg.d_hidden > 0) {
                h.assign(cfg.d_hidden, 0.f);
                for (int j = 0; j < cfg.d_hidden; ++j) {
                    float acc = b1[j];
                    const float* w = &w1[(size_t)j * cfg.d_in];
                    for (int i = 0; i < cfg.d_in; ++i) acc += w[i] * xn[i];
                    h[j] = gelu(acc);
                }
                for (int j = 0; j < cfg.d_out; ++j) {
                    float acc = b2[j];
                    const float* w = &w2[(size_t)j * cfg.d_hidden];
                    for (int i = 0; i < cfg.d_hidden; ++i) acc += w[i] * h[i];
                    o[j] = acc;
                }
            } else {
                for (int j = 0; j < cfg.d_out; ++j) {
                    float acc = bl[j];
                    const float* w = &wl[(size_t)j * cfg.d_in];
                    for (int i = 0; i < cfg.d_in; ++i) acc += w[i] * xn[i];
                    o[j] = acc;
                }
            }
            for (int j = 0; j < cfg.d_out; ++j)
                o[j] = o[j] * escala_saida + vies_saida[j];
        }
        return true;
    }

    // ---- calibração estatística (SEM pares) ------------------------------
    // Casa média e RMS da saída com os da tabela token_embd do modelo.
    // O que isto resolve: magnitude (o LLM não recebe vetores 100x maiores
    // que os embeddings dele). O que NÃO resolve: significado. Por isso o
    // estado vira CalibradoSoEscala e forward() continua recusando.
    bool calibrar_escala(const std::vector<float>& tokens, int n_tok,
                         float media_alvo, float rms_alvo, std::string& err) {
        std::vector<float> out;
        escala_saida = 1.f;
        std::fill(vies_saida.begin(), vies_saida.end(), 0.f);
        if (!forward(tokens, n_tok, out, err, /*experimental=*/true)) return false;
        double soma = 0, soma2 = 0;
        for (float v : out) { soma += v; soma2 += (double)v * v; }
        double media = soma / out.size();
        double rms = std::sqrt(soma2 / out.size());
        if (rms < 1e-9) { err = "calibracao: saida degenerada (RMS~0)"; return false; }
        escala_saida = (float)(rms_alvo / rms);
        // viés uniforme: media_final = escala*media + vies = media_alvo
        float vies = (float)(media_alvo - escala_saida * media);
        std::fill(vies_saida.begin(), vies_saida.end(), vies);
        if (!utilizavel()) cfg.estado = EstadoProjetor::CalibradoSoEscala;
        cfg.metodo = "calibracao estatistica (media/RMS vs token_embd); "
                     "SEM alinhamento semantico";
        return true;
    }

    // ---- treino linear fechado: ridge dual -------------------------------
    // Para poucos pares (n << d_in): resolve no espaço dual,
    //   alpha = (X X^T + lambda I)^-1 Yc ,  W^T = Xc^T alpha
    // custo O(n^3 + n^2*d_in), trivial p/ n<=1024 mesmo com d_in=4608
    // (o primal X^T X seria 4608^2 e Cholesky ~3e10 ops: inviável no A32).
    // X: [n][d_in] tokens do encoder (ou pooling da imagem);
    // Y: [n][d_out] alvo (professor mmproj, ou embedding da legenda).
    // Promove p/ TreinadoPares só se validação passar (ver promover()).
    bool treinar_ridge(const std::vector<float>& X, const std::vector<float>& Y,
                       int n, float lambda,
                       const std::vector<float>& Xv, const std::vector<float>& Yv,
                       int n_valid, std::string& err,
                       EstadoProjetor estado_se_passar = EstadoProjetor::TreinadoPares) {
        if (cfg.d_hidden != 0) { err = "ridge exige projetor linear (d_hidden=0)"; return false; }
        if (n < 8 || (int)X.size() != n * cfg.d_in || (int)Y.size() != n * cfg.d_out) {
            err = "ridge: pares insuficientes ou tamanhos errados"; return false;
        }
        // features = LN(x), igual ao forward
        std::vector<float> F((size_t)n * cfg.d_in);
        for (int t = 0; t < n; ++t)
            normalizar(&X[(size_t)t * cfg.d_in], &F[(size_t)t * cfg.d_in]);
        std::vector<double> xm(cfg.d_in, 0), ym(cfg.d_out, 0);
        for (int t = 0; t < n; ++t) {
            for (int i = 0; i < cfg.d_in; ++i) xm[i] += F[(size_t)t * cfg.d_in + i];
            for (int j = 0; j < cfg.d_out; ++j) ym[j] += Y[(size_t)t * cfg.d_out + j];
        }
        for (auto& v : xm) v /= n;
        for (auto& v : ym) v /= n;
        // K = Fc Fc^T + lambda I  [n][n]; RHS = Yc [n][d_out]
        std::vector<double> A((size_t)n * n), B((size_t)n * cfg.d_out);
        for (int a = 0; a < n; ++a) {
            for (int b = 0; b < n; ++b) {
                double acc = 0;
                for (int i = 0; i < cfg.d_in; ++i)
                    acc += (F[(size_t)a * cfg.d_in + i] - xm[i]) *
                           (F[(size_t)b * cfg.d_in + i] - xm[i]);
                A[(size_t)a * n + b] = acc + (a == b ? lambda : 0.0);
            }
            for (int j = 0; j < cfg.d_out; ++j)
                B[(size_t)a * cfg.d_out + j] = Y[(size_t)a * cfg.d_out + j] - ym[j];
        }
        if (!resolver(A, B, n, cfg.d_out)) { err = "ridge: sistema singular"; return false; }
        // W[j][i] = sum_a B[a][j] * (F[a][i]-xm[i]);  bl = ym - W xm
        wl.assign((size_t)cfg.d_out * cfg.d_in, 0.f);
        for (int a = 0; a < n; ++a)
            for (int j = 0; j < cfg.d_out; ++j) {
                double coef = B[(size_t)a * cfg.d_out + j];
                if (coef == 0) continue;
                float* w = &wl[(size_t)j * cfg.d_in];
                for (int i = 0; i < cfg.d_in; ++i)
                    w[i] += (float)(coef * (F[(size_t)a * cfg.d_in + i] - xm[i]));
            }
        bl.assign(cfg.d_out, 0.f);
        for (int j = 0; j < cfg.d_out; ++j) {
            double acc = ym[j];
            for (int i = 0; i < cfg.d_in; ++i) acc -= (double)wl[(size_t)j * cfg.d_in + i] * xm[i];
            bl[j] = (float)acc;
        }
        escala_saida = 1.f;
        std::fill(vies_saida.begin(), vies_saida.end(), 0.f);
        cfg.n_pares = (uint32_t)n;
        if (cfg.metodo.empty()) cfg.metodo = "ridge dual (lambda=" + std::to_string(lambda) + ")";
        return promover(Xv, Yv, n_valid, estado_se_passar, err);
    }

    // ---- treino MLP: Adam, MSE (+ cosseno só como métrica) ---------------
    // Encoder e LLM congelados; só o projetor aprende. Serve p/ destilação
    // (Y = saída do projetor-professor p/ a MESMA imagem) e p/ pares
    // imagem-legenda (Y = média dos token_embd da legenda; nesse caso X
    // deve ser o pooling dos tokens — ver README p/ o limite disso).
    bool treinar_mlp(const std::vector<float>& X, const std::vector<float>& Y,
                     int n, int epocas, float lr, float weight_decay,
                     const std::vector<float>& Xv, const std::vector<float>& Yv,
                     int n_valid, std::string& err,
                     EstadoProjetor estado_se_passar = EstadoProjetor::TreinadoPares) {
        if (cfg.d_hidden <= 0) { err = "treinar_mlp exige d_hidden>0"; return false; }
        if (n < 8 || (int)X.size() != n * cfg.d_in || (int)Y.size() != n * cfg.d_out) {
            err = "mlp: pares insuficientes ou tamanhos errados"; return false;
        }
        struct Grupo { std::vector<float>* p; std::vector<float> g, m, v; };
        std::vector<Grupo> gs;
        for (auto* p : {&ln_g, &ln_b, &w1, &b1, &w2, &b2})
            gs.push_back({p, std::vector<float>(p->size(), 0.f),
                          std::vector<float>(p->size(), 0.f),
                          std::vector<float>(p->size(), 0.f)});
        const int H = cfg.d_hidden, D = cfg.d_in, O = cfg.d_out;
        std::vector<float> xn(D), pre(H), h(H), o(O), dpre(H), dh(H);
        int passo = 0;
        const int LOTE = 32;  // mini-batch: batch cheio = 1 passo/epoca, lento
        std::vector<int> ordem(n);
        for (int i = 0; i < n; ++i) ordem[i] = i;
        uint64_t rng_s = 0x1234567ull;
        for (int ep = 0; ep < epocas; ++ep) {
            for (int i = n - 1; i > 0; --i) {  // Fisher-Yates deterministico
                rng_s = rng_s * 6364136223846793005ull + 1442695040888963407ull;
                int j = (int)((rng_s >> 33) % (uint64_t)(i + 1));
                std::swap(ordem[i], ordem[j]);
            }
            for (int ini = 0; ini < n; ini += LOTE) {
            int lote = std::min(LOTE, n - ini);
            for (auto& g : gs) std::fill(g.g.begin(), g.g.end(), 0.f);
            for (int li = 0; li < lote; ++li) {
                int t = ordem[ini + li];
                normalizar(&X[(size_t)t * D], xn.data());
                for (int j = 0; j < H; ++j) {
                    float acc = b1[j];
                    const float* w = &w1[(size_t)j * D];
                    for (int i = 0; i < D; ++i) acc += w[i] * xn[i];
                    pre[j] = (float)acc; h[j] = gelu(pre[j]);
                }
                for (int j = 0; j < O; ++j) {
                    float acc = b2[j];
                    const float* w = &w2[(size_t)j * H];
                    for (int i = 0; i < H; ++i) acc += w[i] * h[i];
                    o[j] = acc;
                }
                // dL/do, L = MSE sobre (n*O)
                std::fill(dh.begin(), dh.end(), 0.f);
                float esc = 2.f / (float)(lote * O);
                for (int j = 0; j < O; ++j) {
                    float d = esc * (o[j] - Y[(size_t)t * O + j]);
                    gs[5].g[j] += d;  // b2
                    float* gw = &gs[4].g[(size_t)j * H];  // w2
                    const float* w = &w2[(size_t)j * H];
                    for (int i = 0; i < H; ++i) { gw[i] += d * h[i]; dh[i] += d * w[i]; }
                }
                for (int j = 0; j < H; ++j) dpre[j] = dh[j] * gelu_grad(pre[j]);
                // gradiente p/ LN: d/dxn = W1^T dpre; xn = xhat*gamma+beta
                // (recalcula xhat a partir de xn: xhat=(xn-beta)/gamma)
                for (int i = 0; i < D; ++i) {
                    double dxn = 0;
                    for (int j = 0; j < H; ++j) dxn += (double)w1[(size_t)j * D + i] * dpre[j];
                    float xhat = (xn[i] - ln_b[i]) / (std::fabs(ln_g[i]) > 1e-6f ? ln_g[i] : 1.f);
                    gs[0].g[i] += (float)dxn * xhat;  // ln_g
                    gs[1].g[i] += (float)dxn;         // ln_b
                }
                for (int j = 0; j < H; ++j) {
                    gs[3].g[j] += dpre[j];  // b1
                    float* gw = &gs[2].g[(size_t)j * D];  // w1
                    for (int i = 0; i < D; ++i) gw[i] += dpre[j] * xn[i];
                }
            }
            ++passo;
            float bc1 = 1.f - std::pow(0.9f, (float)passo);
            float bc2 = 1.f - std::pow(0.999f, (float)passo);
            for (auto& g : gs)
                for (size_t i = 0; i < g.p->size(); ++i) {
                    float grad = g.g[i] + weight_decay * (*g.p)[i];
                    g.m[i] = 0.9f * g.m[i] + 0.1f * grad;
                    g.v[i] = 0.999f * g.v[i] + 0.001f * grad * grad;
                    (*g.p)[i] -= lr * (g.m[i] / bc1) /
                                 (std::sqrt(g.v[i] / bc2) + 1e-8f);
                }
            }  // lote
        }  // epocas
        escala_saida = 1.f;
        std::fill(vies_saida.begin(), vies_saida.end(), 0.f);
        cfg.n_pares = (uint32_t)n;
        if (cfg.metodo.empty()) cfg.metodo = "MLP Adam MSE mini-batch32 (" + std::to_string(epocas) + " epocas)";
        return promover(Xv, Yv, n_valid, estado_se_passar, err);
    }

    // ---- transplante 1:1 de mmproj existente ----------------------------
    // Quando JÁ existe mmproj p/ este encoder E este modelo (mesmos d_in/
    // d_hidden/d_out), o caminho honesto não é "treinar universal": é
    // copiar mm.input_norm/mm.1/mm.2 (dequantizados pela leitura GGUF que
    // a Luna já tem) p/ dentro do formato próprio. Saída idêntica à do
    // mmproj. O ganho é formato único + validação; não é mágica nova.
    bool transplantar(const std::vector<float>& in_norm_g,
                      const std::vector<float>& in_norm_b,
                      const std::vector<float>& mm1, const std::vector<float>& mm1_b,
                      const std::vector<float>& mm2, const std::vector<float>& mm2_b,
                      std::string& err) {
        if (cfg.d_hidden <= 0 ||
            (int)mm1.size() != cfg.d_hidden * cfg.d_in ||
            (int)mm2.size() != cfg.d_out * cfg.d_hidden ||
            (int)mm1_b.size() != cfg.d_hidden || (int)mm2_b.size() != cfg.d_out) {
            err = "transplante: dims do mmproj nao batem com o projetor";
            return false;
        }
        // mmproj sem input_norm (ex. LFM2.5-VL-450M oficial): LN identidade
        // NÃO é equivalente a "sem norma" — nesse caso o chamador deve
        // marcar ln como identidade e aceitar a diferença, ou (melhor)
        // a integração real ganha uma flag usar_ln. Aqui recusamos fingir:
        if (in_norm_g.empty() || in_norm_b.empty()) {
            err = "transplante: mmproj sem mm.input_norm; LN identidade "
                  "mudaria a saida — precisa flag usar_ln=false na integracao";
            return false;
        }
        if ((int)in_norm_g.size() != cfg.d_in || (int)in_norm_b.size() != cfg.d_in) {
            err = "transplante: input_norm com tamanho errado"; return false;
        }
        ln_g = in_norm_g; ln_b = in_norm_b;
        w1 = mm1; b1 = mm1_b; w2 = mm2; b2 = mm2_b;
        escala_saida = 1.f;
        std::fill(vies_saida.begin(), vies_saida.end(), 0.f);
        cfg.estado = EstadoProjetor::Transplantado;
        cfg.metodo = "transplante 1:1 de mmproj (mm.input_norm/mm.1/mm.2)";
        cfg.cos_valid = 1.f; cfg.mse_valid = 0.f;
        return true;
    }

    // ---- métricas / portão de promoção -----------------------------------
    ProjetorMetricas avaliar(const std::vector<float>& X, const std::vector<float>& Y,
                     int n) const {
        ProjetorMetricas m; m.n = n;
        std::vector<float> out; std::string err;
        if (n <= 0 || !forward(X, n, out, err, /*experimental=*/true)) return m;
        double mse = 0, cos = 0;
        for (int t = 0; t < n; ++t) {
            double dot = 0, na = 0, nb = 0;
            for (int j = 0; j < cfg.d_out; ++j) {
                double a = out[(size_t)t * cfg.d_out + j];
                double b = Y[(size_t)t * cfg.d_out + j];
                mse += (a - b) * (a - b); dot += a * b; na += a * a; nb += b * b;
            }
            cos += dot / (std::sqrt(na * nb) + 1e-12);
        }
        m.mse = (float)(mse / ((double)n * cfg.d_out));
        m.cos = (float)(cos / n);
        return m;
    }

    // Portão honesto: poucos pares ou validação fraca NÃO promovem.
    // Limiares são política, não física: cos>=0.50 em held-out é o mínimo
    // p/ chamar de "alinhado ao alvo"; mesmo assim NÃO garante que o LLM
    // congelado entenda os tokens — isso só o teste ponta-a-ponta diz.
    bool promover(const std::vector<float>& Xv, const std::vector<float>& Yv,
                  int n_valid, EstadoProjetor estado_se_passar, std::string& err) {
        ProjetorMetricas m = avaliar(Xv, Yv, n_valid);
        cfg.cos_valid = m.cos; cfg.mse_valid = m.mse;
        if ((int)cfg.n_pares < 32) {
            cfg.estado = EstadoProjetor::NaoTreinado;
            err = "treino nao promovido: so " + std::to_string(cfg.n_pares) +
                  " pares (minimo 32) — risco de decorar, nao alinhar";
            return false;
        }
        if (n_valid < 16 || m.cos < 0.50f) {
            cfg.estado = EstadoProjetor::NaoTreinado;
            err = "treino nao promovido: validacao fraca (n_valid=" +
                  std::to_string(n_valid) + ", cos=" + std::to_string(m.cos) +
                  ", minimo 16 / 0.50)";
            return false;
        }
        cfg.estado = estado_se_passar;
        return true;
    }

    // ---- validação de par (antes de usar) --------------------------------
    bool validar_para(int d_in_encoder, int d_out_modelo,
                      const std::string& encoder_id, const std::string& modelo_id,
                      std::string& err) const {
        if (cfg.d_in != d_in_encoder) {
            err = "projetor espera d_in=" + std::to_string(cfg.d_in) +
                  ", encoder entrega " + std::to_string(d_in_encoder);
            return false;
        }
        if (cfg.d_out != d_out_modelo) {
            err = "projetor entrega d_out=" + std::to_string(cfg.d_out) +
                  ", modelo espera hidden=" + std::to_string(d_out_modelo);
            return false;
        }
        if (!cfg.encoder_id.empty() && !encoder_id.empty() &&
            cfg.encoder_id != encoder_id) {
            err = "projetor treinado p/ encoder '" + cfg.encoder_id +
                  "', atual e '" + encoder_id + "'";
            return false;
        }
        if (!cfg.modelo_id.empty() && !modelo_id.empty() &&
            cfg.modelo_id != modelo_id) {
            err = "projetor treinado p/ modelo '" + cfg.modelo_id +
                  "', atual e '" + modelo_id +
                  "' (mesma dimensao nao e mesmo espaco semantico)";
            return false;
        }
        if (!utilizavel()) {
            err = std::string("projetor nao utilizavel: estado=") +
                  nome_estado(cfg.estado);
            return false;
        }
        return true;
    }

    static const char* nome_estado(EstadoProjetor e) {
        switch (e) {
            case EstadoProjetor::NaoTreinado: return "NAO_TREINADO";
            case EstadoProjetor::CalibradoSoEscala: return "CALIBRADO_SO_ESCALA";
            case EstadoProjetor::DestiladoMmproj: return "DESTILADO_MMPROJ";
            case EstadoProjetor::TreinadoPares: return "TREINADO_PARES";
            case EstadoProjetor::Transplantado: return "TRANSPLANTADO_MMPROJ";
        }
        return "?";
    }

    // ---- arquivo próprio versionado .lproj -------------------------------
    // Layout (little-endian, explícito):
    //   magic "LPRJ" | u32 versao=1 | u32 d_in d_hidden d_out merge estado
    //   u32 n_pares | f32 cos_valid mse_valid escala_saida
    //   str encoder_id, modelo_id, metodo   (u32 len + bytes, sem NUL)
    //   tensores f32: ln_g ln_b [w1 b1 w2 b2 | wl bl] vies_saida
    //   u32 crc32 de tudo antes dele
    // F32 no protótipo (simples, exato no roundtrip); produção pode ir
    // p/ F16 com campo de tipo — metade do tamanho, perda pequena.
    bool salvar(const std::string& path, std::string& err) const {
        std::vector<uint8_t> buf;
        auto put = [&](const void* p, size_t n) {
            const uint8_t* b = (const uint8_t*)p;
            buf.insert(buf.end(), b, b + n);
        };
        auto u32 = [&](uint32_t v) { put(&v, 4); };
        auto f32 = [&](float v) { put(&v, 4); };
        auto str = [&](const std::string& s) {
            u32((uint32_t)s.size()); put(s.data(), s.size());
        };
        auto ten = [&](const std::vector<float>& v) { put(v.data(), v.size() * 4); };
        put("LPRJ", 4); u32(1);
        u32(cfg.d_in); u32(cfg.d_hidden); u32(cfg.d_out); u32(cfg.merge);
        u32((uint32_t)cfg.estado); u32(cfg.n_pares);
        f32(cfg.cos_valid); f32(cfg.mse_valid); f32(escala_saida);
        str(cfg.encoder_id); str(cfg.modelo_id); str(cfg.metodo);
        ten(ln_g); ten(ln_b);
        if (cfg.d_hidden > 0) { ten(w1); ten(b1); ten(w2); ten(b2); }
        else { ten(wl); ten(bl); }
        ten(vies_saida);
        u32(crc32(buf.data(), buf.size()));
        FILE* f = std::fopen(path.c_str(), "wb");
        if (!f) { err = "nao consegui escrever " + path; return false; }
        bool ok = std::fwrite(buf.data(), 1, buf.size(), f) == buf.size();
        std::fclose(f);
        if (!ok) err = "escrita incompleta em " + path;
        return ok;
    }

    bool carregar(const std::string& path, std::string& err) {
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) { err = "nao consegui abrir " + path; return false; }
        std::vector<uint8_t> buf;
        uint8_t tmp[8192]; size_t r;
        while ((r = std::fread(tmp, 1, sizeof tmp, f)) > 0)
            buf.insert(buf.end(), tmp, tmp + r);
        std::fclose(f);
        if (buf.size() < 8 || std::memcmp(buf.data(), "LPRJ", 4) != 0) {
            err = "nao e um .lproj (magic errado)"; return false;
        }
        uint32_t crc_arq;
        std::memcpy(&crc_arq, &buf[buf.size() - 4], 4);
        if (crc32(buf.data(), buf.size() - 4) != crc_arq) {
            err = ".lproj corrompido (CRC nao bate) — recusando"; return false;
        }
        size_t pos = 4;
        auto u32 = [&]() -> uint32_t {
            uint32_t v = 0;
            if (pos + 4 <= buf.size()) std::memcpy(&v, &buf[pos], 4);
            pos += 4; return v;
        };
        auto f32 = [&]() -> float {
            float v = 0;
            if (pos + 4 <= buf.size()) std::memcpy(&v, &buf[pos], 4);
            pos += 4; return v;
        };
        uint32_t versao = u32();
        if (versao != 1) {
            err = ".lproj versao " + std::to_string(versao) +
                  " nao suportada (este build le a 1)";
            return false;
        }
        ProjetorConfig c;
        c.d_in = (int)u32(); c.d_hidden = (int)u32(); c.d_out = (int)u32();
        c.merge = (int)u32(); c.estado = (EstadoProjetor)u32(); c.n_pares = u32();
        c.cos_valid = f32(); c.mse_valid = f32();
        float esc = f32();
        auto str = [&]() -> std::string {
            uint32_t n = u32();
            std::string s;
            if (pos + n <= buf.size()) s.assign((char*)&buf[pos], n);
            pos += n; return s;
        };
        c.encoder_id = str(); c.modelo_id = str(); c.metodo = str();
        if (c.d_in <= 0 || c.d_out <= 0 || c.d_in > 65536 || c.d_out > 65536 ||
            c.d_hidden < 0 || c.d_hidden > 65536) {
            err = ".lproj com dimensoes absurdas — recusando"; return false;
        }
        cfg = c; escala_saida = esc;
        auto ten = [&](std::vector<float>& v, size_t n) -> bool {
            if (pos + n * 4 > buf.size() - 4) return false;
            v.resize(n);
            std::memcpy(v.data(), &buf[pos], n * 4);
            pos += n * 4; return true;
        };
        bool ok = ten(ln_g, cfg.d_in) && ten(ln_b, cfg.d_in);
        if (ok && cfg.d_hidden > 0)
            ok = ten(w1, (size_t)cfg.d_hidden * cfg.d_in) &&
                 ten(b1, cfg.d_hidden) &&
                 ten(w2, (size_t)cfg.d_out * cfg.d_hidden) &&
                 ten(b2, cfg.d_out);
        if (ok && cfg.d_hidden == 0)
            ok = ten(wl, (size_t)cfg.d_out * cfg.d_in) && ten(bl, cfg.d_out);
        ok = ok && ten(vies_saida, cfg.d_out);
        if (!ok || pos != buf.size() - 4) {
            err = ".lproj truncado ou com sobra — recusando"; return false;
        }
        return true;
    }

    static uint32_t crc32(const uint8_t* p, size_t n) {
        uint32_t crc = 0xFFFFFFFFu;
        for (size_t i = 0; i < n; ++i) {
            crc ^= p[i];
            for (int k = 0; k < 8; ++k)
                crc = (crc >> 1) ^ (0xEDB88320u & (uint32_t)-(int32_t)(crc & 1));
        }
        return ~crc;
    }

private:
    void normalizar(const float* x, float* o) const {
        double soma = 0;
        for (int i = 0; i < cfg.d_in; ++i) soma += x[i];
        double media = soma / cfg.d_in, var = 0;
        for (int i = 0; i < cfg.d_in; ++i) {
            double d = x[i] - media; var += d * d;
        }
        var /= cfg.d_in;
        double inv = 1.0 / std::sqrt(var + 1e-5);
        for (int i = 0; i < cfg.d_in; ++i)
            o[i] = (float)((x[i] - media) * inv) * ln_g[i] + ln_b[i];
    }
    static float gelu(float x) {
        return 0.5f * x * (1.f + std::erf(x / 1.4142135623730951f));
    }
    static float gelu_grad(float x) {
        float cdf = 0.5f * (1.f + std::erf(x / 1.4142135623730951f));
        float pdf = std::exp(-0.5f * x * x) * 0.3989422804014327f;
        return cdf + x * pdf;
    }
    // Eliminação gaussiana com pivô parcial, múltiplos RHS. A:[n][n] B:[n][m]
    static bool resolver(std::vector<double>& A, std::vector<double>& B,
                         int n, int m) {
        for (int col = 0; col < n; ++col) {
            int piv = col;
            for (int r = col + 1; r < n; ++r)
                if (std::fabs(A[(size_t)r * n + col]) >
                    std::fabs(A[(size_t)piv * n + col])) piv = r;
            if (std::fabs(A[(size_t)piv * n + col]) < 1e-12) return false;
            if (piv != col) {
                for (int j = 0; j < n; ++j)
                    std::swap(A[(size_t)col * n + j], A[(size_t)piv * n + j]);
                for (int j = 0; j < m; ++j)
                    std::swap(B[(size_t)col * m + j], B[(size_t)piv * m + j]);
            }
            double d = A[(size_t)col * n + col];
            for (int r = col + 1; r < n; ++r) {
                double f = A[(size_t)r * n + col] / d;
                if (f == 0) continue;
                for (int j = col; j < n; ++j) A[(size_t)r * n + j] -= f * A[(size_t)col * n + j];
                for (int j = 0; j < m; ++j) B[(size_t)r * m + j] -= f * B[(size_t)col * m + j];
            }
        }
        for (int col = n - 1; col >= 0; --col) {
            for (int j = 0; j < m; ++j) {
                double acc = B[(size_t)col * m + j];
                for (int k = col + 1; k < n; ++k)
                    acc -= A[(size_t)col * n + k] * B[(size_t)k * m + j];
                B[(size_t)col * m + j] = acc / A[(size_t)col * n + col];
            }
        }
        return true;
    }
};

}  // namespace luna
