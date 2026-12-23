// tts_pos.cpp — bloqueador DC + normalização de loudness (ver tts_pos.h).
#include "luna/tts_pos.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace luna::tts {
namespace {

constexpr double kFundoEscala = 32768.0;

double rms_ativo_de(const std::vector<double>& x, int taxa, double pico) {
    if (x.empty() || taxa <= 0) return 0.0;
    const size_t janela = std::max<size_t>(1, static_cast<size_t>(taxa / 50));  // 20 ms
    // Limiar de "tem fala": -50 dBFS absoluto ou 2% do pico, o maior.
    const double limiar = std::max(0.003, pico * 0.02);
    double soma = 0.0;
    size_t n = 0;
    for (size_t i = 0; i + janela <= x.size(); i += janela) {
        double q = 0.0;
        for (size_t k = 0; k < janela; ++k) q += x[i + k] * x[i + k];
        if (std::sqrt(q / static_cast<double>(janela)) > limiar) {
            soma += q;
            n += janela;
        }
    }
    return n > 0 ? std::sqrt(soma / static_cast<double>(n)) : 0.0;
}

}  // namespace

MedicaoAudio medir_audio(const AudioFala& audio) {
    MedicaoAudio m;
    if (audio.amostras.empty()) return m;
    std::vector<double> x(audio.amostras.size());
    double soma = 0.0, soma_q = 0.0;
    for (size_t i = 0; i < audio.amostras.size(); ++i) {
        x[i] = audio.amostras[i] / kFundoEscala;
        soma += x[i];
        soma_q += x[i] * x[i];
        m.pico = std::max(m.pico, std::abs(x[i]));
        if (std::abs(static_cast<int>(audio.amostras[i])) >= 32767)
            ++m.amostras_clipadas;
    }
    m.dc = soma / static_cast<double>(x.size());
    m.rms = std::sqrt(soma_q / static_cast<double>(x.size()));
    m.rms_ativo = rms_ativo_de(x, audio.taxa_amostragem, m.pico);
    return m;
}

ResultadoPosProcessamento pos_processar_fala(AudioFala& audio,
                                             const OpcoesPosProcessamento& op) {
    ResultadoPosProcessamento r;
    r.antes = medir_audio(audio);
    r.depois = r.antes;
    if (audio.amostras.empty() || audio.taxa_amostragem <= 0) return r;
    // Sem fala ativa (silêncio/ruído de fundo): não amplifica nada.
    if (r.antes.rms_ativo <= 0.0) return r;

    const double sr = audio.taxa_amostragem;
    std::vector<double> x(audio.amostras.size());
    for (size_t i = 0; i < audio.amostras.size(); ++i)
        x[i] = audio.amostras[i] / kFundoEscala;

    // Bloqueador DC: passa-altas de 1 polo, y[n] = x[n]-x[n-1] + R*y[n-1].
    const double corte = std::clamp(op.corte_dc_hz, 10.0, sr * 0.2);
    const double R = std::exp(-2.0 * 3.14159265358979323846 * corte / sr);
    double x_ant = x[0], y_ant = 0.0;
    for (size_t i = 0; i < x.size(); ++i) {
        double y = x[i] - x_ant + R * y_ant;
        x_ant = x[i];
        y_ant = y;
        x[i] = y;
    }

    double pico = 0.0;
    for (double v : x) pico = std::max(pico, std::abs(v));
    const double ativo = rms_ativo_de(x, audio.taxa_amostragem, pico);
    if (ativo <= 0.0 || pico <= 0.0) return r;

    double ganho = std::clamp(op.rms_ativo_alvo / ativo, op.ganho_minimo,
                              op.ganho_maximo);
    // Teto de pico manda: loudness nunca compra clipping.
    ganho = std::min(ganho, op.pico_maximo / pico);
    r.ganho_aplicado = ganho;
    r.mexeu = true;

    for (size_t i = 0; i < x.size(); ++i) {
        double v = std::clamp(x[i] * ganho, -1.0, 1.0);
        audio.amostras[i] = static_cast<int16_t>(std::lround(v * 32767.0));
    }
    r.depois = medir_audio(audio);
    return r;
}

}  // namespace luna::tts
