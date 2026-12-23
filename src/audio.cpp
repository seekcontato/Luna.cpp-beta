#include "luna/audio.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>

namespace luna {
namespace {

constexpr size_t kMaxArquivoBytes = 256u * 1024u * 1024u;
constexpr size_t kMaxQuadros = 64u * 1024u * 1024u;

uint16_t le16(const uint8_t* p) {
    return (uint16_t)(p[0] | ((uint16_t)p[1] << 8));
}
uint32_t le32(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}
bool tag_eq(const uint8_t* p, const char* tag) {
    return std::memcmp(p, tag, 4) == 0;
}

}  // namespace

bool decode_wav_pcm16(const std::vector<uint8_t>& bytes, AudioWav& out,
                      std::string& err) {
    out = AudioWav{};
    err.clear();
    if (bytes.size() > kMaxArquivoBytes) {
        err = "arquivo WAV grande demais (limite 256 MiB)";
        return false;
    }
    if (bytes.size() < 12) {
        err = "arquivo curto demais pra ser WAV";
        return false;
    }
    if (tag_eq(bytes.data(), "RIFX")) {
        err = "WAV big-endian (RIFX) nao suportado; converta pra RIFF comum";
        return false;
    }
    if (!tag_eq(bytes.data(), "RIFF") || !tag_eq(bytes.data() + 8, "WAVE")) {
        err = "nao e um arquivo WAV (falta RIFF/WAVE)";
        return false;
    }
    // O tamanho declarado no RIFF é ignorado de propósito: gravadores
    // escrevem 0 ou 0xFFFFFFFF em streaming. Quem manda é o tamanho real
    // do buffer, conferido chunk a chunk abaixo.

    const uint8_t* fmt = nullptr;
    size_t fmt_len = 0;
    const uint8_t* data = nullptr;
    size_t data_len = 0;

    size_t pos = 12;
    while (pos + 8 <= bytes.size()) {
        const uint8_t* hdr = bytes.data() + pos;
        const uint32_t len = le32(hdr + 4);
        const size_t corpo = pos + 8;
        if (len > bytes.size() - corpo) {
            err = "chunk WAV truncado (tamanho declarado maior que o arquivo)";
            return false;
        }
        if (tag_eq(hdr, "fmt ") && !fmt) {
            fmt = bytes.data() + corpo;
            fmt_len = len;
        } else if (tag_eq(hdr, "data") && !data) {
            data = bytes.data() + corpo;
            data_len = len;
        }
        // Chunks têm padding pra tamanho par.
        pos = corpo + len + (len & 1u);
    }
    if (!fmt) { err = "WAV sem chunk 'fmt '"; return false; }
    if (!data) { err = "WAV sem chunk 'data'"; return false; }
    if (fmt_len < 16) { err = "chunk 'fmt ' curto demais"; return false; }

    const uint16_t formato = le16(fmt);
    const uint16_t canais = le16(fmt + 2);
    const uint32_t taxa = le32(fmt + 4);
    const uint16_t block_align = le16(fmt + 12);
    const uint16_t bits = le16(fmt + 14);

    bool pcm = (formato == 1);
    if (formato == 0xFFFE) {
        // WAVE_FORMAT_EXTENSIBLE: SubFormat (GUID) começa no offset 24 do
        // fmt; PCM é {00000001-0000-0010-8000-00AA00389B71} em little-endian.
        static const uint8_t kGuidPcm[16] = {
            0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00,
            0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71};
        if (fmt_len >= 40 && std::memcmp(fmt + 24, kGuidPcm, 16) == 0)
            pcm = true;
    }
    if (!pcm) {
        err = "WAV nao e PCM (formato " + std::to_string(formato) +
              "); so PCM de 16 bits e aceito";
        return false;
    }
    if (bits != 16) {
        err = "WAV PCM de " + std::to_string(bits) +
              " bits nao suportado; so 16 bits";
        return false;
    }
    if (canais != 1 && canais != 2) {
        err = "WAV com " + std::to_string(canais) +
              " canais nao suportado; so mono ou estereo";
        return false;
    }
    if (taxa < 8000 || taxa > 192000) {
        err = "taxa de amostragem fora da faixa aceita (8000..192000 Hz): " +
              std::to_string(taxa);
        return false;
    }
    if (block_align != canais * 2) {
        err = "block_align inconsistente com PCM16";
        return false;
    }
    if (data_len % block_align != 0) {
        err = "chunk 'data' nao fecha em quadros inteiros (truncado?)";
        return false;
    }
    const size_t quadros = data_len / block_align;
    if (quadros == 0) { err = "WAV sem amostras"; return false; }
    if (quadros > kMaxQuadros) {
        err = "WAV longo demais (limite de 64M quadros)";
        return false;
    }

    out.sample_rate = (int)taxa;
    out.channels = (int)canais;
    out.mono.resize(quadros);
    for (size_t i = 0; i < quadros; ++i) {
        const uint8_t* p = data + i * block_align;
        const int16_t l = (int16_t)le16(p);
        if (canais == 1) {
            out.mono[i] = (float)l / 32768.0f;
        } else {
            const int16_t r = (int16_t)le16(p + 2);
            out.mono[i] = ((float)l + (float)r) * (0.5f / 32768.0f);
        }
    }
    return true;
}

bool load_wav_pcm16(const std::string& caminho, AudioWav& out,
                    std::string& err) {
    std::ifstream f(caminho, std::ios::binary | std::ios::ate);
    if (!f) {
        err = "nao consegui abrir '" + caminho + "'";
        return false;
    }
    const std::streamoff tam = f.tellg();
    if (tam < 0 || (uint64_t)tam > kMaxArquivoBytes) {
        err = "arquivo WAV grande demais (limite 256 MiB)";
        return false;
    }
    std::vector<uint8_t> bytes((size_t)tam);
    f.seekg(0);
    if (tam > 0 && !f.read(reinterpret_cast<char*>(bytes.data()), tam)) {
        err = "falha lendo '" + caminho + "'";
        return false;
    }
    return decode_wav_pcm16(bytes, out, err);
}

bool resample_linear(const std::vector<float>& entrada, int taxa_origem,
                     int taxa_alvo, std::vector<float>& saida,
                     std::string& err) {
    saida.clear();
    err.clear();
    if (taxa_origem <= 0 || taxa_alvo <= 0) {
        err = "taxa de amostragem invalida no resample";
        return false;
    }
    if (entrada.empty()) return true;
    if (taxa_origem == taxa_alvo) {
        saida = entrada;
        return true;
    }
    const double razao = (double)taxa_alvo / (double)taxa_origem;
    size_t n_out = (size_t)std::llround((double)entrada.size() * razao);
    if (n_out == 0) n_out = 1;
    if (n_out > kMaxQuadros) {
        err = "resample geraria amostras demais (limite de 64M)";
        return false;
    }
    saida.resize(n_out);
    const double passo = (double)taxa_origem / (double)taxa_alvo;
    const size_t ultimo = entrada.size() - 1;
    for (size_t i = 0; i < n_out; ++i) {
        const double pos = (double)i * passo;
        const size_t j = (size_t)pos;
        if (j >= ultimo) {
            saida[i] = entrada[ultimo];
        } else {
            const float frac = (float)(pos - (double)j);
            saida[i] = entrada[j] + (entrada[j + 1] - entrada[j]) * frac;
        }
    }
    return true;
}

AudioStats audio_stats(const std::vector<float>& amostras) {
    AudioStats s;
    if (amostras.empty()) return s;
    double soma = 0.0, soma2 = 0.0;
    float pico = 0.0f;
    for (float x : amostras) {
        pico = std::max(pico, std::fabs(x));
        soma += x;
        soma2 += (double)x * (double)x;
    }
    s.pico = pico;
    s.dc = soma / (double)amostras.size();
    s.rms = std::sqrt(soma2 / (double)amostras.size());
    return s;
}

namespace {

// Escala mel de Slaney (librosa htk=False): linear abaixo de 1000 Hz,
// logarítmica acima.
double hz_para_mel(double f) {
    const double f_sp = 200.0 / 3.0;
    if (f < 1000.0) return f / f_sp;
    return 1000.0 / f_sp + std::log(f / 1000.0) / (std::log(6.4) / 27.0);
}
double mel_para_hz(double m) {
    const double f_sp = 200.0 / 3.0;
    const double min_log_hz = 1000.0;
    const double min_log_mel = min_log_hz / f_sp;
    if (m < min_log_mel) return m * f_sp;
    return min_log_hz * std::exp((std::log(6.4) / 27.0) * (m - min_log_mel));
}

bool valida_config(const MelConfig& cfg, float& fmax, std::string& err) {
    if (cfg.sample_rate <= 0) { err = "sample_rate invalido no log-mel"; return false; }
    if (cfg.n_fft < 8) { err = "n_fft pequeno demais (minimo 8)"; return false; }
    if (cfg.hop <= 0) { err = "hop invalido no log-mel"; return false; }
    if (cfg.n_mels <= 0) { err = "n_mels invalido no log-mel"; return false; }
    fmax = cfg.fmax > 0.0f ? cfg.fmax : cfg.sample_rate * 0.5f;
    if (cfg.fmin < 0.0f || fmax <= cfg.fmin ||
        fmax > cfg.sample_rate * 0.5f + 1e-3f) {
        err = "faixa fmin/fmax invalida no log-mel";
        return false;
    }
    if (!(cfg.piso > 0.0f)) { err = "piso do log invalido"; return false; }
    return true;
}

// Pontos de quebra dos filtros: n_mels+2 frequências em Hz igualmente
// espaçadas na escala mel entre fmin e fmax.
std::vector<double> pontos_mel_hz(const MelConfig& cfg, float fmax) {
    const double lo = hz_para_mel(cfg.fmin);
    const double hi = hz_para_mel(fmax);
    std::vector<double> pts((size_t)cfg.n_mels + 2);
    for (int i = 0; i < cfg.n_mels + 2; ++i)
        pts[(size_t)i] = mel_para_hz(lo + (hi - lo) * i / (cfg.n_mels + 1));
    return pts;
}

// Índice com reflexão (espelho sem repetir a ponta), como o pad 'reflect'
// do numpy/librosa. Funciona pra qualquer deslocamento, inclusive sinal
// mais curto que o padding.
size_t indice_refletido(long long i, size_t n) {
    if (n == 1) return 0;
    const long long periodo = 2 * (long long)n - 2;
    long long r = i % periodo;
    if (r < 0) r += periodo;
    if (r >= (long long)n) r = periodo - r;
    return (size_t)r;
}

}  // namespace

bool mel_center_freqs(const MelConfig& cfg, std::vector<float>& centros_hz,
                      std::string& err) {
    float fmax = 0.0f;
    if (!valida_config(cfg, fmax, err)) return false;
    const auto pts = pontos_mel_hz(cfg, fmax);
    centros_hz.resize((size_t)cfg.n_mels);
    for (int m = 0; m < cfg.n_mels; ++m)
        centros_hz[(size_t)m] = (float)pts[(size_t)m + 1];
    return true;
}

bool compute_log_mel(const std::vector<float>& amostras, const MelConfig& cfg,
                     LogMel& out, std::string& err) {
    out = LogMel{};
    err.clear();
    float fmax = 0.0f;
    if (!valida_config(cfg, fmax, err)) return false;
    if (amostras.empty()) {
        err = "sem amostras pra calcular o log-mel";
        return false;
    }

    const int n_fft = cfg.n_fft;
    const int n_bins = n_fft / 2 + 1;
    const size_t n = amostras.size();
    const size_t n_frames = (n + (size_t)cfg.hop - 1) / (size_t)cfg.hop;
    if (n_frames > kMaxQuadros) {
        err = "audio longo demais pro log-mel (limite de 64M quadros)";
        return false;
    }

    // Janela Hann periódica.
    std::vector<float> janela((size_t)n_fft);
    const double dois_pi = 2.0 * std::acos(-1.0);
    for (int i = 0; i < n_fft; ++i)
        janela[(size_t)i] =
            (float)(0.5 - 0.5 * std::cos(dois_pi * i / n_fft));

    // Tabela da DFT: cos/sin de 2*pi*k*i/n_fft, [bin][i].
    std::vector<float> cos_t((size_t)n_bins * n_fft);
    std::vector<float> sin_t((size_t)n_bins * n_fft);
    for (int k = 0; k < n_bins; ++k)
        for (int i = 0; i < n_fft; ++i) {
            const double ang = dois_pi * k * i / n_fft;
            cos_t[(size_t)k * n_fft + i] = (float)std::cos(ang);
            sin_t[(size_t)k * n_fft + i] = (float)std::sin(ang);
        }

    // Banco de filtros triangulares esparsos: por mel, lista de
    // (bin, peso) só onde o triângulo é > 0, já com a normalização de
    // área de Slaney (2 / (f_direita - f_esquerda)).
    const auto pts = pontos_mel_hz(cfg, fmax);
    struct PesoBin { int bin; float peso; };
    std::vector<std::vector<PesoBin>> filtros((size_t)cfg.n_mels);
    for (int m = 0; m < cfg.n_mels; ++m) {
        const double f_esq = pts[(size_t)m];
        const double f_cen = pts[(size_t)m + 1];
        const double f_dir = pts[(size_t)m + 2];
        const double enorm = 2.0 / (f_dir - f_esq);
        for (int k = 0; k < n_bins; ++k) {
            const double f = (double)k * cfg.sample_rate / n_fft;
            double w = 0.0;
            if (f > f_esq && f <= f_cen)
                w = (f - f_esq) / (f_cen - f_esq);
            else if (f > f_cen && f < f_dir)
                w = (f_dir - f) / (f_dir - f_cen);
            if (w > 0.0)
                filtros[(size_t)m].push_back({k, (float)(w * enorm)});
        }
    }

    out.n_frames = (int)n_frames;
    out.n_mels = cfg.n_mels;
    out.data.resize(n_frames * (size_t)cfg.n_mels);

    const long long pad = n_fft / 2;
    std::vector<float> quadro((size_t)n_fft);
    std::vector<float> potencia((size_t)n_bins);

    for (size_t q = 0; q < n_frames; ++q) {
        const long long inicio = (long long)q * cfg.hop - pad;
        for (int i = 0; i < n_fft; ++i)
            quadro[(size_t)i] =
                amostras[indice_refletido(inicio + i, n)] * janela[(size_t)i];

        for (int k = 0; k < n_bins; ++k) {
            const float* c = &cos_t[(size_t)k * n_fft];
            const float* s = &sin_t[(size_t)k * n_fft];
            float re = 0.0f, im = 0.0f;
            for (int i = 0; i < n_fft; ++i) {
                re += quadro[(size_t)i] * c[i];
                im -= quadro[(size_t)i] * s[i];
            }
            potencia[(size_t)k] = re * re + im * im;
        }

        float* destino = &out.data[q * (size_t)cfg.n_mels];
        for (int m = 0; m < cfg.n_mels; ++m) {
            double energia = 0.0;
            for (const auto& pb : filtros[(size_t)m])
                energia += (double)pb.peso * potencia[(size_t)pb.bin];
            destino[m] = (float)std::log10(
                std::max(energia, (double)cfg.piso));
        }
    }
    return true;
}

}  // namespace luna
