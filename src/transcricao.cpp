#include "luna/transcricao.h"
#include "luna/whisper.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <fstream>

namespace luna {
namespace stt {
namespace {

std::string lower(std::string s) {
    for (auto& c : s) if (c >= 'A' && c <= 'Z') c = (char)(c + 32);
    return s;
}
bool contains(const std::string& s, const char* p) {
    return s.find(p) != std::string::npos;
}

// ---------- leitura binária com limites (sonda e WAV) ----------
struct Reader {
    std::ifstream f;
    uint64_t size = 0;
    bool ok = false;
    explicit Reader(const std::string& path) : f(path, std::ios::binary) {
        if (!f) return;
        f.seekg(0, std::ios::end);
        std::streampos end = f.tellg();
        if (end < 0) return;
        size = (uint64_t)end;
        f.seekg(0, std::ios::beg);
        ok = true;
    }
    bool bytes(void* dst, size_t n) {
        if (!ok) return false;
        f.read((char*)dst, (std::streamsize)n);
        return f.good() || (n == 0);
    }
    template <typename T> bool num(T& v) {  // little-endian (x86/ARM)
        return bytes(&v, sizeof(T));
    }
    bool skip(uint64_t n) {
        if (!ok) return false;
        f.seekg((std::streamoff)n, std::ios::cur);
        return f.good();
    }
    uint64_t pos() {
        std::streampos p = f.tellg();
        return p < 0 ? size : (uint64_t)p;
    }
};

}  // namespace

// ================================ WAV ======================================

bool ler_wav(const std::string& path, AudioBuffer& out, std::string& err) {
    Reader r(path);
    if (!r.ok) { err = "nao consegui abrir o audio '" + path + "'"; return false; }
    char magic[4];
    if (r.size < 44 || !r.bytes(magic, 4) || std::memcmp(magic, "RIFF", 4) != 0) {
        err = "'" + path + "' nao e um WAV (RIFF). Formatos aceitos nesta peca: "
              "WAV PCM/float. mp3/ogg/m4a precisam de outra peca de decodificacao "
              "(converta antes, ex.: ffmpeg -i entrada -ar 16000 -ac 1 saida.wav).";
        return false;
    }
    uint32_t riff_size = 0;
    char wave[4];
    if (!r.num(riff_size) || !r.bytes(wave, 4) || std::memcmp(wave, "WAVE", 4) != 0) {
        err = "'" + path + "': cabecalho WAV corrompido (sem WAVE)";
        return false;
    }
    int fmt_code = 0, channels = 0, sample_rate = 0, bits = 0;
    bool have_fmt = false, have_data = false;
    std::vector<uint8_t> data;
    while (r.pos() + 8 <= r.size) {
        char id[4]; uint32_t chunk = 0;
        if (!r.bytes(id, 4) || !r.num(chunk)) break;
        uint64_t chunk_start = r.pos();
        if (chunk_start + chunk > r.size) {
            err = "'" + path + "': chunk WAV passa do fim do arquivo (truncado?)";
            return false;
        }
        if (std::memcmp(id, "fmt ", 4) == 0 && chunk >= 16) {
            uint16_t fc = 0, ch = 0, block = 0, b = 0;
            uint32_t sr = 0, byte_rate = 0;
            r.num(fc); r.num(ch); r.num(sr); r.num(byte_rate); r.num(block); r.num(b);
            fmt_code = fc; channels = ch; sample_rate = (int)sr; bits = b;
            // WAVE_FORMAT_EXTENSIBLE (0xFFFE): o formato real vai no GUID;
            // os 2 primeiros bytes do GUID dizem PCM(1) ou float(3).
            if (fmt_code == 0xFFFE && chunk >= 40) {
                r.skip(8);  // cbSize(2) + validBits(2) + channelMask(4)
                uint16_t sub = 0; r.num(sub);
                if (sub == 1 || sub == 3) fmt_code = sub;
            }
            have_fmt = true;
        } else if (std::memcmp(id, "data", 4) == 0) {
            data.resize(chunk);
            if (chunk && !r.bytes(data.data(), chunk)) {
                err = "'" + path + "': nao consegui ler os dados do WAV";
                return false;
            }
            have_data = true;
        }
        // chunks têm tamanho par (padding de 1 byte se ímpar)
        uint64_t next = chunk_start + chunk + (chunk & 1);
        if (next > r.size) break;
        r.f.seekg((std::streamoff)next, std::ios::beg);
        if (!r.f.good()) break;
    }
    if (!have_fmt || !have_data) {
        err = "'" + path + "': WAV sem chunk " + std::string(have_fmt ? "data" : "fmt");
        return false;
    }
    if (channels < 1 || channels > 8 || sample_rate < 4000 || sample_rate > 192000) {
        err = "'" + path + "': WAV com canais/taxa fora do esperado (" +
              std::to_string(channels) + " canais, " + std::to_string(sample_rate) + " Hz)";
        return false;
    }
    const bool is_float = (fmt_code == 3);
    if (!is_float && fmt_code != 1) {
        err = "'" + path + "': WAV comprimido (formato " + std::to_string(fmt_code) +
              ") nao suportado; use WAV PCM ou float sem compressao";
        return false;
    }
    if (is_float && bits != 32) {
        err = "'" + path + "': WAV float de " + std::to_string(bits) +
              " bits nao suportado (so float32)";
        return false;
    }
    if (!is_float && bits != 8 && bits != 16 && bits != 24 && bits != 32) {
        err = "'" + path + "': WAV PCM de " + std::to_string(bits) +
              " bits nao suportado (8/16/24/32)";
        return false;
    }
    const int bytes_per = bits / 8;
    const size_t frame_bytes = (size_t)bytes_per * (size_t)channels;
    const size_t n_frames = data.size() / frame_bytes;
    out.sample_rate = sample_rate;
    out.samples.assign(n_frames, 0.0f);
    for (size_t i = 0; i < n_frames; ++i) {
        double acc = 0.0;
        for (int c = 0; c < channels; ++c) {
            const uint8_t* p = data.data() + i * frame_bytes + (size_t)c * bytes_per;
            double v = 0.0;
            if (is_float) { float fv; std::memcpy(&fv, p, 4); v = fv; }
            else if (bits == 8)  v = ((int)p[0] - 128) / 128.0;
            else if (bits == 16) { int16_t s; std::memcpy(&s, p, 2); v = s / 32768.0; }
            else if (bits == 24) {
                int32_t s = (int32_t)(p[0] | (p[1] << 8) | (p[2] << 16));
                if (s & 0x800000) s |= ~0xFFFFFF;
                v = s / 8388608.0;
            } else { int32_t s; std::memcpy(&s, p, 4); v = s / 2147483648.0; }
            acc += v;
        }
        double m = acc / channels;
        out.samples[i] = (float)std::max(-1.0, std::min(1.0, m));
    }
    if (out.samples.empty()) {
        err = "'" + path + "': WAV sem amostras de audio";
        return false;
    }
    return true;
}

bool reamostrar(AudioBuffer& a, int alvo_hz, std::string& err) {
    if (a.sample_rate <= 0 || alvo_hz <= 0) {
        err = "taxa de amostragem invalida para reamostrar";
        return false;
    }
    if (a.sample_rate == alvo_hz) return true;
    const double ratio = (double)alvo_hz / a.sample_rate;
    const size_t n_out = (size_t)std::llround(a.samples.size() * ratio);
    std::vector<float> out(n_out);
    for (size_t i = 0; i < n_out; ++i) {
        double src = i / ratio;
        size_t i0 = (size_t)src;
        double frac = src - (double)i0;
        float s0 = a.samples[std::min(i0, a.samples.size() - 1)];
        float s1 = a.samples[std::min(i0 + 1, a.samples.size() - 1)];
        out[i] = (float)(s0 + (s1 - s0) * frac);
    }
    a.samples.swap(out);
    a.sample_rate = alvo_hz;
    return true;
}

// ============================ log-mel ======================================

namespace {

// FFT iterativa radix-2 (tamanho potência de 2). O Whisper usa
// n_fft=400 com zero-pad para 512 — mesmo caminho aqui.
void fft(std::vector<std::complex<float>>& x) {
    const size_t n = x.size();
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(x[i], x[j]);
    }
    const float pi = 3.14159265358979323846f;
    for (size_t len = 2; len <= n; len <<= 1) {
        float ang = -2.0f * pi / (float)len;
        std::complex<float> wlen(std::cos(ang), std::sin(ang));
        for (size_t i = 0; i < n; i += len) {
            std::complex<float> w(1.0f, 0.0f);
            for (size_t j = 0; j < len / 2; ++j) {
                std::complex<float> u = x[i + j];
                std::complex<float> v = x[i + j + len / 2] * w;
                x[i + j] = u + v;
                x[i + j + len / 2] = u - v;
                w *= wlen;
            }
        }
    }
}

float hz_para_mel(float hz) {  // escala mel do Slaney (a do Whisper/librosa)
    const float f_sp = 200.0f / 3.0f;
    const float min_log_hz = 1000.0f;
    const float min_log_mel = min_log_hz / f_sp;
    const float logstep = std::log(6.4f) / 27.0f;
    return hz < min_log_hz ? hz / f_sp
                           : min_log_mel + std::log(hz / min_log_hz) / logstep;
}
float mel_para_hz(float mel) {
    const float f_sp = 200.0f / 3.0f;
    const float min_log_hz = 1000.0f;
    const float min_log_mel = min_log_hz / f_sp;
    const float logstep = std::log(6.4f) / 27.0f;
    return mel < min_log_mel ? mel * f_sp
                             : min_log_hz * std::exp(logstep * (mel - min_log_mel));
}

}  // namespace

bool log_mel(const AudioBuffer& a, const MelParams& p,
             MelSpectrogram& out, std::string& err) {
    if (a.sample_rate != p.sample_rate) {
        err = "audio a " + std::to_string(a.sample_rate) + " Hz, mas o frontend mel "
              "espera " + std::to_string(p.sample_rate) + " Hz (reamostre antes)";
        return false;
    }
    if (p.n_fft <= 0 || p.hop <= 0 || p.n_mels <= 0 || a.samples.empty()) {
        err = "parametros de mel invalidos ou audio vazio";
        return false;
    }
    // Como o Whisper: padding reflexivo de n_fft/2 dos dois lados e
    // o último frame é descartado (stft center=True, [:-1]).
    const int pad = p.n_fft / 2;
    std::vector<float> padded(a.samples.size() + 2 * (size_t)pad);
    for (size_t i = 0; i < padded.size(); ++i) {
        long idx = (long)i - pad;
        long n = (long)a.samples.size();
        if (n == 1) idx = 0;
        else {
            while (idx < 0 || idx >= n) {
                if (idx < 0) idx = -idx;
                if (idx >= n) idx = 2 * (n - 1) - idx;
            }
        }
        padded[i] = a.samples[(size_t)idx];
    }
    int n_frames = (int)((padded.size() - (size_t)p.n_fft) / (size_t)p.hop) + 1;
    if (n_frames > 1) n_frames -= 1;  // descarta o último, como o Whisper
    if (n_frames <= 0) { err = "audio curto demais para o mel"; return false; }

    int fft_size = 1;
    while (fft_size < p.n_fft) fft_size <<= 1;
    const int n_bins = fft_size / 2 + 1;
    const float pi = 3.14159265358979323846f;
    std::vector<float> window(p.n_fft);
    for (int i = 0; i < p.n_fft; ++i)  // Hann periódica (librosa/torch)
        window[i] = 0.5f - 0.5f * std::cos(2.0f * pi * i / p.n_fft);

    // Banco de filtros mel (Slaney, normalizado por área).
    std::vector<float> mel_pts(p.n_mels + 2);
    float mel_lo = hz_para_mel(p.f_min), mel_hi = hz_para_mel(p.f_max);
    for (int i = 0; i < p.n_mels + 2; ++i)
        mel_pts[i] = mel_para_hz(mel_lo + (mel_hi - mel_lo) * i / (p.n_mels + 1));
    std::vector<std::vector<float>> filters(p.n_mels, std::vector<float>(n_bins, 0.0f));
    for (int m = 0; m < p.n_mels; ++m) {
        float enorm = 2.0f / (mel_pts[m + 2] - mel_pts[m]);
        for (int b = 0; b < n_bins; ++b) {
            float freq = (float)b * p.sample_rate / fft_size;
            float up = (freq - mel_pts[m]) / std::max(1e-9f, mel_pts[m + 1] - mel_pts[m]);
            float down = (mel_pts[m + 2] - freq) /
                         std::max(1e-9f, mel_pts[m + 2] - mel_pts[m + 1]);
            filters[m][b] = std::max(0.0f, std::min(up, down)) * enorm;
        }
    }

    out.n_frames = n_frames;
    out.n_mels = p.n_mels;
    out.hop = p.hop;
    out.sample_rate = p.sample_rate;
    out.data.assign((size_t)n_frames * p.n_mels, 0.0f);
    std::vector<std::complex<float>> buf(fft_size);
    std::vector<float> power(n_bins);
    float global_max = -1e30f;
    for (int fr = 0; fr < n_frames; ++fr) {
        std::fill(buf.begin(), buf.end(), std::complex<float>(0, 0));
        const float* src = padded.data() + (size_t)fr * p.hop;
        for (int i = 0; i < p.n_fft; ++i) buf[i] = src[i] * window[i];
        fft(buf);
        for (int b = 0; b < n_bins; ++b) power[b] = std::norm(buf[b]);
        for (int m = 0; m < p.n_mels; ++m) {
            double acc = 0.0;
            const float* f = filters[m].data();
            for (int b = 0; b < n_bins; ++b) if (f[b] != 0.0f) acc += f[b] * power[b];
            float v = std::log10(std::max((float)acc, 1e-10f));
            out.data[(size_t)fr * p.n_mels + m] = v;
            global_max = std::max(global_max, v);
        }
    }
    // Normalização do Whisper: piso dinâmico e escala fixa.
    const float floor_v = global_max - 8.0f;
    for (float& v : out.data) v = (std::max(v, floor_v) + 4.0f) / 4.0f;
    return true;
}

// ============================ opções =======================================

std::string validar_opcoes(const TranscribeOptions& o) {
    if (!o.language.empty()) {
        bool ok = o.language.size() >= 2 && o.language.size() <= 3;
        for (char c : o.language) if (c < 'a' || c > 'z') ok = false;
        if (!ok) return "idioma '" + o.language + "' invalido (use codigo ISO, ex.: pt, en, es; vazio = detectar)";
    }
    if (o.max_tokens <= 0 || o.max_tokens > 4096)
        return "max_tokens fora do intervalo (1..4096)";
    if (o.beam_size < 1 || o.beam_size > 10)
        return "beam_size fora do intervalo (1..10); no A32 o padrao honesto e 1 (greedy)";
    if (o.temperature < 0.0f || o.temperature > 1.0f)
        return "temperature fora do intervalo (0..1); 0 = greedy deterministico";
    if (o.beam_size > 1 && o.temperature > 0.0f)
        return "beam_size > 1 com temperature > 0 nao faz sentido (escolha um dos dois)";
    if (o.threads < 0 || o.threads > 64)
        return "threads fora do intervalo (0..64)";
    if (o.no_speech_threshold < 0.0f || o.no_speech_threshold > 1.0f)
        return "no_speech_threshold fora do intervalo (0..1); 1 = desligado";
    if (o.logprob_threshold < -10.0f || o.logprob_threshold > 0.0f)
        return "logprob_threshold fora do intervalo (-10..0)";
    if (o.compression_ratio_threshold < 1.0f ||
        o.compression_ratio_threshold > 10.0f)
        return "compression_ratio_threshold fora do intervalo (1..10)";
    if (o.vad_rms_db < -200.0f || o.vad_rms_db > 0.0f ||
        o.vad_peak_db < -200.0f || o.vad_peak_db > 0.0f)
        return "limiares de energia (vad) fora do intervalo (-200..0 dBFS)";
    if (o.min_language_prob < 0.0f || o.min_language_prob > 1.0f)
        return "min_language_prob fora do intervalo (0..1); 0 = desligado";
    if (o.rejeicao_logprob < -10.0f || o.rejeicao_logprob > 0.0f)
        return "rejeicao_logprob fora do intervalo (-10..0)";
    return std::string();
}

AudioEnergy energia_audio(const AudioBuffer& a) {
    AudioEnergy e;
    if (a.samples.empty()) return e;
    double soma = 0.0, pico = 0.0;
    for (float s : a.samples) {
        soma += (double)s * s;
        pico = std::max(pico, (double)std::fabs(s));
    }
    double rms = std::sqrt(soma / (double)a.samples.size());
    if (rms > 0.0) e.rms_db = 20.0 * std::log10(rms);
    if (pico > 0.0) e.peak_db = 20.0 * std::log10(pico);
    return e;
}

float razao_compressao(const std::string& texto) {
    // Estimativa LZ77 gulosa do tamanho comprimido: literal custa
    // 1 byte; casamento (offset,comprimento) custa 2 bytes e cobre
    // >= 3 bytes. Não é gzip, mas separa loop repetitivo de texto
    // normal na mesma escala prática do limiar 2.4 do Whisper.
    const size_t n = texto.size();
    if (n < 8) return 1.0f;
    size_t comprimido = 0, i = 0;
    while (i < n) {
        size_t melhor = 0;
        size_t ini_busca = i > 4096 ? i - 4096 : 0;
        for (size_t j = ini_busca; j < i; ++j) {
            size_t len = 0;
            while (i + len < n && len < 258 &&
                   texto[j + len] == texto[i + len])
                ++len;
            if (len > melhor) melhor = len;
            if (melhor >= 258) break;
        }
        if (melhor >= 3) {
            comprimido += 2;
            i += melhor;
        } else {
            comprimido += 1;
            ++i;
        }
    }
    return comprimido ? (float)n / (float)comprimido : 1.0f;
}

namespace {

// Normaliza p/ comparar tag: minúsculas ASCII, acento latino fora,
// espaços colapsados e pontas aparadas. Só p/ o CONTEÚDO da tag —
// o texto ao redor nunca passa por aqui.
std::string normalizar_tag(const std::string& s) {
    std::string out;
    for (size_t i = 0; i < s.size();) {
        unsigned char c = (unsigned char)s[i];
        if (c < 0x80) {
            char ch = (char)std::tolower(c);
            if (ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r') {
                if (!out.empty() && out.back() != ' ') out += ' ';
            } else if (ch != '.' && ch != '!' && ch != '?' && ch != ',') {
                out += ch;
            }
            ++i;
            continue;
        }
        // Sequência UTF-8 de 2 bytes (latino-1 suplementar: á, ç, ñ...)
        if (c == 0xC3 && i + 1 < s.size()) {
            unsigned char d = (unsigned char)s[i + 1];
            char base = 0;
            if ((d >= 0x80 && d <= 0x85) || (d >= 0xA0 && d <= 0xA5)) base = 'a';
            else if (d == 0x87 || d == 0xA7) base = 'c';
            else if ((d >= 0x88 && d <= 0x8B) || (d >= 0xA8 && d <= 0xAB)) base = 'e';
            else if ((d >= 0x8C && d <= 0x8F) || (d >= 0xAC && d <= 0xAF)) base = 'i';
            else if (d == 0x91 || d == 0xB1) base = 'n';
            else if ((d >= 0x92 && d <= 0x96) || (d >= 0xB2 && d <= 0xB6)) base = 'o';
            else if ((d >= 0x99 && d <= 0x9C) || (d >= 0xB9 && d <= 0xBC)) base = 'u';
            if (base) out += base;
            i += 2;
            continue;
        }
        // Outro multibyte (♪, 【...): pula a sequência inteira.
        size_t n = (c >= 0xF0) ? 4 : (c >= 0xE0) ? 3 : 2;
        i += std::min(n, s.size() - i);
    }
    while (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}

bool eh_tag_nao_fala(const std::string& conteudo) {
    // Marcadores que o Whisper emite p/ não-fala (pt/en/es). Lista
    // fechada de propósito: conteúdo fora dela é fala e fica.
    static const char* kTags[] = {
        "musica", "musica de fundo", "musica tocando", "music",
        "background music", "musica de fondo", "som", "sons",
        "ruido", "ruido de fundo", "noise", "background noise",
        "silencio", "silence", "pausa", "aplausos", "aplauso",
        "applause", "risos", "risadas", "riso", "laughter",
        "laughing", "tosse", "cough", "coughing", "suspiro",
        "sigh", "inaudivel", "inaudible", "ininteligivel",
        "unintelligible", "gritos", "grito", "screaming",
        "choro", "crying", "latidos", "latido", "campainha",
        "telefone tocando", "buzina", "vento", "chuva",
        "barulho", "barulho de fundo", "som de fundo",
        "audio inaudivel", "trecho inaudivel", "sem fala",
        "no speech", "blank audio", "audio em branco",
    };
    std::string n = normalizar_tag(conteudo);
    if (n.empty()) return true;  // "[]", "[♪]": tag vazia não é fala
    for (const char* t : kTags)
        if (n == t) return true;
    return false;
}

}  // namespace

std::string filtrar_nao_fala(const std::string& texto) {
    std::string out;
    for (size_t i = 0; i < texto.size();) {
        char c = texto[i];
        // Nota musical solta (♪ U+266A, ♫ U+266B): nunca é fala.
        if ((unsigned char)c == 0xE2 && i + 2 < texto.size() &&
            (unsigned char)texto[i + 1] == 0x99 &&
            ((unsigned char)texto[i + 2] == 0xAA ||
             (unsigned char)texto[i + 2] == 0xAB)) {
            i += 3;
            continue;
        }
        if (c == '[' || c == '(') {
            char fecha = (c == '[') ? ']' : ')';
            size_t fim = texto.find(fecha, i + 1);
            // Tag curta e sem abertura aninhada: candidata a não-fala.
            if (fim != std::string::npos && fim - i <= 42 &&
                texto.find(c, i + 1) > fim) {
                if (eh_tag_nao_fala(texto.substr(i + 1, fim - i - 1))) {
                    i = fim + 1;  // descarta a tag, mantém o resto
                    continue;
                }
            }
        }
        out += c;
        ++i;
    }
    // Colapsa espaços que a remoção deixou e apara as pontas.
    std::string limpo;
    bool espaco_pendente = false;
    for (char c : out) {
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            espaco_pendente = !limpo.empty();
            continue;
        }
        if (espaco_pendente) { limpo += ' '; espaco_pendente = false; }
        limpo += c;
    }
    return limpo;
}

// ====================== registro de arquiteturas ===========================
//
// Ordem importa: prefixo mais longo primeiro ("whisper" antes de
// nada, "qwen2audio" antes de "qwen2" na lista de não-STT, etc.).
// backend != nullptr SÓ quando o backend existe de verdade neste
// build. Hoje: nenhum backend de STT real — só o sintético, que não
// entra nesta tabela porque não corresponde a arquivo de modelo
// nenhum (é pedido explicitamente, nunca detectado).

namespace {
const SttFamilyDef kDefs[] = {
    // ---- STT reconhecidas, sem backend (ainda) ----
    {"whisper", "whisper", "whisper",
     "Whisper (encoder de audio + decoder de texto com cross-attention): "
     "backend implementado para o formato ggml legado .bin oficial do "
     "whisper.cpp (ex.: ggml-base-q5_1.bin multilíngue). GGUF arch "
     "'whisper' de terceiros e recusado na carga (layout nao padrao)."},
    {"parakeet", "parakeet", nullptr,
     "Parakeet (NVIDIA, encoder Conformer + decoder TDT/RNN-T): arquitetura "
     "propria, sem backend neste build."},
    {"wav2vec2", "wav2vec2", nullptr,
     "wav2vec 2.0 (encoder CTC, sem decoder autoregressivo): precisa de "
     "backend CTC proprio, sem backend neste build."},
    {"moonshine", "moonshine", nullptr,
     "Moonshine (encoder-decoder leve, foco em ingles): sem backend neste "
     "build — e os modelos publicos sao ingles, nao servem para pt-BR."},
    {"sensevoice", "sensevoice", nullptr,
     "SenseVoice (encoder nao-autoregressivo multilíngue): arquitetura "
     "propria, sem backend neste build."},
    {"qwen2audio", "qwen2audio", nullptr,
     "Qwen2-Audio (encoder de audio + LLM): precisa de encoder e injecao "
     "de embeddings de audio no LLM, sem backend neste build."},
    {"qwen3asr", "qwen3asr", nullptr,
     "Qwen3-ASR (encoder de audio + LLM): arquitetura propria, sem backend "
     "neste build."},
    {"vosk", "vosk", nullptr,
     "Vosk/Kaldi (TDNN-F + grafo WFST): o formato nao e GGUF e o decoder e "
     "outro motor; sem backend neste build."},
    {"canary", "canary", nullptr,
     "Canary (NVIDIA, encoder-decoder): arquitetura propria, sem backend "
     "neste build."},
    {"conformer", "conformer", nullptr,
     "Conformer generico: sem saber o decoder (CTC/RNN-T/attention) nao da "
     "para rodar; sem backend neste build."},
};
// Arquiteturas de LLM já conhecidas do luna (backend.h): num comando
// de transcrição, a recusa certa é "isto não transcreve".
const char* kLlmArchs[] = {"qwen2", "qwen3", "lfm2", "lfm3", "gpt2",
                           "llama", "llama2", "llama3", "gemma", "phi3", "clip"};
}  // namespace

const SttFamilyDef* stt_family_defs(size_t& n_out) {
    n_out = sizeof(kDefs) / sizeof(kDefs[0]);
    return kDefs;
}

const SttFamilyDef* find_stt_family(const std::string& arch) {
    std::string a = lower(arch);
    if (a.empty()) return nullptr;
    size_t n = 0;
    const SttFamilyDef* defs = stt_family_defs(n);
    for (size_t i = 0; i < n; ++i)
        if (a == defs[i].match) return &defs[i];
    // Sub-versão com separador + dígitos ("whisper.2", "parakeet-1"):
    // mesma família. Sufixo com letras NÃO casa ("whisperx" é outra
    // coisa — alinhamento, não um modelo), igual à regra do backend.h.
    for (size_t i = 0; i < n; ++i) {
        std::string m = defs[i].match;
        if (a.size() <= m.size() || a.compare(0, m.size(), m) != 0) continue;
        char first = a[m.size()];
        if (first != '.' && first != '_' && first != '-') continue;
        bool ok = false;
        for (size_t j = m.size() + 1; j < a.size(); ++j) {
            char c = a[j];
            if (c >= '0' && c <= '9') ok = true;
            else if (c == '.' || c == '_' || c == '-') continue;
            else { ok = false; break; }
        }
        if (ok) return &defs[i];
    }
    return nullptr;
}

SttSupport stt_support(const std::string& arch) {
    if (const SttFamilyDef* d = find_stt_family(arch))
        return d->backend ? SttSupport::Supported : SttSupport::RecognizedNoBackend;
    std::string a = lower(arch);
    for (const char* llm : kLlmArchs) {
        std::string m = llm;
        if (a == m) return SttSupport::NotStt;
        if (a.size() > m.size() && a.compare(0, m.size(), m) == 0 &&
            (a[m.size()] == '.' || a[m.size()] == '_' || a[m.size()] == '-'))
            return SttSupport::NotStt;
    }
    return SttSupport::Unknown;
}

std::string stt_support_message(const std::string& arch) {
    switch (stt_support(arch)) {
        case SttSupport::Supported:
            return std::string();
        case SttSupport::RecognizedNoBackend: {
            const SttFamilyDef* d = find_stt_family(arch);
            return "familia '" + std::string(d->family) + "' reconhecida (arch '" +
                   arch + "'), mas sem backend de transcricao implementado neste "
                   "build: " + d->note;
        }
        case SttSupport::NotStt:
            return "arquitetura '" + arch + "' e de modelo de linguagem/visao, "
                   "nao de transcricao: ela nao ouve audio. Para transcrever, "
                   "passe um modelo de STT (ex.: Whisper) com -m; o texto "
                   "transcrito pode depois ir para o LLM como prompt.";
        case SttSupport::Unknown: {
            std::string s = "arquitetura '" + arch + "' desconhecida para "
                            "transcricao neste build. Familias de STT reconhecidas: ";
            auto fams = stt_recognized_families();
            for (size_t i = 0; i < fams.size(); ++i) {
                if (i) s += ", ";
                s += fams[i];
            }
            s += " (nenhuma com backend ainda — ver DESENHO.md da frente de transcricao).";
            return s;
        }
    }
    return std::string();
}

std::vector<std::string> stt_supported_families() {
    std::vector<std::string> out;
    size_t n = 0;
    const SttFamilyDef* defs = stt_family_defs(n);
    for (size_t i = 0; i < n; ++i) {
        if (!defs[i].backend) continue;
        if (std::find(out.begin(), out.end(), defs[i].family) == out.end())
            out.push_back(defs[i].family);
    }
    return out;
}
std::vector<std::string> stt_recognized_families() {
    std::vector<std::string> out;
    size_t n = 0;
    const SttFamilyDef* defs = stt_family_defs(n);
    for (size_t i = 0; i < n; ++i)
        if (std::find(out.begin(), out.end(), defs[i].family) == out.end())
            out.push_back(defs[i].family);
    return out;
}

// ============================ sonda GGUF ===================================
//
// Parser mínimo e defensivo do cabeçalho GGUF v2/v3: magic, versão,
// contagens, pares chave-valor e infos de tensores (nome/dims/tipo/
// offset). Não mapeia pesos. Todo comprimento vindo do arquivo é
// conferido contra o tamanho do arquivo antes de alocar/ler — um
// GGUF hostil ou truncado vira recusa com motivo, não crash.

namespace {

bool ler_str_gguf(Reader& r, std::string& out) {
    uint64_t len = 0;
    if (!r.num(len)) return false;
    if (len > (1u << 24) || r.pos() + len > r.size) return false;
    out.resize((size_t)len);
    return len == 0 || r.bytes(out.data(), (size_t)len);
}

// Tipos de valor GGUF: 0 u8,1 i8,2 u16,3 i16,4 u32,5 i32,6 f32,
// 7 bool,8 string,9 array,10 u64,11 i64,12 f64.
bool ler_valor_gguf(Reader& r, uint32_t type, int depth,
                    std::string* as_str, int64_t* as_int) {
    if (depth > 4) return false;
    switch (type) {
        case 0: { uint8_t v; if (!r.num(v)) return false; if (as_int) *as_int = v; return true; }
        case 1: { int8_t v; if (!r.num(v)) return false; if (as_int) *as_int = v; return true; }
        case 2: { uint16_t v; if (!r.num(v)) return false; if (as_int) *as_int = v; return true; }
        case 3: { int16_t v; if (!r.num(v)) return false; if (as_int) *as_int = v; return true; }
        case 4: { uint32_t v; if (!r.num(v)) return false; if (as_int) *as_int = v; return true; }
        case 5: { int32_t v; if (!r.num(v)) return false; if (as_int) *as_int = v; return true; }
        case 6: { float v; if (!r.num(v)) return false; return true; }
        case 7: { uint8_t v; if (!r.num(v)) return false; if (as_int) *as_int = v ? 1 : 0; return true; }
        case 8: { std::string s; if (!ler_str_gguf(r, s)) return false;
                  if (as_str) *as_str = s;
                  return true; }
        case 9: {
            uint32_t elem = 0; uint64_t count = 0;
            if (!r.num(elem) || !r.num(count)) return false;
            if (count > (1u << 22)) return false;
            // Para arrays de strings (ex.: general.languages), guarda
            // a junção "pt,en,..." — é o que a sonda precisa saber.
            std::string joined;
            for (uint64_t i = 0; i < count; ++i) {
                std::string one;
                if (!ler_valor_gguf(r, elem, depth + 1,
                                    elem == 8 ? &one : nullptr, nullptr))
                    return false;
                if (elem == 8 && joined.size() < 4096) {
                    if (!joined.empty()) joined += ",";
                    joined += one;
                }
            }
            if (as_str && elem == 8) *as_str = joined;
            return true;
        }
        case 10: { uint64_t v; if (!r.num(v)) return false;
                   if (as_int) *as_int = v > (uint64_t)INT64_MAX ? INT64_MAX : (int64_t)v;
                   return true; }
        case 11: { int64_t v; if (!r.num(v)) return false; if (as_int) *as_int = v; return true; }
        case 12: { double v; if (!r.num(v)) return false; return true; }
        default: return false;
    }
}

std::string prefixo_tensor(const std::string& nome) {
    size_t dot = nome.find('.');
    return dot == std::string::npos ? nome : nome.substr(0, dot);
}

}  // namespace

bool sondar_modelo(const std::string& path, ModelProbe& out, std::string& err) {
    out = ModelProbe{};
    out.path = path;
    Reader r(path);
    if (!r.ok) { err = "nao consegui abrir o modelo '" + path + "'"; return false; }
    out.file_bytes = r.size;
    uint32_t magic = 0;
    if (r.size < 4 || !r.num(magic)) {
        err = "'" + path + "' e pequeno demais para ser um modelo";
        return false;
    }
    // ggml legado do whisper.cpp: magic 0x67676d6c ("ggml") ou
    // 0x67676d66 ("ggmf", com scores). Não é GGUF.
    if (magic == 0x67676d6cu || magic == 0x67676d66u) {
        // Formato oficial do whisper.cpp — o backend Whisper lê este
        // formato direto. Sonda lê os hparams pra diagnóstico.
        out.is_legacy_ggml = true;
        out.arch = "whisper";
        int32_t hp[11];
        for (int i = 0; i < 11; ++i) {
            if (!r.num(hp[i])) {
                out.problems.push_back("cabecalho ggml legado truncado");
                return true;
            }
        }
        out.meta_int["whisper.vocab_size"] = hp[0];
        out.meta_int["whisper.audio.context_length"] = hp[1];
        out.meta_int["whisper.encoder.embedding_length"] = hp[2];
        out.meta_int["whisper.encoder.attention.head_count"] = hp[3];
        out.meta_int["whisper.encoder.block_count"] = hp[4];
        out.meta_int["whisper.text.context_length"] = hp[5];
        out.meta_int["whisper.decoder.embedding_length"] = hp[6];
        out.meta_int["whisper.decoder.attention.head_count"] = hp[7];
        out.meta_int["whisper.decoder.block_count"] = hp[8];
        out.meta_int["whisper.audio.mel_bins"] = hp[9];
        out.meta_int["whisper.english_only"] = hp[0] < 51865 ? 1 : 0;
        return true;
    }
    if (magic != 0x46554747u) {  // "GGUF"
        err = "'" + path + "' nao e um arquivo GGUF (magic errado). "
              "Modelos de transcricao desta peca sao GGUF com "
              "general.architecture de STT (ex.: 'whisper').";
        return false;
    }
    uint32_t version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!r.num(version) || !r.num(n_tensors) || !r.num(n_kv)) {
        err = "'" + path + "': cabecalho GGUF truncado";
        return false;
    }
    if (version < 2 || version > 3) {
        err = "'" + path + "': versao GGUF " + std::to_string(version) +
              " nao suportada (esperado 2 ou 3)";
        return false;
    }
    if (n_tensors > (1u << 20) || n_kv > (1u << 20)) {
        err = "'" + path + "': contagens GGUF absurdas (arquivo corrompido?)";
        return false;
    }
    out.is_gguf = true;
    out.gguf_version = version;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t type = 0;
        if (!ler_str_gguf(r, key) || !r.num(type)) {
            err = "'" + path + "': metadados GGUF truncados/corrompidos";
            return false;
        }
        std::string as_str;
        int64_t as_int = 0;
        bool is_str = (type == 8 || type == 9);
        if (!ler_valor_gguf(r, type, 0, is_str ? &as_str : nullptr,
                            is_str ? nullptr : &as_int)) {
            err = "'" + path + "': valor GGUF invalido na chave '" + key + "'";
            return false;
        }
        if (type == 8 || (type == 9 && !as_str.empty()))
            out.meta_str[key] = as_str;
        else if (type != 9 && type != 6 && type != 12)
            out.meta_int[key] = as_int;
    }
    for (uint64_t i = 0; i < n_tensors; ++i) {
        std::string nome;
        uint32_t n_dims = 0, type = 0;
        uint64_t offset = 0;
        if (!ler_str_gguf(r, nome) || !r.num(n_dims) || n_dims > 4) {
            err = "'" + path + "': infos de tensores GGUF truncadas/corrompidas";
            return false;
        }
        for (uint32_t d = 0; d < n_dims; ++d) {
            uint64_t dim = 0;
            if (!r.num(dim)) {
                err = "'" + path + "': dims de tensor truncadas";
                return false;
            }
        }
        if (!r.num(type) || !r.num(offset)) {
            err = "'" + path + "': info de tensor truncada";
            return false;
        }
        out.tensor_names.push_back(nome);
        out.tensor_prefix_counts[prefixo_tensor(nome)]++;
    }
    auto it = out.meta_str.find("general.architecture");
    out.arch = it == out.meta_str.end() ? "" : lower(it->second);
    it = out.meta_str.find("general.name");
    out.name = it == out.meta_str.end() ? "" : it->second;
    if (out.arch.empty())
        out.problems.push_back(
            "GGUF sem general.architecture: nao da para saber que modelo e "
            "este, entao nao da para escolher backend com honestidade.");
    if (out.tensor_names.empty())
        out.problems.push_back("GGUF sem tensores: nao ha pesos para rodar.");
    return true;
}

WhisperLikeConfig config_whisper_like(const ModelProbe& p) {
    WhisperLikeConfig c;
    c.encoder_layers = (int)p.meta_int_alias(
        {"whisper.encoder.block_count", "whisper.audio.block_count",
         "stt.encoder.block_count", "audio.block_count"}, 0);
    c.encoder_dim = (int)p.meta_int_alias(
        {"whisper.encoder.embedding_length", "whisper.audio.embedding_length",
         "stt.encoder.embedding_length", "audio.embedding_length"}, 0);
    c.encoder_heads = (int)p.meta_int_alias(
        {"whisper.encoder.attention.head_count", "whisper.audio.attention.head_count",
         "stt.encoder.attention.head_count"}, 0);
    c.decoder_layers = (int)p.meta_int_alias(
        {"whisper.decoder.block_count", "whisper.text.block_count",
         "stt.decoder.block_count", "text.block_count"}, 0);
    c.decoder_dim = (int)p.meta_int_alias(
        {"whisper.decoder.embedding_length", "whisper.text.embedding_length",
         "stt.decoder.embedding_length", "text.embedding_length"}, 0);
    c.decoder_heads = (int)p.meta_int_alias(
        {"whisper.decoder.attention.head_count", "whisper.text.attention.head_count",
         "stt.decoder.attention.head_count"}, 0);
    c.mel_bins = (int)p.meta_int_alias(
        {"whisper.audio.mel_bins", "whisper.mel_bins", "stt.frontend.num_mels",
         "stt.mel_bins", "audio.mel_bins"}, 0);
    c.audio_ctx = (int)p.meta_int_alias(
        {"whisper.audio.context_length", "whisper.encoder.context_length",
         "stt.audio.context_length"}, 0);
    c.text_ctx = (int)p.meta_int_alias(
        {"whisper.text.context_length", "whisper.decoder.context_length",
         "stt.text.context_length"}, 0);
    c.vocab_size = (int)p.meta_int_alias(
        {"whisper.text.vocab_size", "whisper.vocab_size", "stt.vocab_size"}, 0);
    c.sample_rate = (int)p.meta_int_alias(
        {"whisper.audio.sample_rate", "stt.frontend.sample_rate",
         "stt.sample_rate"}, 16000);
    // Inglês-só: declarado, ou nome/arquivo com ".en" (convenção do
    // Whisper: tiny.en, base.en...). Importa: .en NÃO transcreve pt.
    auto lang = p.meta_str.find("general.languages");
    std::string nome = lower(p.name + " " + p.path);
    c.english_only =
        p.meta_int_or("whisper.english_only", 0) != 0 ||
        (lang != p.meta_str.end() && lang->second == "en") ||
        contains(nome, ".en.") || contains(nome, ".en-") ||
        contains(nome, "-en.") || contains(nome, "_en.");
    return c;
}

// ============================ pipeline =====================================

bool ITranscriptionBackend::transcribe(
    const AudioBuffer& audio, const TranscribeOptions& opts,
    TranscribeResult& out, std::string& err,
    const std::function<void(int32_t)>& on_token) {
    if (std::string bad = validar_opcoes(opts); !bad.empty()) { err = bad; return false; }
    if (!opts.language.empty() && !supports_language(opts.language)) {
        err = std::string("backend '") + name() + "' nao suporta o idioma '" +
              opts.language + "'";
        return false;
    }
    if (opts.timestamps && !supports_timestamps()) {
        err = std::string("backend '") + name() + "' nao produz timestamps";
        return false;
    }
    if (audio.samples.empty() || audio.sample_rate <= 0) {
        err = "audio vazio";
        return false;
    }
    AudioBuffer a = audio;
    if (!reamostrar(a, sample_rate(), err)) return false;
    MelSpectrogram mel;
    if (!log_mel(a, mel_params(), mel, err)) return false;
    EncodedAudio enc;
    if (!encode(mel, enc, err)) return false;
    if (!decode(enc, opts, out, err, on_token)) return false;
    out.synthetic = synthetic();
    if (out.language.empty()) out.language = opts.language;
    return true;
}

// ===================== backend sintético (teste) ===========================
//
// Prova a interface de ponta a ponta SEM modelo e SEM fingir que
// transcreve: o "encoder" resume a energia por janela de frames e o
// "decoder" emite um token sintético por janela com energia acima
// do limiar, com texto explicitamente marcado. Serve para testar
// CLI, segmentos, timestamps, JSON e o encanamento encode->decode.
// Nunca é criado a partir de um arquivo de modelo.

namespace {

class SyntheticBackend : public ITranscriptionBackend {
public:
    const char* name() const override { return "sintetico"; }
    const char* arch() const override { return "luna-sintetico"; }
    bool synthetic() const override { return true; }
    bool load(const ModelProbe&, std::string& err) override {
        err = "o backend sintetico nao carrega modelo nenhum (ele e so "
              "para testar a interface)";
        return false;
    }
    bool encode(const MelSpectrogram& mel, EncodedAudio& out,
                std::string& err) override {
        if (mel.n_frames <= 0 || mel.n_mels <= 0) {
            err = "mel vazio no encoder sintetico";
            return false;
        }
        // 1 frame "do encoder" a cada 50 frames de mel (0,5 s),
        // dim=2: [energia media normalizada, pico].
        const int janela = 50;
        out.n_frames = (mel.n_frames + janela - 1) / janela;
        out.dim = 2;
        out.segundos_por_frame =
            (double)janela * mel.hop / mel.sample_rate;
        out.data.assign((size_t)out.n_frames * 2, 0.0f);
        for (int f = 0; f < out.n_frames; ++f) {
            double acc = 0.0; float pico = -1e30f; int conta = 0;
            for (int i = f * janela; i < std::min(mel.n_frames, (f + 1) * janela); ++i)
                for (int m = 0; m < mel.n_mels; ++m) {
                    float v = mel.data[(size_t)i * mel.n_mels + m];
                    acc += v; pico = std::max(pico, v); ++conta;
                }
            out.data[(size_t)f * 2 + 0] = conta ? (float)(acc / conta) : 0.0f;
            out.data[(size_t)f * 2 + 1] = pico;
        }
        return true;
    }
    bool decode(const EncodedAudio& enc, const TranscribeOptions& opts,
                TranscribeResult& out, std::string& err,
                const std::function<void(int32_t)>& on_token) override {
        if (enc.n_frames <= 0 || enc.dim < 2) {
            err = "saida do encoder vazia no decoder sintetico";
            return false;
        }
        out = TranscribeResult{};
        out.language = opts.language.empty() ? "pt" : opts.language;
        out.synthetic = true;
        // Limiar sobre o pico do mel normalizado. Atenção: a
        // normalização do Whisper é relativa (piso = max - 8), então
        // silêncio ao lado de som forte fica em ~max-2, não num valor
        // absoluto fixo. Limiar = 0,75 abaixo do maior pico (30 dB),
        // com piso absoluto para silêncio puro não emitir nada.
        float maior_pico = -1e30f;
        for (int f = 0; f < enc.n_frames; ++f)
            maior_pico = std::max(maior_pico, enc.data[(size_t)f * enc.dim + 1]);
        const float limiar = std::max(-0.5f, maior_pico - 0.75f);
        int emitidos = 0;
        for (int f = 0; f < enc.n_frames && emitidos < opts.max_tokens; ++f) {
            float pico = enc.data[(size_t)f * enc.dim + 1];
            if (pico <= limiar) continue;
            int32_t token = 1000 + f;  // id sintético, fora de vocabulário real
            Segment seg;
            seg.t0_s = f * enc.segundos_por_frame;
            seg.t1_s = seg.t0_s + enc.segundos_por_frame;
            seg.text = "[sintetico: som em " +
                       std::to_string((int)std::llround(seg.t0_s * 10) / 10) + "." +
                       std::to_string((int)std::llround(seg.t0_s * 10) % 10) + "s]";
            seg.tokens = {token};
            out.segments.push_back(seg);
            out.tokens.push_back(token);
            if (!out.text.empty()) out.text += " ";
            out.text += seg.text;
            if (on_token) on_token(token);
            ++emitidos;
        }
        if (out.text.empty())
            out.text = "[sintetico: nenhum som acima do limiar]";
        return true;
    }
};

}  // namespace

std::unique_ptr<ITranscriptionBackend> create_synthetic_backend() {
    return std::make_unique<SyntheticBackend>();
}

std::unique_ptr<ITranscriptionBackend> create_stt_backend(const std::string& arch) {
    const SttFamilyDef* d = find_stt_family(arch);
    if (d && d->backend && std::string(d->family) == "whisper")
        return create_whisper_backend();
    return nullptr;
}

}  // namespace stt
}  // namespace luna
