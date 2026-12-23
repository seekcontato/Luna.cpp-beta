#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace luna {

// -----------------------------------------------------------------------------
// Entrada de áudio (frente A): WAV PCM16 + log-mel, sem dependência externa.
//
// O que ISTO é: a frente de sinal que um modelo de áudio futuro vai consumir
// (decodifica o WAV, mistura pra mono, reamostra e extrai features log-mel).
// O que isto NÃO é: não há modelo de áudio/transcrição aqui — nenhum peso,
// nenhum encoder. `luna audio mel` só mede e despeja as features.
//
// WAV aceito (recusa o resto com mensagem clara, sem ler fora do buffer):
//   - RIFF/WAVE little-endian (RIFX big-endian é recusado);
//   - PCM inteiro de 16 bits (formato 1, ou WAVE_FORMAT_EXTENSIBLE 0xFFFE
//     com SubFormat PCM — é o que gravadores do Windows/Android escrevem);
//   - 1 canal (mono) ou 2 (estéreo, misturado pela média dos canais);
//   - taxa de amostragem de 8000 a 192000 Hz;
//   - chunks extras (LIST, fact, bext...) em qualquer posição, com o
//     padding de byte ímpar do padrão RIFF; `data` pode vir antes do `fmt `.
// Recusado: float/24/32 bits, ADPCM e outros codecs, >2 canais, arquivo
// truncado, `data` que não fecha em quadros inteiros, zero amostras.
// Limites de segurança: arquivo <= 256 MiB e <= 64M quadros (a 16 kHz mono
// isso é ~66 min; o vetor mono em float ocupa no máximo 256 MiB).
//
// Amostras normalizadas para [-1, 1): valor = int16 / 32768, logo -32768
// vira exatamente -1.0 e 32767 vira 0.99997.
// -----------------------------------------------------------------------------
struct AudioWav {
    int sample_rate = 0;          // Hz, como está no arquivo
    int channels = 0;             // 1 ou 2, como está no arquivo
    std::vector<float> mono;      // 1 amostra por quadro, já misturado
    double duracao_s() const {
        return sample_rate > 0 ? (double)mono.size() / (double)sample_rate : 0.0;
    }
};

bool decode_wav_pcm16(const std::vector<uint8_t>& bytes, AudioWav& out,
                      std::string& err);
bool load_wav_pcm16(const std::string& caminho, AudioWav& out, std::string& err);

// Reamostragem linear simples (interpolação entre vizinhos, ponta presa no
// último valor). Comprimento de saída: round(n * alvo / origem), mínimo 1
// se a entrada não é vazia; taxas iguais devolvem cópia exata.
// Limite honesto: NÃO há filtro anti-alias — reduzir 48 kHz -> 16 kHz assim
// dobra energia acima de 8 kHz pra dentro da banda. Serve pra frente de
// sinal e testes; antes de ligar um modelo de verdade, trocar por um
// reamostrador com filtro (ex.: sinc janelado) e medir de novo.
bool resample_linear(const std::vector<float>& entrada, int taxa_origem,
                     int taxa_alvo, std::vector<float>& saida, std::string& err);

struct AudioStats {
    float pico = 0.0f;   // max |x|
    double rms = 0.0;    // sqrt(média de x^2)
    double dc = 0.0;     // média de x (deslocamento DC)
};
AudioStats audio_stats(const std::vector<float>& amostras);

// -----------------------------------------------------------------------------
// Log-mel no molde Whisper/librosa (parâmetros padrão iguais aos do Whisper):
//   janela Hann periódica de n_fft amostras (400 = 25 ms a 16 kHz),
//   salto hop (160 = 10 ms), padding central por reflexão de n_fft/2
//   (como o center=True do librosa), espectro de POTÊNCIA |X|^2 sem escala,
//   banco de filtros mel triangulares na escala Slaney com normalização de
//   área (norm='slaney' do librosa, o mesmo dos mel_filters do Whisper),
//   saída log10(max(energia_mel, piso)) — SEM o clamp de faixa dinâmica nem
//   a renormalização (x+4)/4 que o Whisper aplica depois; isso é decisão do
//   modelo que consumir, não da frente de sinal.
// Quadros: ceil(n / hop) — 1 s a 16 kHz com hop 160 dá 100 quadros,
// 30 s dão 3000, igual ao Whisper. Saída row-major [quadro][mel].
// A DFT é direta O(n_fft^2/2) com tabela de cosseno/seno pré-computada
// (n_fft=400 não é potência de 2); medido no relatório da frente.
// -----------------------------------------------------------------------------
struct MelConfig {
    int sample_rate = 16000;
    int n_fft = 400;
    int hop = 160;
    int n_mels = 80;
    float fmin = 0.0f;
    float fmax = 0.0f;        // 0 = sample_rate/2
    float piso = 1e-10f;      // piso antes do log10
};

struct LogMel {
    int n_frames = 0;
    int n_mels = 0;
    std::vector<float> data;  // row-major: data[quadro * n_mels + mel]
    float at(int quadro, int mel) const {
        return data[(size_t)quadro * (size_t)n_mels + (size_t)mel];
    }
};

bool compute_log_mel(const std::vector<float>& amostras, const MelConfig& cfg,
                     LogMel& out, std::string& err);

// Frequências centrais (Hz) de cada filtro mel da configuração — pra
// rotular a saída e pros testes conferirem onde um tom cai.
bool mel_center_freqs(const MelConfig& cfg, std::vector<float>& centros_hz,
                      std::string& err);

}  // namespace luna
