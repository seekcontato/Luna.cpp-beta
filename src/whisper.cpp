// Backend Whisper (ggml legado .bin) — ver include/luna/whisper.h.
//
// Matemática (Whisper original, OpenAI):
//   mel [3000 x 80] -> conv1d k3 p1 -> GELU -> conv1d k3 s2 p1 -> GELU
//   -> + posicional -> 6 blocos pre-norm (attn 8 cabecas d64, MLP 2048
//   GELU) -> ln_post. Decoder: embedding de token + posicional, blocos
//   com self-attention causal (KV cache), cross-attention sobre o
//   encoder e MLP; logits pela embedding amarrada (tied). Greedy.
//
// Pesos quantizados (q5_1) são desquantizados linha a linha na hora do
// matmul (buffer por thread), sem expandir o modelo inteiro pra f32
// (74M params virariam ~300 MB — não cabe folgado no A32).
#include "luna/whisper.h"
#include "luna/pool.h"
#include "luna/quant.h"
#include "luna/simd.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <unordered_map>

namespace luna {
namespace stt {
namespace {

struct Tensor {
    std::vector<int> dims;   // ordem ggml: dims[0] = dimensão interna
    GgmlType type = GgmlType::F32;
    size_t offset = 0;       // no arquivo mapeado em memória
    int64_t n() const {
        int64_t v = 1;
        for (int d : dims) v *= d;
        return v;
    }
};

struct HParams {
    int n_vocab = 0, n_audio_ctx = 0, n_audio_state = 0, n_audio_head = 0,
        n_audio_layer = 0, n_text_ctx = 0, n_text_state = 0, n_text_head = 0,
        n_text_layer = 0, n_mels = 0, ftype = 0;
};

// Idiomas do Whisper na ordem dos tokens especiais (multilíngue).
// Token do idioma i = 50259 + i. pt = índice 8 -> 50267.
const char* kLangs[] = {
    "en","zh","de","es","ru","ko","fr","ja","pt","tr","pl","ca","nl","ar",
    "sv","it","id","hi","fi","vi","he","uk","el","ms","cs","ro","da","hu",
    "ta","no","th","ur","hr","bg","lt","la","mi","ml","cy","sk","te","fa",
    "lv","bn","sr","az","sl","kn","et","mk","br","eu","is","hy","ne","mn",
    "bs","kk","sq","sw","gl","mr","pa","si","km","sn","yo","so","af","oc",
    "ka","be","tg","sd","gu","am","yi","lo","uz","fo","ht","ps","tk","nn",
    "mt","sa","lb","my","bo","tl","mg","as","tt","haw","ln","ha","ba","jw","su",
};
constexpr int kNumLangs = (int)(sizeof(kLangs) / sizeof(kLangs[0]));

int lang_token(const std::string& lang) {
    for (int i = 0; i < kNumLangs; ++i)
        if (lang == kLangs[i]) return 50259 + i;
    return -1;
}


bool whisper_debug() {
    static int v = -1;
    if (v < 0) v = std::getenv("LUNA_WHISPER_DEBUG") ? 1 : 0;
    return v != 0;
}
double env_double(const char* nome, double padrao) {
    const char* v = std::getenv(nome);
    return v ? std::atof(v) : padrao;
}
double logsumexp(const std::vector<float>& logits) {
    float mx = -1e30f;
    for (float v : logits) mx = std::max(mx, v);
    double soma = 0.0;
    for (float v : logits) soma += std::exp((double)v - mx);
    return mx + std::log(soma);
}

float gelu(float x) { return 0.5f * x * (1.0f + std::erf(x * 0.7071067811865475f)); }

// Rejeição final de janela (depois do retry de temperatura): o
// retry escolhe a melhor tentativa, mas "a melhor" de um áudio sem
// fala continua sendo alucinação — sem este portão ela ia pro LLM
// como se fosse a fala do usuário ("Queen size." na ligação).
// Dois sinais combinados, nenhum sozinho apaga fala real:
//  1. avg_logprob abaixo do limiar de qualidade E p_no_speech
//     relevante (> 0,25): o modelo não acredita no que escreveu
//     nem que havia fala.
//  2. idioma forçado com prob. quase zero E avg_logprob ruim: o
//     áudio não soa como o idioma forçado (música/ruído/outra
//     língua) — medido: fala pt real a SNR -5 dB tem prob. pt
//     0,84; "[música]" tem 0,03. Limiares em TranscribeOptions,
//     ajustáveis no aparelho sem recompilar via ambiente.
bool janela_rejeitada(const TranscribeOptions& opts, float language_prob,
                      float avg_logprob, float no_speech_prob) {
    if (avg_logprob < opts.logprob_threshold && no_speech_prob > 0.25f)
        return true;
    float min_lang = (float)env_double("LUNA_WHISPER_MIN_LANG_PROB",
                                       opts.min_language_prob);
    float rej_lp = (float)env_double("LUNA_WHISPER_REJEITA_LP",
                                     opts.rejeicao_logprob);
    if (!opts.language.empty() && min_lang > 0.0f &&
        language_prob < min_lang && avg_logprob < rej_lp)
        return true;
    return false;
}

class WhisperBackend : public ITranscriptionBackend {
public:
    const char* name() const override { return "whisper"; }
    const char* arch() const override { return "whisper"; }
    bool supports_language(const std::string& lang) const override {
        if (lang.empty()) return true;  // detectar: logits do <|sot|> em decode_janela
        if (!multilingual_) return lang == "en";
        return lang_token(lang) >= 0;
    }
    bool supports_timestamps() const override { return true; }

    bool load(const ModelProbe& probe, std::string& err) override {
        if (!probe.is_legacy_ggml) {
            err = "este backend le o formato ggml legado (.bin oficial do "
                  "whisper.cpp, ex.: ggml-base-q5_1.bin). GGUF arch 'whisper' "
                  "de conversores de terceiros tem layout nao padronizado e "
                  "nao e rodado no chute.";
            return false;
        }
        std::ifstream f(probe.path, std::ios::binary);
        if (!f) { err = "nao consegui abrir o modelo '" + probe.path + "'"; return false; }
        f.seekg(0, std::ios::end);
        std::streamoff sz = f.tellg();
        if (sz <= 0) { err = "modelo vazio: '" + probe.path + "'"; return false; }
        data_.resize((size_t)sz);
        f.seekg(0, std::ios::beg);
        if (!f.read((char*)data_.data(), sz)) {
            err = "falha lendo o modelo '" + probe.path + "'";
            return false;
        }
        return parse(err);
    }

    // ---- frontend: STFT exata do Whisper (n_fft=400, hop=160, Hann
    // periódica, padding reflexivo, filtros mel DO ARQUIVO, log10 com
    // piso dinâmico max-8 e escala (x+4)/4). A transcricao.cpp usa
    // FFT 512 com zero-pad; aqui a DFT é de 400, como o torch.
    bool mel_do_audio(const AudioBuffer& a, MelSpectrogram& out, std::string& err) {
        const int n_fft = 400, hop = 160, pad = 200;
        const int n_bins = n_fft / 2 + 1;  // 201
        if (a.sample_rate != 16000) { err = "audio precisa estar em 16 kHz"; return false; }
        if (a.samples.empty()) { err = "audio vazio"; return false; }
        const long n = (long)a.samples.size();
        auto amostra = [&](long idx) -> float {
            if (n == 1) return a.samples[0];
            while (idx < 0 || idx >= n) {
                if (idx < 0) idx = -idx;
                if (idx >= n) idx = 2 * (n - 1) - idx;
            }
            return a.samples[(size_t)idx];
        };
        int n_frames = (int)((n + 2L * pad - n_fft) / hop) + 1;
        if (n_frames > 1) n_frames -= 1;  // descarta o último, como o Whisper
        if (n_frames <= 0) { err = "audio curto demais"; return false; }
        // Tabelas cos/sin da DFT de 400 e janela Hann periódica.
        // static compartilhado (workers do pool leem): inicializa 1x
        // na thread chamadora antes do parallel_for.
        static std::vector<float> cos_t, sin_t, window;
        if (cos_t.empty()) {
            cos_t.resize((size_t)n_bins * n_fft);
            sin_t.resize((size_t)n_bins * n_fft);
            window.resize(n_fft);
            const double pi = 3.14159265358979323846;
            for (int i = 0; i < n_fft; ++i)
                window[i] = (float)(0.5 - 0.5 * std::cos(2.0 * pi * i / n_fft));
            for (int b = 0; b < n_bins; ++b)
                for (int i = 0; i < n_fft; ++i) {
                    double ang = -2.0 * pi * b * i / n_fft;
                    cos_t[(size_t)b * n_fft + i] = (float)std::cos(ang);
                    sin_t[(size_t)b * n_fft + i] = (float)std::sin(ang);
                }
        }
        out.n_frames = n_frames;
        out.n_mels = hp_.n_mels;
        out.hop = hop;
        out.sample_rate = 16000;
        out.data.assign((size_t)n_frames * hp_.n_mels, 0.0f);
        global_pool().parallel_for(n_frames, [&](int fr) {
            float xw[400];
            long base = (long)fr * hop - pad;
            for (int i = 0; i < n_fft; ++i) xw[i] = amostra(base + i) * window[i];
            float power[201];
            for (int b = 0; b < n_bins; ++b) {
                const float* c = &cos_t[(size_t)b * n_fft];
                const float* s = &sin_t[(size_t)b * n_fft];
                double re = 0, im = 0;
                for (int i = 0; i < n_fft; ++i) { re += xw[i] * c[i]; im += xw[i] * s[i]; }
                power[b] = (float)(re * re + im * im);
            }
            for (int m = 0; m < hp_.n_mels; ++m) {
                const float* filt = &mel_filters_[(size_t)m * n_bins];
                double acc = 0;
                for (int b = 0; b < n_bins; ++b) acc += (double)filt[b] * power[b];
                out.data[(size_t)fr * hp_.n_mels + m] =
                    std::log10(std::max((float)acc, 1e-10f));
            }
        });
        float mx = -1e30f;
        for (float v : out.data) mx = std::max(mx, v);
        const float piso = mx - 8.0f;
        for (float& v : out.data) v = (std::max(v, piso) + 4.0f) / 4.0f;
        return true;
    }

    bool encode(const MelSpectrogram& mel, EncodedAudio& out, std::string& err) override {
        if (data_.empty()) { err = "modelo nao carregado"; return false; }
        if (mel.n_mels != hp_.n_mels) {
            err = "mel com " + std::to_string(mel.n_mels) + " bandas, modelo espera " +
                  std::to_string(hp_.n_mels);
            return false;
        }
        const int d = hp_.n_audio_state;
        // Frames do encoder: metade do mel, teto n_audio_ctx (1500).
        // Áudio curto não paga os 1500 frames do padding de 30 s.
        // Mínimo de 750 frames (15 s de contexto com silêncio): cortar
        // rente ao áudio fez o decoder entrar em loop de repetição
        // (medido); 750 resolveu e a janela cheia também.
        int enc_frames = std::min(hp_.n_audio_ctx,
                                  std::max(750, (mel.n_frames + 1) / 2));
        // LUNA_WHISPER_FULL=1: janela cheia de 30 s (1500 frames), como
        // o whisper.cpp padrão — mais lento, pra A/B de qualidade.
        if (std::getenv("LUNA_WHISPER_FULL")) enc_frames = hp_.n_audio_ctx;
        if (const char* mf = std::getenv("LUNA_WHISPER_MIN_FRAMES"))
            enc_frames = std::min(hp_.n_audio_ctx,
                                  std::max(enc_frames, std::atoi(mf)));
        if (enc_frames <= 0) { err = "mel vazio"; return false; }
        const int mel_frames = enc_frames * 2;
        // mel_t [banda][frame], padding com o valor de silêncio normalizado.
        float silencio = 1e30f;
        for (float v : mel.data) silencio = std::min(silencio, v);
        std::vector<float> x((size_t)mel_frames * hp_.n_mels, silencio);
        for (int fr = 0; fr < std::min(mel.n_frames, mel_frames); ++fr)
            std::memcpy(&x[(size_t)fr * hp_.n_mels],
                        &mel.data[(size_t)fr * hp_.n_mels],
                        sizeof(float) * hp_.n_mels);
        // conv1: [mel_frames x 80] -> [mel_frames x d], k3 p1, GELU
        std::vector<float> h;
        if (!conv1d(x, mel_frames, hp_.n_mels, "encoder.conv1", 1, h, err)) return false;
        for (float& v : h) v = gelu(v);
        // conv2: stride 2 -> [enc_frames x d], GELU
        std::vector<float> e;
        if (!conv1d(h, mel_frames, d, "encoder.conv2", 2, e, err)) return false;
        for (float& v : e) v = gelu(v);
        // + posicional do encoder [d x 1500] (ggml: dims[0]=d interno)
        const Tensor* pos = tensor("encoder.positional_embedding");
        if (!pos) { err = "falta encoder.positional_embedding"; return false; }
        std::vector<float> posf = dequant_all(*pos);
        for (int t = 0; t < enc_frames; ++t)
            for (int i = 0; i < d; ++i)
                e[(size_t)t * d + i] += posf[(size_t)t * d + i];
        // blocos do encoder
        for (int l = 0; l < hp_.n_audio_layer; ++l) {
            std::string p = "encoder.blocks." + std::to_string(l) + ".";
            if (!bloco(e, enc_frames, d, hp_.n_audio_head, p,
                       /*cross=*/nullptr, 0, /*causal=*/false, err))
                return false;
        }
        layernorm(e, enc_frames, d, "encoder.ln_post", err);
        out.n_frames = enc_frames;
        out.dim = d;
        out.segundos_por_frame = 0.02;  // hop 160/16k * stride 2
        out.data = std::move(e);
        return true;
    }

    // K/V de cross-attention por camada, computados 1x por janela e
    // reusados entre tentativas do fallback de temperatura (sao a
    // parte cara do decoder: Tc x d x d por camada, x2, x6 camadas).
    struct CrossKV {
        std::vector<std::vector<float>> k, v;
        int tc = 0;
    };
    // Diagnostico de uma janela (p/ fallback, CLI e debug).
    struct JanelaInfo {
        float no_speech_prob = 0.0f;
        float language_prob = 0.0f;
        std::string language;
        float avg_logprob = 0.0f;
        float compression_ratio = 0.0f;
        bool pulada_no_speech = false;
        bool rejeitada = false;  // rejeição final pós-retry (ver transcribe)
        int tokens_gerados = 0;
        double decode_ms = 0.0;
    };

    bool decode(const EncodedAudio& enc, const TranscribeOptions& opts,
                TranscribeResult& out, std::string& err,
                const std::function<void(int32_t)>& on_token = nullptr) override {
        CrossKV cross;
        if (!preparar_cross(enc, cross, err)) return false;
        JanelaInfo info;
        if (!decode_janela(enc, cross, opts, 0.0, 0.0, out, info, err, on_token))
            return false;
        out.language_prob = info.language_prob;
        out.no_speech_prob = info.no_speech_prob;
        out.avg_logprob = info.avg_logprob;
        if (!out.text.empty() && !info.pulada_no_speech &&
            janela_rejeitada(opts, info.language_prob, info.avg_logprob,
                             info.no_speech_prob)) {
            out.text.clear();
            out.segments.clear();
            out.tokens.clear();
        }
        return true;
    }

    // Pipeline completo com janelas de 30 s (o encoder só vê 30 s).
    bool transcribe(const AudioBuffer& audio, const TranscribeOptions& opts,
                    TranscribeResult& out, std::string& err,
                    const std::function<void(int32_t)>& on_token = nullptr) override {
        if (std::string bad = validar_opcoes(opts); !bad.empty()) { err = bad; return false; }
        if (!opts.prompt.empty()) {
            err = "prompt inicial ainda nao implementado neste backend — "
                  "nao vou ignorar a opcao em silencio";
            return false;
        }
        if (!supports_language(opts.language)) {
            err = multilingual_
                ? "idioma '" + opts.language + "' nao suportado pelo Whisper"
                : "este modelo e ingles-somente (.en): nao transcreve '" +
                      opts.language + "'; use a versao multilíngue";
            return false;
        }
        AudioBuffer a = audio;
        if (!reamostrar(a, 16000, err)) return false;
        out = TranscribeResult{};
        out.language = opts.language;  // "" ate detectar na 1a janela com fala
        TranscribeOptions opts_janela = opts;
        const size_t janela = 16000 * 30;
        for (size_t ini = 0; ini < a.samples.size(); ini += janela) {
            size_t fim = std::min(a.samples.size(), ini + janela);
            AudioBuffer trecho;
            trecho.sample_rate = 16000;
            trecho.samples.assign(a.samples.begin() + ini, a.samples.begin() + fim);
            // Portao de energia: so silencia digital (mic mudo). Fala
            // fraca NAO cai aqui (limiar -75/-65 dBFS; ver transcricao.h).
            AudioEnergy energia = energia_audio(trecho);
            if (energia.rms_db < opts.vad_rms_db &&
                energia.peak_db < opts.vad_peak_db) {
                if (whisper_debug())
                    std::fprintf(stderr,
                        "[whisper] janela %.1fs pulada por energia "
                        "(rms %.1f dBFS, pico %.1f dBFS)\n",
                        ini / 16000.0, energia.rms_db, energia.peak_db);
                if (fim == a.samples.size()) break;
                continue;
            }
            auto t_enc0 = std::chrono::steady_clock::now();
            MelSpectrogram mel;
            if (!mel_do_audio(trecho, mel, err)) return false;
            EncodedAudio enc;
            if (!encode(mel, enc, err)) return false;
            CrossKV cross;
            if (!preparar_cross(enc, cross, err)) return false;
            double encode_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_enc0).count();
            // Tentativas: greedy; se a qualidade ficar abaixo do
            // limiar (avg_logprob/compressao, os criterios do Whisper
            // original), repete amostrando com temperatura crescente.
            // Beam ou temperatura explicita = tentativa unica.
            std::vector<float> temperaturas = {opts.temperature};
            if (opts.temperature_fallback && opts.temperature == 0.0f &&
                opts.beam_size == 1)
                temperaturas = {0.0f, 0.2f, 0.4f};  // 0.6 medido: sempre pior
            TranscribeResult parcial, melhor;
            JanelaInfo info, melhor_info;
            bool tem_melhor = false;
            for (float temp : temperaturas) {
                TranscribeOptions tentativa = opts_janela;
                tentativa.temperature = temp;
                if (!decode_janela(enc, cross, tentativa,
                                   (double)ini / 16000.0, trecho.duracao_s(),
                                   parcial, info, err, on_token))
                    return false;
                if (whisper_debug())
                    std::fprintf(stderr,
                        "[whisper] janela %.1fs encode+cross %.0f ms, "
                        "decode %.0f ms, temp %.1f, tokens %d, "
                        "avg_logprob %.3f, compressao %.2f, "
                        "p_no_speech %.4f, idioma %s (%.3f)%s\n",
                        ini / 16000.0, encode_ms, info.decode_ms, temp,
                        info.tokens_gerados, info.avg_logprob,
                        info.compression_ratio, info.no_speech_prob,
                        info.language.c_str(), info.language_prob,
                        info.pulada_no_speech ? " [pulada: no_speech]" : "");
                if (info.pulada_no_speech) { melhor = parcial; melhor_info = info; tem_melhor = true; break; }
                bool qualidade_ok =
                    info.avg_logprob >= opts.logprob_threshold &&
                    info.compression_ratio <= opts.compression_ratio_threshold;
                // Escolha entre tentativas: compressao acima do teto
                // (loop) perde sempre, mesmo com avg_logprob maior —
                // medido: T0.4 em SNR-10 fez loop "[Mai] [Mai]..."
                // com lp -0.425 e ganharia do greedy lp -2.0.
                auto melhor_que = [&](const JanelaInfo& a, const JanelaInfo& b) {
                    bool a_loop = a.compression_ratio > opts.compression_ratio_threshold;
                    bool b_loop = b.compression_ratio > opts.compression_ratio_threshold;
                    if (a_loop != b_loop) return !a_loop;
                    if (a_loop) return a.compression_ratio < b.compression_ratio;
                    return a.avg_logprob > b.avg_logprob;
                };
                if (!tem_melhor || melhor_que(info, melhor_info)) {
                    melhor = parcial; melhor_info = info; tem_melhor = true;
                }
                if (qualidade_ok) break;
            }
            parcial = melhor;
            info = melhor_info;
            out.no_speech_prob = std::max(out.no_speech_prob, info.no_speech_prob);
            if (info.tokens_gerados > 0 &&
                (out.avg_logprob == 0.0f ||
                 info.avg_logprob < out.avg_logprob))
                out.avg_logprob = info.avg_logprob;
            if (!parcial.text.empty()) {
                // Portão final: nem a melhor tentativa passa se os
                // sinais dizem não-fala. Texto vazio = sem_fala p/
                // quem chama (ligação volta a ouvir, não responde
                // alucinação). Métricas ficam no resultado/debug.
                if (!info.pulada_no_speech &&
                    janela_rejeitada(opts_janela, info.language_prob,
                                     info.avg_logprob,
                                     info.no_speech_prob)) {
                    info.rejeitada = true;
                    if (whisper_debug())
                        std::fprintf(stderr,
                            "[whisper] janela %.1fs REJEITADA como "
                            "nao-fala: texto \"%s\", idioma %s (%.3f), "
                            "avg_logprob %.3f, p_no_speech %.4f\n",
                            ini / 16000.0, parcial.text.c_str(),
                            info.language.c_str(), info.language_prob,
                            info.avg_logprob, info.no_speech_prob);
                    parcial.text.clear();
                    parcial.segments.clear();
                    parcial.tokens.clear();
                }
            }
            // Idioma detectado na 1a janela COM fala vale pras demais
            // (nao troca de idioma no meio do audio).
            if (opts_janela.language.empty() && !info.pulada_no_speech) {
                opts_janela.language = info.language;
                out.language = info.language;
                out.language_prob = info.language_prob;
            } else if (out.language.empty()) {
                out.language = info.language;
                out.language_prob = info.language_prob;
            } else if (out.language_prob == 0.0f) {
                // idioma fixo pelo usuario: prob. do modelo p/ ele
                out.language_prob = info.language_prob;
            }
            if (!parcial.text.empty()) {
                if (!out.text.empty() && out.text.back() != ' ' &&
                    parcial.text.front() != ' ')
                    out.text += ' ';
                out.text += parcial.text;
            }
            out.segments.insert(out.segments.end(), parcial.segments.begin(),
                                parcial.segments.end());
            out.tokens.insert(out.tokens.end(), parcial.tokens.begin(),
                              parcial.tokens.end());
            if (fim == a.samples.size()) break;
        }
        if (out.language.empty()) out.language = multilingual_ ? "pt" : "en";
        // apara espaços das pontas
        size_t b = out.text.find_first_not_of(' ');
        size_t e = out.text.find_last_not_of(' ');
        out.text = (b == std::string::npos) ? "" : out.text.substr(b, e - b + 1);
        return true;
    }

private:
    HParams hp_;
    bool multilingual_ = true;
    std::vector<uint8_t> data_;
    std::unordered_map<std::string, Tensor> tensors_;
    std::vector<float> mel_filters_;       // [n_mels x 201]
    std::vector<std::string> vocab_;       // tokens base (bytes crus)
    // Tokens de não-fala p/ suprimir no decode (peça com '[', ']',
    // '【', '】', '♪' ou '♫'): sem isto o modelo escreve "[música]"
    // em vez de calar — é o suppress_tokens=-1 do Whisper original.
    std::vector<char> suprimir_token_;

    const Tensor* tensor(const std::string& nome) const {
        auto it = tensors_.find(nome);
        return it == tensors_.end() ? nullptr : &it->second;
    }

    bool parse(std::string& err) {
        size_t o = 0;
        auto i32 = [&](int32_t& v) -> bool {
            if (o + 4 > data_.size()) return false;
            std::memcpy(&v, data_.data() + o, 4);
            o += 4;
            return true;
        };
        int32_t magic = 0;
        if (!i32(magic) || (uint32_t)magic != 0x67676d6cu) {
            err = "magic ggml invalido (esperado .bin do whisper.cpp)";
            return false;
        }
        int32_t hp[11];
        for (int i = 0; i < 11; ++i)
            if (!i32(hp[i])) { err = "cabecalho truncado"; return false; }
        hp_ = {hp[0], hp[1], hp[2], hp[3], hp[4], hp[5],
               hp[6], hp[7], hp[8], hp[9], hp[10]};
        // Todos os campos entram em divisao/alocacao depois: zero ou
        // negativo em qualquer um e arquivo corrompido (n_audio_head=0
        // derrubava com SIGFPE no modulo abaixo).
        if (hp_.n_vocab <= 0 || hp_.n_audio_ctx <= 0 || hp_.n_audio_state <= 0 ||
            hp_.n_audio_head <= 0 || hp_.n_audio_layer <= 0 ||
            hp_.n_text_ctx <= 0 || hp_.n_text_state <= 0 ||
            hp_.n_text_head <= 0 || hp_.n_text_layer <= 0 || hp_.n_mels <= 0 ||
            hp_.n_audio_state % hp_.n_audio_head != 0 ||
            hp_.n_text_state % hp_.n_text_head != 0) {
            err = "hparams do Whisper fora do esperado (arquivo corrompido?)";
            return false;
        }
        multilingual_ = hp_.n_vocab >= 51865;
        int32_t n_mel = 0, n_fft = 0;
        if (!i32(n_mel) || !i32(n_fft) || n_mel != hp_.n_mels || n_fft != 201) {
            err = "filtros mel inesperados no arquivo";
            return false;
        }
        size_t mel_bytes = (size_t)n_mel * n_fft * 4;
        if (o + mel_bytes > data_.size()) { err = "filtros mel truncados"; return false; }
        mel_filters_.resize((size_t)n_mel * n_fft);
        std::memcpy(mel_filters_.data(), data_.data() + o, mel_bytes);
        o += mel_bytes;
        int32_t n_vocab_file = 0;
        if (!i32(n_vocab_file) || n_vocab_file <= 0 || n_vocab_file > hp_.n_vocab) {
            err = "vocabulario inesperado no arquivo";
            return false;
        }
        // Cada token ocupa ao menos 4 bytes (o len) no arquivo: contagem
        // maior que isso e impossivel e o reserve() alocava dezenas de GB
        // com um arquivo de poucos bytes.
        if ((uint64_t)n_vocab_file > (data_.size() - o) / 4 + 1) {
            err = "vocabulario maior que o arquivo (corrompido?)";
            return false;
        }
        vocab_.reserve(n_vocab_file);
        for (int i = 0; i < n_vocab_file; ++i) {
            int32_t len = 0;
            if (!i32(len) || len < 0 || o + (size_t)len > data_.size()) {
                err = "vocabulario truncado";
                return false;
            }
            vocab_.emplace_back((const char*)data_.data() + o, (size_t)len);
            o += (size_t)len;
        }
        suprimir_token_.assign(vocab_.size(), 0);
        for (size_t i = 0; i < vocab_.size(); ++i) {
            const std::string& p = vocab_[i];
            if (p.find_first_of("[]") != std::string::npos ||
                p.find("\xE2\x99\xAA") != std::string::npos ||  // ♪
                p.find("\xE2\x99\xAB") != std::string::npos ||  // ♫
                p.find("\xE3\x80\x90") != std::string::npos ||  // 【
                p.find("\xE3\x80\x91") != std::string::npos)    // 】
                suprimir_token_[i] = 1;
        }
        // tensores até o fim do arquivo
        while (o < data_.size()) {
            int32_t n_dims = 0, name_len = 0, ftype = 0;
            if (!i32(n_dims) || !i32(name_len) || !i32(ftype) ||
                n_dims < 1 || n_dims > 4 || name_len <= 0 || name_len > 256) {
                err = "cabecalho de tensor invalido (arquivo corrompido?)";
                return false;
            }
            Tensor t;
            for (int i = 0; i < n_dims; ++i) {
                int32_t dim = 0;
                if (!i32(dim) || dim <= 0) { err = "dim de tensor invalida"; return false; }
                t.dims.push_back(dim);
            }
            if (o + (size_t)name_len > data_.size()) { err = "nome de tensor truncado"; return false; }
            std::string nome((const char*)data_.data() + o, (size_t)name_len);
            o += (size_t)name_len;
            t.type = (GgmlType)(uint32_t)ftype;
            if (!get_dequant(t.type)) {
                err = "tensor '" + nome + "' com tipo " + ggml_type_name(t.type) +
                      " sem dequant neste build";
                return false;
            }
            // t.n() pode passar de INT_MAX (dims hostis): o cast p/ int
            // truncava e bytes virava 0/pequeno, aceitando tensor sem
            // dados no arquivo (leitura fora do buffer no dequant).
            if (t.n() <= 0 || t.n() > INT32_MAX) {
                err = "tensor '" + nome + "' grande demais (corrompido?)";
                return false;
            }
            size_t bytes = ggml_row_bytes(t.type, (int)t.n());
            if (o + bytes > data_.size()) {
                err = "tensor '" + nome + "' passa do fim do arquivo";
                return false;
            }
            t.offset = o;
            o += bytes;
            tensors_[nome] = std::move(t);
        }
        // peças obrigatórias
        for (const char* nome : {"encoder.conv1.weight", "encoder.conv2.weight",
                                 "encoder.positional_embedding", "encoder.ln_post.weight",
                                 "decoder.token_embedding.weight",
                                 "decoder.positional_embedding", "decoder.ln.weight"})
            if (!tensor(nome)) {
                err = std::string("falta o tensor ") + nome + " (nao e um Whisper completo?)";
                return false;
            }
        return true;
    }

    std::vector<float> dequant_all(const Tensor& t) const {
        std::vector<float> out((size_t)t.n());
        get_dequant(t.type)(data_.data() + t.offset, out.data(), t.n());
        return out;
    }

    // Y[T x out] = X[T x in] * W^T + bias. W ggml dims [in, out]:
    // a linha `out` é contígua em `in`. Desquantiza a linha 1x e reusa
    // pros T tokens. Paralelo sobre `out`.
    bool linear(const std::vector<float>& x, int T, int in,
                const std::string& nome_w, const std::string& nome_b,
                std::vector<float>& y, std::string& err) {
        const Tensor* w = tensor(nome_w);
        if (!w || w->dims.size() != 2 || w->dims[0] != in) {
            err = "peso " + nome_w + " ausente ou com shape errado";
            return false;
        }
        const int out = w->dims[1];
        std::vector<float> bias;
        if (!nome_b.empty()) {
            const Tensor* b = tensor(nome_b);
            if (!b) { err = "falta o bias " + nome_b; return false; }
            bias = dequant_all(*b);
        }
        y.assign((size_t)T * out, 0.0f);
        const uint8_t* wdata = data_.data() + w->offset;
        const size_t row_bytes = ggml_row_bytes(w->type, in);
        DequantFn dq = get_dequant(w->type);
        global_pool().parallel_for(out, [&](int o_) {
            thread_local std::vector<float> linha;
            linha.resize(in);
            dq(wdata + (size_t)o_ * row_bytes, linha.data(), in);
            const float bb = bias.empty() ? 0.0f : bias[o_];
            for (int t = 0; t < T; ++t)
                y[(size_t)t * out + o_] =
                    bb + dot_f32_simd(&x[(size_t)t * in], linha.data(), in);
        });
        return true;
    }

    // conv1d k=3 p=1 (stride 1 ou 2). Peso dims ggml [3, in, out].
    bool conv1d(const std::vector<float>& x, int T, int in,
                const std::string& prefixo, int stride,
                std::vector<float>& y, std::string& err) {
        const Tensor* w = tensor(prefixo + ".weight");
        const Tensor* b = tensor(prefixo + ".bias");
        if (!w || !b || w->dims.size() != 3 || w->dims[0] != 3 || w->dims[1] != in) {
            err = "conv " + prefixo + " ausente ou com shape errado";
            return false;
        }
        const int out = w->dims[2];
        const int T_out = (T + 2 - 3) / stride + 1;
        std::vector<float> wf = dequant_all(*w);  // [out][in][k]
        std::vector<float> bias = dequant_all(*b);
        y.assign((size_t)T_out * out, 0.0f);
        global_pool().parallel_for(T_out, [&](int t) {
            int centro = t * stride;
            for (int o_ = 0; o_ < out; ++o_) {
                double acc = bias[o_];
                const float* wo = &wf[(size_t)o_ * in * 3];
                for (int c = 0; c < in; ++c) {
                    const float* wc = wo + (size_t)c * 3;
                    for (int k = 0; k < 3; ++k) {
                        int src = centro + k - 1;
                        if (src < 0 || src >= T) continue;
                        acc += (double)x[(size_t)src * in + c] * wc[k];
                    }
                }
                y[(size_t)t * out + o_] = (float)acc;
            }
        });
        return true;
    }

    bool layernorm(std::vector<float>& x, int T, int d,
                   const std::string& prefixo, std::string& err) {
        const Tensor* w = tensor(prefixo + ".weight");
        const Tensor* b = tensor(prefixo + ".bias");
        if (!w || !b) { err = "layernorm " + prefixo + " ausente"; return false; }
        std::vector<float> wf = dequant_all(*w), bf = dequant_all(*b);
        global_pool().parallel_for(T, [&](int t) {
            float* row = &x[(size_t)t * d];
            double mean = 0;
            for (int i = 0; i < d; ++i) mean += row[i];
            mean /= d;
            double var = 0;
            for (int i = 0; i < d; ++i) { double v = row[i] - mean; var += v * v; }
            var /= d;
            double inv = 1.0 / std::sqrt(var + 1e-5);
            for (int i = 0; i < d; ++i)
                row[i] = (float)((row[i] - mean) * inv) * wf[i] + bf[i];
        });
        return true;
    }

    // Atenção multi-cabeça: Q [Tq x d], K/V [Tk x d] já projetados.
    void atencao(const std::vector<float>& q, int Tq,
                 const std::vector<float>& k, const std::vector<float>& v, int Tk,
                 int d, int heads, bool causal, std::vector<float>& out) {
        const int dh = d / heads;
        const float escala = 1.0f / std::sqrt((float)dh);
        out.assign((size_t)Tq * d, 0.0f);
        global_pool().parallel_for(heads * Tq, [&](int idx) {
            int head = idx / Tq, t = idx % Tq;
            int limite = causal ? std::min(Tk, t + 1) : Tk;
            thread_local std::vector<float> scores;
            scores.resize(Tk);
            float mx = -1e30f;
            const float* qt = &q[(size_t)t * d + head * dh];
            for (int s = 0; s < limite; ++s) {
                const float* ks = &k[(size_t)s * d + head * dh];
                scores[s] = dot_f32_simd(qt, ks, dh) * escala;
                mx = std::max(mx, scores[s]);
            }
            double soma = 0;
            for (int s = 0; s < limite; ++s) {
                scores[s] = std::exp(scores[s] - mx);
                soma += scores[s];
            }
            float* ot = &out[(size_t)t * d + head * dh];
            for (int s = 0; s < limite; ++s) {
                float wgt = (float)(scores[s] / soma);
                const float* vs = &v[(size_t)s * d + head * dh];
                for (int i = 0; i < dh; ++i) ot[i] += wgt * vs[i];
            }
        });
    }

    // Um bloco transformer pre-norm sobre x [T x d] (in-place, residual).
    // cross != nullptr: cross-attention sobre cross [Tc x d] entre o
    // self-attention e o MLP (bloco do decoder). Sem cross: encoder.
    // Para o decoder token-a-token usamos caminho próprio com KV cache
    // (decode_janela); este bloco serve o encoder (T grande).
    bool bloco(std::vector<float>& x, int T, int d, int heads,
               const std::string& p, const std::vector<float>* cross, int Tc,
               bool causal, std::string& err) {
        std::vector<float> h = x;
        if (!layernorm(h, T, d, p + "attn_ln", err)) return false;
        std::vector<float> q, k, v, att, proj;
        if (!linear(h, T, d, p + "attn.query.weight", p + "attn.query.bias", q, err) ||
            !linear(h, T, d, p + "attn.key.weight", "", k, err) ||
            !linear(h, T, d, p + "attn.value.weight", p + "attn.value.bias", v, err))
            return false;
        atencao(q, T, k, v, T, d, heads, causal, att);
        if (!linear(att, T, d, p + "attn.out.weight", p + "attn.out.bias", proj, err))
            return false;
        for (size_t i = 0; i < x.size(); ++i) x[i] += proj[i];

        if (cross) {
            h = x;
            if (!layernorm(h, T, d, p + "cross_attn_ln", err)) return false;
            std::vector<float> cq, ck, cv;
            if (!linear(h, T, d, p + "cross_attn.query.weight",
                        p + "cross_attn.query.bias", cq, err) ||
                !linear(*cross, Tc, d, p + "cross_attn.key.weight", "", ck, err) ||
                !linear(*cross, Tc, d, p + "cross_attn.value.weight",
                        p + "cross_attn.value.bias", cv, err))
                return false;
            atencao(cq, T, ck, cv, Tc, d, heads, false, att);
            if (!linear(att, T, d, p + "cross_attn.out.weight",
                        p + "cross_attn.out.bias", proj, err))
                return false;
            for (size_t i = 0; i < x.size(); ++i) x[i] += proj[i];
        }

        h = x;
        if (!layernorm(h, T, d, p + "mlp_ln", err)) return false;
        std::vector<float> m1, m2;
        if (!linear(h, T, d, p + "mlp.0.weight", p + "mlp.0.bias", m1, err))
            return false;
        for (float& val : m1) val = gelu(val);
        const int d_ff = (int)(m1.size() / (size_t)T);
        if (!linear(m1, T, d_ff, p + "mlp.2.weight", p + "mlp.2.bias", m2, err))
            return false;
        for (size_t i = 0; i < x.size(); ++i) x[i] += m2[i];
        return true;
    }

    bool preparar_cross(const EncodedAudio& enc, CrossKV& cross, std::string& err) {
        const int d = hp_.n_text_state, L = hp_.n_text_layer;
        cross.tc = enc.n_frames;
        cross.k.assign(L, {});
        cross.v.assign(L, {});
        for (int l = 0; l < L; ++l) {
            std::string p = "decoder.blocks." + std::to_string(l) + ".";
            if (!linear(enc.data, cross.tc, d, p + "cross_attn.key.weight", "",
                        cross.k[l], err) ||
                !linear(enc.data, cross.tc, d, p + "cross_attn.value.weight",
                        p + "cross_attn.value.bias", cross.v[l], err))
                return false;
        }
        return true;
    }

    // Estado do decoder token-a-token (KV cache do self-attention).
    // Copiavel: e o que o beam search duplica por hipotese.
    struct EstadoDecoder {
        std::vector<std::vector<float>> kv_k, kv_v;  // por camada [pos x d]
        int posicao = 0;
    };

    // Decoder de uma janela (<=30 s): greedy, amostragem com
    // temperatura ou beam pequeno, conforme opts. O primeiro passo
    // (so o <|sot|>) da de graca duas coisas que o Whisper original
    // le dos mesmos logits: a distribuicao de idioma (deteccao de
    // verdade no --idioma auto) e p(<|nospeech|>) (silencio nao vira
    // "[MUSICA DE FUNDO]").
    bool decode_janela(const EncodedAudio& enc, const CrossKV& cross,
                       const TranscribeOptions& opts,
                       double offset_s, double duracao_s,
                       TranscribeResult& out, JanelaInfo& info,
                       std::string& err,
                       const std::function<void(int32_t)>& on_token) {
        if (data_.empty()) { err = "modelo nao carregado"; return false; }
        auto t0 = std::chrono::steady_clock::now();
        info = JanelaInfo{};
        const int d = hp_.n_text_state, heads = hp_.n_text_head;
        const int L = hp_.n_text_layer, Tc = cross.tc;
        const int eot = 50257, sot = 50258;
        const int translate_tok = multilingual_ ? 50358 : -1;
        const int transcribe_tok = multilingual_ ? 50359 : -1;
        // <|nospeech|>: logo antes do <|notimestamps|> no multilíngue.
        const int no_speech_tok = multilingual_ ? 50362 : -1;
        const int no_timestamps = multilingual_ ? 50363 : 50362;
        const int timestamp_begin = no_timestamps + 1;
        const float limiar_no_speech = (float)env_double(
            "LUNA_WHISPER_NOSPEECH_THOLD", opts.no_speech_threshold);

        const Tensor* emb = tensor("decoder.token_embedding.weight");
        const Tensor* pos = tensor("decoder.positional_embedding");
        std::vector<float> posf = dequant_all(*pos);
        const size_t emb_row = ggml_row_bytes(emb->type, d);
        DequantFn emb_dq = get_dequant(emb->type);

        auto passo = [&](int32_t token, EstadoDecoder& est,
                         std::vector<float>& logits) -> bool {
            const int posicao = est.posicao++;
            std::vector<float> x(d);
            emb_dq(data_.data() + emb->offset + (size_t)token * emb_row,
                   x.data(), d);
            for (int i = 0; i < d; ++i) x[i] += posf[(size_t)posicao * d + i];
            for (int l = 0; l < L; ++l) {
                std::string p = "decoder.blocks." + std::to_string(l) + ".";
                std::vector<float> h = x;
                if (!layernorm(h, 1, d, p + "attn_ln", err)) return false;
                std::vector<float> q, k1, v1, att, proj;
                if (!linear(h, 1, d, p + "attn.query.weight", p + "attn.query.bias", q, err) ||
                    !linear(h, 1, d, p + "attn.key.weight", "", k1, err) ||
                    !linear(h, 1, d, p + "attn.value.weight", p + "attn.value.bias", v1, err))
                    return false;
                est.kv_k[l].insert(est.kv_k[l].end(), k1.begin(), k1.end());
                est.kv_v[l].insert(est.kv_v[l].end(), v1.begin(), v1.end());
                int Tk = (int)(est.kv_k[l].size() / (size_t)d);
                atencao(q, 1, est.kv_k[l], est.kv_v[l], Tk, d, heads, false, att);
                if (!linear(att, 1, d, p + "attn.out.weight", p + "attn.out.bias", proj, err))
                    return false;
                for (int i = 0; i < d; ++i) x[i] += proj[i];
                h = x;
                if (!layernorm(h, 1, d, p + "cross_attn_ln", err)) return false;
                if (!linear(h, 1, d, p + "cross_attn.query.weight",
                            p + "cross_attn.query.bias", q, err))
                    return false;
                atencao(q, 1, cross.k[l], cross.v[l], Tc, d, heads, false, att);
                if (!linear(att, 1, d, p + "cross_attn.out.weight",
                            p + "cross_attn.out.bias", proj, err))
                    return false;
                for (int i = 0; i < d; ++i) x[i] += proj[i];
                h = x;
                if (!layernorm(h, 1, d, p + "mlp_ln", err)) return false;
                std::vector<float> m1, m2;
                if (!linear(h, 1, d, p + "mlp.0.weight", p + "mlp.0.bias", m1, err))
                    return false;
                for (float& val : m1) val = gelu(val);
                if (!linear(m1, 1, (int)m1.size(), p + "mlp.2.weight",
                            p + "mlp.2.bias", m2, err))
                    return false;
                for (int i = 0; i < d; ++i) x[i] += m2[i];
            }
            if (!layernorm(x, 1, d, "decoder.ln", err)) return false;
            logits.assign(hp_.n_vocab, 0.0f);
            global_pool().parallel_for(hp_.n_vocab, [&](int t) {
                thread_local std::vector<float> linha;
                linha.resize(d);
                emb_dq(data_.data() + emb->offset + (size_t)t * emb_row,
                       linha.data(), d);
                logits[t] = dot_f32_simd(x.data(), linha.data(), d);
            });
            return true;
        };

        // ---- passo do <|sot|>: idioma + no_speech dos mesmos logits ----
        EstadoDecoder estado;
        estado.kv_k.assign(L, {});
        estado.kv_v.assign(L, {});
        std::vector<float> logits;
        if (!passo(sot, estado, logits)) return false;
        std::string lang = opts.language;
        if (multilingual_) {
            // softmax restrito aos tokens de idioma (como o original)
            float mx = -1e30f;
            for (int i = 0; i < kNumLangs; ++i)
                mx = std::max(mx, logits[50259 + i]);
            double soma = 0.0;
            for (int i = 0; i < kNumLangs; ++i)
                soma += std::exp((double)logits[50259 + i] - mx);
            double lse_lang = mx + std::log(soma);
            int melhor_lang = 0;
            for (int i = 1; i < kNumLangs; ++i)
                if (logits[50259 + i] > logits[50259 + melhor_lang])
                    melhor_lang = i;
            if (lang.empty()) lang = kLangs[melhor_lang];
            int lt = lang_token(lang);
            if (lt < 0) { err = "idioma nao suportado: " + lang; return false; }
            info.language_prob =
                (float)std::exp((double)logits[lt] - lse_lang);
            if (whisper_debug()) {
                int top[3] = {0, 1, 2};
                for (int i = 0; i < kNumLangs; ++i) {
                    if (logits[50259 + i] > logits[50259 + top[0]]) {
                        top[2] = top[1]; top[1] = top[0]; top[0] = i;
                    } else if (i != top[0] &&
                               logits[50259 + i] > logits[50259 + top[1]]) {
                        top[2] = top[1]; top[1] = i;
                    } else if (i != top[0] && i != top[1] &&
                               logits[50259 + i] > logits[50259 + top[2]]) {
                        top[2] = i;
                    }
                }
                std::fprintf(stderr,
                    "[whisper] idiomas: %s %.3f, %s %.3f, %s %.3f\n",
                    kLangs[top[0]],
                    std::exp((double)logits[50259 + top[0]] - lse_lang),
                    kLangs[top[1]],
                    std::exp((double)logits[50259 + top[1]] - lse_lang),
                    kLangs[top[2]],
                    std::exp((double)logits[50259 + top[2]] - lse_lang));
            }
            info.no_speech_prob = (float)std::exp(
                (double)logits[no_speech_tok] - logsumexp(logits));
        } else {
            lang = "en";
            info.language_prob = 1.0f;
        }
        info.language = lang;
        out = TranscribeResult{};
        out.language = lang;
        out.language_prob = info.language_prob;
        out.no_speech_prob = info.no_speech_prob;
        // Acima do limiar: nem gera texto. Alem de economizar o
        // decode, evita o pior caso medido: ruido com idioma auto
        // detectado errado entrou em loop de 445 tokens (72 s de
        // decode na VM) pra no fim ser descartado pelo mesmo limiar.
        if (limiar_no_speech < 1.0f &&
            info.no_speech_prob > limiar_no_speech) {
            info.pulada_no_speech = true;
            info.decode_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            return true;
        }
        // ---- resto do prompt ----
        int prompt_len = 1;
        if (multilingual_) {
            if (!passo(lang_token(lang), estado, logits)) return false;
            if (!passo(opts.translate ? translate_tok : transcribe_tok,
                       estado, logits))
                return false;
            prompt_len += 2;
        }
        if (!opts.timestamps) {
            if (!passo(no_timestamps, estado, logits)) return false;
            ++prompt_len;
        }
        int max_tokens = std::min(opts.max_tokens,
                                  hp_.n_text_ctx - prompt_len);
        // Teto fisico por duracao: fala real nao passa de ~14
        // tokens/s; sem isto um loop amostrado gerou 161 tokens pra
        // 2,2 s de audio (21 s de decode na VM). 0 = sem teto extra.
        if (duracao_s > 0.0)
            max_tokens = std::min(max_tokens, 32 + (int)(14.0 * duracao_s));
        if (max_tokens <= 0) { err = "max_tokens pequeno demais pro prompt"; return false; }

        // Prepara logits p/ escolha: suprime especiais (exceto EOT e
        // timestamps pedidos), tokens de não-fala (colchete/nota
        // musical) e bloqueia fechar 8-grama repetido. Com
        // timestamps: o 1o token é timestamp ou EOT (texto solto sem
        // âncora de tempo é onde a alucinação começa), timestamp não
        // volta no tempo nem passa da duração do áudio (+1 s).
        auto preparar = [&](std::vector<float>& lg,
                            const std::vector<int32_t>& gerados) {
            for (int t = eot + 1; t < hp_.n_vocab; ++t) {
                if (opts.timestamps && t >= timestamp_begin) continue;
                lg[t] = -1e30f;
            }
            if (opts.suprimir_nao_fala)
                for (size_t t = 0; t < suprimir_token_.size(); ++t)
                    if (suprimir_token_[t]) lg[t] = -1e30f;
            if (opts.timestamps) {
                int ultimo_ts = -1;
                for (int32_t g : gerados)
                    if (g >= timestamp_begin) ultimo_ts = g;
                int ts_max = hp_.n_vocab - 1;
                if (duracao_s > 0.0)
                    ts_max = std::min(ts_max, timestamp_begin +
                        (int)((duracao_s + 1.0) / 0.02));
                for (int t = timestamp_begin; t < hp_.n_vocab; ++t)
                    if (t < ultimo_ts || t > ts_max) lg[t] = -1e30f;
                if (gerados.empty())
                    for (int t = 0; t < eot; ++t) lg[t] = -1e30f;
            }
            if (gerados.size() >= 8) {
                const int N = 8;
                for (size_t ini = 0; ini + N <= gerados.size(); ++ini) {
                    bool igual = true;
                    for (int j = 0; j < N - 1; ++j)
                        if (gerados[ini + j] !=
                            gerados[gerados.size() - (N - 1) + j]) {
                            igual = false;
                            break;
                        }
                    if (igual) lg[gerados[ini + N - 1]] = -1e30f;
                }
            }
        };

        struct Hipotese {
            EstadoDecoder est;
            std::vector<int32_t> gerados;
            std::vector<float> logprobs;
            double soma_lp = 0.0;
            std::vector<float> logits;  // logits do proximo token
        };
        std::vector<int32_t> gerados;
        std::vector<float> logprobs;

        if (opts.beam_size <= 1) {
            // greedy (temp 0) ou amostragem (temp > 0, semente fixa
            // p/ ser reproduzivel; LUNA_WHISPER_SEED muda)
            std::mt19937 rng((uint32_t)env_double("LUNA_WHISPER_SEED", 1234));
            Hipotese h;
            h.est = std::move(estado);
            h.logits = logits;
            for (int passo_i = 0; passo_i < max_tokens; ++passo_i) {
                preparar(h.logits, h.gerados);
                double lse = logsumexp(h.logits);
                int escolhido = 0;
                if (opts.temperature > 0.0f) {
                    float mx = -1e30f;
                    for (float v : h.logits) mx = std::max(mx, v);
                    double soma = 0.0;
                    for (float v : h.logits)
                        soma += std::exp(((double)v - mx) / opts.temperature);
                    std::uniform_real_distribution<double> uni(0.0, soma);
                    double alvo = uni(rng), acc = 0.0;
                    escolhido = hp_.n_vocab - 1;
                    for (int t = 0; t < hp_.n_vocab; ++t) {
                        acc += std::exp(((double)h.logits[t] - mx) /
                                        opts.temperature);
                        if (acc >= alvo) { escolhido = t; break; }
                    }
                } else {
                    for (int t = 1; t < hp_.n_vocab; ++t)
                        if (h.logits[t] > h.logits[escolhido]) escolhido = t;
                }
                float lp = (float)((double)h.logits[escolhido] - lse);
                if (escolhido == eot) break;
                h.gerados.push_back(escolhido);
                h.logprobs.push_back(lp);
                if (on_token) on_token(escolhido);
                if (h.est.posicao >= hp_.n_text_ctx) break;
                if (!passo(escolhido, h.est, h.logits)) return false;
            }
            gerados = h.gerados;
            logprobs = h.logprobs;
        } else {
            // Beam pequeno: cada hipotese carrega seu KV cache
            // (copia barata: 6 camadas x pos x 512 floats) e paga um
            // passo de decoder por token — custo ~beam x o greedy.
            // Score com penalidade de comprimento alpha=0.6.
            const int beam = opts.beam_size;
            auto score = [](const Hipotese& h) {
                double n = std::max<size_t>(1, h.gerados.size());
                return h.soma_lp / std::pow(n, 0.6);
            };
            std::vector<Hipotese> ativas, terminadas;
            Hipotese inicial;
            inicial.est = std::move(estado);
            inicial.logits = logits;
            ativas.push_back(std::move(inicial));
            for (int passo_i = 0; passo_i < max_tokens && !ativas.empty();
                 ++passo_i) {
                struct Cand { double score; int hip; int32_t tok; float lp; };
                std::vector<Cand> cands;
                for (int hi = 0; hi < (int)ativas.size(); ++hi) {
                    std::vector<float> lg = ativas[hi].logits;
                    preparar(lg, ativas[hi].gerados);
                    double lse = logsumexp(lg);
                    std::vector<char> usado(hp_.n_vocab, 0);
                    for (int b = 0; b < beam; ++b) {
                        int melhor = -1;
                        for (int t = 0; t < hp_.n_vocab; ++t)
                            if (!usado[t] &&
                                (melhor < 0 || lg[t] > lg[melhor]))
                                melhor = t;
                        usado[melhor] = 1;
                        float lp = (float)((double)lg[melhor] - lse);
                        double n = (double)ativas[hi].gerados.size() + 1.0;
                        cands.push_back({(ativas[hi].soma_lp + lp) /
                                             std::pow(n, 0.6),
                                         hi, melhor, lp});
                    }
                }
                std::sort(cands.begin(), cands.end(),
                          [](const Cand& a, const Cand& b) {
                              return a.score > b.score;
                          });
                std::vector<Hipotese> proximas;
                for (const Cand& c : cands) {
                    if ((int)proximas.size() >= beam) break;
                    Hipotese h = ativas[c.hip];  // copia KV cache
                    h.soma_lp += c.lp;
                    if (c.tok == eot) {
                        terminadas.push_back(std::move(h));
                        continue;
                    }
                    h.gerados.push_back(c.tok);
                    h.logprobs.push_back(c.lp);
                    if (h.est.posicao < hp_.n_text_ctx) {
                        if (!passo(c.tok, h.est, h.logits)) return false;
                        proximas.push_back(std::move(h));
                    } else {
                        terminadas.push_back(std::move(h));
                    }
                }
                ativas = std::move(proximas);
                if ((int)terminadas.size() >= beam) break;
            }
            const std::vector<Hipotese>& fonte =
                terminadas.empty() ? ativas : terminadas;
            if (!fonte.empty()) {
                const Hipotese* melhor = &fonte[0];
                for (const Hipotese& h : fonte)
                    if (score(h) > score(*melhor)) melhor = &h;
                gerados = melhor->gerados;
                logprobs = melhor->logprobs;
            }
        }

        info.tokens_gerados = (int)gerados.size();
        out.tokens = gerados;
        // Monta texto/segmentos: timestamp token = 0.02 s por unidade.
        Segment seg;
        seg.t0_s = offset_s;
        seg.t1_s = offset_s + Tc * 0.02;
        bool seg_aberto = false;
        double soma_lp_seg = 0.0, soma_lp_total = 0.0;
        int n_lp_seg = 0, n_lp_total = 0;
        auto fechar_seg = [&]() {
            if (n_lp_seg) seg.avg_logprob = (float)(soma_lp_seg / n_lp_seg);
            seg.no_speech_prob = info.no_speech_prob;
            out.segments.push_back(seg);
            soma_lp_seg = 0.0;
            n_lp_seg = 0;
        };
        for (size_t i = 0; i < gerados.size(); ++i) {
            int32_t tok = gerados[i];
            if (tok >= timestamp_begin) {
                double tempo = offset_s + (tok - timestamp_begin) * 0.02;
                if (!seg_aberto) {
                    seg = Segment{};
                    seg.t0_s = tempo;
                    seg_aberto = true;
                } else {
                    seg.t1_s = tempo;
                    if (!seg.text.empty()) fechar_seg();
                    seg = Segment{};
                    seg.t0_s = tempo;
                    seg_aberto = true;
                }
                continue;
            }
            if (tok >= 0 && tok < (int32_t)vocab_.size()) {
                seg.text += vocab_[tok];
                seg.tokens.push_back(tok);
                if (i < logprobs.size()) {
                    soma_lp_seg += logprobs[i]; ++n_lp_seg;
                    soma_lp_total += logprobs[i]; ++n_lp_total;
                }
            }
        }
        if (seg_aberto && !seg.text.empty()) {
            if (seg.t1_s <= seg.t0_s) seg.t1_s = offset_s + Tc * 0.02;
            fechar_seg();
        }
        if (out.segments.empty() && !seg.text.empty()) fechar_seg();
        // Rede de segurança do texto: tag de não-fala que escapou da
        // supressão de tokens ("(risos)", "[music]") sai aqui; fala
        // real ao redor fica. Segmento que era só tag some.
        if (opts.suprimir_nao_fala) {
            std::vector<Segment> limpos;
            for (auto& sg : out.segments) {
                sg.text = filtrar_nao_fala(sg.text);
                if (!sg.text.empty()) limpos.push_back(std::move(sg));
            }
            out.segments = std::move(limpos);
        }
        for (auto& sg : out.segments) {
            if (!out.text.empty() && out.text.back() != ' ' &&
                !sg.text.empty() && sg.text.front() != ' ')
                out.text += ' ';
            out.text += sg.text;
        }
        info.avg_logprob = n_lp_total ? (float)(soma_lp_total / n_lp_total) : 0.0f;
        out.avg_logprob = info.avg_logprob;
        info.compression_ratio = razao_compressao(out.text);
        for (auto& sg : out.segments)
            sg.compression_ratio = info.compression_ratio;
        // Rede de seguranca (o corte principal e antes do decode):
        // se mesmo assim decodificou acima do limiar, descarta.
        if (limiar_no_speech < 1.0f &&
            info.no_speech_prob > limiar_no_speech) {
            info.pulada_no_speech = true;
            out.text.clear();
            out.segments.clear();
            out.tokens.clear();
        }
        info.decode_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        (void)enc;
        return true;
    }

};

}  // namespace

std::unique_ptr<ITranscriptionBackend> create_whisper_backend() {
    return std::make_unique<WhisperBackend>();
}

}  // namespace stt
}  // namespace luna
