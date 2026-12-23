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
#include <cmath>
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

float gelu(float x) { return 0.5f * x * (1.0f + std::erf(x * 0.7071067811865475f)); }

class WhisperBackend : public ITranscriptionBackend {
public:
    const char* name() const override { return "whisper"; }
    const char* arch() const override { return "whisper"; }
    bool supports_language(const std::string& lang) const override {
        if (lang.empty()) return true;  // detectar: ver decode (força pt se incerto)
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

    bool decode(const EncodedAudio& enc, const TranscribeOptions& opts,
                TranscribeResult& out, std::string& err,
                const std::function<void(int32_t)>& on_token = nullptr) override {
        return decode_janela(enc, opts, 0.0, out, err, on_token);
    }

    // Pipeline completo com janelas de 30 s (o encoder só vê 30 s).
    bool transcribe(const AudioBuffer& audio, const TranscribeOptions& opts,
                    TranscribeResult& out, std::string& err,
                    const std::function<void(int32_t)>& on_token = nullptr) override {
        if (std::string bad = validar_opcoes(opts); !bad.empty()) { err = bad; return false; }
        if (opts.beam_size > 1 || opts.temperature > 0.0f || !opts.prompt.empty()) {
            err = "este backend roda greedy (beam 1, temperatura 0, sem prompt); "
                  "beam/temperature/prompt ainda nao implementados — nao vou "
                  "ignorar a opcao em silencio";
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
        out.language = opts.language.empty() ? "pt" : opts.language;
        const size_t janela = 16000 * 30;
        for (size_t ini = 0; ini < a.samples.size(); ini += janela) {
            size_t fim = std::min(a.samples.size(), ini + janela);
            AudioBuffer trecho;
            trecho.sample_rate = 16000;
            trecho.samples.assign(a.samples.begin() + ini, a.samples.begin() + fim);
            MelSpectrogram mel;
            if (!mel_do_audio(trecho, mel, err)) return false;
            EncodedAudio enc;
            if (!encode(mel, enc, err)) return false;
            TranscribeResult parcial;
            if (!decode_janela(enc, opts, (double)ini / 16000.0, parcial, err, on_token))
                return false;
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
        if (hp_.n_vocab <= 0 || hp_.n_audio_state <= 0 || hp_.n_mels <= 0 ||
            hp_.n_audio_layer <= 0 || hp_.n_text_layer <= 0 ||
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

    // Decoder greedy de uma janela (<=30 s) com KV cache do
    // self-attention e K/V de cross pré-computados por camada.
    bool decode_janela(const EncodedAudio& enc, const TranscribeOptions& opts,
                       double offset_s, TranscribeResult& out, std::string& err,
                       const std::function<void(int32_t)>& on_token) {
        if (data_.empty()) { err = "modelo nao carregado"; return false; }
        const int d = hp_.n_text_state, heads = hp_.n_text_head;
        const int L = hp_.n_text_layer, Tc = enc.n_frames;
        const int eot = 50257, sot = 50258;
        const int translate_tok = multilingual_ ? 50358 : -1;
        const int transcribe_tok = multilingual_ ? 50359 : -1;
        const int no_timestamps = multilingual_ ? 50363 : 50362;
        const int timestamp_begin = no_timestamps + 1;

        std::vector<int32_t> prompt;
        prompt.push_back(sot);
        std::string lang = opts.language.empty() ? "pt" : opts.language;
        if (multilingual_) {
            int lt = lang_token(lang);
            if (lt < 0) { err = "idioma nao suportado: " + lang; return false; }
            prompt.push_back(lt);
            prompt.push_back(opts.translate ? translate_tok : transcribe_tok);
        }
        if (!opts.timestamps) prompt.push_back(no_timestamps);

        // K/V de cross por camada.
        std::vector<std::vector<float>> cross_k(L), cross_v(L);
        for (int l = 0; l < L; ++l) {
            std::string p = "decoder.blocks." + std::to_string(l) + ".";
            if (!linear(enc.data, Tc, d, p + "cross_attn.key.weight", "",
                        cross_k[l], err) ||
                !linear(enc.data, Tc, d, p + "cross_attn.value.weight",
                        p + "cross_attn.value.bias", cross_v[l], err))
                return false;
        }
        // Embedding de token (tied) desquantizada linha a linha no uso;
        // posicional f32 inteira (448x512, pequena).
        const Tensor* emb = tensor("decoder.token_embedding.weight");
        const Tensor* pos = tensor("decoder.positional_embedding");
        std::vector<float> posf = dequant_all(*pos);
        const size_t emb_row = ggml_row_bytes(emb->type, d);
        DequantFn emb_dq = get_dequant(emb->type);

        // KV cache do self-attention por camada: [pos x d]
        std::vector<std::vector<float>> kv_k(L), kv_v(L);
        std::vector<int32_t> gerados;
        std::vector<float> logprobs;
        int max_tokens = std::min(opts.max_tokens, hp_.n_text_ctx - (int)prompt.size());
        if (max_tokens <= 0) { err = "max_tokens pequeno demais pro prompt"; return false; }

        auto passo = [&](int32_t token, int posicao,
                         std::vector<float>& logits) -> bool {
            std::vector<float> x(d);
            emb_dq(data_.data() + emb->offset + (size_t)token * emb_row,
                   x.data(), d);
            for (int i = 0; i < d; ++i) x[i] += posf[(size_t)posicao * d + i];
            for (int l = 0; l < L; ++l) {
                std::string p = "decoder.blocks." + std::to_string(l) + ".";
                // self-attention com KV cache
                std::vector<float> h = x;
                if (!layernorm(h, 1, d, p + "attn_ln", err)) return false;
                std::vector<float> q, k1, v1, att, proj;
                if (!linear(h, 1, d, p + "attn.query.weight", p + "attn.query.bias", q, err) ||
                    !linear(h, 1, d, p + "attn.key.weight", "", k1, err) ||
                    !linear(h, 1, d, p + "attn.value.weight", p + "attn.value.bias", v1, err))
                    return false;
                kv_k[l].insert(kv_k[l].end(), k1.begin(), k1.end());
                kv_v[l].insert(kv_v[l].end(), v1.begin(), v1.end());
                int Tk = (int)(kv_k[l].size() / (size_t)d);
                atencao(q, 1, kv_k[l], kv_v[l], Tk, d, heads, false, att);
                if (!linear(att, 1, d, p + "attn.out.weight", p + "attn.out.bias", proj, err))
                    return false;
                for (int i = 0; i < d; ++i) x[i] += proj[i];
                // cross-attention
                h = x;
                if (!layernorm(h, 1, d, p + "cross_attn_ln", err)) return false;
                if (!linear(h, 1, d, p + "cross_attn.query.weight",
                            p + "cross_attn.query.bias", q, err))
                    return false;
                atencao(q, 1, cross_k[l], cross_v[l], Tc, d, heads, false, att);
                if (!linear(att, 1, d, p + "cross_attn.out.weight",
                            p + "cross_attn.out.bias", proj, err))
                    return false;
                for (int i = 0; i < d; ++i) x[i] += proj[i];
                // MLP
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
            // logits = embedding amarrada x h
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

        std::vector<float> logits;
        int posicao = 0;
        for (int32_t tok : prompt) {
            if (!passo(tok, posicao++, logits)) return false;
        }
        for (int passo_i = 0; passo_i < max_tokens; ++passo_i) {
            // suprime especiais (exceto EOT e timestamps se pedidos)
            for (int t = eot + 1; t < hp_.n_vocab; ++t) {
                if (opts.timestamps && t >= timestamp_begin) continue;
                logits[t] = -1e30f;
            }
            // Bloqueio de n-grama repetido (8 tokens): sem timestamps o
            // greedy pode entrar em loop repetindo a última frase
            // (medido no jfk.wav). Token que fecharia um 8-grama já
            // gerado é suprimido nesta posição.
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
                    if (igual) logits[gerados[ini + N - 1]] = -1e30f;
                }
            }
            int melhor = 0;
            for (int t = 1; t < hp_.n_vocab; ++t)
                if (logits[t] > logits[melhor]) melhor = t;
            // logprob do escolhido (softmax)
            float mx = logits[melhor];
            double soma = 0;
            for (float v : logits) soma += std::exp((double)v - mx);
            logprobs.push_back((float)-std::log(soma));  // log p(melhor)
            if (melhor == eot) break;
            gerados.push_back(melhor);
            if (on_token) on_token(melhor);
            if (posicao >= hp_.n_text_ctx) break;
            if (!passo(melhor, posicao++, logits)) return false;
        }

        out = TranscribeResult{};
        out.language = lang;
        out.tokens = gerados;
        // Monta texto/segmentos: timestamp token = 0.02 s por unidade.
        Segment seg;
        seg.t0_s = offset_s;
        seg.t1_s = offset_s + Tc * 0.02;
        bool seg_aberto = false;
        double soma_lp = 0;
        int n_lp = 0;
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
                    if (!seg.text.empty()) out.segments.push_back(seg);
                    seg = Segment{};
                    seg.t0_s = tempo;
                    seg_aberto = true;
                }
                continue;
            }
            if (tok >= 0 && tok < (int32_t)vocab_.size()) {
                seg.text += vocab_[tok];
                seg.tokens.push_back(tok);
                if (i < logprobs.size()) { soma_lp += logprobs[i]; ++n_lp; }
            }
        }
        if (seg_aberto && !seg.text.empty()) {
            if (seg.t1_s <= seg.t0_s) seg.t1_s = offset_s + Tc * 0.02;
            out.segments.push_back(seg);
        }
        if (out.segments.empty() && !seg.text.empty()) out.segments.push_back(seg);
        for (auto& s : out.segments) {
            out.text += s.text;
            if (n_lp) s.avg_logprob = (float)(soma_lp / n_lp);
        }
        return true;
    }
};

}  // namespace

std::unique_ptr<ITranscriptionBackend> create_whisper_backend() {
    return std::make_unique<WhisperBackend>();
}

}  // namespace stt
}  // namespace luna
