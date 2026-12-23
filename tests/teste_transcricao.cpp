// Testes sintéticos da interface de transcrição (sem modelo, sem rede).
// Provam: registro/recusa honesta, sonda GGUF, WAV, reamostragem,
// log-mel e o pipeline encode->decode com o backend sintético.
// NÃO provam transcrição de fala — não há backend Whisper ainda.
#include "luna/transcricao.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace luna::stt;

static int g_total = 0, g_falhas = 0;
#define CHECK(cond, nome)                                              \
    do {                                                               \
        ++g_total;                                                     \
        if (!(cond)) {                                                 \
            ++g_falhas;                                                \
            std::printf("FALHOU: %s (linha %d)\n", nome, __LINE__);    \
        }                                                              \
    } while (0)

// ---------- escritores mínimos p/ fixtures ----------
static void w_u32(std::ofstream& f, uint32_t v) { f.write((char*)&v, 4); }
static void w_u64(std::ofstream& f, uint64_t v) { f.write((char*)&v, 8); }
static void w_str(std::ofstream& f, const std::string& s) {
    w_u64(f, s.size());
    f.write(s.data(), (std::streamsize)s.size());
}

// GGUF v3 mínimo: arch + metadados whisper-like + tensores falsos
// (só infos; a sonda não lê pesos, então não precisa de dados).
static bool escrever_gguf(const std::string& path, const std::string& arch,
                          bool com_meta_whisper) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    std::vector<std::string> tensores = com_meta_whisper
        ? std::vector<std::string>{"encoder.conv1.weight",
                                   "encoder.blocks.0.attn.query.weight",
                                   "decoder.blocks.0.cross_attn.query.weight",
                                   "decoder.token_embedding.weight"}
        : std::vector<std::string>{"token_embd.weight", "blk.0.attn_q.weight"};
    int n_kv = com_meta_whisper ? 8 : 1;
    w_u32(f, 0x46554747u);  // GGUF
    w_u32(f, 3);            // versão
    w_u64(f, tensores.size());
    w_u64(f, (uint64_t)n_kv);
    w_str(f, "general.architecture"); w_u32(f, 8); w_str(f, arch);
    if (com_meta_whisper) {
        auto kv_int = [&](const char* k, uint32_t v) {
            w_str(f, k); w_u32(f, 4); w_u32(f, v);
        };
        kv_int("whisper.encoder.block_count", 6);
        kv_int("whisper.encoder.embedding_length", 512);
        kv_int("whisper.encoder.attention.head_count", 8);
        kv_int("whisper.decoder.block_count", 6);
        kv_int("whisper.decoder.embedding_length", 512);
        kv_int("whisper.audio.mel_bins", 80);
        kv_int("whisper.text.context_length", 448);
    }
    for (auto& t : tensores) {
        w_str(f, t);
        w_u32(f, 2);        // n_dims
        w_u64(f, 512); w_u64(f, 512);
        w_u32(f, 1);        // tipo F16
        w_u64(f, 0);        // offset
    }
    return f.good();
}

static bool escrever_wav(const std::string& path, int sr, int canais,
                         const std::vector<float>& mono) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t data_bytes = (uint32_t)mono.size() * (uint32_t)canais * 2;
    f.write("RIFF", 4); w_u32(f, 36 + data_bytes); f.write("WAVE", 4);
    f.write("fmt ", 4); w_u32(f, 16);
    uint16_t pcm = 1, ch = (uint16_t)canais, block = (uint16_t)(canais * 2), bits = 16;
    uint32_t sru = (uint32_t)sr, byte_rate = (uint32_t)sr * block;
    f.write((char*)&pcm, 2); f.write((char*)&ch, 2);
    w_u32(f, sru); w_u32(f, byte_rate);
    f.write((char*)&block, 2); f.write((char*)&bits, 2);
    f.write("data", 4); w_u32(f, data_bytes);
    for (float s : mono)
        for (int c = 0; c < canais; ++c) {
            int16_t v = (int16_t)std::lround(
                std::max(-1.0f, std::min(1.0f, s)) * 32767.0f);
            f.write((char*)&v, 2);
        }
    return f.good();
}

static std::vector<float> tom(int sr, double seg, double hz, float amp) {
    std::vector<float> out((size_t)(sr * seg));
    for (size_t i = 0; i < out.size(); ++i)
        out[i] = amp * (float)std::sin(2.0 * 3.14159265358979 * hz * i / sr);
    return out;
}

int main() {
    const std::string tmp = "/tmp/luna_transcricao_teste_";
    std::string err;

    // ---- registro: recusa honesta ----
    CHECK(stt_support("whisper") == SttSupport::Supported,
          "whisper com backend real (ggml legado .bin)");
    CHECK(stt_support_message("whisper").empty(),
          "whisper suportado nao tem mensagem de recusa");
    CHECK(stt_support("whisper.2") == SttSupport::Supported,
          "sub-versao whisper.2 casa na familia");
    CHECK(stt_support("whisperx") == SttSupport::Unknown,
          "whisperx (sufixo com letras) nao casa");
    CHECK(stt_support("parakeet") == SttSupport::RecognizedNoBackend,
          "parakeet reconhecido sem backend");
    CHECK(stt_support("qwen2") == SttSupport::NotStt,
          "qwen2 e LLM, nao STT");
    CHECK(stt_support_message("qwen2").find("nao ouve audio") != std::string::npos,
          "mensagem qwen2 explica que LLM nao ouve");
    CHECK(stt_support("clip") == SttSupport::NotStt, "clip (mmproj) nao e STT");
    CHECK(stt_support("arquitetura-inventada") == SttSupport::Unknown,
          "desconhecida e desconhecida");
    CHECK(create_stt_backend("whisper") != nullptr,
          "backend whisper registrado");
    CHECK(create_stt_backend("parakeet") == nullptr,
          "parakeet continua sem backend (honesto)");
    CHECK(stt_supported_families().size() == 1 &&
          stt_supported_families()[0] == "whisper",
          "lista de suportadas = whisper");

    // ---- opções ----
    TranscribeOptions ok;
    CHECK(validar_opcoes(ok).empty(), "opcoes padrao validas (pt, greedy)");
    TranscribeOptions bad = ok; bad.language = "portugues";
    CHECK(!validar_opcoes(bad).empty(), "idioma por extenso recusado");
    bad = ok; bad.beam_size = 5; bad.temperature = 0.5f;
    CHECK(!validar_opcoes(bad).empty(), "beam+temperature recusado");
    bad = ok; bad.no_speech_threshold = 1.5f;
    CHECK(!validar_opcoes(bad).empty(), "no_speech_threshold > 1 recusado");
    bad = ok; bad.no_speech_threshold = 1.0f;
    CHECK(validar_opcoes(bad).empty(), "no_speech desligado (1.0) valido");
    bad = ok; bad.compression_ratio_threshold = 0.5f;
    CHECK(!validar_opcoes(bad).empty(), "compressao < 1 recusada");
    bad = ok; bad.vad_rms_db = 10.0f;
    CHECK(!validar_opcoes(bad).empty(), "vad positivo recusado");
    CHECK(ok.language == "pt" && ok.no_speech_threshold == 0.6f &&
          ok.temperature_fallback,
          "padrao: pt, no_speech 0.6, fallback ligado");

    // ---- energia + compressao (portao de silencio / fallback) ----
    AudioBuffer silencio_digital;
    silencio_digital.sample_rate = 16000;
    silencio_digital.samples.assign(16000, 0.0f);
    AudioEnergy e_sil = energia_audio(silencio_digital);
    CHECK(e_sil.rms_db < -75.0 && e_sil.peak_db < -65.0,
          "silencio digital cai no portao de energia");
    AudioBuffer fala_fraca = silencio_digital;
    for (size_t i = 0; i < fala_fraca.samples.size(); ++i)
        fala_fraca.samples[i] = 0.001f * ((i % 2) ? 1.0f : -1.0f);
    AudioEnergy e_fraca = energia_audio(fala_fraca);
    CHECK(e_fraca.rms_db > -75.0,
          "sinal a -60 dBFS NAO cai no portao (fala fraca transcreve)");
    CHECK(razao_compressao("Hoje esta fazendo um dia muito bonito.") < 2.4f,
          "texto normal abaixo do limiar de compressao");
    std::string loop;
    for (int i = 0; i < 40; ++i) loop += "frania de ";
    CHECK(razao_compressao(loop) > 2.4f,
          "loop repetitivo acima do limiar de compressao");

    // ---- sonda GGUF ----
    std::string p_whisper = tmp + "whisper.gguf";
    CHECK(escrever_gguf(p_whisper, "whisper", true), "fixture gguf whisper");
    ModelProbe probe;
    CHECK(sondar_modelo(p_whisper, probe, err), "sonda le gguf whisper");
    CHECK(probe.is_gguf && probe.arch == "whisper", "sonda: arch whisper");
    CHECK(probe.tensor_names.size() == 4, "sonda: 4 tensores");
    CHECK(probe.tensor_prefix_counts["encoder"] == 2 &&
          probe.tensor_prefix_counts["decoder"] == 2,
          "sonda: prefixos encoder/decoder");
    WhisperLikeConfig cfg = config_whisper_like(probe);
    CHECK(cfg.encoder_layers == 6 && cfg.encoder_dim == 512 &&
          cfg.decoder_layers == 6 && cfg.mel_bins == 80 && cfg.text_ctx == 448,
          "config whisper-like extraida dos metadados");
    CHECK(!cfg.english_only, "sem .en nao e ingles-somente");

    std::string p_en = tmp + "whisper-base.en.gguf";
    CHECK(escrever_gguf(p_en, "whisper", true), "fixture gguf .en");
    CHECK(sondar_modelo(p_en, probe, err) && config_whisper_like(probe).english_only,
          ".en no nome marca ingles-somente");

    std::string p_llm = tmp + "qwen2.gguf";
    CHECK(escrever_gguf(p_llm, "qwen2", false), "fixture gguf qwen2");
    CHECK(sondar_modelo(p_llm, probe, err) && probe.arch == "qwen2",
          "sonda le gguf de LLM");
    CHECK(stt_support(probe.arch) == SttSupport::NotStt,
          "LLM recusado como STT a partir da sonda");

    // ggml legado (.bin do whisper.cpp) e arquivo que nao e modelo
    std::string p_bin = tmp + "ggml-tiny.bin";
    { std::ofstream f(p_bin, std::ios::binary); w_u32(f, 0x67676d6cu);
      // hparams do base multilíngue: vocab, audio_ctx, state, heads,
      // layers, text_ctx, state, heads, layers, mels, ftype
      for (uint32_t v : {51865u,1500u,512u,8u,6u,448u,512u,8u,6u,80u,1009u})
          w_u32(f, v); }
    CHECK(sondar_modelo(p_bin, probe, err) && probe.is_legacy_ggml &&
          probe.problems.empty() && probe.arch == "whisper",
          "ggml legado detectado, hparams lidos, sem problema");
    CHECK(config_whisper_like(probe).encoder_layers == 6 &&
          config_whisper_like(probe).vocab_size == 51865 &&
          !config_whisper_like(probe).english_only,
          "config do .bin: base multilíngue");
    // backend recusa GGUF whisper de terceiro e .bin truncado, sem crash
    {
        auto be = create_stt_backend("whisper");
        ModelProbe pg; pg.path = p_whisper; pg.is_gguf = true; pg.arch = "whisper";
        CHECK(be && !be->load(pg, err) && err.find("ggml legado") != std::string::npos,
              "GGUF whisper de terceiro recusado com motivo");
        ModelProbe pb; pb.path = p_bin; pb.is_legacy_ggml = true; pb.arch = "whisper";
        CHECK(!be->load(pb, err) && !err.empty(),
              ".bin truncado recusado sem crash");
    }
    std::string p_txt = tmp + "nada.txt";
    { std::ofstream f(p_txt); f << "isto nao e um modelo, e um texto qualquer...."; }
    CHECK(!sondar_modelo(p_txt, probe, err) && !err.empty(),
          "arquivo qualquer recusado com motivo");
    // GGUF truncado nao pode crashar nem passar
    std::string p_trunc = tmp + "truncado.gguf";
    { std::ofstream f(p_trunc, std::ios::binary);
      w_u32(f, 0x46554747u); w_u32(f, 3); w_u64(f, 999); w_u64(f, 999); }
    CHECK(!sondar_modelo(p_trunc, probe, err), "gguf truncado recusado sem crash");

    // ---- WAV + reamostragem ----
    std::string p_wav = tmp + "tom.wav";
    CHECK(escrever_wav(p_wav, 44100, 2, tom(44100, 1.0, 440.0, 0.5f)),
          "fixture wav estereo 44.1k");
    AudioBuffer audio;
    CHECK(ler_wav(p_wav, audio, err), "le wav estereo");
    CHECK(audio.sample_rate == 44100 && audio.samples.size() == 44100,
          "wav vira mono mantendo a taxa");
    CHECK(reamostrar(audio, 16000, err) && audio.sample_rate == 16000 &&
          std::abs((long)audio.samples.size() - 16000) <= 1,
          "reamostra 44.1k -> 16k");
    CHECK(!ler_wav(p_txt, audio, err) && err.find("WAV") != std::string::npos,
          "texto como audio recusado explicando o formato");

    // ---- log-mel ----
    AudioBuffer tom16{16000, tom(16000, 1.0, 1000.0, 0.8f)};
    MelSpectrogram mel;
    CHECK(log_mel(tom16, MelParams{}, mel, err), "log-mel de tom de 1 kHz");
    CHECK(mel.n_mels == 80, "mel com 80 bandas");
    // 1 s a 16 kHz, hop 160: ~100 frames (menos o ultimo, como o Whisper)
    CHECK(mel.n_frames >= 98 && mel.n_frames <= 101, "mel ~100 frames por segundo");
    // A banda de maior energia media deve estar na vizinhanca de 1 kHz
    // (bandas mel sao largas no agudo; 1 kHz cai bem abaixo do meio).
    int melhor_banda = -1; double melhor = -1e30;
    for (int m = 0; m < mel.n_mels; ++m) {
        double acc = 0;
        for (int fr = 0; fr < mel.n_frames; ++fr)
            acc += mel.data[(size_t)fr * mel.n_mels + m];
        if (acc > melhor) { melhor = acc; melhor_banda = m; }
    }
    CHECK(melhor_banda >= 15 && melhor_banda <= 45,
          "energia do tom de 1 kHz cai nas bandas mel esperadas");
    AudioBuffer silencio{16000, std::vector<float>(16000, 0.0f)};
    MelSpectrogram mel_sil;
    CHECK(log_mel(silencio, MelParams{}, mel_sil, err), "log-mel de silencio");
    float max_sil = -1e30f;
    for (float v : mel_sil.data) max_sil = std::max(max_sil, v);
    CHECK(max_sil <= -0.9f, "silencio fica no piso do mel normalizado");
    AudioBuffer taxa_errada{8000, tom(8000, 1.0, 440.0, 0.5f)};
    CHECK(!log_mel(taxa_errada, MelParams{}, mel, err),
          "mel recusa taxa errada em vez de escalar errado");

    // ---- pipeline sintetico encode -> decode ----
    auto backend = create_synthetic_backend();
    CHECK(backend && backend->synthetic(), "backend sintetico se declara sintetico");
    // 0,6 s de silencio + 1,0 s de tom + 0,6 s de silencio
    std::vector<float> misto(9600, 0.0f);
    auto t = tom(16000, 1.0, 440.0, 0.8f);
    misto.insert(misto.end(), t.begin(), t.end());
    misto.insert(misto.end(), 9600, 0.0f);
    AudioBuffer audio_misto{16000, misto};
    TranscribeResult r;
    int tokens_vistos = 0;
    CHECK(backend->transcribe(audio_misto, ok, r, err,
                              [&](int32_t) { ++tokens_vistos; }),
          "pipeline sintetico roda de ponta a ponta");
    CHECK(r.synthetic, "resultado marcado como sintetico");
    CHECK(!r.segments.empty(), "segmentos gerados onde ha som");
    CHECK(tokens_vistos == (int)r.tokens.size() && tokens_vistos > 0,
          "callback de token chamado por token");
    bool tempos_ok = true, marcado = true;
    double ultimo_fim = 0.0;
    for (auto& s : r.segments) {
        if (s.t1_s < s.t0_s || s.t0_s < ultimo_fim - 1e-9) tempos_ok = false;
        if (s.text.find("[sintetico") == std::string::npos) marcado = false;
        ultimo_fim = s.t1_s;
    }
    CHECK(tempos_ok, "tempos dos segmentos monotonicos e validos");
    CHECK(marcado, "todo segmento sintetico vem marcado");
    // O som comeca em 0,6 s: nenhum segmento pode comecar no silencio inicial
    CHECK(r.segments.front().t0_s >= 0.5, "sem segmento no silencio inicial");
    // So silencio: nenhum token, texto diz que nao houve som
    TranscribeResult r_sil;
    CHECK(backend->transcribe(silencio, ok, r_sil, err) && r_sil.tokens.empty() &&
          r_sil.text.find("nenhum som") != std::string::npos,
          "silencio nao gera token nem texto inventado");
    // Idioma invalido para nas opcoes, antes do backend
    TranscribeOptions ruim = ok; ruim.language = "xx1";
    CHECK(!backend->transcribe(audio_misto, ruim, r, err),
          "opcao invalida recusada no pipeline");

    std::printf("%d/%d testes passaram\n", g_total - g_falhas, g_total);
    return g_falhas ? 1 : 0;
}
