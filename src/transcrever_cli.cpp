// CLI `luna transcrever` — esqueleto honesto (Frente B, integrada).
// Chamado pelo dispatch do src/main.cpp com argv[1] == "transcrever";
// o prefixo é descartado aqui embaixo, como na frente separada.
// -m aceita caminho completo OU nome parcial de um GGUF de STT nas
// pastas de modelo (ResolveKind::Stt — nunca resolve um LLM/mmproj).
//
// Comportamento honesto, por código de saída:
//   0  transcreveu (hoje: só com --sintetico, marcado como tal)
//   1  erro de uso (argumentos)
//   2  arquivo inválido (áudio/modelo não lê, formato errado)
//   3  arquitetura reconhecida mas SEM backend (whisper ggml TEM backend)
//      ou arquitetura que não é de transcrição — recusa com motivo,
//      nunca inventa texto.
//   4  opções inválidas / backend recusou a carga
#include "luna/transcricao.h"
#include "luna/models.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace luna::stt {
namespace {

void usage(const char* p) {
    std::fprintf(stderr,
        "Uso:\n"
        "  %s transcrever -m <ggml-base-q5_1.bin> <audio.wav> [opcoes]\n"
        "  %s transcrever --sintetico <audio.wav>   (teste da interface; NAO transcreve fala)\n"
        "\n"
        "Opcoes:\n"
        "  -m, --modelo <arq>   modelo Whisper ggml legado .bin (ex.: ggml-base-q5_1.bin)\n"
        "  --idioma <codigo>    idioma da fala (padrao: pt; 'auto' = detectar)\n"
        "  --traduzir           traduzir para ingles (se o backend souber)\n"
        "  --sem-tempos         nao pedir timestamps por segmento\n"
        "  --max-tokens N       teto de tokens do decoder (padrao 448)\n"
        "  --beam N             largura do beam (padrao 1 = greedy, o certo p/ A32)\n"
        "  --temperatura F      amostragem (padrao 0 = greedy; sem fallback se > 0)\n"
        "  --sem-fallback       nao repetir com temperatura se a qualidade ficar ruim\n"
        "  --limiar-silencio F  prob. de nao-fala p/ descartar a janela (padrao 0.6; 1 = desligado)\n"
        "  --json               saida em JSON (texto, idioma, segmentos com tempos)\n"
        "  --inspecionar        so sonda o modelo e mostra o diagnostico (nao transcreve)\n"
        "  --sintetico          backend sintetico de teste (sem modelo; saida marcada)\n"
        "\n"
        "Audio: WAV PCM/float, qualquer taxa/canais (vira mono 16 kHz aqui).\n"
        "mp3/ogg/m4a ainda nao: converta antes (ffmpeg -i in -ar 16000 -ac 1 out.wav).\n"
        "Backend Whisper real: le o .bin oficial do whisper.cpp e transcreve\n"
        "com encoder+decoder (greedy/beam/amostragem, janelas de 30 s, deteccao\n"
        "de idioma e de silencio). GGUF de terceiros: recusado.\n",
        p, p);
}

std::string json_escape(const std::string& s) {
    std::string o;
    for (unsigned char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); o += b; }
                else o += (char)c;
        }
    }
    return o;
}

void imprimir_resultado(const TranscribeResult& r, bool json, bool tempos) {
    if (json) {
        std::printf("{\"texto\":\"%s\",\"idioma\":\"%s\",\"idioma_prob\":%.3f,"
                    "\"no_speech_prob\":%.4f,\"avg_logprob\":%.3f,"
                    "\"sintetico\":%s,\"segmentos\":[",
                    json_escape(r.text).c_str(), json_escape(r.language).c_str(),
                    r.language_prob, r.no_speech_prob, r.avg_logprob,
                    r.synthetic ? "true" : "false");
        for (size_t i = 0; i < r.segments.size(); ++i) {
            const Segment& s = r.segments[i];
            std::printf("%s{\"inicio_s\":%.2f,\"fim_s\":%.2f,\"texto\":\"%s\","
                        "\"avg_logprob\":%.3f,\"no_speech_prob\":%.4f,"
                        "\"compressao\":%.2f}",
                        i ? "," : "", s.t0_s, s.t1_s, json_escape(s.text).c_str(),
                        s.avg_logprob, s.no_speech_prob, s.compression_ratio);
        }
        std::printf("]}\n");
        return;
    }
    if (tempos && !r.segments.empty()) {
        for (const Segment& s : r.segments)
            std::printf("[%6.2fs -> %6.2fs] %s\n", s.t0_s, s.t1_s, s.text.c_str());
    } else {
        std::printf("%s\n", r.text.c_str());
    }
}

int inspecionar(const ModelProbe& p) {
    std::printf("arquivo     : %s (%.1f MiB)\n", p.path.c_str(),
                p.file_bytes / 1048576.0);
    if (p.is_legacy_ggml) {
        std::printf("formato     : ggml legado (.bin do whisper.cpp), nao GGUF\n");
    } else {
        std::printf("formato     : GGUF v%u\n", p.gguf_version);
    }
    std::printf("arquitetura : %s\n", p.arch.empty() ? "(ausente)" : p.arch.c_str());
    if (!p.name.empty()) std::printf("nome        : %s\n", p.name.c_str());
    std::printf("tensores    : %zu", p.tensor_names.size());
    if (!p.tensor_prefix_counts.empty()) {
        std::printf(" (");
        bool first = true;
        for (auto& kv : p.tensor_prefix_counts) {
            std::printf("%s%s.*=%d", first ? "" : ", ", kv.first.c_str(), kv.second);
            first = false;
        }
        std::printf(")");
    }
    std::printf("\n");
    if (find_stt_family(p.arch) &&
        find_stt_family(p.arch)->family == std::string("whisper")) {
        WhisperLikeConfig c = config_whisper_like(p);
        std::printf("encoder     : %d camadas, dim %d, %d cabecas\n",
                    c.encoder_layers, c.encoder_dim, c.encoder_heads);
        std::printf("decoder     : %d camadas, dim %d, %d cabecas\n",
                    c.decoder_layers, c.decoder_dim, c.decoder_heads);
        std::printf("mel/vocab   : %d bandas, vocab %d, audio_ctx %d, text_ctx %d, %d Hz\n",
                    c.mel_bins, c.vocab_size, c.audio_ctx, c.text_ctx, c.sample_rate);
        if (c.english_only)
            std::printf("AVISO       : modelo ingles-somente (.en) — NAO transcreve pt-BR\n");
    }
    for (auto& prob : p.problems) std::printf("problema    : %s\n", prob.c_str());
    std::string msg = stt_support_message(p.arch);
    if (msg.empty()) std::printf("backend     : disponivel neste build\n");
    else std::printf("backend     : %s\n", msg.c_str());
    return msg.empty() && p.problems.empty() ? 0 : 3;
}

}  // namespace

int cmd_transcrever(int argc, char** argv) {
    std::vector<std::string> args(argv + 1, argv + argc);
    // Aceita o prefixo do comando, como será dentro do luna.
    if (!args.empty() && args[0] == "transcrever") args.erase(args.begin());
    if (args.empty() || args[0] == "--help" || args[0] == "-h") {
        usage(argv[0]);
        return args.empty() ? 1 : 0;
    }

    std::string modelo, audio_path;
    bool sintetico = false, json = false, inspecionar_flag = false;
    TranscribeOptions opts;
    for (size_t i = 0; i < args.size(); ++i) {
        const std::string& a = args[i];
        auto precisa_valor = [&](const char* flag) -> std::string {
            if (i + 1 >= args.size()) {
                std::fprintf(stderr, "%s precisa de um valor\n", flag);
                return std::string();
            }
            return args[++i];
        };
        if (a == "-m" || a == "--modelo") { modelo = precisa_valor("-m"); if (modelo.empty()) return 1; }
        else if (a == "--idioma") {
            std::string v = precisa_valor("--idioma"); if (v.empty()) return 1;
            opts.language = (v == "auto") ? "" : v;
        }
        else if (a == "--traduzir") opts.translate = true;
        else if (a == "--sem-tempos") opts.timestamps = false;
        else if (a == "--max-tokens") { std::string v = precisa_valor("--max-tokens"); if (v.empty()) return 1; opts.max_tokens = std::atoi(v.c_str()); }
        else if (a == "--beam") { std::string v = precisa_valor("--beam"); if (v.empty()) return 1; opts.beam_size = std::atoi(v.c_str()); }
        else if (a == "--temperatura") { std::string v = precisa_valor("--temperatura"); if (v.empty()) return 1; opts.temperature = (float)std::atof(v.c_str()); }
        else if (a == "--sem-fallback") opts.temperature_fallback = false;
        else if (a == "--limiar-silencio") { std::string v = precisa_valor("--limiar-silencio"); if (v.empty()) return 1; opts.no_speech_threshold = (float)std::atof(v.c_str()); }
        else if (a == "--json") json = true;
        else if (a == "--inspecionar") inspecionar_flag = true;
        else if (a == "--sintetico") sintetico = true;
        else if (!a.empty() && a[0] == '-') {
            std::fprintf(stderr, "opcao desconhecida: %s\n", a.c_str());
            usage(argv[0]);
            return 1;
        }
        else if (audio_path.empty()) audio_path = a;
        else {
            std::fprintf(stderr, "argumento a mais: %s\n", a.c_str());
            usage(argv[0]);
            return 1;
        }
    }
    if (std::string bad = validar_opcoes(opts); !bad.empty()) {
        std::fprintf(stderr, "opcoes invalidas: %s\n", bad.c_str());
        return 4;
    }
    if (sintetico && !modelo.empty()) {
        std::fprintf(stderr, "--sintetico e -m juntos nao faz sentido: o sintetico nao usa modelo\n");
        return 1;
    }
    if (!sintetico && modelo.empty()) {
        std::fprintf(stderr, "falta o modelo (-m <ggml-base-q5_1.bin>) ou --sintetico para testar a interface\n");
        usage(argv[0]);
        return 1;
    }
    if (audio_path.empty() && !inspecionar_flag) {
        std::fprintf(stderr, "falta o arquivo de audio (.wav)\n");
        usage(argv[0]);
        return 1;
    }

    std::unique_ptr<ITranscriptionBackend> backend;
    if (sintetico) {
        std::fprintf(stderr,
            "AVISO: backend sintetico de teste — ele NAO transcreve fala, "
            "so prova a interface (a saida vem marcada como [sintetico: ...]).\n");
        backend = create_synthetic_backend();
    } else {
        // -m por nome parcial: só resolve GGUF de STT (arch whisper etc.)
        // nas pastas de modelo; caminho existente passa direto. Se não
        // resolver, mantém o texto original e a sonda recusa com o motivo.
        {
            std::string resolvido;
            std::vector<luna::ModelEntry> cands;
            if (luna::resolve_model_path(modelo, luna::default_model_dirs(),
                                         resolvido, cands,
                                         luna::ResolveKind::Stt))
                modelo = resolvido;
            else if (cands.size() > 1) {
                std::fprintf(stderr,
                             "'%s' bate com %zu modelos de transcricao -- "
                             "seja mais especifico:\n",
                             modelo.c_str(), cands.size());
                for (auto& c : cands)
                    std::fprintf(stderr, "  - %s\n", c.filename.c_str());
                return 1;
            }
        }
        ModelProbe probe;
        std::string err;
        if (!sondar_modelo(modelo, probe, err)) {
            std::fprintf(stderr, "modelo invalido: %s\n", err.c_str());
            return 2;
        }
        if (inspecionar_flag) return inspecionar(probe);
        for (auto& prob : probe.problems)
            std::fprintf(stderr, "problema no modelo: %s\n", prob.c_str());
        if (!probe.problems.empty()) return 2;
        // Recusa honesta ANTES de ler o áudio: sem backend, sem texto.
        std::string msg = stt_support_message(probe.arch);
        if (!msg.empty()) {
            std::fprintf(stderr, "nao da para transcrever com este modelo: %s\n",
                         msg.c_str());
            return 3;
        }
        backend = create_stt_backend(probe.arch);
        if (!backend) {  // tabela diz que há, registro não: bug nosso, dizer isso
            std::fprintf(stderr,
                "erro interno: a tabela diz que '%s' tem backend, mas nenhum "
                "esta registrado neste build\n", probe.arch.c_str());
            return 3;
        }
        WhisperLikeConfig cfg = config_whisper_like(probe);
        if (cfg.english_only && opts.language == "pt")
            std::fprintf(stderr,
                "AVISO: este modelo parece ingles-somente (.en) e voce pediu pt — "
                "a transcricao tende a sair errada; use a versao multilíngue.\n");
        if (!backend->load(probe, err)) {
            std::fprintf(stderr, "backend recusou o modelo: %s\n", err.c_str());
            return 4;
        }
    }

    AudioBuffer audio;
    std::string err;
    if (!ler_wav(audio_path, audio, err)) {
        std::fprintf(stderr, "audio invalido: %s\n", err.c_str());
        return 2;
    }
    TranscribeResult r;
    if (!backend->transcribe(audio, opts, r, err)) {
        std::fprintf(stderr, "transcricao falhou: %s\n", err.c_str());
        return 4;
    }
    imprimir_resultado(r, json, opts.timestamps);
    return 0;
}

}  // namespace luna::stt
