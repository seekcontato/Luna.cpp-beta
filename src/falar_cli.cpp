// falar_cli.cpp — CLI da frente C (TTS), integrada ao luna.
// Uso:   luna falar "texto" saida.wav
// Chamado pelo dispatch do src/main.cpp com argv[1] == "falar" (o
// subcomando é pulado aqui embaixo, como na frente separada).
// Opções: --voz masculina|feminina  --tom HZ  --velocidade F
//         --taxa HZ  --fonemas (só mostra a transcrição, não gera áudio)
#include "luna/tts.h"
#include "luna/tts_neural.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace luna::tts {
namespace {

void uso(const char* prog) {
    std::fprintf(stderr,
        "luna falar — texto para fala (TTS formante pt-BR, sem modelo externo)\n"
        "Uso:\n"
        "  %s falar \"texto\" [saida.wav] [--voz masculina|feminina]\n"
        "        [--tom HZ] [--velocidade F] [--taxa HZ] [--fonemas]\n"
        "        [--motor formante|neural|auto] [--modelo-tts voz.onnx]\n"
        "        [--permitir-fallback]  (auto sem neural: formante rotulado)\n"
        "Exemplo:\n"
        "  %s falar \"Olá, eu sou a Luna.\" ola.wav\n"
        "Sem saida.wav, grava em fala.wav. Voz robótica (formante), honesto:\n"
        "não é TTS neural — é leve, offline e roda no A32 sem baixar nada.\n",
        prog, prog);
}

}  // namespace

int cmd_falar(int argc, char** argv) {
    OpcoesFala op;
    std::string texto, saida, modelo_tts;
    bool so_fonemas = false, permitir_fallback = false;
    MotorTTS motor_pref = MotorTTS::Formante;  // padrão: comportamento atual

    int i = 1;
    if (i < argc && std::strcmp(argv[i], "falar") == 0) ++i;  // subcomando
    for (; i < argc; ++i) {
        std::string a = argv[i];
        auto valor = [&](const char* nome) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "erro: %s precisa de um valor\n", nome);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--ajuda" || a == "-h" || a == "--help") { uso(argv[0]); return 0; }
        else if (a == "--fonemas") so_fonemas = true;
        else if (a == "--voz") {
            std::string v = valor("--voz");
            if (v == "feminina" || v == "f") op.tom_hz = 200.0f;
            else if (v == "masculina" || v == "m") op.tom_hz = 115.0f;
            else { std::fprintf(stderr, "erro: --voz masculina|feminina\n"); return 2; }
        }
        else if (a == "--tom") op.tom_hz = static_cast<float>(std::atof(valor("--tom")));
        else if (a == "--velocidade")
            op.velocidade = static_cast<float>(std::atof(valor("--velocidade")));
        else if (a == "--taxa") op.taxa_amostragem = std::atoi(valor("--taxa"));
        else if (a == "--motor") {
            std::string v = valor("--motor");
            if (v == "formante") motor_pref = MotorTTS::Formante;
            else if (v == "neural") motor_pref = MotorTTS::Neural;
            else if (v == "auto") motor_pref = MotorTTS::Auto;
            else { std::fprintf(stderr, "erro: --motor formante|neural|auto\n"); return 2; }
        }
        else if (a == "--modelo-tts") modelo_tts = valor("--modelo-tts");
        else if (a == "--permitir-fallback") permitir_fallback = true;
        else if (!a.empty() && a[0] == '-' && a != "-") {
            std::fprintf(stderr, "erro: opção desconhecida '%s'\n", a.c_str());
            uso(argv[0]);
            return 2;
        }
        else if (texto.empty()) texto = a;
        else if (saida.empty()) saida = a;
        else {  // texto sem aspas: junta as palavras restantes
            texto += " " + saida;
            saida = a;
        }
    }
    if (texto.empty()) { uso(argv[0]); return 2; }

    if (so_fonemas) {
        std::printf("%s\n", luna::tts::texto_para_fonemas(texto).c_str());
        return 0;
    }
    if (saida.empty()) saida = "fala.wav";

    auto criado = luna::tts::criar_sintetizador(motor_pref, modelo_tts,
                                                permitir_fallback);
    if (!criado.motor) {
        std::fprintf(stderr, "erro: %s\n", criado.erro.c_str());
        return 1;  // recusa honesta: nenhum WAV, nenhum robô disfarçado
    }
    if (!criado.aviso.empty())
        std::fprintf(stderr, "aviso: %s\n", criado.aviso.c_str());
    auto audio = criado.motor->sintetizar(texto, op);
    if (audio.amostras.empty()) {
        std::fprintf(stderr, "erro: nada para falar (texto sem letras?)\n");
        return 1;
    }
    std::string erro;
    if (!luna::tts::escrever_wav(saida, audio, &erro)) {
        std::fprintf(stderr, "erro: %s\n", erro.c_str());
        return 1;
    }
    std::printf("%s: %.2f s, %d Hz, rota %s\n", saida.c_str(),
                audio.duracao_segundos(), audio.taxa_amostragem,
                criado.rota.c_str());
    return 0;
}

}  // namespace luna::tts
