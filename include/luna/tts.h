// luna/tts.h — saída de áudio texto->fala (TTS) leve, próprio, sem modelo externo.
//
// Frente C (áudio) do Luna.cpp-beta. Sintetizador FORMANTE (estilo Klatt):
// grafema -> fonema (regras do pt-BR) -> fonte glotal/ruído -> ressonadores
// de formantes (F1/F2/F3) -> WAV PCM 16 bits mono.
//
// Honesto: a voz é ROBÓTICA (anos 80, tipo eSpeak/Klatt). Não é TTS neural:
// não há modelo, não há gravação, não há rede. O ganho é rodar em qualquer
// aparelho (A32/Termux) com ~zero RAM além do áudio gerado e zero download.
// A interface ISintetizadorFala é o ponto plugável: um TTS neural futuro
// (ex.: Piper/ONNX, se um dia entrar) implementa a mesma interface e o resto
// (CLI `luna falar`, WAV, testes) não muda.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace luna::tts {

struct OpcoesFala {
    int   taxa_amostragem = 22050;  // Hz; 22050 chega p/ formante e pesa metade de 44100
    float tom_hz          = 115.0f; // F0 base (voz "masculina"); ~200 = "feminina"
    float velocidade      = 1.0f;   // 1.0 normal; 1.5 = 50% mais rápido; 0.7 = mais devagar
};

struct AudioFala {
    int taxa_amostragem = 22050;
    std::vector<int16_t> amostras;  // PCM mono 16 bits
    double duracao_segundos() const {
        return taxa_amostragem > 0
                   ? static_cast<double>(amostras.size()) / taxa_amostragem
                   : 0.0;
    }
};

// Ponto plugável: qualquer motor de fala (formante hoje, neural amanhã)
// entrega texto -> AudioFala. Quem chama não sabe qual motor é.
class ISintetizadorFala {
public:
    virtual ~ISintetizadorFala() = default;
    virtual AudioFala sintetizar(const std::string& texto,
                                 const OpcoesFala& opcoes) = 0;
    virtual const char* nome() const = 0;  // ex.: "formante-ptbr"
};

// Motor atual: formante/grapheme pt-BR, 100% código próprio, sem dados externos.
class SintetizadorFormante : public ISintetizadorFala {
public:
    AudioFala sintetizar(const std::string& texto,
                         const OpcoesFala& opcoes) override;
    const char* nome() const override { return "formante-ptbr"; }
};

// Conveniência: usa o SintetizadorFormante.
AudioFala sintetizar_fala(const std::string& texto,
                          const OpcoesFala& opcoes = {});

// Debug/teste: mostra a transcrição fonética (IPA simplificado) que as regras
// grafema->fonema produzem. Ex.: "casa" -> "ˈkazɐ", "chave" -> "ˈʃavi".
// Vogal tônica vem marcada com ˈ antes da sílaba (aproximação: antes da vogal).
std::string texto_para_fonemas(const std::string& texto);

// Escreve WAV PCM 16 bits mono (RIFF/fmt/data). Retorna false + erro legível.
bool escrever_wav(const std::string& caminho, const AudioFala& audio,
                  std::string* erro = nullptr);

// CLI `luna falar "texto" [saida.wav]` (src/falar_cli.cpp).
// argc/argv do processo inteiro: argv[1] == "falar".
int cmd_falar(int argc, char** argv);

}  // namespace luna::tts
