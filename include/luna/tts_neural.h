// luna/tts_neural.h — interface plugável do TTS neural (Piper/VITS ONNX).
//
// Estado honesto (integração 2026-12-23): o backend neural OPCIONAL via
// onnxruntime existe atrás da flag CMake LUNA_TTS_ONNXRUNTIME (padrão OFF:
// build sem dependência nova, recusa honesta). Com a flag ON e a lib
// instalada (VM: tarball oficial; Termux: pkg install onnxruntime), a
// síntese roda de verdade: texto -> luna/fonemas_piper.h -> ids -> grafo
// VITS -> pos_processar_fala(). Provado na VM com pt_BR-faber-medium
// (Whisper local transcreveu; ver RELATORIO-INTEGRACAO-TTS.md). O que
// existe e é testado aqui:
//  - detecção/validação superficial do par de arquivos do Piper
//    (<voz>.onnx + <voz>.onnx.json): existência, tamanho, config legível,
//    taxa de amostragem, tipo de fonema, voz do espeak, nº de falantes;
//  - leitura do phoneme_id_map da config e conversão fonemas -> ids no
//    formato que o grafo VITS do Piper espera (BOS ^, EOS $, pad _
//    intercalado), com contagem de fonemas desconhecidos;
//  - fábrica de motores com RECUSA HONESTA: pedir "neural" sem backend ou
//    sem modelo válido é erro explícito, nunca fallback silencioso para o
//    formante. Fallback só acontece no modo "auto" E com permissão
//    explícita de quem chama, e a rota real vem nomeada no resultado
//    (regra do projeto: rotular a rota de cada resultado).
//
// Executor ONNX em C++ puro (sem dependência) continua sendo o plano de
// longo prazo; o onnxruntime opcional é a ponte medida de hoje.
#pragma once

#include "luna/tts.h"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace luna::tts {

enum class MotorTTS { Formante, Neural, Auto };

// Config do Piper (<voz>.onnx.json), campos que o backend consome.
struct ConfigPiper {
    int taxa_amostragem = 0;        // audio.sample_rate (22050 medium, 16000 low)
    std::string qualidade;          // audio.quality: low|medium|high
    std::string voz_espeak;         // espeak.voice (ex.: "pt-br")
    std::string tipo_fonema;        // phoneme_type: "espeak" | "text"
    int num_falantes = 1;           // num_speakers
    double noise_scale = 0.667;     // inference.*
    double length_scale = 1.0;
    double noise_w = 0.8;
    // phoneme_id_map: fonema (UTF-8, pode ser multi-codepoint) -> ids.
    std::map<std::string, std::vector<int>> mapa_fonema_id;
};

// Lê e valida a config. Retorna false + motivo legível em *erro.
bool carregar_config_piper(const std::string& caminho_json, ConfigPiper& config,
                           std::string* erro = nullptr);

// Converte uma string de fonemas IPA (saída do espeak-ng) nos ids de
// entrada do VITS/Piper: [^, _, f1, _, f2, _, ..., $, _] — BOS/EOS e pad
// intercalado, como o piper faz. Fonema fora do mapa é pulado e contado
// em *desconhecidos (nunca inventa id). Retorna vazio se faltar ^/$/_.
std::vector<int64_t> fonemas_para_ids(const ConfigPiper& config,
                                      const std::string& fonemas_ipa,
                                      int* desconhecidos = nullptr);

// Resultado da detecção de um modelo em disco. "valido" = par de arquivos
// presente e config legível; NÃO significa que o grafo ONNX foi validado
// nem que existe backend capaz de rodá-lo (ver backend_neural_disponivel).
struct InfoModeloTTS {
    bool valido = false;
    std::string caminho_onnx;
    std::string caminho_config;
    uint64_t tamanho_onnx_bytes = 0;
    ConfigPiper config;
    std::string motivo;  // por que não é válido (vazio se válido)
};

InfoModeloTTS detectar_modelo_tts(const std::string& caminho_onnx);

// true só se compilado com LUNA_TTS_ONNXRUNTIME (onnxruntime linkado).
bool backend_neural_disponivel();
std::string motivo_backend_neural_indisponivel();

// Motor neural plugável. Sem backend compilado ou sem modelo válido:
// RECUSA sintetizar com motivo (amostras vazias + ultimo_erro()), em vez
// de fingir voz neural com o formante por baixo.
class SintetizadorNeural : public ISintetizadorFala {
public:
    explicit SintetizadorNeural(std::string caminho_onnx);
    ~SintetizadorNeural() override;
    AudioFala sintetizar(const std::string& texto,
                         const OpcoesFala& opcoes) override;
    const char* nome() const override { return "piper-vits-onnx"; }
    bool disponivel() const;
    const InfoModeloTTS& info_modelo() const { return info_; }
    const std::string& ultimo_erro() const { return ultimo_erro_; }

private:
    InfoModeloTTS info_;
    std::string ultimo_erro_;
    void* sessao_ort_ = nullptr;  // Ort::Session* (só com LUNA_TTS_ONNXRUNTIME)
};

struct ResultadoCriacaoMotor {
    std::unique_ptr<ISintetizadorFala> motor;  // nullptr = recusa (ver erro)
    std::string rota;   // rota REAL: "formante-ptbr" | "piper-vits-onnx" |
                        // "formante-ptbr (fallback explicito do auto)"
    std::string aviso;  // preenchido quando houve fallback permitido
    std::string erro;   // preenchido quando motor == nullptr
};

// Fábrica com rota rotulada:
//  - Formante: sempre o formante (modelo ignorado).
//  - Neural: exige backend + modelo válido; senão recusa (erro), SEM
//    fallback — quem pediu neural não recebe robô disfarçado.
//  - Auto: neural se backend+modelo ok; senão, só cai para o formante se
//    permitir_fallback_formante=true, com rota/aviso dizendo isso.
ResultadoCriacaoMotor criar_sintetizador(MotorTTS preferencia,
                                         const std::string& caminho_modelo,
                                         bool permitir_fallback_formante);

}  // namespace luna::tts
