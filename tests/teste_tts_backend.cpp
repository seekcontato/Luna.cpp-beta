// teste_tts_backend.cpp — frente TTS neural: detecção Piper, recusa
// honesta, fonema->ids e pós-processamento medido (antes/depois).
#include "luna/tts.h"
#include "luna/tts_neural.h"
#include "luna/fonemas_piper.h"
#include "luna/tts_pos.h"
#include "luna/trechos_fala.h"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>

static int passaram = 0, falharam = 0;
#define CHECA(cond, nome)                                                     \
    do {                                                                      \
        if (cond) { ++passaram; std::printf("ok   %s\n", nome); }             \
        else { ++falharam; std::printf("FALHOU %s (linha %d)\n", nome, __LINE__); } \
    } while (0)

static bool contem(const std::string& s, const char* trecho) {
    return s.find(trecho) != std::string::npos;
}

// Config sintética no formato real do Piper (campos do pt_BR-faber-medium,
// mapa reduzido mas com pad/BOS/EOS e fonema multi-codepoint).
static const char* kConfigSintetica = R"JSON({
  "audio": {"sample_rate": 22050, "quality": "medium"},
  "espeak": {"voice": "pt-br"},
  "inference": {"noise_scale": 0.667, "length_scale": 1, "noise_w": 0.8},
  "phoneme_type": "espeak",
  "phoneme_map": {},
  "phoneme_id_map": {
    "_": [0], "^": [1], "$": [2], " ": [3], "ˈ": [4],
    "a": [10], "e": [11], "i": [12], "o": [13], "u": [14],
    "k": [20], "s": [21], "z": [22], "ʃ": [23], "tʃ": [24],
    "ɐ": [15], "ã": [16], "w": [25], "j": [26], "ɾ": [27]
  },
  "num_speakers": 1
})JSON";

int main() {
    using namespace luna::tts;

    // ---- config Piper sintética em disco (par .onnx + .onnx.json)
    const std::string onnx = "teste_voz_sintetica.onnx";
    {
        std::ofstream f(onnx, std::ios::binary);
        std::string lixo(2'000'000, '\0');  // tamanho plausível, conteúdo não
        f << lixo;
        std::ofstream j(onnx + ".json");
        j << kConfigSintetica;
    }
    ConfigPiper cfg;
    std::string erro;
    CHECA(carregar_config_piper(onnx + ".json", cfg, &erro), "config piper carrega");
    CHECA(cfg.taxa_amostragem == 22050, "config: sample_rate 22050");
    CHECA(cfg.voz_espeak == "pt-br", "config: espeak voice pt-br");
    CHECA(cfg.tipo_fonema == "espeak", "config: phoneme_type espeak");
    CHECA(cfg.mapa_fonema_id.size() == 20, "config: phoneme_id_map lido inteiro");
    CHECA(std::abs(cfg.noise_scale - 0.667) < 1e-9, "config: noise_scale");

    // ---- fonema -> ids (BOS, pad intercalado, EOS; casamento mais longo)
    int desc = -1;
    auto ids = fonemas_para_ids(cfg, "ˈkazɐ", &desc);
    CHECA(desc == 0, "ids: nenhum desconhecido em kazɐ");
    CHECA(ids.size() == 14 && ids.front() == 1 && ids[1] == 0 &&
              ids[ids.size() - 2] == 2 && ids.back() == 0,
          "ids: BOS ^ ... EOS $ com pad intercalado");
    auto ids_tch = fonemas_para_ids(cfg, "tʃi", &desc);
    CHECA(ids_tch.size() == 8 && ids_tch[2] == 24,
          "ids: tʃ casa como UM fonema (mais longo primeiro)");
    auto ids_desc = fonemas_para_ids(cfg, "kaΩa", &desc);
    CHECA(desc == 1 && !ids_desc.empty(),
          "ids: fonema fora do mapa pulado e contado, sem inventar id");

    // ---- detecção de modelo
    auto info = detectar_modelo_tts(onnx);
    CHECA(info.valido, "detectar: par onnx+json sintético é válido");
    CHECA(info.tamanho_onnx_bytes == 2000000, "detectar: tamanho lido");
    CHECA(!detectar_modelo_tts("").valido, "detectar: caminho vazio recusado");
    CHECA(!detectar_modelo_tts("voz.wav").valido, "detectar: não-.onnx recusado");
    CHECA(contem(detectar_modelo_tts("nao_existe.onnx").motivo, "não encontrado"),
          "detectar: arquivo ausente com motivo");
    {
        std::ofstream f("teste_pequeno.onnx", std::ios::binary);
        f << "curto";
    }
    CHECA(contem(detectar_modelo_tts("teste_pequeno.onnx").motivo, "pequeno"),
          "detectar: .onnx truncado recusado pelo tamanho");
    {
        std::ofstream f("teste_sem_config.onnx", std::ios::binary);
        f << std::string(2'000'000, '\0');
    }
    CHECA(contem(detectar_modelo_tts("teste_sem_config.onnx").motivo, "config"),
          "detectar: sem .onnx.json ao lado recusado");

    // ---- fonemizador Piper (porte do fonemizar.py validado com Whisper):
    // ˈ pre-vogal, coda nasal mantida, ditongo ɪ/ʊ — igual ao prototipo.
    CHECA(texto_para_ipa_piper("casa") == "kˈazɐ", "fonemas piper: casa");
    CHECA(texto_para_ipa_piper("vento") == "vˈẽntʊ", "fonemas piper: vento (ancora espeak)");
    CHECA(texto_para_ipa_piper("Oi, mundo!") == "ˈoɪ, mˈũndʊ!",
          "fonemas piper: oi mundo (ancora espeak)");
    CHECA(texto_para_ipa_piper("Olá Sergio, eu sou a Luna.") ==
              "olˈa sˈɛɾʒiʊ, ˈeʊ sˈoʊ ɐ lˈunɐ.",
          "fonemas piper: frase de prova 1 (Sergio com e aberto, medido)");
    // Chunking: frases curtas juntam, abreviatura/decimal nao cortam.
    CHECA(luna::tts::dividir_em_trechos("Oi. Tudo bem?").size() == 1,
          "trechos: frases curtas vizinhas juntam");
    CHECA(luna::tts::dividir_em_trechos(
              "O Sr. Silva chegou às 14:30, trouxeram o relatório etc. e foram embora.")
                  .size() == 1,
          "trechos: abreviatura nao corta");
    {
        auto tr = luna::tts::dividir_em_trechos(
            "Olá Sergio, eu sou a Luna. Hoje está fazendo um dia muito bonito e eu "
            "queria te contar uma coisa importante sobre o projeto. Você quer ouvir "
            "agora ou depois do café?");
        CHECA(tr.size() >= 2 && tr[0].pausa_ms_depois > 0,
              "trechos: paragrafo quebra com pausa entre frases");
    }
    CHECA(texto_para_ipa_piper("Hoje está fazendo um dia muito bonito.") ==
              "ˈoʒi estˈa fɐzˈẽndʊ ũn dʒˈiɐ mˈũɪ̃tʊ bonˈitʊ.",
          "fonemas piper: frase de prova 2 igual ao Python");
    CHECA(texto_para_ipa_piper("O gato bebe água e o cachorro corre no quintal.") ==
              "ʊ ɡˈatʊ bˈebi ˈaɡwɐ i ʊ kɐʃˈoxʊ kˈoxi nʊ kĩntˈaʊ.",
          "fonemas piper: bateria 2 igual ao Python");
    CHECA(texto_para_ipa_piper("eu tenho 3 gatos") ==
              "ˈeʊ tˈeɲʊ tɾˈes ɡˈatʊs", "fonemas piper: numero por extenso");

    // ---- backend neural: com flag ON sintetiza (modelo sintetico de zeros
    // falha no grafo, com erro do onnxruntime); sem flag, recusa honesta.
    SintetizadorNeural neural(onnx);
    if (backend_neural_disponivel()) {
        CHECA(neural.disponivel(), "backend neural: compilado com onnxruntime");
        auto recusado = neural.sintetizar("Olá", {});
        CHECA(recusado.amostras.empty() && !neural.ultimo_erro().empty(),
              "neural: modelo de zeros falha com erro, sem fingir audio");
    } else {
        CHECA(!neural.disponivel(), "backend neural: indisponível sem a flag (honesto)");
        auto recusado = neural.sintetizar("Olá", {});
        CHECA(recusado.amostras.empty(), "neural recusa: sem amostras, sem fingir");
        CHECA(contem(neural.ultimo_erro(), "LUNA_TTS_ONNXRUNTIME"),
              "neural recusa: motivo nomeia a flag que falta");
    }

    // ---- fábrica: rotas rotuladas, fallback nunca silencioso
    auto f_formante = criar_sintetizador(MotorTTS::Formante, "", false);
    CHECA(f_formante.motor && f_formante.rota == "formante-ptbr",
          "fabrica formante: rota formante-ptbr");
    if (backend_neural_disponivel()) {
        auto f_neural = criar_sintetizador(MotorTTS::Neural, onnx, true);
        CHECA(f_neural.motor && f_neural.rota == "piper-vits-onnx",
              "fabrica neural: rota piper-vits-onnx com backend compilado");
        auto f_auto = criar_sintetizador(MotorTTS::Auto, onnx, false);
        CHECA(f_auto.motor && f_auto.rota == "piper-vits-onnx",
              "fabrica auto: neural direto, sem fallback");
    } else {
        auto f_neural = criar_sintetizador(MotorTTS::Neural, onnx, true);
        CHECA(!f_neural.motor && contem(f_neural.erro, "indisponível"),
              "fabrica neural: recusa mesmo com fallback permitido (pediu neural)");
        auto f_auto_sem = criar_sintetizador(MotorTTS::Auto, onnx, false);
        CHECA(!f_auto_sem.motor, "fabrica auto sem permissão: recusa, sem fallback calado");
        auto f_auto_com = criar_sintetizador(MotorTTS::Auto, onnx, true);
        CHECA(f_auto_com.motor && contem(f_auto_com.rota, "fallback") &&
                  !f_auto_com.aviso.empty(),
              "fabrica auto com permissão: formante com rota/aviso de fallback");
        auto audio_fb = f_auto_com.motor->sintetizar("Olá, eu sou a Luna.", {});
        CHECA(!audio_fb.amostras.empty(), "fallback formante sintetiza de verdade");
    }

    // ---- pós-processamento medido (o bug de volume/DC do formante).
    // Na arvore integrada a sintese do formante JA sai pos-processada
    // (patch 0001), entao o "antes" aqui ja vem corrigido (dispersao
    // ~1,07x; antes da integracao era 1,82x) e a 2a passada nao pode piorar.
    std::printf("\n-- medição sintese (ja pos-processada) + 2a passada --\n");
    struct Caso { const char* rotulo; const char* texto; };
    const Caso casos[] = {
        {"ola", "Olá, eu sou a Luna."},
        {"longa", "Olá, eu sou a Luna e consigo falar em português brasileiro "
                  "usando apenas código próprio, sem nenhum modelo externo."},
        {"oi", "oi"},
        {"vogal sustentada", "aaaaaaaaaa"},
        {"fricativas", "ssss chacha xaxim sucesso"},
        {"pergunta", "Você tem 25 anos e 3 gatos?"},
    };
    double ativo_min_antes = 1e9, ativo_max_antes = 0;
    double ativo_min_depois = 1e9, ativo_max_depois = 0;
    for (const auto& caso : casos) {
        auto audio = sintetizar_fala(caso.texto);
        auto r = pos_processar_fala(audio);
        std::printf("%-18s antes RMS=%.3f ativo=%.3f pico=%.3f DC=%+.4f | "
                    "depois RMS=%.3f ativo=%.3f pico=%.3f DC=%+.4f ganho=%.2f clip=%d\n",
                    caso.rotulo, r.antes.rms, r.antes.rms_ativo, r.antes.pico,
                    r.antes.dc, r.depois.rms, r.depois.rms_ativo, r.depois.pico,
                    r.depois.dc, r.ganho_aplicado, r.depois.amostras_clipadas);
        CHECA(r.mexeu, "pos: mexeu em fala de verdade");
        CHECA(r.depois.pico <= 0.89 + 1e-9, "pos: pico dentro do teto 0,89");
        CHECA(r.depois.amostras_clipadas == 0, "pos: zero clipping");
        CHECA(std::abs(r.depois.dc) < 0.002, "pos: DC removido");
        ativo_min_antes = std::min(ativo_min_antes, r.antes.rms_ativo);
        ativo_max_antes = std::max(ativo_max_antes, r.antes.rms_ativo);
        ativo_min_depois = std::min(ativo_min_depois, r.depois.rms_ativo);
        ativo_max_depois = std::max(ativo_max_depois, r.depois.rms_ativo);
    }
    std::printf("dispersão RMS ativo entre frases: antes %.2fx -> depois %.2fx\n",
                ativo_max_antes / ativo_min_antes,
                ativo_max_depois / ativo_min_depois);
    CHECA(ativo_max_antes / ativo_min_antes < 1.35,
          "pos: sintese ja sai com volume consistente entre frases");
    CHECA(ativo_max_depois / ativo_min_depois <=
              ativo_max_antes / ativo_min_antes + 0.02,
          "pos: segunda passada nao piora a dispersao");
    CHECA(ativo_max_depois / ativo_min_depois < 1.35,
          "pos: dispersão de loudness abaixo de 1,35x");

    // silêncio não é amplificado; vazio não crasha
    AudioFala silencio;
    silencio.amostras.assign(22050, 0);
    auto r_sil = pos_processar_fala(silencio);
    CHECA(!r_sil.mexeu && r_sil.ganho_aplicado == 1.0,
          "pos: silêncio intacto (não amplifica fundo)");
    AudioFala vazio;
    CHECA(!pos_processar_fala(vazio).mexeu, "pos: áudio vazio sem crash");
    // ruído baixinho contínuo: ganho limitado, pico respeitado
    AudioFala ruido;
    ruido.amostras.resize(22050);
    uint32_t estado = 42;
    for (auto& s : ruido.amostras) {
        estado = estado * 1664525u + 1013904223u;
        s = static_cast<int16_t>((static_cast<int>((estado >> 16) & 0xFF) - 128) * 4);
    }
    auto r_ruido = pos_processar_fala(ruido);
    CHECA(r_ruido.depois.pico <= 0.89 + 1e-9 && r_ruido.ganho_aplicado <= 4.0,
          "pos: ruído baixo com ganho/piso limitados");

    std::remove(onnx.c_str());
    std::remove((onnx + ".json").c_str());
    std::remove("teste_pequeno.onnx");
    std::remove("teste_sem_config.onnx");
    std::printf("\n%d passaram, %d falharam\n", passaram, falharam);
    return falharam == 0 ? 0 : 1;
}
