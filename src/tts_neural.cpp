// tts_neural.cpp — detecção de modelo Piper, config, fonema->ids, fábrica
// com recusa honesta e backend neural opcional via onnxruntime atrás de
// LUNA_TTS_ONNXRUNTIME (ver tts_neural.h). Sem a flag: nada aqui finge
// síntese neural.
#include "luna/tts_neural.h"

#include "luna/fonemas_piper.h"
#include "luna/trechos_fala.h"
#include "luna/tts_pos.h"

#include <cmath>
#ifdef LUNA_TTS_ONNXRUNTIME
#include <onnxruntime_cxx_api.h>
#endif

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <sys/stat.h>

namespace luna::tts {
namespace {

// ------------------------------------------------- scanner JSON mínimo
// Só o suficiente p/ a config do Piper: objetos, strings (com escapes
// \" \\ \/ \n \uXXXX incl. pares substitutos), números, arrays de números.
// Não é um parser JSON geral e não valida o documento inteiro: procura as
// chaves conhecidas e o objeto phoneme_id_map. Config malformada nos
// campos usados = erro legível, nunca valor inventado.
struct Scanner {
    std::string s;
    size_t i = 0;
    void espacos() {
        while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
    }
    bool consome(char c) {
        espacos();
        if (i < s.size() && s[i] == c) { ++i; return true; }
        return false;
    }
    static void utf8(std::string& out, uint32_t cp) {
        if (cp < 0x80) out += static_cast<char>(cp);
        else if (cp < 0x800) {
            out += static_cast<char>(0xC0 | (cp >> 6));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        } else if (cp < 0x10000) {
            out += static_cast<char>(0xE0 | (cp >> 12));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        } else {
            out += static_cast<char>(0xF0 | (cp >> 18));
            out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        }
    }
    bool hex4(uint32_t& v) {
        if (i + 4 > s.size()) return false;
        v = 0;
        for (int k = 0; k < 4; ++k) {
            char c = s[i++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
            else return false;
        }
        return true;
    }
    bool texto(std::string& out) {
        espacos();
        if (i >= s.size() || s[i] != '"') return false;
        ++i;
        out.clear();
        while (i < s.size()) {
            char c = s[i++];
            if (c == '"') return true;
            if (c != '\\') { out += c; continue; }
            if (i >= s.size()) return false;
            char e = s[i++];
            switch (e) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    uint32_t cp;
                    if (!hex4(cp)) return false;
                    if (cp >= 0xD800 && cp <= 0xDBFF && i + 6 <= s.size() &&
                        s[i] == '\\' && s[i + 1] == 'u') {
                        size_t salva = i;
                        i += 2;
                        uint32_t lo;
                        if (hex4(lo) && lo >= 0xDC00 && lo <= 0xDFFF)
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        else i = salva;
                    }
                    utf8(out, cp);
                    break;
                }
                default: return false;
            }
        }
        return false;
    }
    bool numero(double& out) {
        espacos();
        const char* ini = s.c_str() + i;
        char* fim = nullptr;
        out = std::strtod(ini, &fim);
        if (fim == ini) return false;
        i += static_cast<size_t>(fim - ini);
        return true;
    }
};

// Acha `"chave"` e posiciona o scanner depois do ':' seguinte.
bool achar_chave(Scanner& sc, const char* chave) {
    std::string alvo = std::string("\"") + chave + "\"";
    size_t pos = sc.s.find(alvo);
    if (pos == std::string::npos) return false;
    sc.i = pos + alvo.size();
    return sc.consome(':');
}

bool campo_texto(const std::string& json, const char* chave, std::string& out) {
    Scanner sc{json, 0};
    return achar_chave(sc, chave) && sc.texto(out);
}
bool campo_numero(const std::string& json, const char* chave, double& out) {
    Scanner sc{json, 0};
    return achar_chave(sc, chave) && sc.numero(out);
}

bool arquivo_regular(const std::string& caminho, uint64_t* tamanho) {
    struct stat st {};
    if (::stat(caminho.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return false;
    if (tamanho) *tamanho = static_cast<uint64_t>(st.st_size);
    return true;
}

bool termina_com(const std::string& s, const char* sufixo) {
    size_t n = std::strlen(sufixo);
    return s.size() >= n && s.compare(s.size() - n, n, sufixo) == 0;
}

}  // namespace

bool carregar_config_piper(const std::string& caminho_json, ConfigPiper& config,
                           std::string* erro) {
    auto falha = [&](const std::string& m) {
        if (erro) *erro = m;
        return false;
    };
    std::ifstream in(caminho_json, std::ios::binary);
    if (!in) return falha("não consegui abrir a config '" + caminho_json + "'");
    std::stringstream ss;
    ss << in.rdbuf();
    std::string json = ss.str();
    if (json.empty()) return falha("config vazia: '" + caminho_json + "'");

    ConfigPiper c;
    double v;
    if (!campo_numero(json, "sample_rate", v) || v < 8000 || v > 48000)
        return falha("config sem audio.sample_rate válido (8000..48000)");
    c.taxa_amostragem = static_cast<int>(v);
    campo_texto(json, "quality", c.qualidade);
    campo_texto(json, "voice", c.voz_espeak);
    if (!campo_texto(json, "phoneme_type", c.tipo_fonema))
        c.tipo_fonema = "espeak";  // padrão histórico do Piper
    if (campo_numero(json, "num_speakers", v)) c.num_falantes = std::max(1, (int)v);
    if (campo_numero(json, "noise_scale", v)) c.noise_scale = v;
    if (campo_numero(json, "length_scale", v)) c.length_scale = v;
    if (campo_numero(json, "noise_w", v)) c.noise_w = v;

    // phoneme_id_map: objeto { "fonema": [ids...], ... }
    Scanner sc{json, 0};
    if (!achar_chave(sc, "phoneme_id_map") || !sc.consome('{'))
        return falha("config sem phoneme_id_map (não parece config do Piper)");
    while (true) {
        sc.espacos();
        if (sc.consome('}')) break;
        std::string fonema;
        if (!sc.texto(fonema) || !sc.consome(':') || !sc.consome('['))
            return falha("phoneme_id_map malformado perto da posição " +
                         std::to_string(sc.i));
        std::vector<int> ids;
        while (true) {
            sc.espacos();
            if (sc.consome(']')) break;
            double id;
            if (!sc.numero(id))
                return falha("id não numérico no phoneme_id_map");
            ids.push_back(static_cast<int>(id));
            sc.consome(',');
        }
        if (!ids.empty()) c.mapa_fonema_id[fonema] = ids;
        sc.consome(',');
    }
    if (c.mapa_fonema_id.size() < 10)
        return falha("phoneme_id_map pequeno demais (" +
                     std::to_string(c.mapa_fonema_id.size()) + " fonemas)");
    for (const char* obrigatorio : {"_", "^", "$"})
        if (!c.mapa_fonema_id.count(obrigatorio))
            return falha(std::string("phoneme_id_map sem '") + obrigatorio +
                         "' (pad/BOS/EOS do Piper)");
    config = std::move(c);
    return true;
}

std::vector<int64_t> fonemas_para_ids(const ConfigPiper& config,
                                      const std::string& fonemas_ipa,
                                      int* desconhecidos) {
    if (desconhecidos) *desconhecidos = 0;
    auto it_pad = config.mapa_fonema_id.find("_");
    auto it_bos = config.mapa_fonema_id.find("^");
    auto it_eos = config.mapa_fonema_id.find("$");
    if (it_pad == config.mapa_fonema_id.end() ||
        it_bos == config.mapa_fonema_id.end() ||
        it_eos == config.mapa_fonema_id.end())
        return {};
    const int64_t pad = it_pad->second.front();

    std::vector<int64_t> ids;
    ids.push_back(it_bos->second.front());
    ids.push_back(pad);
    // Varredura UTF-8 com casamento mais longo primeiro: fonemas do espeak
    // podem ser multi-codepoint (ex.: "tʃ", "aɪ" com diacríticos).
    size_t i = 0;
    while (i < fonemas_ipa.size()) {
        size_t melhor = 0;
        const std::vector<int>* melhor_ids = nullptr;
        for (const auto& [fonema, fids] : config.mapa_fonema_id) {
            if (fonema.size() > melhor && fonema.size() <= fonemas_ipa.size() - i &&
                fonemas_ipa.compare(i, fonema.size(), fonema) == 0) {
                melhor = fonema.size();
                melhor_ids = &fids;
            }
        }
        if (!melhor_ids) {
            // pula 1 codepoint UTF-8 e conta como desconhecido
            unsigned char c = static_cast<unsigned char>(fonemas_ipa[i]);
            size_t n = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
            i += std::min(n, fonemas_ipa.size() - i);
            if (desconhecidos) ++*desconhecidos;
            continue;
        }
        for (int id : *melhor_ids) {
            ids.push_back(id);
            ids.push_back(pad);
        }
        i += melhor;
    }
    ids.push_back(it_eos->second.front());
    ids.push_back(pad);
    return ids;
}

InfoModeloTTS detectar_modelo_tts(const std::string& caminho_onnx) {
    InfoModeloTTS info;
    info.caminho_onnx = caminho_onnx;
    info.caminho_config = caminho_onnx + ".json";
    if (caminho_onnx.empty()) {
        info.motivo = "nenhum modelo TTS informado (--modelo-tts)";
        return info;
    }
    if (!termina_com(caminho_onnx, ".onnx")) {
        info.motivo = "'" + caminho_onnx + "' não termina em .onnx";
        return info;
    }
    if (!arquivo_regular(caminho_onnx, &info.tamanho_onnx_bytes)) {
        info.motivo = "modelo não encontrado: '" + caminho_onnx + "'";
        return info;
    }
    // Voz Piper real: low ~15-20 MB, medium ~63 MB. Abaixo de 1 MB é
    // arquivo truncado/errado, não voz.
    if (info.tamanho_onnx_bytes < 1000000) {
        info.motivo = "modelo pequeno demais (" +
                      std::to_string(info.tamanho_onnx_bytes) +
                      " bytes; voz Piper tem dezenas de MB) — download truncado?";
        return info;
    }
    if (!arquivo_regular(info.caminho_config, nullptr)) {
        info.motivo = "falta a config do Piper ao lado do modelo: '" +
                      info.caminho_config + "'";
        return info;
    }
    std::string erro;
    if (!carregar_config_piper(info.caminho_config, info.config, &erro)) {
        info.motivo = erro;
        return info;
    }
    info.valido = true;
    return info;
}

bool backend_neural_disponivel() {
#ifdef LUNA_TTS_ONNXRUNTIME
    return true;
#else
    return false;
#endif
}

std::string motivo_backend_neural_indisponivel() {
    return "backend TTS neural não compilado nesta árvore (build sem "
           "-DLUNA_TTS_ONNXRUNTIME=ON; Termux: pkg install onnxruntime) — "
           "modelo detectado não é modelo rodando";
}

SintetizadorNeural::SintetizadorNeural(std::string caminho_onnx)
    : info_(detectar_modelo_tts(caminho_onnx)) {}

SintetizadorNeural::~SintetizadorNeural() {
#ifdef LUNA_TTS_ONNXRUNTIME
    delete static_cast<Ort::Session*>(sessao_ort_);
#endif
}

bool SintetizadorNeural::disponivel() const {
    return backend_neural_disponivel() && info_.valido;
}

AudioFala SintetizadorNeural::sintetizar(const std::string& texto,
                                         const OpcoesFala& opcoes) {
    // Recusa honesta: amostras vazias + motivo. Nunca devolve formante
    // disfarçado de neural.
    if (!info_.valido) {
        ultimo_erro_ = info_.motivo;
        return AudioFala{};
    }
#ifndef LUNA_TTS_ONNXRUNTIME
    (void)texto; (void)opcoes;
    ultimo_erro_ = motivo_backend_neural_indisponivel();
    return AudioFala{};
#else
    try {
        if (!sessao_ort_) {
            static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "luna-tts");
            Ort::SessionOptions so;
            // 2 threads, nao "todos os nucleos" (0): no celular a
            // sintese roda DURANTE o decode do LLM (chat em streaming)
            // e o ORT com 8 threads disputa CPU com o motor e com o
            // navegador — decode cai, a proxima frase atrasa e o audio
            // trava. Piper medium satura bem antes de 8 threads.
            so.SetIntraOpNumThreads(2);
            so.SetInterOpNumThreads(1);
            sessao_ort_ = new Ort::Session(env, info_.caminho_onnx.c_str(), so);
        }
        auto* sessao = static_cast<Ort::Session*>(sessao_ort_);
        // Texto longo vai em trechos (frase a frase, com pausa): uma
        // sequencia so degrada a prosodia do VITS. pos_processar roda
        // UMA vez no audio inteiro (loudness consistente entre trechos).
        float velocidade = opcoes.velocidade > 0.1f ? opcoes.velocidade : 1.0f;
        std::vector<float> scales = {
            static_cast<float>(info_.config.noise_scale),
            static_cast<float>(info_.config.length_scale / velocidade),
            static_cast<float>(info_.config.noise_w)};
        Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(
            OrtArenaAllocator, OrtMemTypeDefault);
        AudioFala audio;
        audio.taxa_amostragem = info_.config.taxa_amostragem;
        for (const auto& trecho : dividir_em_trechos(texto)) {
            std::string ipa = texto_para_ipa_piper(trecho.texto);
            int desconhecidos = 0;
            std::vector<int64_t> ids =
                fonemas_para_ids(info_.config, ipa, &desconhecidos);
            if (ids.size() < 4) continue;  // trecho so de pontuacao
            int64_t n_ids = static_cast<int64_t>(ids.size());
            std::vector<int64_t> forma_ids = {1, n_ids};
            std::vector<int64_t> forma_len = {1};
            std::vector<int64_t> forma_scales = {3};
            std::vector<Ort::Value> entradas;
            entradas.push_back(Ort::Value::CreateTensor<int64_t>(
                mem, ids.data(), ids.size(), forma_ids.data(), forma_ids.size()));
            entradas.push_back(Ort::Value::CreateTensor<int64_t>(
                mem, &n_ids, 1, forma_len.data(), forma_len.size()));
            entradas.push_back(Ort::Value::CreateTensor<float>(
                mem, scales.data(), scales.size(), forma_scales.data(),
                forma_scales.size()));
            const char* nomes_in[] = {"input", "input_lengths", "scales"};
            const char* nomes_out[] = {"output"};
            auto saidas = sessao->Run(Ort::RunOptions{nullptr}, nomes_in,
                                      entradas.data(), entradas.size(),
                                      nomes_out, 1);
            auto info_saida = saidas[0].GetTensorTypeAndShapeInfo();
            size_t total = info_saida.GetElementCount();
            const float* dados = saidas[0].GetTensorData<float>();
            for (size_t k = 0; k < total; ++k) {
                float v = std::clamp(dados[k], -1.0f, 1.0f);
                audio.amostras.push_back(
                    static_cast<int16_t>(std::lround(v * 32767.0f)));
            }
            // Pausa natural entre frases (silencio curto).
            size_t pausa = (size_t)audio.taxa_amostragem *
                           (size_t)std::max(0, trecho.pausa_ms_depois) / 1000;
            audio.amostras.insert(audio.amostras.end(), pausa, 0);
        }
        if (audio.amostras.empty()) {
            ultimo_erro_ = "texto sem fonemas aproveitáveis p/ a voz Piper";
            return AudioFala{};
        }
        // Mesmo pós-processamento do formante: DC-block + loudness
        // consistente (a saída bruta do faber tem pico ~0,35-0,53).
        pos_processar_fala(audio);
        ultimo_erro_.clear();
        return audio;
    } catch (const std::exception& e) {
        ultimo_erro_ = std::string("onnxruntime: ") + e.what();
        return AudioFala{};
    }
#endif
}

ResultadoCriacaoMotor criar_sintetizador(MotorTTS preferencia,
                                         const std::string& caminho_modelo,
                                         bool permitir_fallback_formante) {
    ResultadoCriacaoMotor r;
    if (preferencia == MotorTTS::Formante) {
        r.motor = std::make_unique<SintetizadorFormante>();
        r.rota = "formante-ptbr";
        return r;
    }
    auto neural = std::make_unique<SintetizadorNeural>(caminho_modelo);
    if (neural->disponivel()) {
        r.motor = std::move(neural);
        r.rota = "piper-vits-onnx";
        return r;
    }
    std::string motivo = !neural->info_modelo().valido
                             ? neural->info_modelo().motivo
                             : motivo_backend_neural_indisponivel();
    if (preferencia == MotorTTS::Neural || !permitir_fallback_formante) {
        r.erro = "TTS neural indisponível: " + motivo;
        return r;
    }
    r.motor = std::make_unique<SintetizadorFormante>();
    r.rota = "formante-ptbr (fallback explicito do auto)";
    r.aviso = "neural indisponível (" + motivo +
              "); usando formante porque o fallback foi permitido";
    return r;
}

}  // namespace luna::tts
