#pragma once
// -----------------------------------------------------------------------------
// Transcrição (speech-to-text) plugável — Frente B, Luna.cpp-beta.
//
// Desenho em uma frase: áudio -> [frontend: WAV 16 kHz mono + log-mel]
//   -> [encoder do backend] -> vetores (frames x dim)
//   -> [decoder do backend] -> tokens de texto -> segmentos com tempo.
//
// O que este arquivo É:
//   - a interface que um backend de transcrição implementa
//     (ITranscriptionBackend), no mesmo espírito de IArchBackend
//     (backend.h) e VisionEncoder (vision.h): uma peça, uma função,
//     sinais entre peças, nada de texto pronto;
//   - o registro de arquiteturas de STT reconhecidas, com a mesma
//     regra de honestidade da tabela de famílias do backend.h:
//     arquitetura reconhecida SEM backend é recusada com o motivo em
//     pt-BR, nunca cai num backend errado nem inventa transcrição;
//   - a sonda (probe) de um arquivo de modelo: lê só o cabeçalho
//     GGUF (metadados + inventário de tensores, sem mapear pesos),
//     classifica a arquitetura e diz se há backend para ela.
//
// O que este arquivo NÃO é (ainda):
//   - NÃO há backend Whisper de verdade neste build. "whisper" está
//     registrado como reconhecido-sem-backend: o CLI recusa com o
//     motivo. Quem implementar o encoder/decoder Whisper registra o
//     backend em transcricao.cpp e a recusa some — nada mais muda.
//   - O backend sintético (arch "luna-sintetico") existe só para
//     testar a interface de ponta a ponta sem modelo. Ele NÃO
//     transcreve fala: gera tokens marcados como sintéticos a partir
//     da energia do áudio. Só é alcançável com pedido explícito
//     (--sintetico no CLI) e avisa no stderr. Nunca é escolhido
//     automaticamente para um arquivo de modelo real.
//
// Por que interface separada do IArchBackend: um modelo de
// transcrição não é um LLM causal. O encoder consome mel (não
// tokens), o decoder faz cross-attention sobre os frames do encoder
// e o vocabulário/tokens especiais (<|sot|>, <|pt|>, timestamps) são
// do modelo de STT, não do LLM do luna. Misturar os dois no mesmo
// backend esconderia exatamente a fronteira que o Sergio quer
// visível (quebra-cabeça: cada peça com sua função). A saída desta
// peça é texto + segmentos; quem quiser, alimenta o texto no LLM
// como prompt normal — as peças conversam por sinal (texto), não
// por dentro uma da outra.
//
// Formato de modelo: GGUF, como o resto do luna. Atenção honesta:
// NÃO existe um padrão oficial único de "Whisper em GGUF".
//   - O whisper.cpp clássico usa o formato ggml antigo (.bin,
//     ggml-tiny-q5_1.bin etc.), que NÃO é GGUF.
//   - Conversões GGUF de Whisper que circulam (transcribe.cpp,
//     orangu e outras) usam general.architecture="whisper", mas as
//     chaves de metadados e os nomes de tensores variam entre
//     conversores (whisper.*, stt.*, audio.*/blk.*, encoder.*...).
// Por isso a sonda aceita apelidos (aliases) de chaves, inventaria
// os prefixos de tensores e um backend futuro deve declarar qual
// layout aceita — layout diferente do esperado é recusa com motivo,
// não tentativa silenciosa. As chaves canônicas propostas para o
// luna estão documentadas em DESENHO.md desta frente.
// -----------------------------------------------------------------------------
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace luna {
namespace stt {

// ----------------------------- áudio ---------------------------------------

// Áudio já normalizado para o que os encoders de STT esperam:
// mono, float em [-1, 1]. A taxa alvo é a do modelo (Whisper: 16 kHz);
// ler_wav() entrega na taxa do arquivo e reamostrar() converte.
struct AudioBuffer {
    int sample_rate = 0;            // Hz; 0 = vazio
    std::vector<float> samples;     // mono, [-1, 1]
    double duracao_s() const {
        return sample_rate > 0 ? (double)samples.size() / sample_rate : 0.0;
    }
};

// Lê um WAV (PCM 8/16/24/32 bits ou float32, qualquer nº de canais;
// canais são misturados para mono). Outros formatos (mp3/ogg/m4a)
// são recusados com o motivo — decodificar esses formatos é outra
// peça, não escondida aqui dentro.
bool ler_wav(const std::string& path, AudioBuffer& out, std::string& err);

// Reamostragem linear para `alvo_hz` (suficiente para fala em
// 16 kHz; não é um resampler de estúdio). Sem efeito se já estiver
// na taxa alvo. Devolve false com motivo para taxa inválida.
bool reamostrar(AudioBuffer& a, int alvo_hz, std::string& err);

// --------------------------- frontend mel ----------------------------------

// Parâmetros do log-mel estilo Whisper: janela de 25 ms (400 amostras
// a 16 kHz), salto de 10 ms (160), FFT de 512 (zero-pad), 80 bandas
// mel (128 no large-v3), log10 com piso dinâmico igual ao do Whisper
// (max - 8, depois (x + 4) / 4).
struct MelParams {
    int sample_rate = 16000;
    int n_fft = 400;       // janela (amostras)
    int hop = 160;         // salto entre frames
    int n_mels = 80;       // bandas mel
    float f_min = 0.0f;
    float f_max = 8000.0f; // Nyquist a 16 kHz
};

struct MelSpectrogram {
    int n_frames = 0;
    int n_mels = 0;
    int hop = 160;
    int sample_rate = 16000;
    // [frame * n_mels + banda], já normalizado como o Whisper espera.
    std::vector<float> data;
    double frame_inicio_s(int frame) const {
        return sample_rate > 0 ? (double)frame * hop / sample_rate : 0.0;
    }
};

// Calcula o log-mel. O áudio precisa estar em params.sample_rate
// (use reamostrar antes); taxa diferente é recusa com motivo, para
// nunca alimentar o encoder com mel na escala errada em silêncio.
bool log_mel(const AudioBuffer& a, const MelParams& p,
             MelSpectrogram& out, std::string& err);

// ------------------------- opções e resultado ------------------------------

struct TranscribeOptions {
    std::string language = "pt";   // ISO 639-1; "" = detectar (se o backend souber)
    bool translate = false;        // traduzir para inglês (Whisper); padrão: transcrever
    bool timestamps = true;        // pedir tempos por segmento
    int max_tokens = 448;          // teto de tokens do decoder por janela
    int beam_size = 1;             // 1 = greedy (o padrão honesto p/ A32)
    float temperature = 0.0f;      // 0 = greedy determinístico
    int threads = 0;               // 0 = padrão do backend
    std::string prompt;            // prompt inicial opcional (contexto/vocabulário)
    // Janela com prob. de não-fala (token <|nospeech|> do Whisper)
    // acima disto é descartada como silêncio/ruído em vez de virar
    // "[MÚSICA DE FUNDO]" inventado. 1.0 = desligado. Padrão 0.6,
    // o mesmo do Whisper original.
    float no_speech_threshold = 0.6f;
    // Qualidade mínima aceita sem retry: abaixo disto (logprob médio
    // dos tokens) ou com compressão acima do teto, o backend pode
    // repetir a janela com temperatura maior (fallback), se ligado.
    float logprob_threshold = -1.0f;
    float compression_ratio_threshold = 2.4f;
    bool temperature_fallback = true;  // retry 0.2/0.4/0.6 se qualidade ruim
    // Portão de energia: janela com RMS E pico abaixo destes dBFS é
    // silêncio digital (mic mudo/arquivo vazio) e nem roda o encoder.
    // Limiar bem baixo de propósito: o frontend mel do Whisper é
    // relativo ao máximo, então fala limpa a -68 dBFS ainda
    // transcreve (medido) — energia NÃO separa fala fraca de ruído;
    // quem separa é o no_speech. -200 = desligado.
    float vad_rms_db = -75.0f;
    float vad_peak_db = -65.0f;
    // Não-fala não vira texto: suprime no decoder os tokens de
    // colchete/nota musical ("[música]", "♪" — o suppress_tokens do
    // Whisper original, que faltava aqui) e remove tags de não-fala
    // do texto montado (filtrar_nao_fala). Medido no base q5_1:
    // música pura gerava "[música]" com p_no_speech 0,525 — abaixo
    // do portão 0,6, ou seja, o portão sozinho não segura. Desligar
    // só p/ transcrever legenda com tags de propósito.
    bool suprimir_nao_fala = true;
    // Rejeição final da janela (depois do retry de temperatura —
    // escolher "o melhor mesmo ruim" sem rejeitar foi o que deixou
    // alucinação em inglês passar na ligação): com idioma FORÇADO,
    // janela cuja prob. do idioma forçado ficar abaixo disto E com
    // avg_logprob abaixo de rejeicao_logprob é descartada como
    // não-fala (texto vazio -> quem chama trata como sem_fala).
    // Medido: fala pt real, mesmo a SNR -5 dB, fica com prob. pt
    // >= 0,83 e avg_logprob >= -0,62; "[música]"/alucinação ficam
    // com prob. pt <= 0,04 e avg_logprob <= -0,83. 0 = desligado.
    float min_language_prob = 0.05f;
    float rejeicao_logprob = -0.7f;
};

// Valida as opções antes de qualquer backend rodar. Devolve "" se
// estiver tudo bem, ou o motivo em pt-BR.
std::string validar_opcoes(const TranscribeOptions& o);

struct Segment {
    double t0_s = 0.0;             // início no áudio original
    double t1_s = 0.0;             // fim (>= t0_s)
    std::string text;              // texto do segmento (utf-8)
    std::vector<int32_t> tokens;   // tokens do decoder que geraram o texto
    float avg_logprob = 0.0f;      // confiança média (0 = backend não informa)
    float no_speech_prob = 0.0f;   // prob. de não ser fala (0 = não informa)
    float compression_ratio = 0.0f;  // repetição do texto (0 = não informa)
};

struct TranscribeResult {
    std::string text;              // transcrição completa
    std::string language;          // idioma usado/detectado ("pt", ...)
    float language_prob = 0.0f;    // prob. do idioma (0 = não informado/fixo)
    float no_speech_prob = 0.0f;   // maior prob. de não-fala entre as janelas
    float avg_logprob = 0.0f;      // menor avg_logprob entre as janelas com texto
    std::vector<Segment> segments;
    std::vector<int32_t> tokens;   // todos os tokens gerados, em ordem
    bool synthetic = false;        // true SÓ no backend sintético de teste
};

// Energia do áudio em dBFS (0 = fundo de escala). Vazio/silêncio
// digital devolve -200. Usado pelo portão de silêncio e p/ diagnóstico.
struct AudioEnergy {
    double rms_db = -200.0;
    double peak_db = -200.0;
};
AudioEnergy energia_audio(const AudioBuffer& a);

// Razão de compressão do texto (bytes / bytes comprimidos, estimativa
// LZ77 própria, sem zlib): texto repetitivo/loop do decoder passa de
// ~2.4, texto normal fica bem abaixo. É o sinal que o Whisper
// original usa pra disparar o fallback de temperatura.
float razao_compressao(const std::string& texto);

// Remove tags de não-fala do texto transcrito: "[música]",
// "[MÚSICA DE FUNDO]", "(risos)", "[music]", "♪" solto etc. Só cai
// o trecho entre colchetes/parênteses cujo conteúdo normalizado
// (minúsculas, sem acento) é um marcador conhecido de não-fala —
// fala real ao redor fica ("oi [música] tudo bem" -> "oi tudo
// bem"), e colchete com conteúdo qualquer ("[capítulo 2]") fica.
// Texto que é só tag vira "" (quem chama trata como sem fala).
// Função pura: serve, CLI e testes usam a mesma.
std::string filtrar_nao_fala(const std::string& texto);

// Saída do encoder: a fronteira encoder -> decoder. Um backend pode
// expor só transcribe(), mas a interface pede as duas metades
// separadas para a peça ser testável e reutilizável (ex.: reusar o
// encoder para embeddings de áudio depois, como o `luna embed`).
struct EncodedAudio {
    int n_frames = 0;              // posições temporais do encoder
    int dim = 0;                   // dimensão de cada vetor
    double segundos_por_frame = 0.0;
    std::vector<float> data;       // [frame * dim + d]
};

// --------------------------- sonda do modelo -------------------------------

// O que a sonda leu do arquivo, sem carregar pesos. É o equivalente
// STT do MmprojInfo (mmproj.h): validar e diagnosticar antes de
// tentar rodar qualquer coisa.
struct ModelProbe {
    std::string path;
    bool is_gguf = false;          // magic GGUF + cabeçalho legível
    bool is_legacy_ggml = false;   // .bin do whisper.cpp antigo (não é GGUF)
    uint32_t gguf_version = 0;
    uint64_t file_bytes = 0;
    std::string arch;              // general.architecture ("" se ausente)
    std::string name;              // general.name ("" se ausente)
    std::unordered_map<std::string, std::string> meta_str;
    std::unordered_map<std::string, int64_t> meta_int;
    std::vector<std::string> tensor_names;
    // Inventário por prefixo ("encoder", "decoder", "audio", "blk",
    // "model", ...): é assim que um backend confere o layout.
    std::unordered_map<std::string, int> tensor_prefix_counts;
    std::vector<std::string> problems;  // pt-BR; vazio = sonda limpa

    int64_t meta_int_or(const std::string& k, int64_t def) const {
        auto it = meta_int.find(k);
        return it == meta_int.end() ? def : it->second;
    }
    // Primeiro valor presente entre apelidos de uma mesma chave.
    int64_t meta_int_alias(std::initializer_list<const char*> keys,
                           int64_t def) const {
        for (const char* k : keys) {
            auto it = meta_int.find(k);
            if (it != meta_int.end()) return it->second;
        }
        return def;
    }
};

// Lê só o cabeçalho do arquivo (metadados + nomes/dims de tensores).
// Devolve false (err em pt-BR) quando o arquivo não existe, não é
// GGUF nem ggml legado reconhecível, ou o cabeçalho está truncado/
// corrompido. Quando é GGUF mas tem problemas (sem arch, etc.),
// devolve true e os problemas vão em out.problems.
bool sondar_modelo(const std::string& path, ModelProbe& out, std::string& err);

// Configuração whisper-like extraída da sonda, aceitando os apelidos
// de chaves dos conversores conhecidos. Campos 0 = não declarado.
struct WhisperLikeConfig {
    int encoder_layers = 0, encoder_dim = 0, encoder_heads = 0;
    int decoder_layers = 0, decoder_dim = 0, decoder_heads = 0;
    int mel_bins = 0;              // 80 (tiny..medium) ou 128 (large-v3)
    int audio_ctx = 0;             // frames do encoder (Whisper: 1500)
    int text_ctx = 0;              // tokens do decoder (Whisper: 448)
    int vocab_size = 0;
    int sample_rate = 16000;
    bool english_only = false;     // declarado ou inferido do nome (.en)
};
WhisperLikeConfig config_whisper_like(const ModelProbe& p);

// -------------------- registro de arquiteturas -----------------------------
//
// Mesma regra do backend.h: família reconhecida sem backend é
// recusada COM O MOTIVO; desconhecida também, dizendo quais são as
// reconhecidas. Arquitetura de LLM (qwen2, lfm2...) num comando de
// transcrição é recusa explícita: "isto é um modelo de linguagem,
// não transcreve áudio" — nunca tentar rodar como STT.

enum class SttSupport { Supported, RecognizedNoBackend, Unknown, NotStt };

struct SttFamilyDef {
    const char* match;    // general.architecture como aparece no GGUF
    const char* family;   // família canônica
    const char* backend;  // nome do backend registrado, ou nullptr
    const char* note;     // motivo em pt-BR quando não há backend
};

const SttFamilyDef* stt_family_defs(size_t& n_out);
const SttFamilyDef* find_stt_family(const std::string& arch);
SttSupport stt_support(const std::string& arch);
// Mensagem pronta em pt-BR para mostrar ao usuário. Vazia se suportada.
std::string stt_support_message(const std::string& arch);
std::vector<std::string> stt_supported_families();
std::vector<std::string> stt_recognized_families();

// ------------------------------ backend ------------------------------------

class ITranscriptionBackend {
public:
    virtual ~ITranscriptionBackend() = default;

    virtual const char* name() const = 0;   // "whisper", "sintetico", ...
    virtual const char* arch() const = 0;   // general.architecture que aceita
    // true só no backend sintético de teste. O CLI avisa e marca a
    // saída; um backend de verdade devolve false (padrão).
    virtual bool synthetic() const { return false; }

    // Valida a sonda (arch, layout de tensores, dims) e prepara o
    // backend. `probe.path` é o arquivo de onde mapear os pesos.
    // Recusa = false + motivo em pt-BR em `err`.
    virtual bool load(const ModelProbe& probe, std::string& err) = 0;

    virtual int sample_rate() const { return 16000; }
    virtual MelParams mel_params() const { return MelParams{}; }
    virtual bool supports_language(const std::string& lang) const {
        (void)lang; return true;
    }
    virtual bool supports_timestamps() const { return true; }

    // Metade 1: mel -> vetores do encoder.
    virtual bool encode(const MelSpectrogram& mel, EncodedAudio& out,
                        std::string& err) = 0;
    // Metade 2: vetores do encoder -> tokens/texto. `on_token`, se
    // dado, é chamado a cada token gerado (streaming p/ CLI/serve).
    virtual bool decode(const EncodedAudio& enc, const TranscribeOptions& opts,
                        TranscribeResult& out, std::string& err,
                        const std::function<void(int32_t)>& on_token = nullptr) = 0;

    // Pipeline completo (padrão): valida opções/idioma, reamostra se
    // preciso, mel, encode, decode. Backends podem sobrescrever,
    // mas o padrão mantém o comportamento honesto num lugar só.
    virtual bool transcribe(const AudioBuffer& audio,
                            const TranscribeOptions& opts,
                            TranscribeResult& out, std::string& err,
                            const std::function<void(int32_t)>& on_token = nullptr);
};

// Cria o backend da arquitetura, ou nullptr se não há backend
// registrado para ela (use stt_support_message() para o motivo).
std::unique_ptr<ITranscriptionBackend> create_stt_backend(const std::string& arch);

// Backend sintético de teste da interface (arch "luna-sintetico").
// NÃO transcreve fala. Só para testes e para o CLI com --sintetico.
std::unique_ptr<ITranscriptionBackend> create_synthetic_backend();

// CLI `luna transcrever ...` (src/transcrever_cli.cpp). argc/argv do
// processo inteiro: argv[1] == "transcrever".
int cmd_transcrever(int argc, char** argv);

}  // namespace stt
}  // namespace luna
